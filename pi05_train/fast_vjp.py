"""The derivative of the original model's actions, by hand (2026-12-17), for the derivative policy (pi05_train/derivative.py).

Between calls there is one frame period (67 ms) for J = d(actions) / d(hidden state before SigLIP layer `cut`) on the earlier frame and for
the next call's noise. Autograd takes 440 ms and more: it launches thousands of small kernels, and its batched backward pass works in
fp32 with whole-matrix masks. Here the forward pass keeps just what the backward pass needs, and R cotangents go back together as one
long matrix through the same few GEMMs the forward pass uses, transposed:

  F = FastVJP(model, cut)
  f = F.forward(h1, ids, eps)                 # one frame, one noise; f["x"]: the actions [H, A]
  kv = F.expert_backward(f, C)                # C [R, H, A] cotangents of the actions -> cotangents of every layer's K/V
  J = F.prefix_backward(f, kv)                # -> [R, 2, 256, 1152]

Cheaper, approximate backward passes: prefix_backward(units=0.25) sends the cotangents only through the MLP units that matter most on this
frame (a quarter of each layer's 16,384; the MLPs are 90% of the cost), and rows=content_rows(images) drops the rows of black padding.

The small model of the difference policy (pi05_train/train_diff.py --derivative): FastVJP(m, cut, time=0.7, skip=1, pool=True) runs its one
expert pass x_t - t v(x_t, t) on the pooled image tokens; expert_backward(cond=True) adds the gradient for the vector that --extra puts in.

No padding in the prompt (one frame at a time). expert_backward can take all 64 actions and prefix_backward only the directions that
matter (choose()). Test: tests/test_cpu.py, test_fast_vjp_matches_autograd.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from pi05_train.model import Pi05Torch, posemb_sincos  # noqa: F401

C1, C2 = (2.0 / torch.pi) ** 0.5, 0.044715


def gelu_slope(g: torch.Tensor) -> torch.Tensor:
    """d/dg of gelu(g, approximate='tanh')."""
    g = g.float()
    t = torch.tanh(C1 * (g + C2 * g**3))
    return 0.5 * (1 + t) + 0.5 * g * (1 - t * t) * C1 * (1 + 3 * C2 * g * g)


def rms_back(c: torch.Tensor, h: torch.Tensor, s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Cotangent of y = h s w, s = 1 / sqrt(mean(h^2) + eps): c [R, N, D], h [N, D], s [N, 1], w [D] or [N, D]."""
    c = c.float() * w
    return s * c - h.float() * (s**3 * (h.float() * c).mean(-1, keepdim=True))


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, back: bool = False) -> torch.Tensor:
    """RoPE of [..., N, D] with cos, sin [N, D / 2]; back: its transpose."""
    a, b = x.float().chunk(2, dim=-1)
    sin = -sin if back else sin
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """q [..., Q, d] over k, v [..., K, d] -> (probabilities, output)."""
    p = torch.softmax((q @ k.transpose(-1, -2)).float() * scale, dim=-1).to(q.dtype)
    return p, p @ v


def attend_back(c: torch.Tensor, p: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> tuple:
    """Cotangents of (q, k, v) for c [R, ..., Q, d] of attend()'s output."""
    cp = c @ v.transpose(-1, -2)
    cs = p * (cp - (p * cp).sum(-1, keepdim=True)) * scale
    return cs @ k, cs.transpose(-1, -2) @ q, p.transpose(-1, -2) @ c


def add_rms_back(x: torch.Tensor, c: torch.Tensor, h: torch.Tensor, s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x + rms_back(c, h, s, w)


def ln_back(c: torch.Tensor, z: torch.Tensor, s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Cotangent of layer_norm's input: z the normed input before its weight w, s = 1 / std."""
    c = c.float() * w
    return s * (c - c.mean(-1, keepdim=True) - z * (c * z).mean(-1, keepdim=True))


def add_ln_back(x: torch.Tensor, c: torch.Tensor, z: torch.Tensor, s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x + ln_back(c, z, s, w)


def rms_in(h: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """(h s w in h's dtype, s)."""
    s = torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + eps)
    return (h.float() * s * w).to(h.dtype), s


def glu_parts(g: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(gelu'(g) u, gelu(g), gelu(g) u)."""
    a = F.gelu(g, approximate="tanh")
    return (gelu_slope(g) * u).to(g.dtype), a, a * u


def rows3(cq: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Gemma's cotangents cq [R, 8 N, 256] and ck, cv [R, N, 256] (rotated q and k) as those of one qkv product's rows [R, N, 2560]."""
    r, n, d = cv.shape
    cq = rotate(cq.view(r, n, 8, d).transpose(1, 2), cos, sin, back=True).transpose(1, 2).reshape(r, n, 8 * d)
    return torch.cat([cq, rotate(ck, cos, sin, back=True), cv], dim=-1)


OPS = ("add_rms_back", "add_ln_back", "attend_back", "rms_in", "glu_parts", "rows3", "attend")  # what FastVJP calls through self.ops
PLAIN = types.SimpleNamespace(**{k: globals()[k] for k in OPS})


def compiled_ops() -> types.SimpleNamespace:
    """The same, each fused by torch.compile into a kernel or two (the prompt's length may vary)."""
    return types.SimpleNamespace(**{k: torch.compile(globals()[k], dynamic=True) for k in OPS})


def content_rows(images, prompt: int) -> torch.Tensor:
    """Prefix rows of the patches that hold picture (not letterbox padding), then the prompt's. images: uint8 [2, 224, 224, 3]."""
    from pi05_vllm import change

    at = []
    for c, x in enumerate(images):
        lo, hi = change.content_rows(x)
        at.append(256 * c + torch.arange(lo // 14 * 16, -(-hi // 14) * 16))
    return torch.cat([*at, 512 + torch.arange(prompt)])


class FastVJP:
    ops = PLAIN

    def __init__(self, m: Pi05Torch, cut: int = 14, schedule: str = "euler10", time: float | None = None, skip: int = 0, pool: bool = False):
        from pi05_vllm.sampler import get_schedule

        from pi05_train.train_distill import pool2_positions

        self.m, self.cut, self.pool = m, cut, pool
        self.pool_at = pool2_positions(2, m.device)  # made here: a CUDA graph cannot copy from the CPU
        self.sch = get_schedule(schedule) if time is None else types.SimpleNamespace(times=[time], steps=[-time], betas=[0.0])
        if any(self.sch.betas):
            raise ValueError(f"{schedule}: multistep schedules are not differentiated here")
        W, cat = m.w, lambda names: torch.cat([m.w[n + ".weight"] for n in names])  # noqa: E731
        self.L = m.L
        self.gemma = []
        for i in range(m.L):
            p = f"prefix_lm.layers.{i}."
            self.gemma.append({"qkv": cat([p + f"self_attn.{x}_proj" for x in "qkv"]), "n1": 1.0 + W[p + "input_layernorm.weight"].float(),
                               **({} if i >= m.L - 1 - skip else {
                                   "o": W[p + "self_attn.o_proj.weight"], "n2": 1.0 + W[p + "post_attention_layernorm.weight"].float(),
                                   "gu": cat([p + "mlp.gate_proj", p + "mlp.up_proj"]), "down": W[p + "mlp.down_proj.weight"]})})
        self.expert = []
        for i in range(m.L):
            p = f"expert.layers.{i}."
            self.expert.append({"qkv": cat([p + f"self_attn.{x}_proj" for x in "qkv"]), "o": W[p + "self_attn.o_proj.weight"],
                                "gu": cat([p + "mlp.gate_proj", p + "mlp.up_proj"]), "down": W[p + "mlp.down_proj.weight"]})
        self.mods = [self._mods(t) for t in self.sch.times]
        self.vit = []
        for i in range(cut, m.VL):
            p = f"vision_tower.vision_model.encoder.layers.{i}."
            self.vit.append({"qkv": cat([p + f"self_attn.{x}_proj" for x in "qkv"]), "o": W[p + "self_attn.out_proj.weight"],
                             "up": W[p + "mlp.fc1.weight"], "down": W[p + "mlp.fc2.weight"], "n1": W[p + "layer_norm1.weight"].float(),
                             "n2": W[p + "layer_norm2.weight"].float(),
                             "bias": [torch.cat([W[p + f"self_attn.{x}_proj.bias"] for x in "qkv"]), W[p + "self_attn.out_proj.bias"],
                                      W[p + "mlp.fc1.bias"], W[p + "mlp.fc2.bias"], W[p + "layer_norm1.bias"], W[p + "layer_norm2.bias"]]})

    def _mods(self, t: float) -> list:
        """Per expert layer the six adaRMS vectors at time t, then the final norm's two."""
        m = self.m
        c = m.time_cond(torch.tensor([t], device=m.device))
        get = lambda name: [x[0].float() for x in m.lin(c, name + ".dense", True).chunk(3, dim=-1)]  # noqa: E731
        out = [(get(f"expert.layers.{i}.input_layernorm"), get(f"expert.layers.{i}.post_attention_layernorm")) for i in range(m.L)]
        return out + [get("expert.norm")[:2]]

    def _angles(self, pos: torch.Tensor, d: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        rad = pos.float()[:, None] * 10_000.0 ** (-(2.0 / d) * torch.arange(d // 2, dtype=torch.float32, device=pos.device))
        return torch.cos(rad), torch.sin(rad)

    # ------------------------------------------------------------------------------------------------- forward, keeping what backward needs
    @staticmethod
    def _norm(h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + eps)

    def _siglip(self, x: torch.Tensor) -> tuple[torch.Tensor, list]:
        n, t, d = x.shape
        keep = []

        def norm(x, w, b):
            xf = x.float()
            c = xf - xf.mean(-1, keepdim=True)
            s = torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + 1e-6)
            z = c * s
            return (z * w + b).to(x.dtype), z, s

        for w in self.vit:
            bq, bo, bu, bd, b1, b2 = w["bias"]
            y, z1, s1 = norm(x, w["n1"], b1)
            q, k, v = F.linear(y, w["qkv"], bq).view(n, t, 3, 16, 72).permute(2, 0, 3, 1, 4)
            p, o = self.ops.attend(q, k, v, 72**-0.5)
            x = x + F.linear(o.transpose(1, 2).reshape(n, t, d), w["o"], bo)
            y, z2, s2 = norm(x, w["n2"], b2)
            g = F.linear(y, w["up"], bu)
            x = x + F.linear(F.gelu(g, approximate="tanh"), w["down"], bd)
            keep.append((z1, s1, q, k, v, p, z2, s2, gelu_slope(g).to(x.dtype)))
        W, q = self.m.w, "vision_tower.vision_model.post_layernorm."
        y, z, s = norm(x, W[q + "weight"].float(), W[q + "bias"].float())
        return F.linear(y, W["multi_modal_projector.weight"], W["multi_modal_projector.bias"]), [*keep, (z, s)]

    @torch.no_grad()
    def forward(self, h1: torch.Tensor, ids: list[int], eps: torch.Tensor) -> dict:
        """h1 [2, 256, 1152], the state before SigLIP layer `cut`; eps [H, A]."""
        m, dt = self.m, self.m.dtype
        img, vit = self._siglip(h1.to(dt))
        text, n = m.text(torch.as_tensor(ids, device=m.device)), 512 + len(ids)  # n: the first action's RoPE position
        pos = torch.arange(n, device=m.device)
        img = img.reshape(512, -1)
        if self.pool:
            img = img.view(2, 8, 2, 8, 2, -1).float().mean(dim=(2, 4)).reshape(128, -1).to(dt)  # pool2_rows
            pos = torch.cat([self.pool_at, pos[512:]])
        h, ang = torch.cat([img, text]), self._angles(pos)
        ea = self._angles(torch.arange(n, n + eps.shape[0], device=m.device))
        n = len(h)
        kv, gem = [], []
        for w in self.gemma:
            y, s1 = self.ops.rms_in(h, w["n1"])
            qkv = F.linear(y, w["qkv"])
            k, v = rotate(qkv[:, 2048:2304], *ang), qkv[:, 2304:]
            kv.append((k, v))
            if "o" not in w:
                gem.append((h, s1))
                continue
            q = rotate(qkv[:, :2048].view(n, 8, 256).transpose(0, 1), *ang).transpose(0, 1).reshape(8 * n, 256)
            p, o = self.ops.attend(q, k, v, 1 / 16)
            h2 = h + F.linear(o.view(n, 2048), w["o"])
            y, s2 = self.ops.rms_in(h2, w["n2"])
            slope_u, a, au = self.ops.glu_parts(*F.linear(y, w["gu"]).chunk(2, dim=-1))
            gem.append((h, s1, q, k, v, p, h2, s2, slope_u, a))
            h = h2 + F.linear(au, w["down"])
        # the expert: 10 steps on this K/V
        W, hz = m.w, eps.shape[0]
        steps, x = [], eps.float()
        for mods, dt_ in zip(self.mods, self.sch.steps):
            e, keep = F.linear(x.to(dt), W["expert.action_in_proj.weight"], W["expert.action_in_proj.bias"]), []
            for i, w in enumerate(self.expert):
                (sc, sh, ga), (sc2, sh2, ga2) = mods[i]
                s1 = self._norm(e)
                qkv = F.linear((e.float() * s1 * (1 + sc) + sh).to(dt), w["qkv"])
                q = rotate(qkv[:, :2048].view(hz, 8, 256).transpose(0, 1), *ea).transpose(0, 1).reshape(8 * hz, 256)
                k = torch.cat([kv[i][0], rotate(qkv[:, 2048:2304], *ea)])
                v = torch.cat([kv[i][1], qkv[:, 2304:]])
                p, o = self.ops.attend(q, k, v, 1 / 16)
                e2 = (e.float() + ga * F.linear(o.view(hz, 2048), w["o"]).float()).to(dt)
                s2 = self._norm(e2)
                slope_u, a, au = self.ops.glu_parts(*F.linear((e2.float() * s2 * (1 + sc2) + sh2).to(dt), w["gu"]).chunk(2, dim=-1))
                keep.append((e, s1, q, k, v, p, e2, s2, slope_u, a))
                e = (e2.float() + ga2 * F.linear(au, w["down"]).float()).to(dt)
            s, (sc, sh) = self._norm(e), mods[-1]
            out = F.linear((e.float() * s * (1 + sc) + sh).to(dt), W["expert.action_out_proj.weight"], W["expert.action_out_proj.bias"])
            steps.append((keep, e, s))
            x = x + dt_ * out.float()
        return {"x": x, "vit": vit, "gemma": gem, "steps": steps, "n": n, "images": len(img), "angles": ang, "expert_angles": ea}

    # ------------------------------------------------------------------------------------------------- backward
    def _mlp_back(self, c: torch.Tensor, w: dict, slope_u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        d = c @ w["down"]  # [R, N, ff]
        return torch.cat([d * slope_u, d * a], dim=-1) @ w["gu"]

    def _qkv_back(self, cq: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor, w: torch.Tensor, ang: tuple) -> torch.Tensor:
        """cq [R, 8 N, 256], ck, cv [R, N, 256] (rotated q and k) -> the cotangent of the normed input [R, N, D]."""
        return self.ops.rows3(cq, ck, cv, *ang) @ w

    @torch.no_grad()
    def expert_backward(self, f: dict, c: torch.Tensor, cond: bool = False):
        """c [R, H, A]: cotangents of the actions -> [(ck, cv)] per layer, [R, N, 256] each. cond: also the gradient [R, width] for a vector
        added to every action row's input embedding at every step."""
        W, n, dt = self.m.w, f["n"], self.m.dtype
        total: list = [None] * self.L
        cx, extra = c.float(), 0.0
        for (keep, e, s), mods, dt_ in zip(reversed(f["steps"]), reversed(self.mods), reversed(self.sch.steps)):
            sc, _ = mods[-1]
            ce = rms_back((dt_ * cx).to(dt) @ W["expert.action_out_proj.weight"], e, s, 1 + sc)
            for i in reversed(range(self.L)):
                w, ((sc, _, ga), (sc2, _, ga2)) = self.expert[i], mods[i]
                e1, s1, q, k, v, p, e2, s2, slope_u, a = keep[i]
                ce = self.ops.add_rms_back(ce, self._mlp_back((ce * ga2).to(dt), w, slope_u, a), e2, s2, 1 + sc2)
                r, hz = ce.shape[:2]
                co = ((ce * ga).to(dt) @ w["o"]).view(r, 8 * hz, 256)
                cq, ck, cv = self.ops.attend_back(co, p, q, k, v, 1 / 16)
                if total[i] is None:
                    total[i] = [ck[:, :n].clone(), cv[:, :n].clone()]
                else:
                    total[i][0] += ck[:, :n]
                    total[i][1] += cv[:, :n]
                ce = self.ops.add_rms_back(ce, self._qkv_back(cq, ck[:, n:], cv[:, n:], w["qkv"], f["expert_angles"]), e1, s1, 1 + sc)
            extra = extra + ce.sum(1)
            cx = cx + (ce.to(dt) @ W["expert.action_in_proj.weight"]).float()
        return (total, extra) if cond else total

    @staticmethod
    def gram(kv: list) -> torch.Tensor:
        return sum((g := t.flatten(1).float()) @ g.T for pair in kv for t in pair)

    @staticmethod
    def choose(kv: list, r: int) -> torch.Tensor:
        """[R0, r]: the combinations of the R0 cotangents that depend most on the K/V (largest eigenvectors of their Gram matrix)."""
        gram = FastVJP.gram(kv)
        return torch.linalg.eigh(gram.double().cpu())[1].flip(1)[:, :r].float().to(gram.device)

    def _unit_weight(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per MLP unit of Gemma layer i: |down's column| |gate's row| and |down's column| |up's row|."""
        if not hasattr(self, "_units"):
            self._units = {}
        if i not in self._units:
            w = self.gemma[i]
            gate, up = w["gu"].float().norm(dim=1).chunk(2)
            down = w["down"].float().norm(dim=0)
            self._units[i] = (down * gate, down * up)
        return self._units[i]

    @torch.no_grad()
    def compact(self, f: dict, units: float = 1.0, rows: torch.Tensor | None = None) -> list:
        """What prefix_backward reads per Gemma layer, for the rows and the fraction of MLP units it keeps."""
        out = []
        for i, (w, s) in enumerate(zip(self.gemma, f["gemma"])):
            pick = (lambda t: t) if rows is None else (lambda t: t.index_select(0, rows))
            if "o" not in w:
                out.append((pick(s[0]), pick(s[1]), w))
                continue
            h, s1, q, k, v, p, h2, s2, slope_u, a = s
            if rows is not None:
                n = len(h)
                eight = (rows[:, None] * 8 + torch.arange(8, device=rows.device)).reshape(-1)
                q, p = q.index_select(0, eight), p.index_select(0, eight).index_select(1, rows)
                h, s1, k, v, h2, s2, slope_u, a = (pick(t) for t in (h, s1, k, v, h2, s2, slope_u, a))
            if units < 1:
                g, u = self._unit_weight(i)
                size = slope_u.float().pow(2).sum(0) * g**2 + a.float().pow(2).sum(0) * u**2
                at = size.topk(int(units * len(size)), sorted=False).indices
                slope_u, a = slope_u.index_select(1, at), a.index_select(1, at)
                w = {**w, "down": w["down"].index_select(1, at), "gu": w["gu"].index_select(0, torch.cat([at, at + len(size)]))}
            out.append((h, s1, q, k, v, p, h2, s2, slope_u, a, w))
        return out

    @torch.no_grad()
    def prefix_backward(self, f: dict, kv: list, units: float = 1.0, rows: torch.Tensor | None = None, small: list | None = None,
                        text: bool = False):
        """[(ck, cv)] per Gemma layer -> J [R, 2, 256, 1152]; with text also d(outputs) / d(the prompt's embedding rows) [R, T, 2048].
        units, rows: approximations (the module's docstring); small: compact()'s result, if it was made already."""
        dt, ch = self.m.dtype, None
        small = self.compact(f, units, rows) if small is None else small
        ang = f["angles"] if rows is None else tuple(t.index_select(0, rows) for t in f["angles"])
        if rows is not None:
            kv = [tuple(t.index_select(1, rows) for t in pair) for pair in kv]
        for i in reversed(range(self.L)):
            s, (ck, cv) = small[i], kv[i]
            w = s[-1]
            if "o" in w:
                _, _, q, k, v, p, h2, s2, slope_u, a, _ = s
                ch = self.ops.add_rms_back(ch, self._mlp_back(ch.to(dt), w, slope_u, a), h2, s2, w["n2"])
                r, n, _ = ch.shape
                cq, ck2, cv2 = self.ops.attend_back(self._o_back(ch.to(dt), w).view(r, 8 * n, 256), p, q, k, v, 1 / 16)
                back = self._gemma_qkv_back(cq, ck + ck2, cv + cv2, w, ang)
            else:  # the last layer: K/V only
                back = torch.cat([rotate(ck, *ang, back=True), cv], dim=-1) @ w["qkv"][2048:]
            ch = rms_back(back, s[0], s[1], w["n1"]) if ch is None else self.ops.add_rms_back(ch, back, s[0], s[1], w["n1"])
        if rows is not None:  # the dropped rows' cotangents are 0
            ch = torch.zeros(len(ch), f["n"], ch.shape[-1], device=ch.device, dtype=ch.dtype).index_copy_(1, rows, ch)
        J = self._siglip_backward(f, ch)
        return (J, ch[:, f["images"]:]) if text else J

    def _gemma_qkv_back(self, cq: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor, w: dict, ang: tuple) -> torch.Tensor:
        return self._qkv_back(cq, ck, cv, w["qkv"], ang)

    def _o_back(self, c: torch.Tensor, w: dict) -> torch.Tensor:
        return c @ w["o"]

    def _vit_mlp_back(self, c: torch.Tensor, w: dict, slope: torch.Tensor) -> torch.Tensor:
        return ((c @ w["down"]) * slope) @ w["up"]

    def _vit_qkv_back(self, c: torch.Tensor, w: dict) -> torch.Tensor:
        return c @ w["qkv"]

    def _siglip_backward(self, f: dict, ch: torch.Tensor) -> torch.Tensor:
        """Cotangents of the prefix rows -> projector, post-norm, SigLIP's last layers -> [R, 2, 256, 1152]."""
        dt, r, ch = self.m.dtype, len(ch), ch[:, : f["images"]]
        if self.pool:  # each pooled row is the mean of 2 x 2 patches
            ch = 0.25 * ch.view(r, 2, 8, 1, 8, 1, -1).expand(-1, -1, -1, 2, -1, 2, -1).reshape(r, 512, -1)
        n, t = f["vit"][0][0].shape[:2] if len(f["vit"]) > 1 else f["vit"][-1][0].shape[:2]
        W, q_ = self.m.w, "vision_tower.vision_model.post_layernorm."

        cx = ln_back(ch.to(dt).view(r, n, t, -1) @ W["multi_modal_projector.weight"], *f["vit"][-1], W[q_ + "weight"].float())
        for w, (z1, s1, q, k, v, p, z2, s2, slope) in zip(reversed(self.vit), reversed(f["vit"][:-1])):
            cx = self.ops.add_ln_back(cx, self._vit_mlp_back(cx.to(dt), w, slope), z2, s2, w["n2"])
            co = self._o_back(cx.to(dt), w).view(r, n, t, 16, 72).transpose(2, 3)
            cq, ck, cv = self.ops.attend_back(co, p, q, k, v, 72**-0.5)
            c3 = torch.stack([cq, ck, cv], dim=0).permute(1, 2, 4, 0, 3, 5).reshape(r, n, t, 3 * 1152)
            cx = self.ops.add_ln_back(cx, self._vit_qkv_back(c3, w), z1, s1, w["n1"])
        return cx
