"""The prepared track in the serving engine (2026-12-16): pi05_train/bridge.py's policy on the fast lane.

  lane = Pi05FastPath.from_llm(llm, lossy="schedule=euler1,depth=skip:1")     # the checkpoint with the expert's LoRA merged
  fast = PreparedLane(lane, "checkpoints/b1/bridge.pt")
  fast.prepare(images, token_ids, state)         # between calls, on every streamed frame: full SigLIP and Gemma
  actions = fast.call(images, state, noise)      # on a call, with the next frame: [H - 1, action_dim], normalised

Gemma does not run on the newest frame: call() corrects the K/V of the frame prepare() saw with a small network that reads
the newest images through a copy of SigLIP's first layers. Only call() counts as latency; say so wherever it is reported.
call() needs a prepare() on the frame one step (1/15 s) before. call_or_full() falls back to the full model when there is
none, when it is too old, or when the images changed suddenly (pi05_vllm/change.py):

  fast = PreparedLane(h2_lane, "checkpoints/b3/bridge.pt")                       # the lane on the original checkpoint
  actions, why = fast.call_or_full(images, state, noise, lambda: h2_lane.infer(images, token_ids, noise))  # why: "" = fast

With a bridge.pt that holds the trained expert ("expert", written by export()), the lane can be any full-prefix lane on the
original checkpoint, H2 included: the prepared policy then runs its own copy of the expert beside the lane's.
"""

from __future__ import annotations

import copy
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm import change
from pi05_vllm.ops import vit_kernels as vk
from pi05_vllm.ops.bridge_kernels import kv_update
from pi05_vllm.quant_formats import encode


TUNED = pathlib.Path(__file__).resolve().parents[1] / "results/tuned_bridge.json"


def _fp8(pair: tuple) -> tuple:
    """(weight, bias) -> (E4M3 codes, row scales, bias)."""
    codes, scales = encode(pair[0].float(), "fp8_channel")
    return codes.contiguous().view(torch.float8_e4m3fn), scales.float().reshape(-1).contiguous(), pair[1]


def _twin(mod: torch.nn.Module) -> torch.nn.Module:
    """A module that shares every tensor and submodule with mod, but can have its own put in their place."""
    new = copy.copy(mod)
    for k in ("_modules", "_parameters", "_buffers"):
        new.__dict__[k] = dict(mod.__dict__[k])
    return new


@torch.no_grad()
def own_expert(expert, weights: dict[str, torch.Tensor], fp8_mlp: bool):
    """The engine's action expert with other linear weights (checkpoint names; what export() stores), sharing the rest:
    adaRMS tables, projections, attention workspace. fp8_mlp: the MLPs as weights=q1v runs them (E4M3, row scales)."""
    from pi05_vllm.ops.quant_linear import SkinnyWeight
    from pi05_vllm.quant_apply import _fuse

    ex, fused = _twin(expert), _fuse(weights)
    ex._qkv_rope_w = ex._side = ex.cond = ex.hidden_out = None
    ex.layers = torch.nn.ModuleList(_twin(layer) for layer in expert.layers)
    for i, layer in enumerate(ex.layers):
        for block, names in (("self_attn", ("qkv_proj", "o_proj")), ("mlp", ("gate_up_proj", "down_proj"))):
            b = _twin(getattr(layer, block))
            setattr(layer, block, b)
            for n in names:
                mod, w = _twin(getattr(b, n)), fused.pop(f"expert.layers.{i}.{block}.{n}.weight")
                if w.shape != mod.weight.shape:
                    raise ValueError(f"expert layer {i} {n}: {tuple(w.shape)}, the engine has {tuple(mod.weight.shape)}")
                mod.weight = torch.nn.Parameter(w.to(mod.weight.device, mod.weight.dtype).contiguous(), requires_grad=False)
                mod._pi05_kernel = (SkinnyWeight.from_codes(*encode(mod.weight.float(), "fp8_channel"), "fp8_channel",
                                                            mod.weight.device) if fp8_mlp and block == "mlp" else None)
                setattr(b, n, mod)
    if fused:
        raise ValueError(f"not the expert's linears: {sorted(fused)[:5]}")
    if ex.use_fused_epilogues or ex.splitk_rope:
        ex.refresh_fused_weights()
    return ex


class PreparedLane:
    def __init__(self, lane, weights: str | dict, fp8: bool = True, noise: float = 1.0):
        """weights: a bridge.pt written by pi05_train/bridge.py export(), or its contents. fp8: the SigLIP copy's qkv, fc1
        and fc2 in W8A8 (as weights=q1v runs the original SigLIP); False: bf16. noise: scale of the starting noise (the
        gripper's stays 1), part of the policy's quality configuration."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        self.lane, self._fa = lane, flash_attn_varlen_func
        st = torch.load(weights, map_location="cpu", weights_only=False) if isinstance(weights, str) else weights
        self.cfg = c = {"state_token": True, "passes": 1, "predict": False, "kv_from": 0, **st["cfg"]}
        self.schedule = f"euler{c['passes']}"
        if lane.lossy.tokens != "all" or lane.n_img != 512:
            raise ValueError(f"this network needs tokens=all, not {lane.lossy}")
        if st.get("expert"):
            self.expert, self.pooler = own_expert(lane.expert, st["expert"], lane.lossy.weights != "bf16"), _twin(lane.pooler)
            self.pooler.expert, self.pooler.actions = self.expert, torch.zeros_like(lane.pooler.actions)
        elif lane.schedule != self.schedule or lane.head is not None:
            raise ValueError(f"without its own expert the network needs a lane with schedule={self.schedule}, not {lane.lossy}")
        else:
            self.expert, self.pooler = lane.expert, lane.pooler
        if vk.TUNED_VIT and TUNED.exists():  # tiles for the network's shapes at 128 rows (bench/bridge_tune.py)
            vk.load_tuned_vit(str(TUNED))
        self.fp8 = fp8
        dev, bf = lane.device, torch.bfloat16
        self.dev, self.ni, self.k0, self.late = dev, lane.n_img, c["kv_from"], c["late"]
        self.layers = c["layers"] - self.k0  # the corrected ones; below them the image rows stay as prepare() left them
        w = {k: v.to(dev, bf) for k, v in {**st["fast"], **{"net." + k: v for k, v in st["net"].items()}}.items()
             if k != "net.kv_unit"}
        # ---- the copy of SigLIP: fp32 patch embedding, vLLM's fused qkv layout
        e = "vision_tower.vision_model.embeddings."
        self.patch_w, self.patch_b, self.vit_pos = (w[e + k].float().contiguous() for k in (
            "patch_embedding.weight", "patch_embedding.bias", "position_embedding.weight"))
        self.vit = []
        for i in range(c["vit_layers"]):
            p = f"vision_tower.vision_model.encoder.layers.{i}."
            q = {k: torch.cat([w[f"{p}self_attn.{x}_proj.{k}"] for x in "qkv"]).contiguous() for k in ("weight", "bias")}
            self.vit.append({"ln1": (w[p + "layer_norm1.weight"], w[p + "layer_norm1.bias"]), "qkv": (q["weight"], q["bias"]),
                             "o": (w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"]),
                             "ln2": (w[p + "layer_norm2.weight"], w[p + "layer_norm2.bias"]),
                             "up": (w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"]),
                             "down": (w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"])})
            if fp8:
                self.vit[-1].update({k: _fp8(self.vit[-1][k]) for k in ("qkv", "up", "down")})
        # ---- the network. in_new(a) + in_diff(4 (a - b)) + stale + pos = (in_new + 4 in_diff)(a) + what prepare() stores
        n, d = "net.", c["width"]
        self.heads = c["heads"]
        diff = st["net"]["in_diff.weight"].to(dev).float()
        self.w_new = (st["net"]["in_new.weight"].to(dev).float() + 4.0 * diff).to(bf).contiguous()
        self.b_new, self.w_old = w[n + "in_new.bias"], (-4.0 * diff).to(bf).contiguous()
        self.w_stale, self.pos = w[n + "in_stale.weight"], w[n + "pos"]
        self.state = [(w[f"{n}in_state.{i}.weight"], w[f"{n}in_state.{i}.bias"]) for i in (0, 2)]
        pair = lambda k: (w[k + ".weight"], w[k + ".bias"])  # noqa: E731
        self.blocks = [{"ln1": pair(f"{n}blocks.{i}.n1"), "qkv": pair(f"{n}blocks.{i}.qkv"), "o": pair(f"{n}blocks.{i}.o"),
                        "ln2": pair(f"{n}blocks.{i}.n2"), "up": pair(f"{n}blocks.{i}.up"),
                        "down": pair(f"{n}blocks.{i}.down")} for i in range(c["depth"])]
        self.norm, self.out_cond = pair(n + "norm"), pair(n + "out_cond")
        unit = st["net"]["kv_unit"].to(dev).float()[:, :, None].expand(-1, -1, 256).reshape(-1).repeat(4)  # one per output
        self.out_kv = ((st["net"]["out_kv.weight"].to(dev).float() * unit[:, None]).to(bf).contiguous(),
                       (st["net"]["out_kv.bias"].to(dev).float() * unit).to(bf).contiguous())
        self.ln_one = {m: (torch.ones(m, device=dev, dtype=bf), torch.zeros(m, device=dev, dtype=bf)) for m in (1152, 2048)}
        # ---- geometry: image row -> (2x2 cell, place in it); cells() as a row permutation
        rows = torch.arange(self.ni).view(2, 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(-1, 4)  # [cells, 4] image rows
        self.perm = rows.reshape(-1).to(dev)
        place = torch.empty(self.ni, dtype=torch.int64)
        place[rows.reshape(-1)] = torch.arange(self.ni)
        self.y_off = (place * (self.layers * 512)).to(dev)
        self.n_cells = self.ni // 4
        # ---- buffers: what prepare() leaves for the calls
        self.kv_old = torch.zeros(self.layers, self.ni, 512, dtype=bf, device=dev)
        self.ctx = torch.zeros(self.n_cells, d, dtype=bf, device=dev)
        self.h_rec = {i: torch.zeros(lane.max_tokens, 2048, dtype=bf, device=dev) for i in c["stale_layers"]}
        self.s_old, self.s_pred = np.zeros(8, np.float32), np.zeros(8, np.float32)
        n_state = 4 * 8 * (3 if c["predict"] else 2)
        size, ha = lane.image_size, lane.horizon * lane.action_dim
        n_pix = 2 * size * size * 3
        self.h_in = torch.zeros(n_pix + n_state + 4 * ha, dtype=torch.uint8, pin_memory=True)  # pixels | states | noise
        self.d_in = torch.zeros_like(self.h_in, device=dev)
        hn = self.h_in.numpy()
        self.np_pixels = hn[:n_pix].reshape(2, size, size, 3)
        self.np_state = hn[n_pix : n_pix + n_state].view(np.float32).reshape(-1, 8)
        self.np_noise = hn[n_pix + n_state :].view(np.float32).reshape(lane.horizon, lane.action_dim)
        self.pixels = self.d_in[:n_pix].view(2, size, size, 3)
        self.state_in = self.d_in[n_pix : n_pix + n_state].view(torch.float32).view(1, -1)
        self.noise = self.d_in[n_pix + n_state :].view(torch.float32).view(lane.horizon, lane.action_dim)
        self.h_out = torch.zeros(lane.horizon, lane.action_dim, dtype=torch.float32, pin_memory=True)
        self.done = torch.cuda.Event()
        self.g_prepare: dict[int, torch.cuda.CUDAGraph] = {}
        self.g_call = None
        self.noise_gain = None if noise == 1.0 else np.full(lane.action_dim, noise, np.float32)
        if self.noise_gain is not None:
            self.noise_gain[7] = 1.0
        self.prepared_at = float("-inf")
        self.rows = self.sharp_old = None  # content rows and sharpness of the prepared images (pi05_vllm/change.py)

    # ------------------------------------------------------------------------------------------- graph bodies
    def _layer(self, h: torch.Tensor, w: dict, n: int, seq: int, heads: int, eps: float) -> None:
        """One pre-norm transformer layer (SigLIP's, and BridgeNet's: the same structure) on h [n * seq, D], in place."""
        rows, d = h.shape
        hd = d // heads

        def linear(name: str, src, **kw) -> torch.Tensor:  # src: bf16 rows, or (codes, scales) from a quantising norm
            if len(w[name]) == 2:
                return vk.vit_gemm(src, w[name][0], bias=w[name][1], **kw)
            q, s = src if isinstance(src, tuple) else vk.token_quant(src)
            return vk.vit_gemm(q, w[name][0], a_scale=s, w_scale=w[name][1], bias=w[name][2], **kw)

        qkv = linear("qkv", vk.layer_norm(h, *w["ln1"], eps, quant=len(w["qkv"]) == 3))
        if self.lane.vit_attn and seq & (seq - 1) == 0:
            o = vk.vit_attention(qkv, n, seq, heads, hd, hd**-0.5)
        else:
            o = torch.empty(rows, heads, hd, dtype=h.dtype, device=h.device)
            cu = self.lane._vit_cu(n, seq)
            q, k, v = (qkv[:, i * d : (i + 1) * d].view(rows, heads, hd) for i in range(3))
            self._fa(q, k, v, max_seqlen_q=seq, cu_seqlens_q=cu, max_seqlen_k=seq, cu_seqlens_k=cu, softmax_scale=hd**-0.5,
                     causal=False, out=o, fa_version=2)
            o = o.view(rows, d)
        vk.vit_gemm(o, w["o"][0], bias=w["o"][1], residual=h, out=h)
        mid = linear("up", vk.layer_norm(h, *w["ln2"], eps, quant=len(w["up"]) == 3), gelu=True)
        linear("down", mid, residual=h, out=h)

    def _features(self, pixels: torch.Tensor) -> torch.Tensor:
        """The fast tower's normed features as 2x2 cells: [128, 4 * 1152]."""
        x = pixels.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
        x = F.conv2d(x, self.patch_w, self.patch_b, stride=self.lane.patch_size).flatten(2).transpose(1, 2) + self.vit_pos
        h = x.to(torch.bfloat16).reshape(self.ni, -1).contiguous()
        for w in self.vit:
            self._layer(h, w, 2, 256, 16, 1e-6)
        return vk.layer_norm(h, *self.ln_one[1152], 1e-5).index_select(0, self.perm).view(self.n_cells, -1)

    def _prepare_body(self, tb: int) -> None:
        lane = self.lane
        lane.record_h = self.h_rec_view(lane.n_img + tb)
        try:
            lane._prefix_layers(lane._embed(tb), tb)
        finally:
            lane.record_h = None
        self.kv_old.copy_(lane.stash[self.k0 : self.k0 + self.layers, : self.ni])
        stale = [vk.layer_norm(self.h_rec[i][: self.ni], *self.ln_one[2048], 1e-5).index_select(0, self.perm)
                 .view(self.n_cells, 4, -1).float().mean(1) for i in self.cfg["stale_layers"]]
        x = F.linear(torch.cat(stale, dim=-1).to(torch.bfloat16), self.w_stale) + self.pos
        self.ctx.copy_(x + F.linear(self._features(lane.pixels), self.w_old))

    def h_rec_view(self, rows: int) -> dict:
        return {i: b[:rows] for i, b in self.h_rec.items()}

    def _network_body(self) -> torch.Tensor:
        """Newest pixels and states -> the corrected K/V in the stash; returns the expert's extra vector [width]."""
        n, tok = self.n_cells, self.cfg["state_token"]
        s = F.linear(F.silu(F.linear(self.state_in.to(torch.bfloat16), *self.state[0])), *self.state[1])
        x = torch.empty(n + tok, self.cfg["width"], dtype=torch.bfloat16, device=self.dev)
        vk.vit_gemm(self._features(self.pixels), self.w_new, bias=self.b_new, residual=self.ctx if tok else self.ctx + s, out=x[:n])
        if tok:
            x[n:].copy_(s)
        for w in self.blocks:
            self._layer(x, w, 1, n + tok, self.heads, 1e-5)
        x = vk.layer_norm(x, *self.norm, 1e-5)
        y = vk.vit_gemm(x[:n], self.out_kv[0], bias=self.out_kv[1])
        lane = self.lane
        kv_update(y, self.y_off, lane.positions[: self.ni], lane.prefix.rope_cos, lane.prefix.rope_sin, self.kv_old,
                  lane.stash[self.k0 : self.k0 + self.layers])
        return F.linear(x[n:] if tok else x.float().mean(0, keepdim=True).to(x.dtype), *self.out_cond)[0]

    def _expert_body(self, cond: torch.Tensor) -> None:
        self.expert.cond = cond
        try:
            self.pooler._run_loop(prefix_len=self.lane.slot_len, noise=self.noise, position_offset=self.lane.pos_len)
        finally:
            self.expert.cond = None

    # ------------------------------------------------------------------------------------------- calls
    @torch.inference_mode()
    def prepare(self, images_u8, token_ids, state: np.ndarray, predicted: np.ndarray | None = None) -> None:
        """The full prefix on one frame. state: the 8 normalised state entries (clipped to [-2, 2] as in training).
        predicted (networks with predict): the state expected at the next frame (openpi_compat.predict_state), normalised;
        token_ids must be the prompt with that state."""
        if self.cfg["predict"] != (predicted is not None):
            raise ValueError("this network was trained " + ("with" if self.cfg["predict"] else "without") + " a predicted state")
        lane, t = self.lane, len(token_ids)
        tb = lane.bucket(t)
        lane._ensure_weights()
        if tb not in self.g_prepare:
            lane._prime_staging(tb)
            self.g_prepare[tb] = lane._capture(lambda: self._prepare_body(tb))
        for k in range(2):
            np.copyto(lane.np_pixels[k], images_u8[k], casting="no")
        lane.np_ids[:t], lane.np_ids[t:tb] = token_ids, 0
        lane.np_len[0], lane.np_len[1] = lane.n_img + t, lane.img_tokens + t
        lane.d_in.copy_(lane.h_in, non_blocking=True)
        self.g_prepare[tb].replay()
        self.s_old[:] = np.clip(state, -2.0, 2.0)
        if predicted is not None:
            self.s_pred[:] = np.clip(predicted, -2.0, 2.0)
        if self.g_call is None:  # needs a prefix in the stash
            torch.cuda.synchronize()
            with self.expert.using_schedule(self.schedule):
                self.g_call = lane._capture(lambda: self._expert_body(self._network_body()))
        self.rows = [change.content_rows(x) for x in images_u8]
        self.sharp_old = change.sharpness(images_u8, self.rows)
        self.prepared_at = time.perf_counter()

    @torch.inference_mode()
    def call(self, images_u8, state: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Actions [H - late, action_dim] for the newest frame; action j starts from noise[j]."""
        self._launch(images_u8, state, noise)
        return self._finish()

    @torch.inference_mode()
    def call_or_full(self, images_u8, state: np.ndarray, noise: np.ndarray, full, max_change: float = 0.08,
                     max_age: float = 0.1) -> tuple[np.ndarray, str]:
        """(actions, why): call()'s, or full()'s (the strict lane on the newest frame) with why = "age" when the last
        prepare() is missing or more than max_age seconds old, or "change" when the images' sharpness changed by more than
        max_change. The check runs on the CPU while the GPU already computes call(), so it costs the fast calls nothing; a
        "change" call takes both times. full() overwrites the prefix K/V: prepare() has to run again before the next call."""
        if time.perf_counter() - self.prepared_at > max_age:
            self.prepared_at = float("-inf")
            return full(), "age"
        self._launch(images_u8, state, noise)
        if change.change(change.sharpness(images_u8, self.rows), self.sharp_old) > max_change:
            self.prepared_at = float("-inf")
            return full(), "change"
        return self._finish(), ""

    def _launch(self, images_u8, state: np.ndarray, noise: np.ndarray) -> None:
        if self.prepared_at == float("-inf"):
            raise RuntimeError("call() needs a prepare() on the frame before")
        for k in range(2):
            np.copyto(self.np_pixels[k], images_u8[k], casting="no")
        s = np.clip(state, -2.0, 2.0)
        self.np_state[0], self.np_state[1] = s, 16.0 * (s - self.s_old)
        if self.cfg["predict"]:
            self.np_state[2] = 16.0 * (s - self.s_pred)
        keep = len(noise) - self.late
        self.np_noise[self.late :], self.np_noise[: self.late] = noise[:keep], noise[keep:]
        if self.noise_gain is not None:
            self.np_noise *= self.noise_gain
        self.d_in.copy_(self.h_in, non_blocking=True)
        self.g_call.replay()
        self.h_out.copy_(self.pooler.actions, non_blocking=True)
        self.done.record()

    def _finish(self) -> np.ndarray:
        while not self.done.query():  # spin, as Pi05FastPath.infer
            pass
        return self.h_out.numpy()[self.late :].copy()

    @torch.inference_mode()
    def profile_stages(self, iters: int = 300) -> dict[str, float]:
        """GPU ms per stage of a call, each captured as its own graph, and of the whole graph."""
        cond = torch.zeros(self.cfg["width"], dtype=torch.bfloat16, device=self.dev)
        feats = torch.zeros(self.n_cells, 4 * 1152, dtype=torch.bfloat16, device=self.dev)
        with self.expert.using_schedule(self.schedule):
            graphs = {"siglip": self.lane._capture(lambda: feats.copy_(self._features(self.pixels))),
                      "siglip_network": self.lane._capture(lambda: cond.copy_(self._network_body())),
                      "expert": self.lane._capture(lambda: self._expert_body(cond))}
        graphs["total"] = self.g_call
        out = {}
        for name, g in graphs.items():
            g.replay()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            out[name] = round(a.elapsed_time(b) / iters, 4)
        return out
