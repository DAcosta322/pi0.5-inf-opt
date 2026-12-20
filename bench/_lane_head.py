# pi05_vllm/derivative_lane.py as committed at 5bbda6c, kept for bench/lane_repro.py --impl head (REPORT.md, "The lane's reproducibility", 2026-12-19).
"""The derivative policy in the serving engine (2026-12-17; pi05_train/train_diff.py --derivative, REPORT.md "The small model's derivative").

  fast = DerivativeLane(full, "checkpoints/<run>", ranks=8)          # full: the original model's lane, 10 steps
  fast.prepare(images, token_ids, s_old, s_pred, noise)              # between calls, on every streamed frame; token_ids: the prompt with the
                                                                     # state expected at the next frame, noise [H, action_dim]: the next call's
  actions = fast.call(images, s_new)                                 # on a call, with the next frame: [8, 8], normalised
  actions, why = fast.call_or_full(images, s_new, token_ids, noise, strict)        # or the strict lane's after a sudden change

Between calls the full model finishes its actions x_old on the earlier frame, and the small model S is differentiated there: J = d(first 8
actions) / d(state before SigLIP layer `cut`), reduced to the `ranks` combinations that matter most (pi05_train/fast_vjp.py). A call runs only
S's first `cut` SigLIP layers on the newest frame: x = x_old + U J (h(newest) - h(earlier)) + the state's parts.

Only call() counts as latency. **Only those SigLIP layers see the newest frame; everything after them is a derivative taken on the earlier
one**: say both wherever it is reported, with how often the fallback is taken and what it costs. s_*: the 8 normalised state entries.
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from pi05_vllm import change
from pi05_vllm.ops import vit_kernels as vk
from pi05_vllm.prepared import PreparedLane, _fp8

ROWS = 8  # the actions a call returns


def _small_vjp():
    """FastVJP with the backward pass's products through Gemma and SigLIP on the engine's FP8 GEMMs: codes with one scale per row of the
    transposed weights, and one per row of the cotangents. Tiles: results/tuned_back.json (bench/tune_back.py)."""
    from pi05_train.fast_vjp import FastVJP, compiled_ops
    from pi05_vllm.ops.back_kernels import mul_quant

    file = pathlib.Path(__file__).resolve().parents[1] / "results/tuned_back.json"
    tiles = {tuple(map(int, k.split(","))): vk.VitGemmConfig(*v) for k, v in json.loads(file.read_text())["tiles"].items()} if file.exists() else {}
    codes = lambda m: _fp8((m.t().contiguous(), None))[:2]  # noqa: E731 - of the transposed matrix

    class EngineVJP(FastVJP):
        def __init__(self, *a, compiled: bool = True, **kw):
            super().__init__(*a, **kw)
            if compiled:
                self.ops = compiled_ops()
            for w in self.gemma:
                if "down" in w:
                    gate, up = w["gu"].chunk(2)
                    w["back"] = {"down": codes(w["down"]), "gate": codes(gate), "up": codes(up), "qkv": codes(w["qkv"]), "o": codes(w["o"])}
            for w in self.vit:
                w["back"] = {k: codes(w[k]) for k in ("down", "up", "qkv", "o")}

        @staticmethod
        def _times(c: torch.Tensor, w: tuple, add: torch.Tensor | None = None, by: torch.Tensor | None = None) -> torch.Tensor:
            """(c [..., K], times by [rows, K]) @ the FP8 matrix [K, N] (+ add, in place)."""
            x = c.reshape(-1, c.shape[-1]).contiguous()
            q, s = vk.token_quant(x) if by is None else mul_quant(x, by.reshape(-1, by.shape[-1]).contiguous())
            out = vk.vit_gemm(q, w[0], a_scale=s, w_scale=w[1], cfg=tiles.get(tuple(w[0].shape)), **({} if add is None else {"residual": add, "out": add}))
            return out if add is not None else out.view(*c.shape[:-1], -1)

        def _mlp_back(self, c, w, slope_u, a):
            if "back" not in w:
                return super()._mlp_back(c, w, slope_u, a)
            b = w["back"]
            d = self._times(c, b["down"])
            out = self._times(d, b["gate"], by=slope_u).view(-1, c.shape[-1])
            return self._times(d, b["up"], add=out, by=a).view(c.shape)

        def _gemma_qkv_back(self, cq, ck, cv, w, ang):
            return self._times(self.ops.rows3(cq, ck, cv, *ang), w["back"]["qkv"]) if "back" in w else super()._gemma_qkv_back(cq, ck, cv, w, ang)

        def _o_back(self, c, w):
            return self._times(c, w["back"]["o"])

        def _vit_mlp_back(self, c, w, slope):
            return self._times(self._times(c, w["back"]["down"]), w["back"]["up"], by=slope)

        def _vit_qkv_back(self, c, w):
            return self._times(c, w["back"]["qkv"])

    return EngineVJP


class DerivativeLane:
    _layer = PreparedLane._layer  # one SigLIP layer on the engine's kernels

    def __init__(self, full, small_dir, ranks: int = 8, cap: float = 0.0, cut: int | None = None, sd=None, fp8: bool = True):
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        from pi05_train.fast_vjp import FastVJP
        from pi05_train.model import Pi05Torch
        from pi05_train.train_diff import Extra

        if fp8:
            FastVJP = _small_vjp()  # noqa: N806

        self.full = self.lane = full
        self._fa, self.dev, self.r, self.cap, dev = flash_attn_varlen_func, full.device, ranks, cap, full.device
        note = json.loads((pathlib.Path(small_dir) / "config.json").read_text()).get("distilled") or {}
        self.cut, self.t = int(cut or note["derivative"]), float(note.get("time", 0.7))
        if cut is None and note.get("rows") != "same":
            raise ValueError(f"{small_dir}: trained with --rows {note.get('rows', 'late')}; this lane reads the earlier actions at the same rows")
        self.sd = np.asarray(note["cap_sd"] if sd is None else sd, np.float32)
        file = pathlib.Path(__file__).resolve().parents[1] / "results/derivative_size_sd.json"
        self.size_sd, self.size = np.asarray(json.loads(file.read_text())["sd"], np.float32), float("nan")  # the scorer's units
        small = Pi05Torch(str(small_dir), device=dev)
        self.vjp = FastVJP(small, self.cut, time=self.t, skip=int(note.get("skip", 0)), pool=True)
        self.C = torch.zeros(ROWS * 8, full.horizon, full.action_dim, device=dev)
        for i in range(ROWS * 8):
            self.C[i, i // 8, i % 8] = 1.0 / float(self.sd[i % 8])
        self.extra = None
        if note.get("extra"):
            ex = Extra(small.width, full.horizon - 1)
            ex.load_state_dict(torch.load(pathlib.Path(small_dir) / "extra.pt", map_location="cpu", weights_only=True))
            self.extra = {k: v.float().numpy() for k, v in ex.state_dict().items()}
        # ---- S's first SigLIP layers, as prepared.py holds its copy
        w, e = small.w, "vision_tower.vision_model.embeddings."
        self.patch_w, self.patch_b, self.vit_pos = (w[e + k].float().contiguous() for k in (
            "patch_embedding.weight", "patch_embedding.bias", "position_embedding.weight"))
        self.vit = []
        for i in range(self.cut):
            p = f"vision_tower.vision_model.encoder.layers.{i}."
            pair = lambda n: (w[p + n + ".weight"], w[p + n + ".bias"])  # noqa: E731
            q = {k: torch.cat([w[f"{p}self_attn.{x}_proj.{k}"] for x in "qkv"]).contiguous() for k in ("weight", "bias")}
            self.vit.append({"ln1": pair("layer_norm1"), "qkv": (q["weight"], q["bias"]), "o": pair("self_attn.out_proj"), "ln2": pair("layer_norm2"),
                             "up": pair("mlp.fc1"), "down": pair("mlp.fc2")})
            if fp8:
                self.vit[-1].update({k: _fp8(self.vit[-1][k]) for k in ("qkv", "up", "down")})
        # ---- buffers
        size = full.image_size
        self.h_in = torch.zeros(2 * size * size * 3, dtype=torch.uint8, pin_memory=True)
        self.d_in = torch.zeros_like(self.h_in, device=dev)
        self.np_pixels, self.pixels = self.h_in.numpy().reshape(2, size, size, 3), self.d_in.view(2, size, size, 3)
        self.h1 = torch.zeros(512, 1152, dtype=torch.bfloat16, device=dev)
        self.J = torch.zeros(ranks, 512 * 1152, dtype=torch.float32, device=dev)
        self.coef = torch.zeros(ranks, dtype=torch.float32, device=dev)
        self.h_out = torch.zeros(ranks, dtype=torch.float32, pin_memory=True)
        self.done = torch.cuda.Event()
        self.g_hidden = full._capture(lambda: self.h1.copy_(self._hidden()))
        self.g_call = full._capture(lambda: self.coef.copy_(torch.mv(self.J, (self._hidden().float() - self.h1.float()).view(-1))))
        self.x_t = torch.zeros(full.horizon, full.action_dim, device=dev)
        self.gram, self.cond = torch.zeros(ROWS * 8, ROWS * 8, device=dev), torch.zeros(ROWS * 8, small.width, device=dev)
        self.u = torch.zeros(ROWS * 8, ranks, device=dev)
        self.pool, self.graphs = torch.cuda.graph_pool_handle(), {}  # per prompt length
        self.prepared_at, self.moved = float("-inf"), float("nan")
        self.rows = self.sharp_old = None

    def _hidden(self) -> torch.Tensor:
        """The staged pixels -> S's state before SigLIP layer `cut`, [512, 1152]."""
        x = self.pixels.permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
        x = F.conv2d(x, self.patch_w, self.patch_b, stride=self.lane.patch_size).flatten(2).transpose(1, 2) + self.vit_pos
        h = x.to(torch.bfloat16).reshape(512, -1).contiguous()
        for w in self.vit:
            self._layer(h, w, 2, 256, 16, 1e-6)
        return h

    def _graph(self, body) -> tuple:
        """body captured after two plain runs (compilation); returns (graph, what body returned)."""
        for _ in range(2):
            body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            kept = body()
        return g, kept

    def warm(self, n: int) -> tuple:
        """The two graphs of prepare() for a prompt of n tokens: S forward and the expert backward; the prefix backward. Their memory is shared
        between lengths: nothing in it outlives a prepare()."""
        if n in self.graphs:
            return self.graphs[n]
        ids = torch.zeros(n, dtype=torch.long, device=self.dev)

        def first():
            f = self.vjp.forward(self.h1.view(2, 256, 1152), ids, self.x_t)
            kv, cond = self.vjp.expert_backward(f, self.C, cond=True)
            self.gram.copy_(self.vjp.gram(kv))
            self.cond.copy_(cond)
            return f, kv

        with self.full._kernels():
            one, (f, kv) = self._graph(first)

            def second():
                few = [tuple(torch.einsum("or,o...->r...", self.u.to(t.dtype), t) for t in pair) for pair in kv]
                self.J.copy_(self.vjp.prefix_backward(f, few).flatten(1))

            two, _ = self._graph(second)
        self.graphs[n] = ids, one, two
        return self.graphs[n]

    def _put(self, images_u8) -> None:
        for k in range(2):
            np.copyto(self.np_pixels[k], images_u8[k], casting="no")
        self.d_in.copy_(self.h_in, non_blocking=True)

    # ------------------------------------------------------------------------------------------- calls
    @torch.inference_mode()
    def prepare(self, images_u8, token_ids, s_old: np.ndarray, s_pred: np.ndarray, noise: np.ndarray) -> None:
        ids, one, two = self.warm(len(token_ids))
        noise = np.asarray(noise, np.float32)
        x_old = self.full.infer(images_u8, token_ids, noise=noise)
        self._put(images_u8)
        self.g_hidden.replay()
        self.x_t.copy_(torch.from_numpy(((1.0 - self.t) * x_old + self.t * noise).astype(np.float32)))
        ids.copy_(torch.tensor(token_ids))
        one.replay()
        u = np.linalg.eigh(self.gram.double().cpu().numpy())[1][:, ::-1][:, : self.r].astype(np.float32).copy()  # FastVJP.choose
        self.u.copy_(torch.from_numpy(u))
        two.replay()
        self.U, self.x_old, self.base = u, x_old.copy(), x_old[:ROWS, :8].copy()
        self.s_pred, self.s_old = np.asarray(s_pred, np.float32), np.asarray(s_old, np.float32)
        if self.extra is not None:  # what a call needs of enc's last layer: its product with the actions' gradient
            g = self.cond.cpu().numpy()
            self.by_state, self.by_none = g @ self.extra["enc.2.weight"], g @ self.extra["enc.2.bias"]
        self.rows = [change.content_rows(x) for x in images_u8]
        self.sharp_old = change.sharpness(images_u8, self.rows)
        torch.cuda.synchronize()
        self.prepared_at = time.perf_counter()

    def _state_parts(self, s_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the state vector's effect in units of sd [64], the learned correction [8, 8]): train_diff.Extra in NumPy."""
        w, silu = self.extra, lambda x: x / (1.0 + np.exp(-x))  # noqa: E731
        moved = lambda a, b: np.clip(16.0 * (a - b), -4.0, 4.0)  # noqa: E731
        s = np.asarray(s_new, np.float32)
        by = self.by_state @ silu(w["enc.0.weight"] @ moved(s, self.s_pred) + w["enc.0.bias"]) + self.by_none
        x = np.concatenate([s, self.s_pred, self.s_old, moved(s, self.s_pred), moved(s, self.s_old), self.base.reshape(-1)])
        for i in (0, 2):
            x = silu(w[f"head.{i}.weight"] @ x + w[f"head.{i}.bias"])
        return by, 0.15 * (w["head.4.weight"][: ROWS * 8] @ x + w["head.4.bias"][: ROWS * 8]).reshape(ROWS, 8)

    @torch.inference_mode()
    def call(self, images_u8, s_new: np.ndarray, check: bool = False) -> np.ndarray:
        """[8, 8] actions for the newest frame. check: also measure the images' change (self.moved) while the GPU works."""
        if self.prepared_at == float("-inf"):
            raise RuntimeError("call() needs a prepare() on the frame before")
        self._put(images_u8)
        self.g_call.replay()
        self.h_out.copy_(self.coef, non_blocking=True)
        self.done.record()
        by, fix = (0.0, 0.0) if self.extra is None else self._state_parts(s_new)
        if check:
            self.moved = change.change(change.sharpness(images_u8, self.rows), self.sharp_old)
        while not self.done.query():
            pass
        d = (self.U @ self.h_out.numpy() + by).reshape(ROWS, 8) + fix / self.sd
        d = d * self.sd
        self.size = float(np.sqrt(np.square(d / self.size_sd).sum()))  # of the correction
        if self.cap and self.size > self.cap:
            d *= self.cap / self.size
        return self.base + d

    def call_or_full(self, images_u8, s_new, token_ids, noise, strict, max_change: float = 0.05, max_size: float = float("inf"),
                     max_age: float = 0.1) -> tuple[np.ndarray, str]:
        """(actions, why): call()'s with why = "", or strict's on the newest frame (its own prompt) with why = "age", "change" (of the images) or
        "size" (of the correction, in units of size_sd): a derivative cannot follow a decision that flips."""
        if time.perf_counter() - self.prepared_at > max_age:
            return strict.infer(images_u8, token_ids, noise=noise)[:ROWS, :8], "age"
        actions = self.call(images_u8, s_new, check=True)
        why = "change" if self.moved > max_change else "size" if self.size > max_size else ""
        if why:
            return strict.infer(images_u8, token_ids, noise=noise)[:ROWS, :8], why
        return actions, ""
