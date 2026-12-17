"""The derivative policy (2026-12-17): the original model's finished actions on the earlier frame, moved by its own derivative.

Between calls the original model runs its 10 steps on the frame 1/15 s before the newest (predicted state in the prompt, the next call's noise)
and is differentiated on a frame `lag` steps before the newest. On a call only SigLIP's first `cut` layers run on the newest frame:

  x = X(f1, s_pred) + cap( J (h(f0) - h(f1)) + sum over the 8 state entries of slope_d (bin of s_now - bin of s_pred)_d )

h: the hidden state before SigLIP layer `cut`; f0, f1: the newest frame and the one before; J = dX/dh and slope_d = dX / d(bin of entry d),
both at the older frame with its own prompt. X runs the rest of SigLIP, Gemma and the 10 expert steps; none of them see the newest frame.
Nothing is trained. Here J's product comes from central differences in fp32, which equals applying J; a robot would store J.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pi05_train.model import Pi05Torch, assemble

BINS = (-1, 255)  # openpi_compat.discretize_state's range


class Derivative:
    schedule = "euler10"  # the derivative's sampler; the finished actions always take the original's 10 steps

    def __init__(self, model_dir, cut: int = 14, device: str = "cuda", step: float = 0.1, bins: int = 4, schedule: str = "euler10"):
        """step: h of the central difference along the images' change; bins: half the width of the state entries' difference."""
        self.schedule = schedule
        self.m, self.cut, self.step, self.bins = Pi05Torch(str(model_dir), device=device, dtype=torch.float32), cut, step, bins
        self.at = torch.arange(512, device=device).float()

    def hidden(self, imgs: torch.Tensor) -> torch.Tensor:
        """uint8 [B, 2, 224, 224, 3] -> the state before SigLIP layer `cut`, [B, 2, 256, 1152]: what a call computes."""
        W, p = self.m.w, "vision_tower.vision_model.embeddings."
        x = F.conv2d(imgs.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0, W[p + "patch_embedding.weight"],
                     W[p + "patch_embedding.bias"], stride=14).flatten(2).transpose(1, 2) + W[p + "position_embedding.weight"]
        for i in range(self.cut):
            x = self.m._vision_layer(i, x)
        return x.unflatten(0, (len(imgs), 2))

    def actions(self, h: torch.Tensor, ids: list, eps: torch.Tensor, robot: int = 8, schedule: str = "euler10") -> torch.Tensor:
        """X: the rest of the model from h [B, 2, 256, 1152], 10 steps from eps [1 or B, S, H, A] -> [B, S, H, robot]."""
        m, p, b = self.m, "vision_tower.vision_model.post_layernorm.", len(ids)
        x = h.flatten(0, 1)
        for i in range(self.cut, m.VL):
            x = m._vision_layer(i, x)
        tok = m.lin(F.layer_norm(x, (x.shape[-1],), m.w[p + "weight"], m.w[p + "bias"], 1e-6), "multi_modal_projector", True)
        g, pos, valid, _, pos0 = assemble(m, tok.view(b, 512, -1), self.at, None, ids)
        return m.sample(m.prefix(g, pos, valid), valid, pos0, eps.expand(b, -1, -1, -1), schedule)[..., :robot].float()

    @torch.no_grad()
    def parts(self, base: tuple, older: list, change: torch.Tensor, state_bins: np.ndarray, prompt, eps: torch.Tensor, batch: int = 8):
        """base: (h, state values) of the earlier frame with the predicted state; older: [(h, state values)] of the frames to differentiate
        on; change: h(newest) - h(earlier) [2, 256, 1152]; state_bins [8]: the newest state's bins minus the predicted ones; prompt(values):
        token ids. Returns (X(earlier) [S, H, 8], [(J change, the state's part, the gripper entry's share of it) per older frame])."""
        runs, todo = [(base[0], prompt(base[1]))], []
        moved = [d for d in range(8) if state_bins[d]]
        for h, vals in older:
            first = len(runs)
            runs += [(h + self.step * change, prompt(vals)), (h - self.step * change, prompt(vals))]
            widths = []
            for d in moved:
                ends = []
                for sign in (1, -1):
                    v = list(vals)
                    v[d] = int(np.clip(v[d] + sign * self.bins, *BINS))
                    ends.append(v[d])
                    runs.append((h, prompt(v)))
                widths.append(max(ends[0] - ends[1], 1))
            todo.append((first, widths))
        out = []
        if self.schedule != "euler10":
            out.append(self.actions(runs[0][0][None], [runs[0][1]], eps))
        for i in range(len(out), len(runs), batch):
            out.append(self.actions(torch.stack([r[0] for r in runs[i: i + batch]]), [r[1] for r in runs[i: i + batch]], eps,
                                    schedule=self.schedule))
        x, res = torch.cat(out), []
        for first, widths in todo:
            lin, state, grip = (x[first] - x[first + 1]) / (2 * self.step), torch.zeros_like(x[0]), torch.zeros_like(x[0])
            for n, (d, w) in enumerate(zip(moved, widths)):
                one = (x[first + 2 + 2 * n] - x[first + 3 + 2 * n]) / w * float(state_bins[d])
                state += one
                grip += one if d == 7 else 0.0
            res.append((lin, state, grip))
        return x[0], res


def capped(d: np.ndarray, sd: np.ndarray, cap: float, horizon: int = 8) -> np.ndarray:
    """Each sample's correction [..., H, 8], shortened where its size over the first 8 actions, in units of sd [8], exceeds cap."""
    size = np.sqrt(((d[..., :horizon, :] / sd) ** 2).sum(axis=(-1, -2), keepdims=True))
    return d * np.minimum(1.0, cap / np.maximum(size, 1e-9))
