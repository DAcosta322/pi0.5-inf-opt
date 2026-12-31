"""Immutable specification of every output-changing inference lever (`LossyConfig`).

Each `LossyConfig` produces a canonical string (`label()`) and deterministic 12-character SHA-256 prefix (`digest()`)
so benchmarks, quantization artifacts, and quality-gate verdicts name an exact configuration:

    LossyConfig()                                                          # lossless 10-step Euler bf16 baseline
    LossyConfig.parse("weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h,head_dtype=bf16")

Production levers (supported by both standalone `EdgeEngine` and `Pi05FastPath`):
  weights     "bf16" (unquantized checkpoint) or a quantization artifact name in `results/quant/`
              (see `pi05_vllm/quant_apply.py`).
  kernels     Execution backend for quantized MLPs:
                fake             bf16 GEMMs on dequantized codes (quality-gate reference)
                triton | cublas | vllm | quack | w4a16 | best | group
                                 hardware low-bit kernels operating on the artifact's exact stored codes.
  depth       Prefix depth reduction:
                full             all 18 Gemma prefix layers run in full
                skip:N           the N layers before the (always K/V-only) final layer project K/V only
                kv:A.B.C         explicit list of Gemma layers projecting K/V only (residual stream passes through).
  schedule    Flow-matching step grid: `"euler<N>"` or a fitted schedule name (`pi05_vllm/sampler.py`).
  head        `"none"` or a trained `SamplerHead` name (`results/train/<name>/head.pt`, `pi05_vllm/addons.py`),
              which provides its own K-pass schedule and initial-noise scale.
  head_dtype  Runtime parameter dtype of `SamplerHead`: `"fp32"` (default) or `"bf16"`.
  noise       Initial Gaussian noise multiplier `G` (default `"1"`) to counter spread narrowing on few-step grids.
  noisekeep   `"none"` or an action dimension index `D` kept at unscaled noise `1.0` when `noise != "1"`
              (e.g., `7` for DROID's near-binary gripper).

Experimental / FastPath-only levers (research ablations; see `docs/ARCHITECTURE.md` and `docs/EXPERIMENTS.md`):
  patches     SigLIP patch selection per camera: `"all"`, `"letterbox"`, `"stride:K"`, or `"contrast:K"`.
  tokens      Post-SigLIP image-token pruning: `"all"`, `"camera0"`, `"random:N"`, `"stride:N[:S]"`, `"pool2"`,
              `"asym192"` (exterior 2x2 -> 64 + wrist 1x2 -> 128), `"coverage:N[:S]"`, or `"learned"` (with
              `compress=<name>`). Kept tokens retain original RoPE positions.
  compress    `"none"` or a trained `TokenCompressor` (`results/train/<name>/compressor.pt`).
  freeze      `"none"` or `"img:L"` (image tokens become K/V-only from Gemma layer `L` onward).
  merge       `"none"` or `"vit:K"` (spatial mean pooling inside SigLIP before layer `K`, paired with
              `tokens=pool2` or `tokens=asym192`).
  prop        `"none"`, `"prefix"`, `"expert"`, or `"both"` (proportional attention key bias for `pool2` / `asym192`).
  vitdrop     `"none"` or `"A:B"` (skip SigLIP encoder layers `A..B-1`).
  vitpar      `"none"` or `"A:K"` (run SigLIP layers `A..26` in parallel groups of `K=2` or `3`).

Note: `head` and `compress` incorporate their checkpoint file hashes (and non-default runtime dtype) into `digest()`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re

PATCH_MODES = ("all", "letterbox")
KERNELS = ("fake", "vllm", "quack", "cublas", "best", "group", "triton", "w4a16")
PATCH_SELECTOR = re.compile(r"(stride|contrast):(\d+)")
SELECTOR = re.compile(r"(stride|coverage):(\d+)(?::(\d+))?|pool2|asym192|hier128")  # token_select.SPEC (no torch import here)
LETTERBOX_ROWS = (3, 13)  # patch rows kept for 180x320 frames resized with padding to 224x224 (content: rows 49-174)


PROP_BIAS = 1.3828125    # lever prop: log 4 rounded to bf16 (2x2 pooled cells)
PROP_BIAS_2 = 0.69140625  # lever prop: log 2 rounded to bf16 (1x2 horizontal-pair cells in asym192)


def hier128_stage2_layer(merge_at: int, n_vit: int) -> int:
    """Second-stage SigLIP wrist 2x1 vertical pooling layer for `tokens=hier128` (after 4 middle `asym192` layers).

    Clamped to `n_vit` so small synthetic models with `n_vit <= merge_at + 4` pool right before `post_layernorm`.
    """
    return min(int(merge_at) + 4, int(n_vit))


def vit_layer_groups(n_layers: int, par: tuple[int, int] | None) -> list[list[int]]:
    """SigLIP layer indices in running order, one list per step: [i] alone, or the K layers of a vitpar=A:K group (the
    last group may be shorter)."""
    if par is None:
        return [[i] for i in range(n_layers)]
    a, k = par
    return [[i] for i in range(min(a, n_layers))] + [list(range(i, min(i + k, n_layers)))
                                                     for i in range(a, n_layers, k)]


@dataclasses.dataclass(frozen=True)
class LossyConfig:
    schedule: str = "euler10"
    patches: str = "all"
    tokens: str = "all"
    weights: str = "bf16"
    kernels: str = "fake"
    depth: str = "full"
    noise: str = "1"
    head: str = "none"
    compress: str = "none"
    head_dtype: str = "fp32"
    freeze: str = "none"
    merge: str = "none"
    prop: str = "none"
    noisekeep: str = "none"
    vitdrop: str = "none"
    vitpar: str = "none"

    def __post_init__(self):
        if self.patches not in PATCH_MODES and not PATCH_SELECTOR.fullmatch(self.patches):
            raise ValueError(f"patches must be all | letterbox | stride:K | contrast:K, got {self.patches!r}")
        if PATCH_SELECTOR.fullmatch(self.patches) and (
            self.tokens in ("pool2", "asym192", "hier128") or self.tokens.startswith("stride:")
        ):
            raise ValueError(f"tokens={self.tokens} needs the full patch grid, not patches={self.patches}")
        if not (self.tokens in ("all", "camera0", "learned") or re.fullmatch(r"random:\d+", self.tokens)
                or SELECTOR.fullmatch(self.tokens)):
            raise ValueError(f"tokens must be all | camera0 | random:N | stride:N[:S] | pool2 | asym192 | hier128 | "
                             f"coverage:N[:S] | learned, got {self.tokens!r}")
        if self.tokens in ("asym192", "hier128") and (self.patches != "all" or self.compress != "none"):
            raise ValueError(f"tokens={self.tokens} needs patches=all and compress=none")
        if self.tokens == "hier128" and self.merge == "none":
            raise ValueError("tokens=hier128 requires merge=vit:K (two-stage ViT merging)")
        if not re.fullmatch(r"[a-z0-9_]+", self.weights):
            raise ValueError(f"weights must be bf16 or an artifact name ([a-z0-9_]+), got {self.weights!r}")
        if self.kernels not in KERNELS:
            raise ValueError(f"kernels must be {' | '.join(KERNELS)}, got {self.kernels!r}")
        if self.kernels != "fake" and self.weights == "bf16":
            raise ValueError(f"kernels={self.kernels} needs a quantisation artifact (weights=...)")
        m = re.fullmatch(r"skip:(\d+)", self.depth)
        kv = re.fullmatch(r"kv:(\d+(?:\.\d+)*)", self.depth)
        ls = [int(x) for x in kv.group(1).split(".")] if kv else []
        if kv and (ls != sorted(set(ls)) or ls[0] < 1 or self.freeze != "none"):
            raise ValueError(f"depth=kv:A.B.C lists prefix layers from 1 on, ascending, without freeze; got {self.depth!r}")
        if self.depth != "full" and not kv and not (m and 1 <= int(m.group(1)) <= 12):
            raise ValueError(f"depth must be full | skip:N (1 <= N <= 12) | kv:A.B.C, got {self.depth!r}")
        try:
            g = float(self.noise)
        except ValueError:
            g = -1.0
        if not (0.5 <= g <= 2.0) or not re.fullmatch(r"\d(\.\d{1,3})?", self.noise):
            raise ValueError(f"noise must be a scale in [0.5, 2] with up to 3 decimals (1, 1.05), got {self.noise!r}")
        if g == 1.0 and self.noise != "1":
            raise ValueError(f"write noise=1 as the default '1', got {self.noise!r} (one config, one digest)")
        for lever in ("head", "compress"):
            if not re.fullmatch(r"[a-z0-9_]+", getattr(self, lever)):
                raise ValueError(f"{lever} must be none or a training run name ([a-z0-9_]+), got {getattr(self, lever)!r}")
        if self.head != "none" and (self.schedule != "euler10" or self.noise != "1"):
            raise ValueError("head=... brings its own grid and noise scale: leave schedule and noise at their defaults")
        if self.head_dtype not in ("fp32", "bf16"):
            raise ValueError(f"head_dtype must be fp32 | bf16, got {self.head_dtype!r}")
        if self.head_dtype != "fp32" and self.head == "none":
            raise ValueError("head_dtype=... needs head=...")
        if self.freeze != "none" and not (re.fullmatch(r"img:(\d+)", self.freeze)
                                          and 1 <= int(self.freeze.split(":")[1]) <= 16):
            raise ValueError(f"freeze must be none | img:L (1 <= L <= 16), got {self.freeze!r}")
        if self.merge != "none":
            if not (re.fullmatch(r"vit:(\d+)", self.merge) and int(self.merge.split(":")[1]) <= 26):
                raise ValueError(f"merge must be none | vit:K (0 <= K <= 26), got {self.merge!r}")
            if self.tokens not in ("pool2", "asym192", "hier128") or self.patches != "all" or self.compress != "none":
                raise ValueError("merge=vit:K needs tokens=pool2|asym192|hier128, patches=all and compress=none")
        if self.prop != "none":
            if self.prop not in ("prefix", "expert", "both"):
                raise ValueError(f"prop must be none | prefix | expert | both, got {self.prop!r}")
            if self.tokens not in ("pool2", "asym192", "hier128") or self.compress != "none":
                raise ValueError("prop=... needs tokens=pool2|asym192|hier128 and compress=none")
            if self.prop != "prefix" and self.schedule.startswith(("par", "picard")):
                raise ValueError("prop=expert|both does not run with parallel-in-time schedules")
        if self.vitdrop != "none":
            m = re.fullmatch(r"(\d{1,2}):(\d{1,2})", self.vitdrop)
            if not (m and 3 <= int(m.group(1)) < int(m.group(2)) <= 26 and int(m.group(2)) - int(m.group(1)) <= 12):
                raise ValueError(f"vitdrop must be none | A:B (SigLIP layers A..B-1; 3 <= A < B <= 26, at most 12), "
                                 f"got {self.vitdrop!r}")
            if self.patches != "all" or self.merge != "none":
                raise ValueError("vitdrop=A:B needs patches=all and merge=none")
        if self.vitpar != "none":
            m = re.fullmatch(r"(\d{1,2}):([23])", self.vitpar)
            if not (m and 3 <= int(m.group(1)) <= 25):
                raise ValueError(f"vitpar must be none | A:K (SigLIP layers from A on in groups of K; 3 <= A <= 25, "
                                 f"K = 2 or 3), got {self.vitpar!r}")
            if self.patches != "all" or self.merge != "none" or self.vitdrop != "none" or self.kernels == "group":
                raise ValueError("vitpar=A:K needs patches=all, merge=none, vitdrop=none and kernels other than group")
        if self.noisekeep != "none":
            if not (re.fullmatch(r"\d{1,2}", self.noisekeep) and int(self.noisekeep) < 32):
                raise ValueError(f"noisekeep must be none | D (an action dimension, 0 <= D < 32), got {self.noisekeep!r}")
            if self.noise == "1" or self.head != "none":
                raise ValueError("noisekeep=D needs noise=G (G != 1) and no head")
        if self.compress != "none" and self.tokens not in ("pool2", "learned"):
            raise ValueError(f"compress=... needs tokens=pool2 or tokens=learned, got tokens={self.tokens}")
        if self.tokens == "learned" and (self.compress == "none" or self.patches != "all"):
            raise ValueError("tokens=learned needs compress=<a compressor with a cell layout> and patches=all")

    @property
    def noise_scale(self) -> float:
        return float(self.noise)

    @property
    def skip_layers(self) -> int:
        """N of depth=skip:N, else 0 (kv_only_layers covers both forms)."""
        return int(self.depth.split(":")[1]) if self.depth.startswith("skip:") else 0

    def kv_only_layers(self, n_layers: int) -> frozenset[int]:
        """The prefix layers of an n_layers model that only project K/V: the last one, and depth's."""
        if self.depth.startswith("kv:"):
            ls = frozenset(int(x) for x in self.depth[3:].split("."))
            if max(ls) > n_layers - 2:
                raise ValueError(f"depth={self.depth}: layers must lie before the last one ({n_layers - 1})")
            return ls | {n_layers - 1}
        return frozenset(range(n_layers - 1 - self.skip_layers, n_layers))

    @property
    def freeze_layer(self) -> int | None:
        """First prefix layer in which the image rows only project K/V (freeze=img:L), else None."""
        return None if self.freeze == "none" else int(self.freeze.split(":")[1])

    @property
    def vit_dropped(self) -> frozenset[int]:
        """SigLIP layer indices that do not run (vitdrop=A:B), else empty."""
        if self.vitdrop == "none":
            return frozenset()
        a, b = (int(x) for x in self.vitdrop.split(":"))
        return frozenset(range(a, b))

    @property
    def vit_par(self) -> tuple[int, int] | None:
        """(A, K): SigLIP layers from A on run in groups of K side by side (vitpar=A:K), else None."""
        return None if self.vitpar == "none" else tuple(int(x) for x in self.vitpar.split(":"))

    @property
    def merge_layer(self) -> int | None:
        """SigLIP layer before which the residual stream is averaged over 2x2 patches (merge=vit:K), else None."""
        return None if self.merge == "none" else int(self.merge.split(":")[1])

    @property
    def prop_prefix(self) -> bool:
        """Proportional attention in Gemma's self-attention (prop=prefix|both)."""
        return self.prop in ("prefix", "both")

    @property
    def prop_expert(self) -> bool:
        """Proportional attention in the expert's attention to the prefix (prop=expert|both)."""
        return self.prop in ("expert", "both")

    @property
    def lossless(self) -> bool:
        return self == LossyConfig()

    def digest(self) -> str:
        """Hash of the levers, of the resolved step grid's numbers (a refit grid under the same name changes it) and of
        the weights artifact. bf16 weights leave the hash as it was before the weights lever existed."""
        from pi05_vllm.sampler import get_schedule

        blob = {**dataclasses.asdict(self), "schedule_digest": get_schedule(self.schedule).digest()}
        if self.kernels == "fake":  # digests from before the kernels lever stay valid
            del blob["kernels"]
        if self.depth == "full":  # likewise for the depth lever
            del blob["depth"]
        if self.noise == "1":  # and the noise scale
            del blob["noise"]
        if self.head_dtype == "fp32":  # and the head's runtime dtype
            del blob["head_dtype"]
        if self.freeze == "none":  # and the freeze lever
            del blob["freeze"]
        if self.merge == "none":  # and the merge lever
            del blob["merge"]
        if self.prop == "none":  # and proportional attention
            del blob["prop"]
        if self.noisekeep == "none":  # and the unscaled noise dimension
            del blob["noisekeep"]
        if self.vitdrop == "none":  # and the dropped SigLIP layers
            del blob["vitdrop"]
        if self.vitpar == "none":  # and the side-by-side SigLIP layers
            del blob["vitpar"]
        for lever in ("head", "compress"):  # and the add-ons
            if blob[lever] == "none":
                del blob[lever]
            else:
                from pi05_vllm.addons import artifact_digest

                blob[f"{lever}_digest"] = artifact_digest(lever, blob[lever])
                if lever == "compress":
                    blob["compress_dtype"] = "bf16"
        if self.weights == "bf16":
            del blob["weights"]
        else:
            from pi05_vllm.quant_apply import artifact_digest

            blob["weights_digest"] = artifact_digest(self.weights)
        return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]

    def label(self) -> str:
        diff = [f"{k}={v}" for k, v in dataclasses.asdict(self).items() if v != getattr(LossyConfig(), k)]
        return ",".join(diff) or "lossless"

    @classmethod
    def parse(cls, spec: str | None) -> "LossyConfig":
        if not spec or spec == "lossless":
            return cls()
        kw = {}
        for part in spec.split(","):
            key, _, value = part.partition("=")
            if key not in {f.name for f in dataclasses.fields(cls)}:
                raise ValueError(f"unknown lever {key!r} in {spec!r}")
            kw[key] = value
        return cls(**kw)

    # ---------------------------------------------------------------- derived shapes
    def patch_rows(self, grid: int) -> tuple[int, int]:
        """[first, last) patch rows fed to SigLIP for a grid x grid patch layout (patch selectors imply letterbox)."""
        return (0, grid) if self.patches == "all" else LETTERBOX_ROWS

    def patch_selector(self, grid: int) -> tuple[str, int] | None:
        """(kind, K per camera) for stride:K / contrast:K, else None."""
        m = PATCH_SELECTOR.fullmatch(self.patches)
        if m is None:
            return None
        k = int(m.group(2))
        r0, r1 = self.patch_rows(grid)
        if not 0 < k <= (r1 - r0) * grid:
            raise ValueError(f"patches={self.patches}: K must be in 1..{(r1 - r0) * grid}")
        return m.group(1), k

    def num_image_tokens(self, patches_per_camera: int, num_cameras: int, grid: int = 16) -> int:
        if self.tokens == "all":
            return patches_per_camera * num_cameras
        if self.tokens == "camera0":
            return patches_per_camera
        if self.tokens == "pool2":
            return (patches_per_camera // grid // 2) * (grid // 2) * num_cameras
        if self.tokens == "asym192":
            if num_cameras != 2 or patches_per_camera != grid * grid or grid % 2:
                raise ValueError(
                    f"tokens=asym192 needs 2 cameras on an even square grid, "
                    f"got num_cameras={num_cameras}, patches_per_camera={patches_per_camera}, grid={grid}"
                )
            return (grid // 2) * (grid // 2) + grid * (grid // 2)
        if self.tokens == "hier128":
            if num_cameras != 2 or patches_per_camera != grid * grid or grid % 2:
                raise ValueError(
                    f"tokens=hier128 needs 2 cameras on an even square grid, "
                    f"got num_cameras={num_cameras}, patches_per_camera={patches_per_camera}, grid={grid}"
                )
            return 2 * (grid // 2) * (grid // 2)
        if self.tokens == "learned":
            from pi05_vllm.addons import compressor_tokens

            return compressor_tokens(self.compress, patches_per_camera, num_cameras, grid)
        if m := SELECTOR.fullmatch(self.tokens):
            n, share = int(m.group(2)), int(m.group(3) or 50)
            ext = round(n * share / 100)
            rest = n - ext
            per_wrist = -(-rest // max(num_cameras - 1, 1))
            if share > 100 or ext > patches_per_camera or (num_cameras > 1 and per_wrist > patches_per_camera) or n < 1:
                raise ValueError(f"tokens={self.tokens}: quotas do not fit {patches_per_camera} tokens per camera")
            return n
        n = int(self.tokens.split(":")[1])
        if not 0 < n <= patches_per_camera * num_cameras:
            raise ValueError(f"tokens={self.tokens}: N must be in 1..{patches_per_camera * num_cameras}")
        return n
