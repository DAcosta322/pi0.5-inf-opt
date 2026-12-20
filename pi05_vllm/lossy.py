"""One frozen description of every output-changing lever, so each gate result names an exact artifact.

  LossyConfig()                                   lossless (the vLLM path's outputs)
  LossyConfig.parse("schedule=euler5,patches=letterbox,tokens=random:64")

Levers (Phases 3 and 4 of the plan; depth arrives in Phase 6):
  schedule  flow step grid: "euler<N>" or a fitted grid name (pi05_vllm/sampler.py).
  noise     initial-noise scale G (default 1): the flow starts from G x the drawn noise. A wider start offsets the sample
            spread few steps lose (bench/sampler_study.py euler:N:gG / warp:N:S:gG); 1 leaves the digest unchanged.
  patches   SigLIP input patches per camera:
              all        256 patches (lossless);
              letterbox  drop the patch rows that are pure padding for 16:9 cameras resized with padding to 224x224
                         (rows 0-2 and 13-15: 160 of 256 patches kept). The fast lane checks the dropped pixels are
                         zero on every call and falls back to all patches when they are not.
              stride:K   letterbox, then K of the 160 content patches per camera on a static near-uniform sub-grid;
              contrast:K letterbox, then the K content patches per camera with the largest luma standard deviation
                         (scored on the current frame's pixels on the GPU, kept in raster order).
                         Selected patches keep their position embeddings; token selection after SigLIP then works on
                         the kept patches (tokens=stride:N and pool2 need the full grid and are refused).
  tokens    image tokens entering the prefix, after SigLIP:
              all        every encoded patch;
              camera0    the exterior camera only (an anchor: "no wrist camera");
              random:N   N tokens drawn uniformly per call, kept in their original order (an anchor);
              stride:N[:S], pool2, coverage:N[:S]   selectors with per-camera quotas (exterior share S percent,
                         default 50), see pi05_vllm/token_select.py;
              learned    a token compressor with a cell layout (compress=<name>; patches=all): one token per cell,
                         at the cell's top-left patch position.
  Kept tokens keep their original RoPE positions (camera c, patch p -> 256 c + p; text from 512), so the prefix's
  K/V slots are dense while positions match the full model.
  weights   bf16 (the checkpoint), or the name of a quantisation artifact in results/quant/ (pi05_vllm/quant_apply.py:
            exact folds/rotation, fake-quantised MLP weights, optional activation fake quantisation). A lane swaps
            its weights into the shared model before every call that needs them.
  kernels   fake: the artifact's quantised MLPs run as bf16 GEMMs on dequantised weights (the R1 screen);
            vllm | quack | cublas: the prefix and SigLIP MLPs run on real low-bit kernels from that provider with the
            same codes (pi05_vllm/ops/quant_linear.py), so only accumulation order and rounding ties differ;
            best: 8-bit, the faster of vllm and cublas per layer;
            group: best, except that SigLIP's fc2 input is quantised by fc1's epilogue with one scale per token and
            128 channels instead of per token (ops/vit_kernels.py, kernels=group; needs PI05_VIT_TRITON=1).
  depth     full: all 18 prefix layers; skip:N: the N layers before the (already K/V-only) last layer only project
            their K/V, all from the residual stream the last full layer leaves; the expert still reads K/V from every
            layer. Papers #93 and #79 report collapse beyond about 3 skipped layers. kv:A.B.C (2026-12-16): exactly
            these layers, anywhere before the last one, only project K/V; the residual stream passes them unchanged
            (skip:1 is kv:16). For adapters trained under it (train_distill.py --kv-only); not with freeze.
  head      none, or a trained sampler head (pi05_vllm/addons.py, results/train/<name>/head.pt): its K-pass grid and
            initial-noise scale replace schedule and noise (which must stay at their defaults), and the head maps the
            last pass's hidden state, the sample and the noise to the output.
  compress  none, or a trained token compressor (results/train/<name>/compressor.pt): one that refines tokens=pool2's
            2x2 means (its patch rows must match patches), or one with a cell layout (tokens=learned). It runs with
            bf16 parameters (trained in fp32).
  head_dtype fp32 (default: the head runs as trained) or bf16 (its parameters cast to bf16 in the fast lane).
  freeze    none, or img:L: from prefix layer L on, the image rows only project K/V, from the residual stream layer
            L-1 left them; the text and state rows run every layer in full, and the expert still reads every row's
            K/V at every layer. Layers from L on then cost what the text rows cost (CPU probe on dev frames: img:15
            moves actions a tenth as much as depth=skip:2; freezing from layer 12 or earlier is far worse).
  merge     none, or vit:K (with tokens=pool2): SigLIP's residual stream is averaged over 2x2 patches before
            SigLIP layer K, so layers K.. run on 64 tokens per camera and pool2's 128 tokens leave SigLIP
            directly (same layout and positions as pool2). K = 0 averages the patch and position embeddings.
            Meant for models trained with it (pi05_train/train_distill.py --merge-vit K); untrained, K >= 6 moves
            actions about as much as pool2 alone (CPU probe), earlier K far more.
  prop      none, prefix, expert or both (with tokens=pool2): proportional attention for the pooled image tokens, as
            in ToMe: each stands for 4 patches, so +log 4 on its attention logits gives it their attention mass, in
            Gemma's self-attention (prefix), in the expert's attention to the prefix (expert) or in both. The
            prefix then runs on the Triton attention kernel (FA2 has no per-key bias). Untrained, both halves
            pool2's change to the actions (CPU probe); pi05_train/train_distill.py --prop trains with it.
  vitdrop   none, or A:B: SigLIP layers A..B-1 do not run (3 <= A < B <= 26, at most 12 layers; patches=all, no
            merge). SigLIP costs about 90 us per layer whatever its rows (REPORT.md, round 3); untrained, layers 15-20
            are the least harmful to remove (REPORT.md, "Layer removal"). pi05_train/train_distill.py --vit-drop trains
            with it.
  vitpar    none, or A:K: SigLIP layers A..26 run in groups of K side by side (3 <= A, K = 2 or 3; patches=all, no merge,
            no vitdrop): every layer of a group reads the group's input, and the group adds the sum of the layers' updates.
            Layers before A, and the groups among themselves, run in order, so 3:2 makes 27 steps 15. All weights stay
            (vitdrop removes them). Untrained it moves actions far less than dropping as few as 6 layers, but more than
            depth=skip:2 (CPU probe, 2026-12-16, REPORT.md "Side-by-side SigLIP layers").
            pi05_train/train_distill.py --vit-par trains with it.
  noisekeep none, or D (with noise=G): action dimension D keeps the drawn noise unscaled, the others start from G x
            it. For a near-binary dimension such as DROID's gripper command (D = 7; LIBERO's is 6) a smaller start
            shifts which mode a few-pass sample lands in instead of narrowing it (a1_k1 on R1's dev frames,
            2026-12-16: the gripper's mean shift grew steadily from noise 1 to 0.90 while the joints' barely moved).
  head and compress add their file's hash to the digest (compress also its runtime dtype, head a bf16 runtime).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re

PATCH_MODES = ("all", "letterbox")
KERNELS = ("fake", "vllm", "quack", "cublas", "best", "group", "triton", "w4a16")
PATCH_SELECTOR = re.compile(r"(stride|contrast):(\d+)")
SELECTOR = re.compile(r"(stride|coverage):(\d+)(?::(\d+))?|pool2")  # token_select.SPEC (no torch import here)
LETTERBOX_ROWS = (3, 13)  # patch rows kept for 180x320 frames resized with padding to 224x224 (content: rows 49-174)


PROP_BIAS = 1.3828125  # lever prop: log 4 rounded to bf16, the bias a bf16 attention mask adds in the reference model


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
        if PATCH_SELECTOR.fullmatch(self.patches) and (self.tokens == "pool2" or self.tokens.startswith("stride:")):
            raise ValueError(f"tokens={self.tokens} needs the full patch grid, not patches={self.patches}")
        if not (self.tokens in ("all", "camera0", "learned") or re.fullmatch(r"random:\d+", self.tokens)
                or SELECTOR.fullmatch(self.tokens)):
            raise ValueError(f"tokens must be all | camera0 | random:N | stride:N[:S] | pool2 | coverage:N[:S] | "
                             f"learned, got {self.tokens!r}")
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
            if self.tokens != "pool2" or self.patches != "all" or self.compress != "none":
                raise ValueError("merge=vit:K needs tokens=pool2, patches=all and compress=none")
        if self.prop != "none":
            if self.prop not in ("prefix", "expert", "both"):
                raise ValueError(f"prop must be none | prefix | expert | both, got {self.prop!r}")
            if self.tokens != "pool2" or self.compress != "none":
                raise ValueError("prop=... needs tokens=pool2 and compress=none")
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
