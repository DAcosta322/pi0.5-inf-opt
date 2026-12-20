# π0.5 (`pi05_droid` & `pi05_libero`) — Standalone Edge & vLLM Runtime

This repository implements Physical Intelligence's openpi π0.5 vision-language-action model as both a **standalone
zero-vLLM edge runtime** (`pi05_vllm.edge.EdgeEngine`, targeting Jetson AGX Thor SM110, RTX PRO 6000 Blackwell SM120,
Ada SM89 L4/L40S, and best-effort Jetson AGX Orin SM87) and an out-of-tree vLLM pooling plugin. It targets single-robot
control at batch size 1 and preserves openpi's DROID/LIBERO inputs, preprocessing, and action format.

## Current results (2026-12-20)

All production presets below run on the **standalone zero-vLLM `EdgeEngine`** (`vllm_imported: false`, `torch.cuda.Event(blocking=True)`
host sync at 2–9% CPU, `<4.3 GB` peak VRAM, CUDA-graph captured, GPU-side bilinear resize, single-session WebSocket or
zero-copy POSIX shared-memory IPC, and multi-arch Triton AOT verified with 0 spills across `sm_87`, `sm_89`, `sm_110`,
and `sm_120`). Detailed experiment logs remain in [`results/REPORT.md`](results/REPORT.md) and calibrated hardware
projections in [`results/roofline.json`](results/roofline.json).

- **Production default (`--preset a17` / `--preset jetson-thor`, strict FP8 + split-K `TritonFp8Op`):**
  - **Quality:** Passed **5 of 5** fresh held-out DROID R1 test sets (`test5`–`test9`, each scored once). On fresh
    `test9` (`EdgeEngine`, `head_dtype=bf16`): clean `shift +0.038, e_mean 0.0141, ooc +1.75`; perturbed `shift +0.028,
    e_mean 0.0106, ooc +0.63` (0 fails).
  - **Multi-GPU latency (15 Hz paced / standalone):**
    - **RTX PRO 6000 Blackwell (SM120):** `8.19 ms` GPU / `8.51 ms` wall p50 (`9.71 ms` WebSocket RTT p50, `12.3%` GPU busy, `4.1%` CPU, `0/200` missed deadlines under `38%` competing GPU load at `10.95 ms` p50).
    - **L40S (SM89, 864 GB/s):** `14.02 ms` paced p50 (`21.1%` GPU busy, `4.8%` CPU, `0/150` missed deadlines under `41%` competing GPU load at `18.30 ms` p50) — **2.06× faster** than cuBLAS `torch._scaled_mm` (`28.8 ms`) and **1.52× faster** than legacy vLLM (`21.3 ms`).
    - **L4 (SM89, 300 GB/s Thor BW proxy, 72 W TDP):** `36.04 ms` paced p50 (`37.28 ms` max, `0/150` overruns at 15 Hz, `3.7%` CPU, `0/150` missed deadlines under `26%` competing GPU load at `49.45 ms` p50) — **2.35× faster** than cuBLAS FP8 (`84.7 ms`, 149/150 overruns) and **1.72× faster** than legacy vLLM (`62.1 ms`).
    - **Jetson AGX Thor T5000 (SM110, 273 GB/s, 517 TFLOPS FP8, calibrated roofline):** `27.6–37.6 ms` (`41–56%` GPU occupancy at 15 Hz, leaving `29–39 ms/frame` free for perception/SLAM).
- **Bandwidth-optimized 4-bit W4A8 (`--preset a17-w4a8`, `q4a8_s3_j3_w4a8h` + BF16-Attn LoRA):**
  - 4.5-bit `lin4` W4A8 on 12/15 Gemma `gate_up_proj`, `int4_g128` on all 18 expert MLPs, FP8 on SigLIP + Gemma `down_proj` + layers `[2, 6, 11]`, and unquantized BF16 attention projections (`2.52 GB` deployed weights — `600 MB` smaller than `A17`, `4.4×` smaller than lossless).
  - **Quality:** Passed 100% of DROID dev R1 (`clean shift +0.045, e_mean 0.0208, ooc +2.83`; `perturbed shift +0.046, e_mean 0.0185, ooc +1.75`). On fresh `test9`: passed 100% of clean (`shift +0.042, e_mean 0.0194, ooc +2.19`) and 6/7 rows on perturbed (`shift +0.037, e_mean 0.0156, ooc +0.92`; missed `switch` by `0.019` pts: `1.019` vs `1.000`).
  - **Latency:** `8.64 ms` GPU / `10.36 ms` WS RTT p50 on RTX (`0/200` missed at `36%` competing load), `14.21 ms` paced / `15.27 ms` WS RTT on L40S (`0/150` missed at `41%` competing load: `17.74 ms` p50), `37.90 ms` paced / `40.07 ms` WS RTT on L4 (`0/150` missed at `23%` competing load), calibrated `24.7–31.8 ms` on Jetson AGX Thor.
- **Closed-loop LIBERO certification (`--preset libero-w4a8`, standalone zero-vLLM `EdgeEngine`, 4-bit `q4a8_f`):**
  - **1,000 paired clean `libero_10` episodes:** **`93.40%` vs `92.20%` lossless** (**`+1.20` pts**, `lower_normal = -0.33 pts > -2.0 pts` margin, **PASS**, `0` errors, `10.8 ms` server p50; [`results/j1_libero/ni_clean_1000.json`](results/j1_libero/ni_clean_1000.json)).
  - **480 paired perturbed `libero_10` episodes (all 6 `perturb.py` kinds):** **`94.79%` vs `91.67%` lossless** (**`+3.13` pts**, `lower_normal = +1.03 pts > -2.0 pts` margin, **PASS**, `0` errors; [`results/j1_libero/ni_perturbed_480.json`](results/j1_libero/ni_perturbed_480.json)).
- **Experimental Blackwell NVFP4 (`--preset a17-nvfp4`, `q4nv_h_j3_nvfp4h`, opt-in):**
  - Fastest full-policy inference on RTX PRO 6000: **`7.63 ms` GPU / `7.96 ms` wall p50** (`11.4%` GPU busy at 15 Hz, `3.66 GB` peak VRAM, `0/200` missed at `37%` competing load, `vllm_imported: false`). Kept opt-in because `test9` missed shift/ooc (`clean shift +0.068, ooc +3.14`).
- **Best-effort Jetson AGX Orin (`--preset jetson-orin`, SM87 W4A16, no FP8):**
  - Pure-Triton `int4_g128` W4A16 (`2.99 GB` peak VRAM, `68.8 ms` paced on L4, calibrated `~185 ms` / `~5.4 Hz` on Orin 64 GB due to Orin's `42.5 TFLOPS` FP16 compute floor).
- **Deprecated / opt-in derivative policy (`--engine derivative`, `i7`):**
  - Kept behind an explicit `--engine derivative` opt-in (never default) with its stale-prepare mutex race and un-normalized image-change bugs fixed, but **not recommended for multi-workload robots or Jetson**: its background prepare consumes `~53 ms` GPU time per frame on RTX (`83%` total GPU busy) and projects `103–310 ms` on Jetson AGX Thor (exceeding the 66.7 ms 15 Hz period).

**Production table (2026-12-20, standalone zero-vLLM `EdgeEngine` at 15 Hz, `vllm_imported: false`).**

| Preset / Mode | RTX PRO 6000 (SM120) p50 / GPU busy / 40% load | L40S (SM89) p50 / GPU busy / 40% load | L4 (SM89, 72W Thor BW proxy) p50 / 20% load | Calibrated Thor / Orin est. | Held-out DROID R1 | LIBERO closed-loop |
|---|---|---|---|---|---|---|
| Lossless (`bf16`) | 24.6 ms / 37% / — | — | — | ~100–130 ms / >300 ms | Reference | Reference |
| **`a17` / `jetson-thor` (default)** | **8.19 ms GPU (9.71 ms WS) / 12.3% / 10.95 ms (0 miss)** | **14.02 ms / 21.1% / 18.30 ms (0 miss)** | **36.04 ms / 49.45 ms (0 miss)** | **27.6–37.6 ms (Thor)** | **PASS 5/5 (`test5`–`test9`)** | — |
| **`a17-w4a8` (4-bit hybrid)** | 8.64 ms GPU (10.36 ms WS) / 13.0% / 11.43 ms (0 miss) | 14.21 ms / 22.0% / 17.74 ms (0 miss) | 37.90 ms / 49.55 ms (0 miss) | **24.7–31.8 ms (Thor)** | Dev PASS; `test9` clean PASS, pert 6/7 (`switch` 1.019) | **PASS (`libero-w4a8`: +1.20 clean / +3.13 pert)** |
| `a17-nvfp4` (experimental) | **7.63 ms GPU** / **11.4%** / 10.44 ms (0 miss) | — | — | ~28.3 ms (Thor) | `test9` FAIL (shift/ooc) | — |
| `jetson-orin` (W4A16) | — | — | 68.83 ms | ~185 ms / 5.4 Hz (Orin) | Untrained fallback | — |
| Opt-in `i7` (deprecated) | 1.90 ms call + 53 ms prep / 83% busy | 73–98 ms prep | 220–282 ms prep | 103–310 ms prep (unusable) | 2/3 sets (`test6,8`) | Design passes (500 pairs) |

**Standalone zero-vLLM quick start:**
```bash
# 1. Start the hardened standalone EdgeEngine WebSocket server (single-session, drop-stale, /readyz, zero vLLM):
python scripts/serve_openpi_ws.py --preset a17 --host 127.0.0.1 --port 8000
# Or Jetson AGX Thor default (explicit Triton split-K FP8) / bandwidth-optimized 4-bit W4A8:
python scripts/serve_openpi_ws.py --preset jetson-thor --host 127.0.0.1 --port 8000
python scripts/serve_openpi_ws.py --preset a17-w4a8 --host 127.0.0.1 --port 8000
# Optional Bearer auth token for non-loopback deployment: --auth-token "$PI05_TOKEN"
# Optional zero-copy local POSIX shared-memory IPC (<0.1 ms transport vs ~0.8 ms WebSocket):
python scripts/serve_openpi_ws.py --preset a17 --shm-socket /tmp/pi05.sock
```
Preset definitions and SHA-256 artifact digests live in [`results/manifest.json`](results/manifest.json) and [`pi05_vllm/manifest.py`](pi05_vllm/manifest.py).

## Quick start

For **standalone zero-vLLM inference** (Jetson AGX Thor/Orin ARM64/JetPack or any CUDA host with PyTorch + Triton
already installed), install this package directly without vLLM:

```bash
pip install --no-deps -e .   # or `uv pip install -e .` (only msgpack, numpy, pillow, safetensors, sentencepiece, websockets)
```

For full **vLLM + openpi conversion, training, and Modal workflows** (x86_64 cu129), install the pinned environments,
download the public checkpoint, and convert it:

```bash
scripts/setup_envs.sh vllm
uv pip install --python .venv/bin/python modal==1.7.0
scripts/setup_envs.sh openpi
scripts/download_assets.sh
scripts/convert_checkpoint.sh
```

The converted DROID checkpoint is written to `checkpoints/pi05_droid_vllm`. Checkpoints and datasets are downloaded or
generated locally and are not tracked in git.

Project batch jobs and the main CPU/GPU test suites run on Modal. Authenticate once, then run a smoke test on the RTX PRO 6000:

```bash
.venv/bin/modal setup
scripts/modal_jobs.sh sh rtx 'python scripts/smoke_test.py --model checkpoints/pi05_droid_vllm'
```

The Modal volume is named `pi05-vol`; it uses the project layout with `data/`, `checkpoints/` and `results/` at the
volume root. `scripts/modal_jobs.sh pull <path>` copies artifacts from that volume into the checkout. Training jobs use
a B200; inference, evaluation and GPU tests use RTX PRO 6000, L40S, and L4. `scripts/setup_envs.sh libero` installs the
optional local LIBERO environment used for closed-loop evaluation.

## Inference

The DROID observation contains two RGB images, the 7 joint positions, the gripper position and a task prompt. Images
should be `uint8` `[H, W, 3]`; `EdgeEngine` resizes arbitrary resolutions on the GPU with openpi's aspect-preserving
bilinear pad, or accepts pre-resized 224×224 images directly. Returned actions have shape `[15, 8]` and are unnormalized
DROID actions.

**Standalone zero-vLLM Python API (recommended):**

```python
from pi05_vllm.edge import EdgePolicy
from pi05_vllm.manifest import resolve_preset

preset = resolve_preset("a17")  # or "jetson-thor", "a17-w4a8", "libero-w4a8"
policy = EdgePolicy(preset["model"], lossy=preset["lossy"])
obs = {
    "observation/exterior_image_1_left": exterior,  # uint8 [H, W, 3]
    "observation/wrist_image_left": wrist,           # uint8 [H, W, 3]
    "observation/joint_position": joints,            # [7]
    "observation/gripper_position": gripper,         # [1]
    "prompt": "put the marker in the cup",
    # Optional: "seed": int, or "noise": float array [15, 32]
}
out = policy.infer(obs)
actions = out["actions"]  # float64 [15, 8]
```

**Hardened WebSocket server & zero-copy POSIX shared-memory IPC:**

`scripts/serve_openpi_ws.py` speaks openpi's msgpack-numpy WebSocket protocol (`openpi_client.WebsocketClientPolicy`
connects unchanged), sends model metadata on connect, reports server timing, and exposes `/healthz` (liveness) and
`/readyz` (readiness, returning `503` while loading/capturing graphs and `200` once ready). Security and real-time
defaults include single-session locking (rejecting a second client with WebSocket `1013`, override with
`--allow-multi-client`), drop-stale latest-frame queueing (override with `--no-drop-stale`), bounded payload/shape/finite
input validation, optional Bearer auth (`--auth-token`), and clean `SIGINT`/`SIGTERM` shutdown.

- **Production default (`--preset a17` / `--preset jetson-thor`):** serves the standalone zero-vLLM `EdgeEngine`
  resolved from [`results/manifest.json`](results/manifest.json) (`checkpoints/a14_s2`, `weights=q1v_a14_s2`,
  `depth=skip:2`, `head=a17_h`, `head_dtype=bf16`), auto-selecting split-K `TritonFp8Op` on SM89/SM110 and `CublasFp8Op`
  on SM120 with `vllm_imported: false`.
- **Bandwidth-optimized 4-bit hybrid (`--preset a17-w4a8`):** serves `checkpoints/j3_w4a8h` (`q4a8_s3_j3_w4a8h`, `2.52 GB`
  deployed weights).
- **Zero-copy local IPC (`--shm-socket /tmp/pi05.sock`):** bypasses WebSocket/msgpack serialization on the same host
  (`pi05_vllm.ipc_shm.ShmServer` / `ShmClient`, `<0.1 ms` transport overhead).
- **Legacy vLLM plugin:** `pi05_vllm.engine.make_llm(...)`, `scripts/serve_openpi_ws.py --preset a17-fast` (`--engine fast`),
  and `vllm serve` (`POST /pooling`) remain available for reference comparisons.

**Opt-in / deprecated derivative policy (`--engine derivative`):** retained behind an explicit opt-in for single-robot
RTX PRO 6000 experiments (`--small checkpoints/i7`, A17 fallback), with its prepare mutex race and image-change metric
fixed, but **not recommended** for multi-workload robots or Jetson GPUs due to its `~53 ms` RTX / `103–310 ms` Thor
background prepare cost:

```python
from pi05_vllm.stream_client import StreamClient

client = StreamClient("localhost", 8000, every=8)  # openpi DROID's schedule: a call every 8 frames
for step, obs in enumerate(camera):                 # every frame, at 15 Hz
    answer, prepare = client.schedule(step)         # prepare on the frame before each call
    out = client.send(obs, answer=answer, prepare=prepare, t_capture=capture_time)
    if out is not None:
        actions = out["actions"]                    # [8, 8] robot actions; out["why"]: "" or the fallback's reason
```

A call is answered by the derivative only in the setting it was validated in:
- its frame is the one right after the prepared frame, at most 1.5 periods later at 15 Hz;
- the prepare finished in time;
- the image change and the correction's size are within their limits;
- SigLIP's layer-14 states did not change too much (`top8` at most 0.784670, the scene fallback chosen on dev on
  2026-12-19; `--max-scene inf` turns it off).

Otherwise A17 answers, and `why` gives the reason: "age", "prompt", "change", "size" or "scene". Plain openpi requests get A17's
`[15, 8]` chunk. `--engine libero-derivative` is the same design on `pi05_libero`, with its exact derivative; it is a
closed-loop test, not a fast server.

On a Slurm cluster, start either server with the commands below. The project ran on Slurm until 2026-12-15 and has
run its jobs on Modal since; on another machine, set the environment variables in `scripts/gpu_run.sh` and run the
command without it.

```bash
scripts/gpu_run.sh python scripts/serve_openpi_ws.py --model checkpoints/pi05_droid_vllm --port 8000
scripts/gpu_run.sh python scripts/serve_openpi_ws.py --model checkpoints/pi05_droid_vllm --engine fast --port 8000
scripts/gpu_run.sh scripts/serve.sh --port 8000
```

`scripts/gpu_run.sh` is the Slurm wrapper for a persistent GPU process. Project batch jobs and tests use
`scripts/modal_jobs.sh`. The websocket server accepts the openpi observation format; the HTTP endpoint served by
`vllm serve` accepts `POST /pooling` with `{"model": "pi05_droid", "data": obs}`. HTTP arrays may be JSON lists or
base64 objects containing `b64`, `shape` and `dtype`.

## Model and implementation

π0.5 has a bidirectional Gemma prefix, a SigLIP vision tower and a 300M action expert. A request encodes the two images
and prompt into the prefix, then denoises a 15-action chunk. The default lossless path uses 10 Euler steps; the
production A17 / 4-bit presets use 2 expert passes plus a learned residual `SamplerHead` (`head_dtype=bf16`) and
SwiftKV-style K/V-only Gemma layers 15–17 (`depth=skip:2`).

The **standalone edge runtime** ([`pi05_vllm/edge/`](pi05_vllm/edge/)) loads safetensors checkpoints and quantization
artifacts directly into packed GPU operands without importing `vllm` (`<3.9–4.3 GB` peak VRAM, `6–14 s` startup),
captures vision + prefix + denoising into CUDA graphs per text-length bucket, performs GPU-side bilinear image resizing,
synchronizes with `torch.cuda.Event(blocking=True)` (`2–9%` host CPU), and dispatches kernels per SM architecture via
[`pi05_vllm/arch_profiles.py`](pi05_vllm/arch_profiles.py) (`results/profiles/*.json`). All Triton kernels compile AOT
with 0 register spills across `sm_87` (Orin), `sm_89` (L4/L40S), `sm_110` (Thor), and `sm_120` (RTX PRO 6000), including
split-K `fp8_gemm`, `lin4` W4A8, and `int4_g128` W4A16 in [`pi05_vllm/ops/w4a8.py`](pi05_vllm/ops/w4a8.py), SM-safe
cooperative expert attention in [`pi05_vllm/ops/expert_attn.py`](pi05_vllm/ops/expert_attn.py), and QuACK NVFP4
(`split_k=4`) in [`pi05_vllm/ops/quant_linear.py`](pi05_vllm/ops/quant_linear.py).

The **vLLM plugin** registers the `pi05` model and `pi05_droid` IO processor through the entry points in
`pyproject.toml`. Its IO processor reproduces openpi's DROID quantile normalization, state digitization, prompt
formatting, token truncation and image resizing. Masked prefix tokens are omitted while preserving their effective
positions. The in-process vLLM fast lane ([`pi05_vllm/fastpath.py`](pi05_vllm/fastpath.py)) and lossless `LLM.encode`
path remain available as reference implementations. Low-bit formats, sampler schedules, depth reductions, token
selection and trained add-ons are configured in [`pi05_vllm/lossy.py`](pi05_vllm/lossy.py).

## Experiments

`pi05_vllm/fastpath.py` accepts a `LossyConfig` with sampler schedules, quantized weights and kernel providers, prefix
depth and image-token choices, plus trained sampler heads or token compressors. The supported options and artifact
checks are defined in [`pi05_vllm/lossy.py`](pi05_vllm/lossy.py) and [`pi05_vllm/addons.py`](pi05_vllm/addons.py).
Use a lossy configuration only when its artifacts are available and its R1 result passes.

The training tools in `pi05_train/` cover teacher-velocity caching, sampler-head and token-compressor training, LoRA
adapters, and layer-pruned students. `train_distill.py` trains under the image levers the engine deploys:
`--tokens pool2`, `--merge-vit`, `--prop`, `--skip`, and since 2026-12-16 `--patches letterbox` and `--vit-drop`.

The `vitdrop=A:B` lever (2026-12-16) skips SigLIP layers A to B-1, in the engine and in training. Once the prefix is
pooled, SigLIP is the largest stage, and its cost follows its layer count (about 90 us per layer), not its patch
count.

The `noisekeep=D` lever (2026-12-16) keeps action dimension D at the unscaled noise while `noise=G` scales the others.
It exists for one-pass adapters whose samples are too wide: shrinking the noise of DROID's near-binary gripper
command (D = 7) shifts its mean instead of narrowing it.

The `depth=kv:A.B.C` lever (2026-12-16, trainer `--kv-only`) lets any listed Gemma layers only project K/V, as `skip:N`
does for the last ones. The action expert keeps all of its layers, unlike in the pruned students.

The engine pins FlashAttention 2 (2026-12-16, `pi05_vllm/engine.py`): the fast lane needs it, and vLLM picks 4 on a B200.
New measurements: `bench/kvonly_probe.py`, `bench/kvonly_job.sh`, `bench/rows_sweep.py`, `bench/layout_probe.py` and
`bench/b200_latency.sh` (REPORT.md, "Fewer full Gemma layers, more tokens, and a B200").

**The prepared track (2026-12-16)** is a separate, labelled result: Gemma runs between calls on the frame 1/15 s before the
newest one, and a call corrects its K/V with a small network. `pi05_train/bridge.py` holds the model, `train_bridge.py` trains
it, `pi05_vllm/prepared.py` serves it, `scripts/r1_sample_bridge.py` samples its R1 arms and `bench/prepared_bench.py` checks and
times it. `scripts/fetch_droid_prev.py` fetches the frame before each frame of a set (`data/*_prev`), `scripts/fetch_droid_hist.py` the robot's states
before it (`data/*_hist`), `bench/bridge_oracle.py` measures the best any correction could reach, `bench/bridge_fit.py` how much of it a network can learn, `bench/bridge_tune.py` tunes tiles, `scripts/droid_lagged.py`
frames with their last 8 predecessors. For `b3` the trainer can change the newest images and compute their targets on the spot (`--aug`), take
earlier frames from further back (`--far`, `fetch_droid_prev.py --lag N`), continue from another run (`--init-bridge`) and score dev
frames where only the newest image is perturbed (`--eval-news`). Since 2026-12-17 a sudden change of the images sends the call to a
full lane such as H2 (`PreparedLane.call_or_full`, `pi05_vllm/change.py`); the prepared policy then keeps its own copy of the expert
beside that lane, from the `bridge.pt` that `python -m pi05_train.bridge <run> <out>` writes. `bench/fallback_probe.py` compares such
checks, `bench/fallback_job.sh` exports a run and measures the latency with the fallback, and `scripts/r1_sample_prepared.py`
(`bench/engine_r1_job.sh`) samples R1 from the engine itself. See REPORT.md, "The prepared track".

**The difference policy (2026-12-17)** is a second prepared design: between calls the original model finishes its actions on the earlier
frame, and on a call a small complete policy runs on the whole newest frame and moves them by its own change. `bench/warm_probe.py` and
`bench/diff_probe.py` measured the idea with existing weights, `pi05_train/train_diff.py` trains a student for it (`bench/f1_job.sh`, failed R1; `bench/f2_job.sh`, a larger one, made worse by training every weight; `bench/f3_job.sh`, the same with
adapters), `pi05_train/reuse.py` lets it skip layers and reuse what they added on the earlier frame (`bench/reuse_probe.py`), and
`scripts/r1_sample_diff.py` (`bench/diff_r1_job.sh`) samples R1. `bench/diff_engine_job.sh <run> <set> [limits]` scores R1 from the real engine with the
real fallback and times it (`DifferenceLane.call_or_full`, `scripts/r1_sample_diff_engine.py`, `bench/diff_bench.py --strict`); `f3` passes on dev
at 5.6 ms per call but fails on held-out frames (gripper shift 0.063). `train_diff.py` also has `--mean`, `--calm` and `--derivative` (next paragraph). See REPORT.md, "The difference
policy".

**The derivative policy (2026-12-17)** is a third prepared design: between calls the original model's finished actions are
differentiated with respect to SigLIP's hidden state on the earlier frame, and a call runs only SigLIP's first 14 layers on the newest frame
and applies that derivative. `pi05_train/derivative.py` is the policy in PyTorch, `scripts/r1_sample_derivative.py` (`bench/derivative_job.sh`) samples its
parts, `bench/derivative_score.py` puts them together and scores R1 on the CPU, `pi05_train/fast_vjp.py` computes the derivative by hand
(`bench/fast_vjp_bench.py`, `bench/jacobian_time_job.sh`), and `bench/linear_probe.py`, `bench/linear_full_probe.py`, `bench/jacobian_time.py` and
`bench/jacobian_rank.py` are the probes behind it. Frames further back come from `bench/lag_job.sh`. See REPORT.md, "The derivative policy".

The original model's derivative cannot be computed between two frames, so the current version takes it from `f3`'s small model, trained for it
(`train_diff.py --derivative 14 --rows same --derivative-step 0 --calm 0.3 --extra`; `bench/f3_job.sh`, modes `start`, `train`, `r1`). **The engine lane is
`pi05_vllm/derivative_lane.py`: a call takes 1.47 ms p50 / 1.66 p99 at 15 Hz with both fallback checks (`i7`, job `dl_i7`), preparing 54 ms with the original's prefix in FP8 (61 in bf16).** It has passed R1 on one held-out set (`i7`, below), and only SigLIP's first 14 layers see
the newest frame. Around it: `bench/derivative_lane_job.sh` (latency), `bench/derivative_r1_job.sh` (R1 samples from the lane itself),
`bench/f3_job.sh r1` (from PyTorch, exact derivative), `bench/small_vjp_bench.py` and `bench/tune_back.py` (the backward pass and its tiles, read from
`results/tuned_back.json`), `pi05_vllm/ops/back_kernels.py`, `bench/derivative_lane_score.py` (scores the lane's samples with both fallbacks).
`bench/test6_job.sh` builds and uses a fresh held-out set.

**`i7` passed dev from the lane (2026-12-17, 18:10), and these settings are fixed for its one score on `test6`:** `checkpoints/i7`, 8 directions,
SigLIP's first 14 layers in FP8 on the newest frame, the original's earlier actions from `weights=q1v,kernels=best,schedule=euler10`; fall back to A17
(`checkpoints/a14_s2`, `weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h`) when the image change is above 0.05 or the correction's size above
1.85 (scale `results/derivative_size_sd.json`). Steps: `bench/test6_job.sh prep`, then `bench/test6_job.sh pick i7 --full-levers
weights=q1v,kernels=best,schedule=euler10`, then `bench/derivative_lane_score.py results/r1_test6_lane_i7 --ref results/r1_test6 --fallback
results/r1_test6_a17/cand__*.npz --limits 1.85`. It passes if every R1 row passes in all three arms (clean, both frames changed, only the newest
changed) at the gate's own limits. On dev it falls back on 21% of unchanged frames: median 1.5 ms, mean about 3.2 ms (timings of job `dl_i7`).
**Result, scored once at 19:17: `i7` passes `test6`.** Largest shift bound 0.025 on clean frames, 0.035 when both frames change and 0.042 when only
the newest does; 19%, 14% and 90% of calls fall back. A17 alone passes the same set (0.029 / 0.044) and H2 fails it (0.051). See REPORT.md, "The
derivative policy on `test6`".

The `vitpar=A:K` lever (2026-12-16) runs SigLIP layers from A on side by side in groups of K, in the engine and in
training (`--vit-par`). It saves 0.37 ms with pairs and 0.52 ms with threes, too little to train for; it stays for
experiments that correct each layer's input from an earlier frame.

Trainer options added on 2026-12-16: `--ema D` evaluates and exports an exponential moving average of the trained
weights and logs the raw weights beside it (`eval_raw`); `--init-adapter FILE` starts from another run's adapters with a
fresh schedule (run `p1`, `bench/p1_job.sh`). `bench/ladder.py --pace-hz 15` also times calls at a robot's rate instead
of back to back.
Since 2026-12-17, `--targets online` also works with `--objective endpoint` (one-pass models): the teacher's samples
come from `--teacher-samples` fresh noises on each step's frames, so `--augment` can be used (run `a11`, which
failed R1; see REPORT.md).

The quantisation class `prefix_qkv` and artifact `q1p` (2026-12-16) run Gemma's qkv projections in FP8 on top of `q1v`.
On the frozen model this fails R1 (mean shift 0.13), so no configuration uses it.
`bench/lane_compare.py` compares the actions of several configurations on the same noise.

`scripts/bias_correct.py` (2026-12-16) folds a one-pass model's systematic action offset, fitted on the dev frames,
into the expert's output bias in a copy of the checkpoint. `scripts/merge_frames.py` builds R1 frame sets from many
DROID shards (8 episodes each), because scenes vary between shards more than R1's episode bootstrap assumes.

Tried on 2026-12-16 on RTX PRO 6000: 4-bit weights with 8-bit activations (`ops/w4a8.py`), L2 prefetch of the prefix's
MLP weights (`bench/prefix_prefetch.py`), and small-tile FP8 kernels for the prefix. On 2026-12-20, `ops/w4a8.py` was
extended with split-K `fp8_gemm`, `lin4` W4A8, and `int4_g128` W4A16 for bandwidth-limited GPUs (SM89 L4/L40S, SM110
Thor, SM87 Orin), where split-K `TritonFp8Op` sped up FP8 `A17` by 2.35× on L4 and 2.06× on L40S (see 2026-12-20 below).

**Strict line, 2026-12-17: A17, 8.23 ms p50 / 8.48 p99, passes the fifth test set** (scored once; H2 8.53 ms in the
same job). A17 is `checkpoints/a14_s2` (K/V-only Gemma layers 15-17 with trained k / v) with
`weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h` (REPORT.md, "Strict 5 ms, confirmation"). It also passes the
sixth test set (`test6`, job `test6`; H2 misses its perturbed shift row, 0.051).

**Strict stage 4 (2026-12-17 evening, approved, capped at $50): job `a18`** (`bench/a18_job.sh`). `train_distill.py --weights
ARTIFACT` trains LoRA adapters under an FP8 artifact's deployed numerics (`pi05_train/fakequant.py`, as `train_sampler.py`
does for heads; export merges into the reference weights, checked by `bench/a18_check.py`). On A17's stack it trains a
one-pass expert (`a18_k1`, about -0.7 ms) and K/V-only layers at `skip:3` (`a18_s3`, -0.27 ms). **Neither trains to the
gate.** The one-pass expert stays at a dev energy coefficient of 0.024 (the a11 adapter that failed three test sets was at
0.015). skip:3 plateaus at 0.032, against skip:2's 0.0066 on the same metric. Both runs were stopped at 35 minutes,
before any R1 arm. NVFP4 MLPs were not run (-0.44 ms at most; untrained they fail clean ooc). **The strict line ends at
A17, 8.23 ms** (REPORT.md, "Strict 5 ms, stage 4").

**The strict 5 ms plan (2026-12-17)** keeps every call on the newest frame and works in stages, each with a
go/no-go (results/DISTILL_PLAN.md, "Strict 5 ms"). Stage 0, job `a12` (`bench/a12_probe.py`, `bench/a12_job.sh`),
measures before building. At the prefix's real 560-576 rows no FP8 GEMM tile or provider and no attention kernel
beats the lane's by 0.1 ms, NVFP4 MLPs save at most 0.44 ms, and each K/V-only Gemma layer saves 0.27 ms (REPORT.md,
"Strict 5 ms, stage 0"). `a12b` found 0.13 ms in SigLIP's fc2 (K padded to 4352, split-K) and screened two NVFP4
recipes in `pi05_vllm/quant_apply.py`, `q2f` (Gemma's gate_up and down) and `q2g` (gate_up only), without the fold
and Hadamard rotation `q2ra` used: much closer than `q2ra`, but both fail R1 untrained.
Stage 2, `a13`: `pi05_train/fakequant.py` gives the training model a quantisation artifact's deployed numerics
(dequantised weights, activation quantisation with straight-through gradients), and `train_sampler.py --weights q1v
--skip 1` retrains H2's head under them on all 126k frames: `a13_h` cuts H2's dev shift bound from 0.047 to 0.026
at the same 8.7 ms, which leaves headroom for lossy levers (REPORT.md, "Strict 5 ms, stage 2"). Stage 3, `a14`: LoRA tower `kv` (`train_distill.py --towers kv`) adapts only
the k and v projections of the K/V-only layers (SwiftKV-style): trained, skip:2 passes dev R1 (`checkpoints/a14_s2`,
0.27 ms less than H2; perturbed shift bound 0.0405, just over the stage's 0.04) and skip:4 fails. `a17` retrains the
head for that stack (`bench/a17_job.sh`). `PI05_VIT_FC2_PAD=1` (off by default in the code; jobs `a16`, `a16b`) runs SigLIP's fp8 MLP with fc1's N and fc2's K zero-padded 4304 -> 4352, so
fc2 has no masked K tail: bit-exact on H2's dev actions, 0.14 ms faster (8.64 -> 8.50 ms p50); on in
`bench/kernel_flags.sh` since 2026-12-17 12:15 (`PI05_VIT_FC2_PAD=0` for earlier latencies). Split-K for fc2 (`vit_gemm(..., split=2)` in
`pi05_vllm/ops/vit_kernels.py`) was slower than padding alone and is not used by the lane. The
fifth test set (`data/droid101_test5.npz`, `bench/a15_job.sh`, 16 unused shards) is kept for the strict stack's
one-time confirmation.

The one-pass objective's energy term (`--energy-weight`) was corrected on 2026-12-16. It had counted each sample's
matched-noise teacher sample as an independent draw, which pushed samples apart. Adapters trained with it before
then come out 7-11% too wide. π0.5 remains the frozen teacher for these experiments. The current training plan
is in [`results/DISTILL_PLAN.md`](results/DISTILL_PLAN.md); measured outcomes and rejected approaches are in the
benchmark report.

**The plan of 2026-12-19: A17 the default, the derivative policy an opt-in** (REPORT.md, "A17 the default, the
derivative policy an opt-in"). It fixes the review's concerns about the derivative policy and adds the evidence it
lacked: a frame-clock test, the server, L4 and L40S runs, a roofline, LIBERO and two more held-out sets. Changes:
- **The rules** (`pi05_vllm/derivative_rules.py`, new):
  - frame identity (`stale`): a prepare serves only the call on the next frame, captured at most 1.5 periods later;
  - the deadline (`PrepClock`): a prepare starts only if it should end before the next frame. Since the afternoon of
    2026-12-19 it expects the 10th percentile of the last 64 prepares, not their median, and never skips two prepares in
    a row while one would fit;
  - the scene statistic (`scene_stat`).
- **The lane** (`pi05_vllm/derivative_lane.py`):
  - those rules. The image-change check was decided before the call (fix 4A) until the afternoon, when it was reverted:
    it runs on the CPU while the GPU runs the call, as before;
  - the per-patch change of SigLIP's states, recorded on every call;
  - a prepare without host syncs between its parts, and per-part timing of each call.
- **The image-change check** (`pi05_vllm/change.py`): compiled with Numba, with the same values. It takes 0.04 ms in
  a tight loop and 0.13 ms in the server, and since the afternoon it keeps the GIL.
- **Serving:**
  - `pi05_vllm/derivative_serve.py` and `pi05_vllm/stream_client.py` (new);
  - `scripts/serve_openpi_ws.py`: `--preset a17`, `--engine derivative`, `--engine libero-derivative`, the kernel
    flags, and the service's counters logged at exit;
  - `scripts/droid_stream.py` (new): whole DROID-100 episodes for the clock tests.
- **The scene arms, jump and paste**, kept apart from the six gate kinds:
  - `pi05_vllm/perturb.py` (`paste_observation`) and `pi05_train/train_bridge.py` (`scene_pairs`, and `stride` in
    `eval_pairs`);
  - `scripts/r1_sample.py` (`--stride`) and `scripts/r1_sample_derivative_lane.py` (`--scene-frames`, 512 since the
    afternoon: at 128 frames even the null failed R1);
  - `bench/derivative_lane_score.py` (`--scene-from`, `--scene-stats`, `--scene-limits`, `--scene-prefix`);
  - `bench/scene_job.sh` (128 or 512 frames) and `bench/subset_gate.py` (R1 on a subset of a sample set's frames).
- **The scene fallback** chosen on dev, `top8` above 0.784670 (`SCENE_STAT` and `MAX_SCENE` in
  `pi05_vllm/derivative_rules.py`): the default of `DerivativeEngine`, `scripts/serve_openpi_ws.py --engine
  derivative` and `bench/derivative_clock.py` since 2026-12-19, 13:19 (`--max-scene inf` turns it off).
- **Timing and checks:**
  - `bench/derivative_clock.py` (the 15 Hz frame clock) and `bench/clock_job.sh`;
  - `bench/serve_e2e.py` (the server against the in-process lanes);
  - `bench/lane_equal.py` (with R1-unit outputs since the afternoon), `bench/verify_job.sh` (a tag names its outputs)
    and `bench/drift_job.sh` (the lane's run-to-run drift, old code against new).
- **Other GPUs:**
  - `bench/roofline.py`;
  - the `l4` and `l40s` steps in `scripts/modal_app.py`, `scripts/modal_dispatch.py` and `scripts/modal_jobs.sh`;
  - `PI05_GPU_MEMORY_UTILIZATION` in `pi05_vllm/engine.py`;
  - `AOT_ARCH` (sm_89) in `bench/aot_check.py`;
  - `bench/proxy_job.sh`.
- **LIBERO with the exact derivative:**
  - `pi05_vllm/derivative_libero.py`;
  - `--send-prev` in `bench/libero/libero_eval.py`;
  - `bench/libero/size_limit.py`, `bench/libero_job.sh` and `bench/libero_deriv_job.sh`;
  - `bench/libero_ext_job.sh`: trials 50-99, the 1,000-pair extension the rule of 08:57 called for.
- **The held-out sets `test7` and `test8`:** `bench/heldout_job.sh` (512-frame scene arms; A17's paste check with
  its own spread rule, `--step-reduction`).
- **Diagnostics of the lane's reproducibility:** `bench/lane_repro.py`, `bench/lane_poison.py`, `bench/lane_trace.py`
  and `bench/lane_sensitivity.py`.
- **`tests/test_cpu.py`:** the rules, the protocol, the change check's values, paste and the roofline.

**What the plan's checks found:**
- **Phase 1** (job `clock`, `bench/clock_job.sh`): over 45 minutes at a call every frame, the opt-in answers in 2.04
  ms p50 and 10.72 ms p99.9 from a frame's arrival, with 25 ms the worst. A17 alone answers in 8.84 ms p50 and 9.68
  ms p99.9.
- **The lane's correction depends on the process's history and host.** The FP8 prefix backward amplifies last-bit
  differences: moving one input entry by one bf16 step changes all but 2 of `J`'s 4.7 million entries. Within a
  process the lane is bitwise repeatable; across processes, the code committed at 5bbda6c and today's both land in
  one of a few states (job `drift`), so this is not a change made today. In 10 of 11 runs that moves R1's mean shift
  by at most 0.001 on a frame, against its 0.05 limit. In one run (job `verify2`) it moved it by 0.026 on a frame and
  0.0065 over the 4 frames checked; how often that happens was not measured. The held-out sets are sampled in new
  processes, so their results include this variation.
- **Job `verify`** re-checked the afternoon's fixes:
  - the 15 Hz end-to-end pass now answers 94% of calls from the derivative, against 0 before the deadline fix;
  - over 15 minutes, the clock run gives 1.99 ms p50 and 10.73 ms p99.9 from arrival.
- **Deciding the image-change fallback before the call does not pay for itself.** It saves 1.1 ms on the 1.7% of
  answers that fall back on an image change, but costs 0.13 ms on every answer that runs the call. With it, the
  opt-in's p99 is 10.46 ms and its mean 2.50 ms, against 10.14 and 2.19 under the old rules. Reverted at the user's
  choice (2026-12-19, afternoon); the decisions are the same either way. Job `verify2` re-timed it over 15 minutes:
  1.63 ms p50, 10.27 ms p99 and 10.62 ms p99.9 from arrival (12.4 ms at most), mean 2.29 ms. A derivative answer
  saves the check's 0.12 ms; the rest of that run's 0.31 ms was run-to-run variation (the call takes 1.42-1.51 ms p50
  across runs). An image-change fallback costs 10.0 ms instead of 8.9.
- **Phase 3** (jobs `scene` and `scene512`): the scene-change arms.
  - At 128 frames even the null (the lossless model against itself) and A17 failed R1's mean-shift row, so the rule
    written that morning could not be met. At the user's choice both arms were rebuilt on all 512 frames, under a
    rule amended before any sample.
  - At 512 frames the null and A17 alone pass both arms. With only the image-change and size checks, the opt-in
    fails the jump arm (out-of-cloud +3.28 points, limit 3) and its paste shift bound sits at the limit (0.050).
  - The scene fallback chosen by the rule, `top8` above 0.784670, makes every R1 row pass in all five arms, with
    every shift bound at most 0.042. It does so by answering 86% of jump calls and 97% of paste calls with A17; it adds
    0.3% fallbacks on unchanged frames. The choice is not robust: a slightly lower limit, with more fallbacks, still
    passes every row but misses the 0.045 cushion.
- **Phase 5** (jobs `test7`, `test8` and their `_pick` jobs): two held-out sets built after the settings were frozen,
  each scored once.
  - A17 passes both; it has passed all four held-out sets it was scored on (test5 to test8).
  - The opt-in passes `test8` and fails `test7` by 0.0017 on one row: the paste arm's spread, where 96.5% of its
    answers are A17's. Its record is 2 of 3 held-out sets (`test6`, `test8`).
- **Phase 2** (job `proxy`): A17 takes 21.3 ms on an L40S and 62.1 ms on an L4. The derivative's prepare does not fit
  in a 15 Hz period on the L40S (98 ms), so there every call goes to A17. The roofline puts A17 on a Jetson AGX Thor
  at 28-51 ms; 4 ms on a Jetson is out of reach.
- **Phase 4** (job `libderiv`): the design, with `pi05_libero`'s exact derivative and C4L as the fallback, passes
  LIBERO's non-inferiority check on libero_10: 93.2% against 92.8% over 500 pairs, lower bounds -1.69 and -1.6 points
  against a -2-point margin.

**The standalone edge & multi-arch overhaul (2026-12-20)** (REPORT.md, "Standalone zero-vLLM EdgeEngine, multi-arch
kernels, and production hardening (2026-12-20)"):
- Built the zero-vLLM [`pi05_vllm/edge/`](pi05_vllm/edge/) runtime (`vllm_imported: false`), SM capability profiles
  ([`pi05_vllm/arch_profiles.py`](pi05_vllm/arch_profiles.py), `results/profiles/*.json`), split-K `TritonFp8Op` /
  `lin4` W4A8 / `int4_g128` W4A16 (`ops/w4a8.py`), cooperative barrier SM-count fix (`ops/expert_attn.py`), deterministic
  `split_k=4` QuACK NVFP4 (`ops/quant_linear.py`), blocking-event sync (`2–9%` CPU), GPU-side bilinear resize, POSIX
  shared-memory IPC (`pi05_vllm/ipc_shm.py`), versioned preset manifest (`results/manifest.json`), and hardened WebSocket
  serving (`scripts/serve_openpi_ws.py`).
- Multi-arch Triton AOT compiles cleanly with 0 failures and 0 B spills across `sm_87`, `sm_89`, `sm_110`, and `sm_120`.
- Split-K `TritonFp8Op` cut strict FP8 `A17` paced latency from `84.74 -> 36.04 ms` on L4 (`0/150` overruns at 15 Hz)
  and `28.82 -> 14.02 ms` on L40S (`21.1%` busy). Verified co-located GPU contention benchmarks
  ([`bench/contention_bench.py`](bench/contention_bench.py), `results/j1_eval/contention_*.json`) recorded `0` missed
  15 Hz deadlines under `~40%` competing GPU load on RTX (`10.95 ms` p50) and L40S (`18.30 ms` p50), and under `~26%`
  competing load on L4 (`49.45 ms` p50).
- Exact-numerics BF16-Attn LoRA (`prefix_attn,expert_attn`) on hybrid 4-bit `q4a8_h` + selective FP8 `[2, 6, 11]`
  (`a17-w4a8`, `2.52 GB` weights) passed 100% of dev R1; scored once on fresh 16-shard `data/droid101_test9.npz`
  ([`results/r1_test9_j1/scored/table.json`](results/r1_test9_j1/scored/table.json)), `a17` passed all rows (5/5 held-out
  sets `test5`–`test9`) and `a17-w4a8` passed all clean rows and 6/7 perturbed rows (`switch` `1.019` vs `1.000`).
- Closed-loop LIBERO-10 paired non-inferiority (`--preset libero-w4a8`, 4-bit `q4a8_f` on standalone `EdgeEngine`)
  passed both 1,000 clean pairs (`93.40%` vs `92.20%`, `+1.20` pts; [`results/j1_libero/ni_clean_1000.json`](results/j1_libero/ni_clean_1000.json))
  and 480 perturbed pairs (`94.79%` vs `91.67%`, `+3.13` pts; [`results/j1_libero/ni_perturbed_480.json`](results/j1_libero/ni_perturbed_480.json)).

## Development and reproduction

Run the local CPU/edge unit, security, IPC, zero-vLLM, openpi compatibility, and multi-arch Triton AOT checks directly:

```bash
.venv/bin/python -m pytest -q tests/test_cpu.py tests/test_edge_cpu.py
JAX_PLATFORMS=cpu .venv-openpi/bin/python -m pytest -q tests/test_openpi_compat.py
CUDA_VISIBLE_DEVICES= .venv/bin/python bench/aot_check.py --arches sm_87,sm_89,sm_110,sm_120
```

Run the GPU parity and kernel test suites on Modal (RTX PRO 6000, L4, L40S):

```bash
scripts/modal_jobs.sh sh rtx 'python -m pytest -q tests/test_edge_gpu.py tests/test_ops_gpu.py'
scripts/modal_jobs.sh sh l4  'python -m pytest -q tests/test_edge_gpu.py'
```

Submit a detached benchmark or training job with `scripts/modal_jobs.sh submit <name> <command...>`. Use `list`, `out`,
and `log` to inspect jobs, and `pull <path>` to retrieve output. See the script header and
[`scripts/modal_app.py`](scripts/modal_app.py) for the job execution model. Modal jobs run the code uploaded at submit
time; each step is logged under `results/logs/` on the shared volume. When Modal reruns a preempted training step, it
resumes from the run's own save, in place of any `--init-adapter` start (since 2026-12-16). Each step reloads the
volume when it starts, so it sees files the previous step wrote seconds earlier.
`.venv/bin/python -I scripts/modal_spend.py [--since 'YYYY-MM-DD HH:MM']` prints this project's spend (apps named
`pi05-*`) from Modal's billing report, which covers whole hours only. On 2026-12-16 a B200 cost $7.49/h and an RTX
PRO 6000 $3.39/h (`modal billing rates`).

Useful entry points:

- `scripts/download_assets.sh` and `scripts/convert_checkpoint.sh` — fetch and convert openpi checkpoints.
- `scripts/serve_openpi_ws.py` and `scripts/serve.sh` — hardened standalone edge / vLLM WebSocket, POSIX SHM, and HTTP servers.
- `bench/edge_bench.py`, `bench/tune_edge.py`, `bench/contention_bench.py`, and `bench/roofline.py` — standalone edge latency, per-arch kernel tuning, 15 Hz co-located GPU contention, and calibrated hardware roofline projections.
- `scripts/parity.py` and `scripts/make_golden.py` — compare outputs against openpi references.
- `scripts/calibrate_quant.py`, `scripts/calibrate_sampler.py` and `scripts/r1_sample.py` — calibration and R1 runs.
- `pi05_train/` — sampler, token-compressor and model-distillation training (including BF16-Attn LoRA compensation).
- `bench/` — latency, quality, kernel and closed-loop evaluation tools.
- `bench/report.py` — builds the benchmark tables from saved result artifacts in `results/` (most are not in git).
  `results/REPORT.md` has been written by hand since 2026-12-16, and the script's default `--out` overwrites it, so
  pass another file: `python bench/report.py --out /tmp/report.md`.

## Repository layout

```text
pi05_vllm/       standalone zero-vLLM edge runtime (edge/), multi-arch profiles, manifest, POSIX SHM IPC, vLLM plugin, and Triton kernels
pi05_train/      DROID/LIBERO data loading, distillation, LoRA compensation, add-on training and R1 screens
scripts/         environment setup, assets, conversion, serving, calibration and Modal jobs
bench/           edge/contention/roofline benchmarks, multi-arch AOT & tuning, job definitions, LIBERO evaluation
tests/           CPU, edge/security/IPC, openpi-compatibility and GPU parity/kernel tests
envs/            pinned vLLM, Modal and LIBERO dependency sets
golden/          reference outputs and quality-gate fixtures
results/         benchmark report, distillation plan, preset manifest (manifest.json), calibrated roofline (roofline.json),
                 per-arch kernel profiles (profiles/*.json), tuned tile tables, and headline test9/contention/LIBERO summaries
data/            downloaded or generated training/evaluation data (ignored by git)
checkpoints/     downloaded or generated model checkpoints (ignored by git)
```
