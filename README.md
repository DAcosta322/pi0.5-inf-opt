# π0.5 (`pi05_droid`) on vLLM 0.31

This repository implements Physical Intelligence's openpi `pi05_droid` vision-language-action model as an out-of-tree
vLLM plugin. It targets one robot at batch size 1 and preserves openpi's DROID inputs, preprocessing and action format.
The plugin uses vLLM's pooling runner; π0.5 predicts an action chunk rather than generating text token by token.

## Current results

Measurements below use an RTX PRO 6000 Blackwell Server Edition (SM120). The full benchmark and quality results are in
[`results/REPORT.md`](results/REPORT.md).

- **Lossless inference:** 24.6 ms p50 per 15-action chunk in the in-process vLLM engine. The openpi-compatible
  websocket server measures 25.6 ms p50 round trip; `vllm serve` over HTTP measures 31.0 ms.
- **Fastest configuration that passes R1, A17 (2026-12-17):** 8.23 ms p50 / 8.48 ms p99, against 8.53 / 8.78 ms for
  H2 in the same job. It passed the fifth held-out test set, scored once; it has not been scored on the earlier test
  sets. A17 is `checkpoints/a14_s2` (Gemma layers 15-17 compute only K/V, with trained k and v projections) with
  `weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h`. Its checkpoint, quantization and head artifacts are not
  part of the source checkout.
- **H2, the configuration tested on the most sets:** 8.95 ms p50 / 9.44 ms p99 on the original GPU run, 8.72 / 9.01 ms
  on the Modal confirmation, and 8.53 / 8.78 ms with SigLIP's padded fc2 (2026-12-17). H2 passes the DROID R1
  distributional gate. On a second test set from unused DROID shards (2026-12-16) it misses one row narrowly: clean mean
  shift 0.051 against 0.05. It passes a third, a fourth and a fifth set, each drawn from 16 unused shards. It uses
  selective FP8 SigLIP qkv weights, one skipped prefix layer and a trained two-pass sampler head
  (`weights=q1v,kernels=best,depth=skip:1,head=t1c_k2`). Its quantization and head artifacts must be available to run
  it; they are not part of the source checkout.
- **Prepared result, reported separately (2026-12-17):** the derivative policy also uses the GPU between the 15 Hz
  frames. Between calls it prepares on the previous frame; a call runs only SigLIP's first 14 layers on the newest frame
  and applies a learned correction. A call takes 1.38 ms p50 / 1.59 ms p99 in the engine, and calls with a large image
  change or correction fall back to A17 (9.6 ms). Run `i7` passed R1 on the dev frames with 21% of calls on unchanged
  frames falling back: median 1.4 ms, mean about 3.1 ms. Its one held-out score (`test6`) is pending. This is not a
  strict result: everything after SigLIP's first 14 layers works from the previous frame.
- **Closed-loop result:** C4L, a separate four-step configuration on the `pi05_libero` checkpoint, passed the LIBERO
  non-inferiority check: 97.45% success against 96.85% for the lossless reference on clean images, and 97.21% against
  96.83% under six image perturbations. H2 has not been evaluated in this closed-loop test.
- **Numerical parity:** on real DROID frames, bf16 actions have mean normalized-action relative L2 error 0.0026 against
  openpi JAX with the same noise, cosine at least 0.99999, and 100% gripper agreement.
- **Quantization:** blanket FP8 quantization of the prefix fails the registered quality gate and remains opt-in.
  Selective FP8 for SigLIP's qkv projection (`q1v`), used by H2 and C4, passes R1.

R1 checks action distributions on 512 clean DROID test frames and frames with six image perturbations. It is the
project's open-loop gate for lossy inference; a LIBERO pass does not override an R1 failure. A pass found after several
variants of one model were scored must also pass a second test set from unused DROID shards (`bench/r1t2_job.sh`,
since 2026-12-16). The report describes the
criteria, baselines, configurations and limitations. The 2.5 ms target remains an active research direction; A17 is the
fastest strict configuration that passes R1, and only the prepared result comes near 2.5 ms. Trained one-pass adapters
(about 7.9 ms) stay at R1's limits: the latest, `a11_ak1b` (2026-12-17), fails three of the four test sets by small
margins. Each later test set (`data/droid101_test3.npz` to `data/droid101_test6.npz`: 8 episodes from each of 16 unused
shards) judges a candidate once.

## Quick start

Install the vLLM environment and openpi reference environment, download the public checkpoint, then convert it for
vLLM. These setup steps require `uv` and network access.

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
a B200; inference, evaluation and GPU tests use the RTX PRO 6000. `scripts/setup_envs.sh libero` installs the optional
local LIBERO environment used for closed-loop evaluation.

## Inference

The DROID observation contains two RGB images, the 7 joint positions, the gripper position and a task prompt. Images
should be `uint8` `[H, W, 3]`; clients commonly send them resized to 224×224, as openpi's DROID client does. The returned
actions have shape `[15, 8]` and are unnormalized DROID actions.

```python
from pi05_vllm.engine import make_llm

llm = make_llm("checkpoints/pi05_droid_vllm")
obs = {
    "observation/exterior_image_1_left": exterior,  # uint8 [H, W, 3]
    "observation/wrist_image_left": wrist,           # uint8 [H, W, 3]
    "observation/joint_position": joints,            # [7]
    "observation/gripper_position": gripper,         # [1]
    "prompt": "put the marker in the cup",
    # Optional: "seed": int, or "noise": float array [15, 32]
}
actions = llm.encode({"data": obs}, pooling_task="plugin")[0].outputs["actions"]
```

The websocket server speaks openpi's msgpack-numpy protocol, sends model metadata on connection, reports server timing,
and exposes `/healthz`. `openpi_client.WebsocketClientPolicy` can connect to it unchanged. The default engine is the
lossless vLLM request path; `--engine fast` enables the CUDA-graph fast lane. A lossy recipe is opt-in with `--lossy`.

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
and prompt into the prefix, then denoises a 15-action chunk. The default path uses 10 Euler steps; the expert attends to
the prefix's per-layer key/value states.

The plugin registers the `pi05` vLLM model and `pi05_droid` IO processor through the entry points in `pyproject.toml`.
Its IO processor reproduces openpi's DROID quantile normalization, state digitization, prompt formatting, token
truncation and image resizing. Masked prefix tokens are omitted while preserving their effective positions.

The in-process fast lane reuses the vLLM-loaded weights and captures the vision, prefix and denoising work in CUDA
graphs. It avoids the per-request vLLM path while keeping the same input/output contract. The lossless `LLM.encode`
path remains the reference implementation. Low-bit formats, sampler schedules, depth reductions, token selection and
trained add-ons are configured in [`pi05_vllm/lossy.py`](pi05_vllm/lossy.py) and applied by
[`pi05_vllm/fastpath.py`](pi05_vllm/fastpath.py).

The optimized inference path includes Triton kernels for RoPE and prefix K/V storage, expert attention, fused adaptive
normalization, skinny expert GEMMs, fused GELU and L2 weight prefetch. See the report for per-kernel timings and parity
checks. The prefix's blanket FP8 path is available for experiments but does not pass the quality gate.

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
`pi05_vllm/derivative_lane.py`: a call takes 1.38 ms p50 / 1.59 p99 at 15 Hz with both fallback checks, preparing 54 ms with the original's prefix in FP8 (61 in bf16).** It has no held-out R1 pass, and only SigLIP's first 14 layers see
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
changed) at the gate's own limits. On dev it falls back on 21% of unchanged frames: median 1.4 ms, mean about 3.1 ms.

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

Tried on 2026-12-16 and not used by any configuration: 4-bit weights with 8-bit activations (`ops/w4a8.py`), an L2
prefetch of the prefix's MLP weights (`bench/prefix_prefetch.py`), and small-tile FP8 kernels for the prefix. The prefix's
GEMMs are limited by arithmetic, not by memory; see the report.

**Strict line, 2026-12-17: A17, 8.23 ms p50 / 8.48 p99, passes the fifth test set** (scored once; H2 8.53 ms in the
same job). A17 is `checkpoints/a14_s2` (K/V-only Gemma layers 15-17 with trained k / v) with
`weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h` (REPORT.md, "Strict 5 ms, confirmation").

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

## Development and reproduction

Use Modal for the main CPU/GPU test suites and GPU jobs:

```bash
scripts/modal_jobs.sh sh cpu 'python -m pytest -q tests/test_cpu.py'
scripts/modal_jobs.sh sh rtx 'python -m pytest -q tests/test_ops_gpu.py'
```

The openpi compatibility suite compares the local ports to openpi and runs in the reference environment:

```bash
JAX_PLATFORMS=cpu .venv-openpi/bin/python -m pytest -q tests/test_openpi_compat.py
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
- `scripts/serve_openpi_ws.py` and `scripts/serve.sh` — websocket policy and OpenAI-compatible vLLM servers.
- `scripts/parity.py` and `scripts/make_golden.py` — compare outputs against openpi references.
- `scripts/calibrate_quant.py`, `scripts/calibrate_sampler.py` and `scripts/r1_sample.py` — calibration and R1 runs.
- `pi05_train/` — sampler, token-compressor and model-distillation training.
- `bench/` — latency, quality, kernel and closed-loop evaluation tools.
- `bench/report.py` — builds the benchmark tables from saved result artifacts in `results/` (most are not in git).
  `results/REPORT.md` has been written by hand since 2026-12-16, and the script's default `--out` overwrites it, so
  pass another file: `python bench/report.py --out /tmp/report.md`.

## Repository layout

```text
pi05_vllm/       vLLM plugin, model, processors, fast path and Triton kernels
pi05_train/      DROID data loading, distillation, add-on training and R1 screens
scripts/         environment setup, assets, conversion, serving, calibration and Modal jobs
bench/           benchmark and kernel studies, job definitions, LIBERO evaluation
tests/           CPU, openpi-compatibility and GPU kernel tests
envs/            pinned vLLM, Modal and LIBERO dependency sets
golden/          reference outputs and quality-gate fixtures
results/         benchmark report, distillation plan, kernel tile tables and run artifacts (only the
                 Markdown, tuned_*.json and derivative_size_sd.json are in git)
data/            downloaded or generated training/evaluation data (ignored by git)
checkpoints/     downloaded or generated model checkpoints (ignored by git)
```
