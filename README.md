# π0.5 (`pi05_droid`) on vLLM 0.31

This repository implements Physical Intelligence's openpi `pi05_droid` vision-language-action model as an out-of-tree
vLLM plugin. It targets one robot at batch size 1 and preserves openpi's DROID inputs, preprocessing and action format.
The plugin uses vLLM's pooling runner; π0.5 predicts an action chunk rather than generating text token by token.

## Current results

Measurements below use an RTX PRO 6000 Blackwell Server Edition (SM120). The full benchmark and quality results are in
[`results/REPORT.md`](results/REPORT.md).

- **Lossless inference:** 24.6 ms p50 per 15-action chunk in the in-process vLLM engine. The openpi-compatible
  websocket server measures 25.6 ms p50 round trip; `vllm serve` over HTTP measures 31.0 ms.
- **Current gated fast configuration, H2:** 8.95 ms p50 / 9.44 ms p99 on the original GPU run, and 8.72 / 9.01 ms
  on the Modal confirmation. H2 passes the DROID R1 distributional gate. It uses selective FP8 SigLIP qkv weights,
  one skipped prefix layer and a trained two-pass sampler head (`weights=q1v,kernels=best,depth=skip:1,head=t1c_k2`).
  Its quantization and head artifacts must be available to run it; they are not part of the source checkout.
- **Closed-loop result:** C4L, a separate four-step configuration on the `pi05_libero` checkpoint, passed the LIBERO
  non-inferiority check: 97.45% success against 96.85% for the lossless reference on clean images, and 97.21% against
  96.83% under six image perturbations. H2 has not been evaluated in this closed-loop test.
- **Numerical parity:** on real DROID frames, bf16 actions have mean normalized-action relative L2 error 0.0026 against
  openpi JAX with the same noise, cosine at least 0.99999, and 100% gripper agreement.
- **Quantization:** blanket FP8 quantization of the prefix fails the registered quality gate and remains opt-in.
  Selective FP8 for SigLIP's qkv projection (`q1v`), used by H2 and C4, passes R1.

R1 checks action distributions on 512 clean DROID test frames and frames with six image perturbations. It is the
project's open-loop gate for lossy inference; a LIBERO pass does not override an R1 failure. The report describes the
criteria, baselines, configurations and limitations. The 2.5 ms target remains an active research direction; H2 is the
best reported R1-passing result.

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

On a Slurm GPU node, start either server with:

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
adapters, and layer-pruned students. π0.5 remains the frozen teacher for these experiments. The current training plan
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
time; each step is logged under `results/logs/` on the shared volume.

Useful entry points:

- `scripts/download_assets.sh` and `scripts/convert_checkpoint.sh` — fetch and convert openpi checkpoints.
- `scripts/serve_openpi_ws.py` and `scripts/serve.sh` — websocket policy and OpenAI-compatible vLLM servers.
- `scripts/parity.py` and `scripts/make_golden.py` — compare outputs against openpi references.
- `scripts/calibrate_quant.py`, `scripts/calibrate_sampler.py` and `scripts/r1_sample.py` — calibration and R1 runs.
- `pi05_train/` — sampler, token-compressor and model-distillation training.
- `bench/` — latency, quality, kernel and closed-loop evaluation tools.
- `python bench/report.py` — regenerate the benchmark report from saved result artifacts.

## Repository layout

```text
pi05_vllm/       vLLM plugin, model, processors, fast path and Triton kernels
pi05_train/      DROID data loading, distillation, add-on training and R1 screens
scripts/         environment setup, assets, conversion, serving, calibration and Modal jobs
bench/           benchmark and kernel studies, job definitions, LIBERO evaluation
tests/           CPU, openpi-compatibility and GPU kernel tests
envs/            pinned vLLM, Modal and LIBERO dependency sets
golden/          reference outputs and quality-gate fixtures
results/         benchmark report, distillation plan and generated run artifacts
data/            downloaded or generated training/evaluation data (ignored by git)
checkpoints/     downloaded or generated model checkpoints (ignored by git)
```
