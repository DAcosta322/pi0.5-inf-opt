# `scripts` — Setup, Serving, Calibration, Datasets, & Modal Ops

Operational scripts for setting up environments, converting openpi checkpoints, running policy servers, calibrating quantization artifacts, building DROID/LIBERO frame sets, and submitting Modal GPU jobs.

---

## 1. Environment Setup & Checkpoint Conversion
| Script | Purpose |
|---|---|
| [`setup_envs.sh`](setup_envs.sh) | Installs pinned virtual environments (`vllm`, `openpi`, `libero`) from [`../envs/`](../envs). |
| [`download_assets.sh`](download_assets.sh) | Downloads public openpi π0.5 checkpoints and assets to local untracked directories. |
| [`convert_checkpoint.sh`](convert_checkpoint.sh), [`convert_checkpoint.py`](convert_checkpoint.py) | Converts an openpi JAX checkpoint into a `safetensors` directory (`checkpoints/pi05_droid_vllm`) readable by both `EdgeEngine` and vLLM. |
| [`clear_execstack.py`](clear_execstack.py) | Clears ELF64 `PT_GNU_STACK` `PF_X` executable-stack flags on shared libraries in place. |
| [`setup_polaris.sh`](setup_polaris.sh) | Environment helper for Polaris evaluation (`polaris_build_constraints.txt`, `polaris_extra_requirements.txt`). |

## 2. Policy Serving & Smoke Tests
| Script | Purpose |
|---|---|
| [`serve_openpi_ws.py`](serve_openpi_ws.py) | Backwards-compatible CLI wrapper around [`../pi05_vllm/serve.py`](../pi05_vllm/serve.py) (equivalent to `pi05-serve`). |
| [`serve.sh`](serve.sh) | Launches the legacy OpenAI-compatible `vllm serve` HTTP server (`POST /pooling`). |
| [`gpu_run.sh`](gpu_run.sh), [`gpu_submit.sh`](gpu_submit.sh) | Slurm wrappers for persistent interactive and batch GPU runs. |
| [`smoke_test.py`](smoke_test.py) | End-to-end vLLM smoke test on synthetic DROID observations. |

## 3. Quantization, Calibration, & Quality Gates
| Script | Purpose |
|---|---|
| [`calibrate_quant.py`](calibrate_quant.py) | Calibrates and writes quantization artifacts (`results/quant/<name>.{json,safetensors}`) using RTN or GPTQ. |
| [`derive_artifact.py`](derive_artifact.py) | Derives modified quantization artifacts (e.g., mixed precision / selective FP8 layers) on CPU from existing artifacts. |
| [`calibrate_sampler.py`](calibrate_sampler.py) | Fits non-uniform flow-matching schedules (`results/sampler_fits.json`) on DROID dev frames. |
| [`bias_correct.py`](bias_correct.py) | Folds a fitted constant action offset into a checkpoint's `action_out_proj.bias`. |
| [`make_golden.py`](make_golden.py) | Generates JAX openpi reference outputs in [`../golden/`](../golden) (run inside `.venv-openpi`). |
| [`parity.py`](parity.py) | Verifies numerical parity of the PyTorch/vLLM model against [`../golden/`](../golden) JAX references. |
| [`fp8_gate.py`](fp8_gate.py) | Deterministic matched-noise FP8 parity gate on real DROID frames. |
| [`r1_sample.py`](r1_sample.py) | Samples action chunks from candidate lanes across clean and perturbed R1 frame sets. |
| [`dist_gate.py`](dist_gate.py) | Pre-registered **R1** open-loop distributional quality gate (mean shift, energy distance, out-of-cloud, spread ratio). |

## 4. Dataset & Frame-Set Builders
| Script | Purpose |
|---|---|
| [`fetch_droid_frames.py`](fetch_droid_frames.py) | Fetches real DROID validation frames from public RLDS releases (no TensorFlow required). |
| [`fetch_droid_train.py`](fetch_droid_train.py) | Builds DROID 1.0.1 training frame shards for [`../pi05_train/`](../pi05_train). |
| [`merge_frames.py`](merge_frames.py) | Merges multi-shard DROID frame sets (capped episodes per shard) for held-out R1 sets (`test5`–`test9`). |
| [`fetch_droid_prev.py`](fetch_droid_prev.py), [`fetch_droid_hist.py`](fetch_droid_hist.py), [`droid_lagged.py`](droid_lagged.py), [`droid_stream.py`](droid_stream.py) | Builds consecutive-frame, lagged-state, and full-episode 15 Hz DROID streams for temporal/clock evaluations. |
| [`libero_frames.py`](libero_frames.py), [`libero_train_shards.py`](libero_train_shards.py) | Packs recorded LIBERO episodes (`bench/libero/libero_eval.py`) into evaluation and training shards. |

## 5. Modal Cloud Execution
| Script | Purpose |
|---|---|
| [`run_2x_program.py`](run_2x_program.py) | Budget-tracked, reproducible Phase-1 (`fast2x`, `2.13–7.97×`) Modal orchestration CLI (`--dry-run`, `--detach --stage all`, `--stage scorecard`). |
| [`run_phase2_program.py`](run_phase2_program.py) | Budget-tracked, reproducible Phase-2 (`fast3x`, `3.60–9.16×`) Modal orchestration CLI (`--dry-run`, `--detach --stage all`, `--stage scorecard`). |
| [`run_phase3_program.py`](run_phase3_program.py) | Budget-tracked, reproducible Phase-3 (`fast5x` + `droid-r1-2x`, `4.61–10.97×`) Modal orchestration CLI (`--dry-run`, `--detach --stage all`, `--stage scorecard`). |
| [`modal_jobs.sh`](modal_jobs.sh) | CLI for Modal GPU shells (`sh rtx/l4/l40s/b200`), detached job submission (`submit`), log inspection (`list`, `out`, `log`), and volume pulls (`pull`). |
| [`modal_app.py`](modal_app.py), [`modal_dispatch.py`](modal_dispatch.py) | Modal application definition mounting the `pi05-vol` volume and dispatching multi-step jobs. |
| [`modal_spend.py`](modal_spend.py) | Summarizes project Modal billing spend (`pi05-*` apps) from Modal's billing report. |

## 6. Experimental R1 Samplers (Research Archive)
- [`r1_sample_bridge.py`](r1_sample_bridge.py), [`r1_sample_prepared.py`](r1_sample_prepared.py) — Prepared K/V bridge track.
- [`r1_sample_diff.py`](r1_sample_diff.py), [`r1_sample_diff_engine.py`](r1_sample_diff_engine.py) — Difference policy track.
- [`r1_sample_derivative.py`](r1_sample_derivative.py), [`r1_sample_small_derivative.py`](r1_sample_small_derivative.py), [`r1_sample_derivative_lane.py`](r1_sample_derivative_lane.py) — Speculative derivative track.
