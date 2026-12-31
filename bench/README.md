# `bench` — Benchmarks, AOT Checks, Autotuning, & Experiment Jobs

This directory contains **active production verification & benchmarking tools** alongside **kernel microbenchmarks** and **historical Modal job scripts (`*_job.sh`)** retained for reproducibility of [`../results/REPORT.md`](../results/REPORT.md).

---

## 1. Active Production Tools (Start Here)

| Tool | Purpose & Example Command |
|---|---|
| [`aot_check.py`](aot_check.py) | Cross-architecture Triton AOT compiler check (verifies **0 failures and 0 B register spills** without a GPU):<br>`CUDA_VISIBLE_DEVICES= python bench/aot_check.py --arches sm_87,sm_89,sm_110,sm_120 int8 w4a8 lane prefetch` |
| [`edge_bench.py`](edge_bench.py) | Standalone zero-vLLM `EdgePolicy` benchmark (cold load, peak VRAM, stage breakdown, back-to-back & 15 Hz paced latency, CPU %):<br>`python bench/edge_bench.py --preset a17 --pace-hz 15` |
| [`contention_bench.py`](contention_bench.py) | 15 Hz robot pacing under co-located competing GPU load (~25–40% busy), counting missed control deadlines. |
| [`tune_edge.py`](tune_edge.py) | Autotunes split-K FP8, `lin4` W4A8, W8A8 INT8, W4A8-INT8, `int4_g128` W4A16, SigLIP, and attention tiles (including `--small-m --merge-into` for merged-token `M <= 256` & `FFN ∈ {6144, 8192, 16384}` shapes), writing [`../results/profiles/`](../results/profiles). |
| [`roofline.py`](roofline.py) | Calibrated multi-GPU hardware roofline model generating [`../results/roofline.json`](../results/roofline.json) (Jetson AGX Thor / Orin projections). |
| [`serve_e2e.py`](serve_e2e.py) | End-to-end WebSocket server latency & parity verification against in-process lanes. |
| [`ni_analysis.py`](ni_analysis.py) | Paired non-inferiority statistical analysis helper. |
| [`libero/`](libero) | Closed-loop LIBERO-10 simulator evaluation (`libero_eval.py`, `ni_libero.py`, `summarize.py`, `egl_device.py`). |
| [`polaris/`](polaris) | Optional Polaris closed-loop evaluation harness (`polaris_eval.py`). |
| [`report.py`](report.py) | Generates markdown benchmark tables from saved JSON artifacts (pass `--out /tmp/report.md` to avoid overwriting hand-edited [`../results/REPORT.md`](../results/REPORT.md)). |

---

## 2. Kernel Microbenchmarks, Probes, & Reference Checks

| Group | Files |
|---|---|
| **Pure-CPU Reference** | [`cpu_ref.py`](cpu_ref.py) (standalone reference π0.5 implementation sharing no code with the serving engine), [`libero_parity.py`](libero_parity.py). |
| **GEMM & Quantization Kernels** | [`w4a8_bench.py`](w4a8_bench.py), [`quant_kernels_check.py`](quant_kernels_check.py), [`microbench_gemm.py`](microbench_gemm.py), [`microbench_attn.py`](microbench_attn.py), [`microbench_step.py`](microbench_step.py), [`gemm_split_k.py`](gemm_split_k.py), [`calib_gemm.py`](calib_gemm.py), [`kernel_fixed_cost.py`](kernel_fixed_cost.py). |
| **Legacy Tile Tuners** | [`tune_step.py`](tune_step.py), [`tune_vit.py`](tune_vit.py), [`tune_back.py`](tune_back.py), [`bridge_tune.py`](bridge_tune.py), [`kernel_flags.sh`](kernel_flags.sh), [`lane_flags.py`](lane_flags.py). |
| **Legacy Fast-Lane Profiling** | [`latency_fast.py`](latency_fast.py), [`ladder.py`](ladder.py), [`profile_phases.py`](profile_phases.py), [`nsys_stages.py`](nsys_stages.py), [`nsys_summary.py`](nsys_summary.py), [`host_profile.py`](host_profile.py), [`capture_smoke.py`](capture_smoke.py), [`lossy_smoke.py`](lossy_smoke.py), [`openpi_baseline.py`](openpi_baseline.py), [`client.py`](client.py). |
| **Lever & Ablation Probes** | [`a12_probe.py`](a12_probe.py), [`a16_probe.py`](a16_probe.py), [`a18_check.py`](a18_check.py), [`sampler_study.py`](sampler_study.py), [`token_study.py`](token_study.py), [`linear_study.py`](linear_study.py), [`parallel_denoise.py`](parallel_denoise.py), [`kvonly_probe.py`](kvonly_probe.py), [`freeze_check.py`](freeze_check.py), [`vit_letterbox_check.py`](vit_letterbox_check.py), [`vitpar_check.py`](vitpar_check.py), [`prefix_prefetch.py`](prefix_prefetch.py), [`stream_l2.py`](stream_l2.py), [`corun.py`](corun.py), [`layout_probe.py`](layout_probe.py), [`rows_sweep.py`](rows_sweep.py), [`budget.py`](budget.py), [`merge_check.py`](merge_check.py), [`student_swap.py`](student_swap.py), [`pick_noise.py`](pick_noise.py). |
| **Experimental Temporal Diagnostics** | [`prepared_bench.py`](prepared_bench.py), [`bridge_bench.py`](bridge_bench.py), [`bridge_fit.py`](bridge_fit.py), [`bridge_oracle.py`](bridge_oracle.py), [`fallback_probe.py`](fallback_probe.py), [`diff_bench.py`](diff_bench.py), [`diff_probe.py`](diff_probe.py), [`warm_probe.py`](warm_probe.py), [`reuse_probe.py`](reuse_probe.py), [`stale_probe.py`](stale_probe.py), [`derivative_clock.py`](derivative_clock.py), [`derivative_lane_bench.py`](derivative_lane_bench.py), [`derivative_lane_score.py`](derivative_lane_score.py), [`derivative_score.py`](derivative_score.py), [`fast_vjp_bench.py`](fast_vjp_bench.py), [`small_vjp_bench.py`](small_vjp_bench.py), [`jacobian_rank.py`](jacobian_rank.py), [`jacobian_time.py`](jacobian_time.py), [`linear_probe.py`](linear_probe.py), [`linear_full_probe.py`](linear_full_probe.py), [`lane_compare.py`](lane_compare.py), [`lane_equal.py`](lane_equal.py), [`lane_guard.py`](lane_guard.py), [`lane_poison.py`](lane_poison.py), [`lane_repro.py`](lane_repro.py), [`lane_sensitivity.py`](lane_sensitivity.py), [`lane_trace.py`](lane_trace.py), [`subset_gate.py`](subset_gate.py). |

---

## 3. Historical Modal Job Definitions (`*_job.sh`)

Shell scripts invoked via `scripts/modal_jobs.sh submit <name> bash bench/<script>.sh` (sharing [`job_common.sh`](job_common.sh), [`distill_common.sh`](distill_common.sh), and [`score_r1_dir.sh`](score_r1_dir.sh)):

| Naming Prefix | Experiment Track (see [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) & [`../docs/MODAL_2X_PLAYBOOK.md`](../docs/MODAL_2X_PLAYBOOK.md)) |
|---|---|
| `fast2x_job.sh`, `fast3x_job.sh`, `fast5x_job.sh` | Certified Phase-1 (`fast2x`, `2.13–7.97×`), Phase-2 (`fast3x`, `3.60–9.16×`), and Phase-3 (`fast5x` + `droid-r1-2x`, `4.61–10.97×`) multi-GPU student distillation, Model Soup, `TreeWY64` QAT, GPTQ, LIBERO-10 paired NI, and 535-shard DROID pipelines. |
| `phase0_job.sh` – `phase6r1_job.sh` | Initial baseline, fast-lane CUDA graph, sampler, quantization, and depth phases. |
| `a2_job.sh` – `a18_job.sh` | Strict single-frame distillation & QAT track (`a14` -> `a17` production default). |
| `j1_*.sh`, `j2_*.sh`, `j3_*.sh` | Standalone multi-arch edge overhaul, 4-bit W4A8/NVFP4 hybrid training, and LIBERO certification. |
| `b1_job.sh` – `b3_job.sh`, `prev_job.sh`, `hist_job.sh`, `oracle_job.sh`, `fit_job.sh` | Experimental Prepared K/V bridge track. |
| `f1_job.sh` – `f3_job.sh`, `diff_*_job.sh`, `warm_job.sh` | Experimental Difference-policy track. |
| `derivative_*_job.sh`, `clock_job.sh`, `scene_job.sh`, `verify_job.sh`, `drift_job.sh`, `heldout_job.sh`, `test6_job.sh` | Experimental Speculative Derivative (`i7`) and held-out R1 verification jobs. |
| `libero_*_job.sh`, `polaris_job.sh` | Closed-loop LIBERO and Polaris simulator evaluation jobs. |
