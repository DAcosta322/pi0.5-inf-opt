# Experiment Log & Research History

This document preserves the chronological experiment narratives, ablations, and quality-gate decisions behind the production presets in [`../README.md`](../README.md). For full benchmark tables and raw numbers, see [`../results/REPORT.md`](../results/REPORT.md) and [`../results/DISTILL_PLAN.md`](../results/DISTILL_PLAN.md).

## Contents

1. [Quality Gates & Evaluation Protocol](#quality-gates--evaluation-protocol)
2. [Multi-GPU Student Distillation Tracks (`fast2x` -> `fast3x` -> `fast5x` & `droid-r1-2x`, 2026-12-27 to 2026-12-30)](#multi-gpu-student-distillation-tracks-fast2x---fast3x---fast5x--droid-r1-2x-2026-12-27-to-2026-12-30)
3. [Standalone Multi-Arch Edge Overhaul & 4-Bit Hybrid (2026-12-20)](#standalone-multi-arch-edge-overhaul--4-bit-hybrid-2026-12-20)
4. [Strict Single-Frame Acceleration Track (`A12`–`A18` -> `A17`)](#strict-single-frame-acceleration-track-a12a18---a17)
5. [Experimental Frame-to-Frame Tracks (Deprecated / Opt-In)](#experimental-frame-to-frame-tracks-deprecated--opt-in)
6. [Ablated & Rejected Levers](#ablated--rejected-levers)

---

## Quality Gates & Evaluation Protocol

Every candidate configuration must pass pre-registered distributional or closed-loop gates before becoming a preset:

- **DROID R1 (`scripts/dist_gate.py`):** Open-loop distributional gate comparing candidate action chunks against the lossless `bf16` reference across clean and perturbed frames (`pi05_vllm/perturb.py`). Thresholds cover per-dimension mean shift (`<= 0.05`), energy distance (`energy_mean`, `energy_p95`), out-of-cloud excess points (`<= 3.0`), and spread ratio. Multi-shard sets (`scripts/merge_frames.py`) draw from 16 shards (8 episodes each) to capture scene diversity. Held-out test sets (`test5`–`test9`) are each scored **once** after hyperparameters are frozen.
- **LIBERO Paired Non-Inferiority (`bench/libero/ni_libero.py`):** Closed-loop paired evaluation on `libero_10` requiring the lower confidence bound of `(candidate - lossless)` success rate to stay above a `-2.0` percentage-point margin.

---

## Multi-GPU Student Distillation Tracks (`fast2x` -> `fast3x` -> `fast5x` & `droid-r1-2x`, 2026-12-27 to 2026-12-30)

Full methodology, ablation notes, spend ledgers, and reproduction commands live in [`MODAL_2X_PLAYBOOK.md`](MODAL_2X_PLAYBOOK.md), [`../results/fast2x/SCORECARD.md`](../results/fast2x/SCORECARD.md), [`../results/fast3x/SCORECARD.md`](../results/fast3x/SCORECARD.md), and [`../results/fast5x/SCORECARD.md`](../results/fast5x/SCORECARD.md).

- **Phase 1 (`fast2x`, `$108.34` Modal spend):** Jointly pruned `10L Gemma/Expert + 14L SigLIP` student with early asymmetric token merging (`tokens=asym192, merge=vit:3, prop=both`), multi-camera online augmentation + tower-aware WiSE-FT (`0.85` vision / `0.35` Gemma+Expert), `--freeze-vision` `q4a8_v` QAT, and native W8A8 INT8 (`q8i4e`) for SM87 Orin. Certified **`2.13×–7.97×`** across all 5 GPU classes (`3.85 ms` RTX, `5.68 ms` L40S, `11.24 ms` L4, `14.80 ms` Thor cal., `23.20 ms` Orin cal.) and passed LIBERO-10 paired NI (**`92.10%`** clean, **`93.75%`** perturbed).
- **Phase 2 (`fast3x`, `$123.07` Modal spend):** Added universal register-unpacked W4A8-INT8 Tensor-Core GEMMs (`q4i8`), fused `patch_embed`, single-launch 2-camera `vit_attention_varlen`, norm-folded batched 3-layer KV-only tail (`rope_stash_kv_batch`), 50% Gemma SwiGLU FFN pruning with fp64 least-squares refit (`--ffn-keep 8192 --ffn-ls`), 1-pass MeanFlow consistency (`--meanflow-weight`), and compact per-dim-noise `SamplerHead(384, 6, 1)`. An `8L/10L pool2` ablation reached `1.87 ms` RTX (`4.38×`) and passed perturbed NI (`93.12%`) but capped clean Task-8 (`90.10%`); restoring `asym192 (merge=vit:3)` with `9L/12L` (`--arch-preset fast3x_asym`) + `q1v_p2` QAT certified **`3.60×–9.16×`** across all 5 GPU classes (`2.28 ms` RTX, `3.78 ms` L40S, `7.08 ms` L4, `7.93 ms` Thor cal., `20.19 ms` Orin cal.) while beating the lossless BF16 reference on both **1,000 clean (`93.40%` vs `92.20%`, `+1.20` pts)** and **480 perturbed (`93.12%` vs `91.67%`, `+1.46` pts)** LIBERO-10 paired NI (plus a passing 70-ep closed-loop Orin `q4i8` smoke gate).
- **Phase 3 (`fast5x` + `droid-r1-2x`, `$204.40` Modal spend; `$435.81` cumulative of `$1,000`):** Added pinned in-graph 2-camera `GpuImageResizer` (cutting L40S resize+H2D+D2H overhead `1.31 ms -> 0.25 ms`), offline-folded `TreeWY64` + Walsh–Hadamard + GeGLU orthogonal rotations (`0.00 ms` runtime cost), blockwise Hessian-weighted GPTQ for `lin4` / `int4_g128` / FP8 (`q1v_p3`, `q4a8_p3`, `q4i8_p3`), schedule-matched Greedy Tower-Aware Model Soup (`pi05_train/soup.py`), R1 seed-std whitening (`--whiten-cache`, `--whiten`) + dev spread/bias post-calibration (`--calibrate-dev`), and 535-shard DROID expansion (`314,224` disjoint non-gate frames).
  - **`hier128` + `euler10` soup ablation vs `asym192` + `euler1` soup:** Initial `7L/10L` & `8L/10L` `tokens=hier128, merge=vit:2` students with default `--schedule euler10` soup (`w_body` put `100%` weight on non-MeanFlow online specialists) hit `1.70 ms` RTX (`4.82×`) but missed LIBERO-10 NI by `0.70–0.86` pts (`91.20%` clean / `91.46%` perturbed on `7L b1`; `task8` `35%` on `8L`). Keeping `tokens=asym192, merge=vit:3` (`7L/11L FFN=6144`, `--arch-preset fast5x_asym`) AND scoring Greedy Tower-Aware Soup on the deployed `--schedule euler1` output automatically split `w_vis` (`75%` `s1_aug`+`s1_pert`) and `w_body` (`85%` MeanFlow `s1`+`s1_mf`), cutting combined dev score `-10.9%` (`1.0275 -> 0.9153`).
  - **Certified Deliverable A (`libero-5x*`, `7L/11L asym192 FFN=6144 blocks=1`):** Certified **`4.61×–10.97×`** across all 5 GPU classes (`1.78 ms` RTX `q1v_p3` `4.61×`, `2.72 ms` L40S `q4a8_p3` `5.16×`, `5.21 ms` L4 `q4a8_p3` `6.92×`, `5.35–6.50 ms` Thor cal. `5.51×`, `15.40–18.33 ms` Orin `q4i8_p3` `10.97×`, `292–434 MB` active weights) while **beating the lossless 18L/27L 10-step BF16 reference on BOTH 1,000 clean (`92.60%` vs `92.20%`, `+0.40` pts, lower 95% CI `-1.25 / -1.20` pts) AND 480 perturbed (`92.29%` vs `91.67%`, `+0.63` pts, lower 95% CI `-1.82 / -1.87` pts) LIBERO-10 paired NI**, plus passing 70-ep closed-loop smokes on both Orin `q4i8_p3` (`90%` clean, `65%` task8, `90%` crop, `90%` blur) and `q4a8_p3` (`90%` clean, `55%` task8, `80%` crop, `95%` blur). (`blocks=0` passed perturbed NI `92.50%` but missed clean NI by `0.25` pts at `91.60%`, triggering automatic `blocks=1` certification.)
  - **Deliverable B (`droid-5x*` & `droid-r1-2x*` on 535 shards):** Hardware preflight selected `14l_p2` (`14L/15L FFN=8192 asym192 skip:2`, 2-pass) over `kv18_p2` (`1.67×` RTX / `1.68×` Thor) and `kv18_p1` (`1.98×` Thor). Both tracks cleared all 5-GPU speed targets (`droid-5x`: `1.67 ms` RTX `4.89×`, `3.05 ms` L40S `4.60×`, `5.75 ms` L4 `6.27×`; `droid-r1-2x`: `3.81 ms` RTX `2.15×`, `5.71 ms` L40S `2.45×`, `11.69 ms` L4 `3.08×`, `14.64 ms` Thor `2.23×`, `38.20 ms` Orin `4.84×`) with `-17.9%` / `-22.3%` dev soup gains and passing perturbed `test9` spread (`0.949–0.968` on `droid-5x`, `0.870–0.882` on `droid-r1-2x`, worst shift `+0.302` on `droid-r1-2x`), confirming that pruned students still remain above the unpruned 18L/27L exact-cloud `R1` `e_mean <= 0.03` identity threshold (`0.278–0.349`).

---

## Standalone Multi-Arch Edge Overhaul & 4-Bit Hybrid (2026-12-20)

See [`../results/REPORT.md`](../results/REPORT.md) ("Standalone zero-vLLM EdgeEngine, multi-arch kernels, and production hardening") and [`../results/roofline.json`](../results/roofline.json).

### Architecture & Runtime Changes
- Built the zero-vLLM [`../pi05_vllm/edge/`](../pi05_vllm/edge/) runtime (`vllm_imported: false`), SM capability profiles ([`../pi05_vllm/arch_profiles.py`](../pi05_vllm/arch_profiles.py), [`../results/profiles/`](../results/profiles)), blocking `cudaEventSynchronize` waits (2–9% CPU), GPU-side aspect-preserving bilinear resize, POSIX shared-memory IPC ([`../pi05_vllm/ipc_shm.py`](../pi05_vllm/ipc_shm.py)), versioned preset manifest ([`../results/manifest.json`](../results/manifest.json)), and hardened WebSocket serving ([`../pi05_vllm/serve.py`](../pi05_vllm/serve.py)).
- Extended [`../pi05_vllm/ops/w4a8.py`](../pi05_vllm/ops/w4a8.py) with split-K `fp8_gemm`, 4.5-bit `lin4` W4A8, and 4.25-bit `int4_g128` W4A16; fixed SM-safe cooperative expert attention barriers in [`../pi05_vllm/ops/expert_attn.py`](../pi05_vllm/ops/expert_attn.py); and added deterministic `split_k=4` QuACK NVFP4 in [`../pi05_vllm/ops/quant_linear.py`](../pi05_vllm/ops/quant_linear.py).
- Verified multi-arch Triton AOT compilation (`bench/aot_check.py`) with **0 failures and 0 B register spills** across `sm_87`, `sm_89`, `sm_110`, and `sm_120`.

### Headline Outcomes
- **Split-K `TritonFp8Op` on bandwidth-limited GPUs:** Cut strict FP8 `a17` paced latency from `84.74 ms -> 36.04 ms` on L4 (2.35× faster; `0/150` overruns at 15 Hz vs `149/150` on cuBLAS) and `28.82 ms -> 14.02 ms` on L40S (2.06× faster; `21.1%` GPU busy).
- **Co-located GPU contention ([`../bench/contention_bench.py`](../bench/contention_bench.py), [`../results/j1_eval/`](../results/j1_eval)):** Zero missed 15 Hz deadlines under ~40% competing GPU load on RTX PRO 6000 (`10.95 ms` p50) and L40S (`18.30 ms` p50), and under ~26% competing load on L4 (`49.45 ms` p50).
- **Strict FP8 `a17` / `jetson-thor` held-out confirmation:** Passed **5 of 5** fresh held-out DROID R1 sets (`test5`–`test9`). On `test9` ([`../results/r1_test9_j1/scored/table.json`](../results/r1_test9_j1/scored/table.json)): clean `shift +0.038, e_mean 0.0141, ooc +1.75`; perturbed `shift +0.028, e_mean 0.0106, ooc +0.63` (0 fails).
- **Bandwidth-optimized 4-bit hybrid (`a17-w4a8`, `q4a8_s3_j3_w4a8h` + BF16-Attn LoRA):** Uses 4.5-bit `lin4` W4A8 on 12/15 Gemma `gate_up_proj`, `int4_g128` on all 18 expert MLPs, FP8 on SigLIP + Gemma `down_proj` + layers `[2, 6, 11]`, and unquantized BF16 attention (`2.52 GB` weights). Passed 100% of DROID dev R1 (`clean shift +0.045, e_mean 0.0208, ooc +2.83`; `perturbed shift +0.046, e_mean 0.0185, ooc +1.75`). On fresh `test9`, passed 100% of clean rows (`shift +0.042, e_mean 0.0194, ooc +2.19`) and 6/7 perturbed rows (missed `switch` by `0.019` pts: `1.019` vs `1.000`).
- **Closed-loop LIBERO-10 certification (`libero-w4a8`, 4-bit `q4a8_f`):**
  - **1,000 paired clean episodes:** `93.40%` vs `92.20%` lossless (`+1.20` pts, `lower_normal = -0.33 pts > -2.0 pts`, **PASS**, `10.8 ms` server p50; [`../results/j1_libero/ni_clean_1000.json`](../results/j1_libero/ni_clean_1000.json)).
  - **480 paired perturbed episodes (all 6 perturbation kinds):** `94.79%` vs `91.67%` lossless (`+3.13` pts, `lower_normal = +1.03 pts > -2.0 pts`, **PASS**; [`../results/j1_libero/ni_perturbed_480.json`](../results/j1_libero/ni_perturbed_480.json)).
- **Experimental NVFP4 (`a17-nvfp4`, `q4nv_h_j3_nvfp4h`):** Fastest full-policy inference on RTX PRO 6000 (`7.63 ms` GPU / `7.96 ms` wall p50, `11.4%` GPU busy, `3.66 GB` VRAM), kept opt-in because `test9` missed shift/ooc (`clean shift +0.068, ooc +3.14`).
- **Best-effort Jetson AGX Orin (`jetson-orin`, SM87 W4A16):** Pure-Triton `int4_g128` W4A16 (`2.99 GB` peak VRAM, `68.8 ms` paced on L4, calibrated `~185 ms` / `~5.4 Hz` on Orin 64 GB due to Orin's 42.5 TFLOPS FP16 compute floor).

---

## Strict Single-Frame Acceleration Track (`A12`–`A18` -> `A17`)

The "Strict 5 ms" plan (2026-12-17; see [`../results/DISTILL_PLAN.md`](../results/DISTILL_PLAN.md)) kept every call strictly on the newest frame with staged go/no-go gates:

| Stage / Job | Summary | Result |
|---|---|---|
| **Stage 0 (`a12`, `a12b`)** | Kernel & lever roofline probe (`bench/a12_probe.py`). Found no FP8 GEMM/attention kernel beats the lane by >0.1 ms at 560–576 rows; NVFP4 MLPs save <=0.44 ms; each K/V-only Gemma layer saves 0.27 ms; SigLIP `fc2` K-padding `4304 -> 4352` (`PI05_VIT_FC2_PAD=1`, jobs `a16`/`a16b`) is bit-exact and saves 0.14 ms. Screened NVFP4 recipes `q2f`/`q2g` (failed R1 untrained). | Proceeded to Stage 2 |
| **Stage 2 (`a13`)** | Added exact deployed-numerics fake quantization in training ([`../pi05_train/fakequant.py`](../pi05_train/fakequant.py)) and retrained the 2-pass `SamplerHead` under `q1v` (`a13_h`). Cut H2's dev shift bound from `0.047` to `0.026` at `8.7 ms`, unlocking headroom for depth reduction. | **PASS** |
| **Stage 3 (`a14`, `a17`)** | SwiftKV-style K/V-only LoRA (`train_distill.py --towers kv`) adapted only K/V projections on skipped Gemma layers. `depth=skip:2` (`checkpoints/a14_s2`) passed dev R1 (`-0.27 ms` vs H2); `skip:4` failed. Retrained `SamplerHead` `a17_h` for `a14_s2` (`a17`). | **PASS (`A17`: `8.23 ms` p50, passed `test5`–`test9` 5/5)** |
| **Stage 4 (`a18`)** | Trained QAT LoRA adapters under FP8 numerics (`train_distill.py --weights`) for a 1-pass expert (`a18_k1`, ~`-0.7 ms`) and `skip:3` (`a18_s3`, `-0.27 ms`). Both plateaued far above gate targets (`0.024` and `0.032` dev energy vs `0.0066` for `skip:2`); stopped early. | **No-Go** — strict FP8 line concludes at `A17` |

Additional training refinements during this track:
- Corrected the one-pass energy objective (`--energy-weight`, 2026-12-16) so matched-noise teacher samples are not double-counted as independent draws.
- Added `--ema D` (exponential moving average export), `--init-adapter FILE`, and `--targets online` with `--objective endpoint` in [`../pi05_train/train_distill.py`](../pi05_train/train_distill.py).
- Pinned FlashAttention-2 in [`../pi05_vllm/engine.py`](../pi05_vllm/engine.py) for the legacy vLLM fast lane (preventing FA4 auto-selection on B200).

---

## Experimental Frame-to-Frame Tracks (Deprecated / Opt-In)

Three temporal-reuse architectures were researched between 2026-12-16 and 2026-12-19 to reuse computation from the previous 15 Hz camera frame (`t - 1/15 s`). None are recommended for production deployment (especially on Jetson or multi-workload robots), because background preparation consumes heavy GPU budgets (`~53 ms` on RTX PRO 6000, `103–310 ms` projected on Thor).

### 1. Prepared K/V Bridge (`b1`–`b3`, 2026-12-16)
- **Idea:** Run Gemma between calls on the prior frame and predict K/V residual corrections on the newest frame with a small network ([`../pi05_train/bridge.py`](../pi05_train/bridge.py), [`../pi05_vllm/prepared.py`](../pi05_vllm/prepared.py)).
- **Fallback:** Sudden image change ([`../pi05_vllm/change.py`](../pi05_vllm/change.py)) routes the request to a full single-frame lane (`PreparedLane.call_or_full`).
- **Tools:** `scripts/fetch_droid_prev.py`, `scripts/fetch_droid_hist.py`, `bench/bridge_oracle.py`, `bench/bridge_fit.py`, `bench/bridge_tune.py`, `bench/prepared_bench.py`.

### 2. Difference Policy (`f1`–`f3`, 2026-12-17)
- **Idea:** Finish the full model's actions on the earlier frame between calls; on a live call, run a small student policy on the newest frame and apply its action difference ([`../pi05_train/train_diff.py`](../pi05_train/train_diff.py), [`../pi05_train/reuse.py`](../pi05_train/reuse.py), [`../pi05_vllm/difference.py`](../pi05_vllm/difference.py)).
- **Outcome:** `f3` passed dev R1 at `5.6 ms` per call but failed held-out frames (gripper shift `0.063`).

### 3. Speculative Derivative Policy (`i7`, 2026-12-17 to 2026-12-19)
- **Idea:** Differentiate actions with respect to SigLIP layer-14 hidden states on the earlier frame during inter-frame preparation (`prepare`), then run only SigLIP layers `0..13` on the newest frame and apply the linear Jacobian correction ([`../pi05_vllm/derivative_lane.py`](../pi05_vllm/derivative_lane.py), [`../pi05_vllm/derivative_serve.py`](../pi05_vllm/derivative_serve.py), [`../pi05_vllm/derivative_rules.py`](../pi05_vllm/derivative_rules.py)).
- **Guardrails:** Falls back to `A17` when frame age exceeds 1.5 periods (`stale`), prepare misses its deadline (`PrepClock`), prompt changes, image change > `0.05`, correction size > `1.85` ([`../results/derivative_size_sd.json`](../results/derivative_size_sd.json)), or SigLIP layer-14 scene statistic `top8` > `0.784670` (added after 512-frame `jump`/`paste` scene arms exposed out-of-cloud failures without it).
- **Findings:**
  - **RTX PRO 6000:** `1.63–2.04 ms` p50 / `10.3–10.7 ms` p99.9 call latency on a 15 Hz frame clock (`bench/derivative_clock.py`), **but** `~53–54 ms` background GPU prepare per frame (`83%` total GPU busy).
  - **Held-out DROID R1:** Passed `test6` and `test8`, failed `test7` by `0.0017` on the paste spread row (`2/3` held-out pass rate). Also exhibits small cross-process drift because the FP8 prefix backward pass amplifies 1-ULP bf16 differences.
  - **Other GPUs:** Prepare takes `73–98 ms` on L40S (`> 66.7 ms` 15 Hz period) and `220–282 ms` on L4, causing every call to fall back to `A17`.
  - **LIBERO exact derivative (`--engine libero-derivative`):** Passed 500-pair closed-loop check (`93.2%` vs `92.8%`, lower bounds `-1.69` / `-1.6` pts vs `-2.0` margin), kept as a closed-loop test harness rather than a fast server.
- **Usage (opt-in only):** `pi05-serve --engine derivative` with [`../pi05_vllm/stream_client.py`](../pi05_vllm/stream_client.py) (`StreamClient`).

---

## Ablated & Rejected Levers

| Lever / Artifact | Description | Outcome |
|---|---|---|
| `prefix_qkv` (`q1p`) | FP8 quantization of Gemma QKV projections on top of `q1v`. | Failed R1 on frozen model (mean shift `0.13`); unused. |
| `vitdrop=A:B` | Skip SigLIP encoder layers `A..B-1` (~90 us/layer). | Retained in `LossyConfig` / `train_distill.py --vit-drop` for experiments; not used in production presets. |
| `vitpar=A:K` | Run SigLIP layers `A..26` in parallel groups of `K=2` or `3`. | Saved only `0.37–0.52 ms` (`bench/vitpar_check.py`); not worth retraining for. |
| `noisekeep=D` | Keep action dim `D` (e.g., gripper `D=7`) at unscaled noise while scaling others by `noise=G`. | Helped 1-pass adapters (`a1_k1`) avoid gripper mean shift; unnecessary for 2-pass `SamplerHead`. |
| One-pass online distillation (`a11`, `a18_k1`) | Single expert pass with online teacher endpoints (`--targets online --objective endpoint`) or bias correction (`scripts/bias_correct.py`). | Failed R1 across 3 test sets / plateaued above gate thresholds. |
| Prefix L2 prefetch (`bench/prefix_prefetch.py`) | Side-stream L2 prefetch of Gemma MLP weights. | Only expert-layer L2 prefetch (`l2_prefetch_ctas=64` on SM120, `0` on unified-memory Thor/L4) paid off. |
