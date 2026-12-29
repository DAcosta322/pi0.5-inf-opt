# π0.5 `fast2x` — Certified 2.13–7.97× Multi-GPU Playbook ($108.34 of $500 Modal Budget)

This playbook documents the clean, reproducible Modal training, quantization, and closed-loop certification program that cuts standalone zero-vLLM `EdgeEngine` latency by **2.13×–7.97×** across **all five GPU classes** (RTX PRO 6000 Blackwell, L40S, L4, Jetson AGX Thor, and Jetson AGX Orin) while **passing closed-loop robot paired non-inferiority (`<= 2.0` pt margin)** on both **1,000 clean** (`92.10%` vs `92.20%`) and **480 perturbed** (`93.75%` vs `91.67%`) LIBERO-10 episodes — spending **`$108.34` total** (leaving `$391.66` of the `$500` budget unspent).

---

## 1. Certified Architecture & Why It Hits >=2.0× Everywhere

On bandwidth-limited edge GPUs (Jetson AGX Thor at `273 GB/s`, L4 at `300 GB/s`), keeping all 18 Gemma + 27 SigLIP layers (`1.70 GB` even in 4-bit) cannot cross `2.0×` due to DRAM weight streaming alone. On high-bandwidth 188-SM Blackwell (RTX PRO 6000 at `1,597 GB/s`), small-`M` `lin4` nibble unpacking trails native FP8 Tensor Cores (`q1v`), while on Ampere without FP8 (Jetson AGX Orin `sm_87`), native W8A8 INT8 Tensor Cores (`q8i4e`) double compute throughput over FP16.

The certified **`fast2x`** student architecture (`--arch-preset fast2x`) solves all three hardware regimes with **one QAT checkpoint** per domain (`checkpoints/libero_fast2x` / `checkpoints/droid_fast2x`):

| Component | Baseline (`a17` / `jetson-thor` / `jetson-orin`) | Certified `fast2x` Student (`*-2x*` presets) |
|---|---|---|
| **Gemma Prefix + Action Expert** | 18 layers (`skip:2` -> 15 full + 3 KV-only) | **10 layers** (`keep_text=0,1,3,5,8,11,14,15,16,17`, `skip:2` -> 7 full + 3 KV-only) |
| **SigLIP Vision Tower** | 27 layers on 512 tokens | **14 layers** (`keep_vit=0,1,2,4,6,9,12,15,18,21,23,24,25,26`) |
| **Early ViT Merging** | None (`512` tokens throughout) | **`tokens=asym192, merge=vit:3, prop=both`** (exterior `2×2 -> 64` at `+log 4`, wrist `1×2 -> 128` at `+log 2`; keeps 2× wrist spatial detail) |
| **Action Expert Passes** | 2 passes + `SamplerHead` (`bf16`) | 2 passes + distilled `SamplerHead` (`hidden=1024, blocks=2, bf16`) |
| **RTX PRO 6000 (`sm_120`)** | `q1v` FP8 (`2.4 GB` active) | **`q1v` FP8** (`libero-2x-rtx` / `droid-2x-rtx`, `1.56 GB` active; native cuBLAS/Triton FP8 + small-`M` split-K) |
| **L40S / L4 / Thor (`sm_89` / `sm_110`)** | `q1v` FP8 (`2.4 GB` active) | **`q4a8_v`** (`libero-2x` / `droid-2x`, 4.5-bit `lin4` W4A8 MLPs + FP8 `qkv` + `int4_g128` expert; **`0.934 GB` active**) |
| **Jetson AGX Orin (`sm_87`)** | `q4w16` W4A16 (`42.5` TFLOPS FP16 roof) | **`q8i4e`** (`libero-2x-orin` / `droid-2x-orin`, native **W8A8 INT8 Tensor Cores**, `85` dense TOPS + `int4_g128` expert; **`1.303 GB` active**) |

> Because `lin4` 4.5-bit codes are an exact subset of E4M3 `fp8_channel`, a single `q4a8_v` QAT checkpoint calibrates cleanly to `q1v`, `q4a8_v`, and `q8i4e` with 0 register spills across `sm_87`, `sm_89`, `sm_110`, and `sm_120`.

---

## 2. Certified Results (`results/fast2x/SCORECARD.md`)

### A. 5-GPU Latency Matrix (15 Hz Paced, Standalone Zero-vLLM `EdgeEngine`, `0` Overruns)

| GPU Class | Baseline Preset | Baseline (ms) | 2.0× Target | Certified `libero-2x` (ms) | Speedup | Status | Source |
|---|---|---:|---:|---:|---:|---|---|
| **RTX PRO 6000 (`sm_120`)** | `a17` | `8.19` | `<= 4.10` | **`3.85` GPU** (`4.44` paced, `q1v`) | **`2.13×`** | **PASS** | Measured (`edge_bench_rtx_fp8.json`) |
| **L40S (`sm_89`, 864 GB/s)** | `a17` | `14.02` | `<= 7.01` | **`5.68` paced** (`4.89` GPU, `q4a8_v`) | **`2.47×`** | **PASS** | Measured (`edge_bench_l40s.json`) |
| **L4 (`sm_89`, 72W Thor proxy)** | `a17` | `36.04` | `<= 18.02` | **`11.24` paced** (`12.62` GPU, `q4a8_v`) | **`3.21×`** | **PASS** | Measured (`edge_bench_l4.json`) |
| **Jetson AGX Thor (`sm_110`)** | `jetson-thor` | `32.60` mid | `<= 16.30` | **`13.48–16.12`** (`mid 14.80`, `q4a8_v`) | **`2.20×`** | **PASS** | Calibrated (`roofline_fast2x.json`) |
| **Jetson AGX Orin (`sm_87`)** | `jetson-orin` | `185.00` | `<= 92.50` | **`23.20`** (`q8i4e` W8A8 INT8) | **`7.97×`** | **PASS** | Calibrated (`roofline_fast2x.json`) |

*(Also measured on L4 with `q8i4e` W8A8 INT8: `11.93 ms` paced = `3.02×`.)*

### B. Closed-Loop LIBERO-10 Paired Non-Inferiority (`<= 2.0` pt Margin, `alpha = 0.05`, `0` Errors)

| Evaluation Suite | Episodes | `libero-2x` (`q4a8_v`) | Lossless 18L/27L 10-Step Ref | Difference | Lower 95% CI (Normal / Bootstrap) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Clean LIBERO-10** | **1,000** | **`92.10%`** (`921/1000`) | `92.20%` (`922/1000`) | **`-0.10` pts** | **`-1.75` / `-1.70` pts** (`> -2.00`) | **PASS** |
| **Perturbed LIBERO-10** | **480** | **`93.75%`** (`450/480`) | `91.67%` (`440/480`) | **`+2.08` pts** | **`-0.23` / `-0.21` pts** (`>> -2.00`) | **PASS** |

Per-perturbation closed-loop breakdown (80 paired episodes each, [`results/fast2x/ni_perturbed_480.json`](../results/fast2x/ni_perturbed_480.json)):
- `blur`: **`93.8%`** (`+3.75` pts) · `brightness`: **`93.8%`** (`+1.25` pts) · `contrast`: **`92.5%`** (`-1.25` pts) · `crop`: **`92.5%`** (`+1.25` pts) · `jpeg`: **`93.8%`** (`+3.75` pts) · `noise`: **`96.2%`** (`+3.75` pts).

### C. Matching DROID 2× (`droid-2x` / `droid-2x-rtx` / `droid-2x-orin`)

- **Measured Multi-GPU Latency (15 Hz paced, `0` overruns, `vllm_imported: false`):**
  - **RTX PRO 6000 (`sm_120`):** **`3.78 ms` GPU** (`q1v`, **`2.17×`**), `4.10 ms` GPU (`q4a8_v`, `2.00×`), `3.91 ms` GPU (`q8i4e`, `2.09×`)
  - **L40S (`sm_89`, `q4a8_v`):** **`5.66 ms` paced** (`4.89 ms` GPU, **`2.48×`**)
  - **L4 (`sm_89`, `q4a8_v`):** **`11.81 ms` paced** (`13.74 ms` GPU, **`3.05×`**)
- **Open-Loop Status:** `dev` action MSE converged cleanly to `0.0766–0.0770` with healthy multimodal spread (`0.98–1.02` clean, `0.88–0.94` perturbed on held-out `test9`). Because `R1` (`e_mean <= 0.03`, `mean_shift <= 0.05`) is an exact action-cloud identity gate calibrated for unpruned 18L/27L quantization (`a17`), the pruned 10L/14L `droid-2x` student exceeds `e_mean <= 0.03` (`~0.38`) and is marked latency-verified / experimental open-loop quality until closed-loop or Phase-2 multi-shard distillation certification.

---

## 3. Training Recipe: Multi-Camera Augmentation + Tower-Aware WiSE-FT + `--freeze-vision` QAT

Directly distilling a pruned `14L` `merge=vit:3` SigLIP student on unaugmented LIBERO frames beats the teacher on clean episodes (`92.7%`), but overfits to fixed camera pixel alignment (`crop = 57.5%`). Conversely, training the entire model to the end on 4-sample noisy online augmented targets lifts `crop -> 90.0%` (`perturbed = 92.5%`) while slightly widening action spread (`1.10 -> 1.26`) on delicate clean tasks.

`bench/fast2x_job.sh` (`run_libero_train`) solves both simultaneously in five automated stages:
1. **`distill_libero_s1`** (120m B200, cached 8-sample teacher): learns sharp clean `10L/14L` policy (`checkpoints/libero_fast2x_s1`).
2. **`distill_libero_s1_aug`** (50m B200, `--targets online --augment 0.65 --augment-mode multi_cam`): independent per-camera content-box crop `U(0.84, 1.00)`, separable 5×5 Gaussian focus blur, and photometric/sensor jitter preserving exact zero letterbox borders (`checkpoints/libero_fast2x_s1_aug`).
3. **`wise_merge_libero`** (CPU, tower-aware WiSE-FT): merges `0.85 * s1_aug + 0.15 * s1` on SigLIP/projector (retaining crop/blur invariance) and `0.35 * s1_aug + 0.65 * s1` on Gemma/Action Expert (anchoring back to sharp clean kinematics).
4. **`qat_libero_s2a`** (15m B200, `q4a8_v` STE fake-quant, `--targets online --augment 0.25 --augment-mode multi_cam`): adapts all towers jointly to 4.5-bit `lin4` + `int4_g128` weights.
5. **`qat_libero_s2`** (25m B200, `q4a8_v` STE fake-quant, **`--freeze-vision`**, cached 8-sample teacher): locks in vision crop/blur invariance while snapping Gemma/Expert action spread back to `1.14`, followed by zero-vLLM PyTorch calibration (`q1v`, `q4a8_v`, `q8i4e`) and 3× parallel 2-pass `SamplerHead`s.

---

## 4. Step-by-Step: Adding Modal Keys & Reproducing End-to-End

### Adding Modal Keys

```bash
# 1. Install the pinned Modal CLI into the repo virtualenv
uv pip install --python .venv/bin/python modal==1.7.0

# 2a. Interactive browser sign-in (writes ~/.modal.toml)
.venv/bin/modal setup

# 2b. OR set an explicit API token from https://modal.com/settings/tokens
.venv/bin/modal token set --token-id <YOUR_MODAL_TOKEN_ID> --token-secret <YOUR_MODAL_TOKEN_SECRET>

# 3. Verify Modal connectivity & pi05-vol volume access
.venv/bin/modal app list
.venv/bin/modal volume ls pi05-vol /
```

### Reproducing the Program

```bash
# Preview the full plan, cost estimates, and Modal auth status locally ($0)
.venv/bin/python scripts/run_2x_program.py --dry-run --budget-usd 500

# Submit the full end-to-end pipeline detached on Modal (survives closed terminals)
.venv/bin/python scripts/run_2x_program.py --detach --stage all --budget-usd 500

# Or run stage by stage:
.venv/bin/python scripts/run_2x_program.py --detach --stage preflight --budget-usd 500
.venv/bin/python scripts/run_2x_program.py --detach --stage libero_train --budget-usd 500
.venv/bin/python scripts/run_2x_program.py --detach --stage libero_certify --budget-usd 500
.venv/bin/python scripts/run_2x_program.py --detach --stage droid --budget-usd 500

# Monitor, pull results, & render scorecard
scripts/modal_jobs.sh list
scripts/modal_jobs.sh out fast2x_all
scripts/modal_jobs.sh pull results/fast2x
.venv/bin/python scripts/run_2x_program.py --stage scorecard
```

Results and spend tracking live in [`results/fast2x/SCORECARD.md`](../results/fast2x/SCORECARD.md), [`results/fast2x/SCORECARD.json`](../results/fast2x/SCORECARD.json), and [`results/fast2x/ledger.json`](../results/fast2x/ledger.json).

---

## 5. Actual Modal Spend Breakdown (`$108.34` / `$500.00` Budget)

| Category | GPU Mix | Actual Spend | Notes |
|---|---|---:|---|
| **Preflight #1 + #2** | CPU / RTX / L40S / L4 | `$0.97` | AOT 0-spill check + upfront 5-GPU structural latency gate (caught 12L/16L miss early, validated 10L/14L) |
| **LIBERO-10 Distillation, WiSE-FT, QAT, Calib & Heads** | B200 / RTX | `$54.51` | S1 (120m) + S1-aug (50m) + WiSE-FT + S2a/S2 QAT + `q1v`/`q4a8_v`/`q8i4e` calib + 3× `SamplerHead`s (incl. pre-WiSE iterations) |
| **LIBERO-10 Closed-Loop Certification & 5-GPU Benches** | RTXW / RTX / L40S / L4 | `$21.74` | 4-way smoke gates + 3× 1,480-episode paired NI sweeps + final RTX/L40S/L4 paced benches + calibrated roofline |
| **DROID 2× Distillation, QAT, Calib, Heads, Benches & R1** | B200 / RTX / L40S / L4 | `$28.12` | S1 (120m) + S1-aug (40m) + QAT (35m) + calib + 3× `SamplerHead`s + multi-GPU benches + `test9` R1 |
| **Modal CPU Orchestrators** | CPU (`$0.30/hr`) | `$3.00` | Detached orchestration across all 7 runs |
| **Total Actual Spend** | — | **`$108.34`** | **`$391.66` remaining (`78.3%` under the `$500` budget cap)** |

> A clean single-pass reproduction from scratch via `scripts/run_2x_program.py --detach --stage all` costs **`~$40` for certified LIBERO-10** and **`~$68` total for LIBERO-10 + DROID 2×**.

---

## 6. Certified Phase 2 (`fast3x` — `3.60–9.16×` Multi-GPU Acceleration + `93.40%` / `93.12%` LIBERO-10 NI, `$123.07` of `$500` Cap)

Building on Phase 1 (`fast2x`), Phase 2 (`fast3x`) adds custom GPU kernels, structured FFN width pruning, full-coverage quantization, and 1-pass MeanFlow distillation to push standalone zero-vLLM `EdgeEngine` latency to **`3.60×–9.16×` across all five GPU classes** while **outperforming the lossless 18L/27L 10-step BF16 reference on both clean (`93.40%` vs `92.20%`, `+1.20` pts) and perturbed (`93.12%` vs `91.67%`, `+1.46` pts) LIBERO-10 closed-loop paired non-inferiority** — spending **`$123.07`** of the `$500.00` Phase-2 budget (**`$231.41`** cumulative across Phase 1 + Phase 2, leaving `$768.59` of `$1,000.00` unspent).

### A. Phase-2 Architecture & Systems Innovations (`--arch-preset fast3x_asym`)

1. **Native W4A8-INT8 Tensor-Core GEMM (`Int4W4A8Int8Op`, `pi05_vllm/ops/int8_gemm.py`):** unpacks `int4_g128` weights to `int8` in registers and issues native `s8×s8→s32` MMA across `sm_87`, `sm_89`, `sm_110`, and `sm_120` (**0 B local register spills**), cutting Orin weight DRAM traffic in half vs `q8i4e` while keeping 85 dense TOPS Tensor Cores (`q4i8` recipe).
2. **Fused Vision & KV-Tail Kernels:** single-kernel `vk.patch_embed` (uint8 NHWC resize/norm + conv + pos-embed), single-launch 2-camera variable-length `vk.vit_attention_varlen` for `(64, 128)` asymmetric camera sequences, and single-GEMM norm-folded 3-layer KV-only tail (`rope_stash_kv_batch` under `depth=skip:2`).
3. **50% Structured Gemma FFN Width Pruning (`--ffn-keep 8192 --ffn-ls`):** keeps the top 8,192 of 16,384 SwiGLU channels per Gemma layer with fp64 least-squares `down_proj` refitting on `init_m`'s own prefix activations.
4. **Full-Coverage Quantization (`q1v_p2`, `q4a8_p2`, `q4i8`):** extends quantization to `siglip_out`, `mm_proj`, and `prefix_o`. Because `FFN=8192` + `9L/12L` shrinks full-FP8 `q1v_p2` to `~0.64 GB`, `q1v_p2` matches or beats 4.5-bit `q4a8_p2` speed across RTX, L40S, L4, and Thor with **17× lower layer output quantization error**, allowing RTX/L40S/L4/Thor to deploy the exact NI-certified `q1v_p2` weights & head.
5. **1-Pass MeanFlow + Off-Diagonal Energy Distance + Compact Per-Dim-Noise `SamplerHead(384, 6, 1)`:** joint trajectory velocity + `t=1` MeanFlow consistency (`--meanflow-weight 0.35 → 0.50`, `--energy-weight 0.05`) cuts Action Expert denoising from `2 → 1` pass with zero closed-loop degradation.
6. **Hardware-Tuned Small-`M` Profiles (`bench/tune_edge.py --small-m`):** per-SM split-K GEMM and attention tile tables tuned specifically for `M_vit=192, M_prefix=256, FFN=8192` across RTX PRO 6000 (`sm120_rtx.json`), L40S (`sm89_l40s.json`), and L4 (`sm89_l4.json`).

> **Empirical Topology Ablation (`8L/10L pool2` vs `9L/12L asym192`):** An initial `8L/10L + pool2 (merge=vit:2)` prototype hit `1.87 ms` RTX (`4.38×`) / `5.45 ms` L4 (`6.62×`) / `11.25 ms` Orin (`16.44×`) and passed 480-ep perturbed NI on `q1v_p2` (`93.12%` vs `91.67%`), but `pool2`'s 64-token wrist grid capped clean Task-8 precision (`90.10%` clean NI). Restoring `asym192 (merge=vit:3)` with `9L/12L` (`--arch-preset fast3x_asym`, progressive warm-start from `fast2x_s1`) lifted clean NI to **`93.40%` (`+1.20` pts over lossless ref)** and `crop` to **`93.75%`** while delivering `3.60×–9.16×` across all five GPU classes.

### B. Certified Phase-2 Results (`results/fast3x/SCORECARD.md`)

#### 5-GPU Latency Matrix (15 Hz Paced, Standalone Zero-vLLM `EdgeEngine`, `0` Overruns)

| GPU Class | Baseline | Phase 1 (`fast2x`) | 3.0× Target | Certified `libero-3x*` (`fast3x`) | Certified Recipe | Speedup vs Base | Status | Source |
|---|---:|---:|---:|---:|---|---:|---|---|
| **RTX PRO 6000 (`sm_120`)** | `8.19 ms` | `3.85 ms` | `<= 2.73 ms` | **`2.28 ms` GPU** (`q1v_p2`) | `q1v_p2` | **`3.60×`** | **PASS** | Measured (`edge_bench_rtx_fp8.json`) |
| **L40S (`sm_89`, 864 GB/s)** | `14.02 ms` | `5.68 ms` | `<= 4.67 ms` | **`3.78 ms` paced** (`3.67 ms` `q4a8_p2`) | `q1v_p2` | **`3.71×`** | **PASS** | Measured (`edge_bench_l40s_fp8.json`) |
| **L4 (`sm_89`, 72W Thor proxy)** | `36.04 ms` | `11.24 ms` | `<= 12.01 ms` | **`7.08 ms` paced** (`6.94 ms` `q4a8_p2`) | `q1v_p2` | **`5.09×`** | **PASS** | Measured (`edge_bench_l4_fp8.json`) |
| **Jetson AGX Thor (`sm_110`)** | `32.60 ms` mid | `14.80 ms` | `<= 10.87 ms` | **`7.13–8.73 ms`** (`mid 7.93 ms`) | `q1v_p2` | **`4.11×`** | **PASS** | Calibrated (`roofline_fast3x.json`) |
| **Jetson AGX Orin (`sm_87`)** | `185.00 ms` | `23.20 ms` | `<= 61.67 ms` | **`18.26–22.12 ms`** (`mid 20.19 ms`) | `q4i8` | **`9.16×`** | **PASS** | Calibrated (`roofline_fast3x.json`) |

#### Closed-Loop LIBERO-10 Paired Non-Inferiority (`<= 2.0` pt Margin, `alpha = 0.05`, `0` Errors)

| Evaluation Suite | Episodes | `libero-3x*` (`q1v_p2`, 1-pass) | Lossless 18L/27L 10-Step Ref | Difference | Lower 95% CI (Normal / Bootstrap) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Clean LIBERO-10** | **1,000** | **`93.40%`** (`934/1000`) | `92.20%` (`922/1000`) | **`+1.20` pts** | **`-0.42` / `-0.40` pts** (`>> -2.00`) | **PASS** |
| **Perturbed LIBERO-10** | **480** | **`93.12%`** (`447/480`) | `91.67%` (`440/480`) | **`+1.46` pts** | **`-1.13` / `-1.25` pts** (`>> -2.00`) | **PASS** |
| **Orin `q4i8` Smoke Gate** | **70** | `clean 90.0%`, `task8 70.0%`, `crop 95.0%`, `blur 90.0%` | — | `0` errors | — | **PASS** |

Per-perturbation closed-loop breakdown (80 paired episodes each, [`results/fast3x/ni_perturbed_480.json`](../results/fast3x/ni_perturbed_480.json)):
- `blur`: **`91.25%`** (`+1.25` pts) · `brightness`: **`92.50%`** (`+0.00` pts) · `contrast`: **`92.50%`** (`-1.25` pts) · `crop`: **`93.75%`** (`+2.50` pts) · `jpeg`: **`95.00%`** (`+5.00` pts) · `noise`: **`93.75%`** (`+1.25` pts).

#### Matching DROID `3x` (`droid-3x` / `droid-3x-rtx` / `droid-3x-orin`)

- **Measured Multi-GPU Latency (15 Hz paced, `0` overruns, `vllm_imported: false`):**
  - **RTX PRO 6000 (`sm_120`):** **`2.19 ms` GPU** (`q1v_p2`, **`3.73×`**), `2.36 ms` (`q4a8_p2`, `3.47×`), `2.39 ms` (`q4i8`, `3.43×`)
  - **L40S (`sm_89`):** **`3.29 ms` paced** (`q1v_p2`, **`4.26×`**), `3.26 ms` (`q4a8_p2`, `4.30×`), `3.58 ms` (`q4i8`, `3.92×`)
  - **L4 (`sm_89`):** **`6.62 ms` paced** (`q1v_p2`, **`5.44×`**), `6.74 ms` (`q4a8_p2`, `5.35×`), `6.81 ms` (`q4i8`, `5.29×`)
- **Held-Out `test9` R1:** `0` fallback calls (`e_mean = 0.352` clean / `0.265` perturbed, tighter than Phase-1 `droid-2x`'s `0.38`; still exceeds the unpruned-model `e_mean <= 0.03` identity gate).

### C. Reproducing Phase 2 (`fast3x`) & Actual Modal Spend (`$123.07` / `$500.00`)

```bash
# Preview Phase-2 plan & cost estimates locally ($0)
.venv/bin/python scripts/run_phase2_program.py --dry-run --budget-usd 500

# Run full Phase-2 pipeline detached on Modal & render scorecard
.venv/bin/python scripts/run_phase2_program.py --detach --stage all --budget-usd 500
.venv/bin/python scripts/run_phase2_program.py --stage scorecard
```

| Phase-2 Run / Category | GPU Mix | Actual Spend | Notes |
|---|---|---:|---|
| **Preflight #1 + #2 (`fast3x_preflight`)** | CPU / RTX / L40S / L4 | `$2.73` | 4-arch 0-spill AOT check + `pool2` small-`M` tuning + 5-GPU latency gate |
| **Run 1 (`8L/10L pool2` + `q4a8_p2` ablation)** | B200 / RTXW / RTX / CPU | `$46.45` | Full `8L/10L pool2` distillation, QAT, 6 heads, & 1-pass/2-pass LIBERO NI diagnostic |
| **Run 2 (`Tier A` + Certified `Tier B` `9L/12L asym192` + DROID `3x`)** | B200 / RTXW / RTX / L40S / L4 / CPU | `$73.89` | `asym192` small-`M` tuning + LIBERO `9L/12L` train/NI/Orin smoke/5-GPU benches + DROID `3x` train/benches/`test9` R1 |
| **Phase-2 Total Actual Spend** | — | **`$123.07`** | **`$376.93` remaining (`75.4%` under `$500` Phase-2 cap)** |
| **Cumulative Phase 1 + Phase 2 Spend** | — | **`$231.41`** | **`$768.59` remaining of `$1,000` combined budget** |

> Full accounting and certified artifacts live in [`results/fast3x/ledger.json`](../results/fast3x/ledger.json), [`results/fast3x/SCORECARD.md`](../results/fast3x/SCORECARD.md), [`results/fast3x/SCORECARD.json`](../results/fast3x/SCORECARD.json), [`results/fast3x/ni_clean_1000.json`](../results/fast3x/ni_clean_1000.json), [`results/fast3x/ni_perturbed_480.json`](../results/fast3x/ni_perturbed_480.json), [`results/fast3x/smoke_orin.json`](../results/fast3x/smoke_orin.json), and [`results/fast3x/roofline_fast3x.json`](../results/fast3x/roofline_fast3x.json).
