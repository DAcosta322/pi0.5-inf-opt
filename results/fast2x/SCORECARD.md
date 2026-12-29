# π0.5 `fast2x` 2.0x+ Multi-GPU Program Scorecard

- **Topology:** `10L Gemma/Expert + 14L SigLIP`, `tokens=asym192, merge=vit:3, prop=both, depth=skip:2`, 2-pass `SamplerHead`
- **Budget:** `$108.34` spent of `$500.00` cap

## Latency Matrix Across All 5 GPU Classes

| GPU Class | Baseline Preset | Baseline (ms) | 2.0x Target (ms) | `fast2x` (ms) | Speedup | Status | Source |
|---|---|---:|---:|---:|---:|---|---|
| RTX PRO 6000 (sm_120) | `a17` | 8.19 | <= 4.10 | **3.85** | **2.13x** | PASS (>=2.0x) | measured |
| L40S (sm_89) | `a17` | 14.02 | <= 7.01 | **5.68** | **2.47x** | PASS (>=2.0x) | measured |
| L4 (sm_89, 72W Thor proxy) | `a17` | 36.04 | <= 18.02 | **11.24** | **3.21x** | PASS (>=2.0x) | measured |
| Jetson AGX Thor (sm_110 est.) | `jetson-thor` | 32.60 | <= 16.30 | **13.48–16.12** | **2.20x** | PASS (>=2.0x) | calibrated_roofline |
| Jetson AGX Orin (sm_87 est.) | `jetson-orin` | 185.00 | <= 92.50 | **23.20** | **7.97x** | PASS (>=2.0x) | calibrated_roofline |

## Closed-Loop LIBERO-10 Paired Non-Inferiority (Margin <= 2.0 pts)

- **Clean 1,000 episodes:** **PASS** — arm `92.10%` vs ref `92.20%` (diff `-0.10` pts, lower normal `-1.75` pts, lower bootstrap `-1.70` pts, pairs `1000`)
- **Perturbed 480 episodes:** **PASS** — arm `93.75%` vs ref `91.67%` (diff `+2.08` pts, lower normal `-0.23` pts, lower bootstrap `-0.21` pts, pairs `480`)

## DROID 2x Measured Multi-GPU Latency (15 Hz Paced, 0 Overruns)

- **RTX PRO 6000 (`droid-2x-rtx`, `q1v` FP8, GPU p50):** `3.78 ms` (**2.17x** vs `a17`)
- **RTX PRO 6000 (`droid-2x`, `q4a8_v`, GPU p50):** `4.10 ms` (**2.00x** vs `a17`)
- **RTX PRO 6000 (`droid-2x-orin`, `q8i4e` INT8, GPU p50):** `3.91 ms` (**2.09x** vs `a17`)
- **L40S (`droid-2x`, `q4a8_v`, paced p50):** `5.66 ms` (**2.48x** vs `a17`)
- **L4 (`droid-2x`, `q4a8_v`, paced p50):** `11.81 ms` (**3.05x** vs `a17`)

## DROID 2x Held-Out `test9` R1 Summary

> Note: Open-loop R1 (`e_mean <= 0.03`, `mean_shift <= 0.05`) is an exact action-cloud identity gate calibrated for unpruned 18L/27L quantization (`a17`). The pruned 10L/14L `droid-2x` student achieves `dev mse = 0.0766–0.0770` and healthy multimodal spread (`0.98–1.02` clean, `0.88–0.94` perturbed) while exceeding `e_mean <= 0.03`; use `a17` when strict open-loop cloud identity is required, or certify closed-loop / Phase-2 multi-shard distillation.

- `cand__tokens=asym192+weights=q1v_droid_fast2x+kernels=best+depth=skip_2+head=droid_fast2x_h_fp8+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
- `cand__tokens=asym192+weights=q4a8_v_droid_fast2x+kernels=triton+depth=skip_2+head=droid_fast2x_h+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
- `cand__tokens=asym192+weights=q8i4e_droid_fast2x+kernels=triton+depth=skip_2+head=droid_fast2x_h_orin+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
