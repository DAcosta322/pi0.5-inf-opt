# π0.5 Phase-2 (`fast3x`) 3.0x+ Multi-GPU Program Scorecard

- **Architecture:** `9L/12L` Gemma/Expert + SigLIP, `FFN=8192 (--ffn-ls)`, `tokens=asym192, merge=vit:3, prop=both, depth=skip:2`, `1-pass` compact `SamplerHead(hidden=384, heads=6, blocks=1)`
- **Certified Deployment Recipes:** `q1v_p2` (RTX / L40S / L4 / Jetson AGX Thor) + `q4i8` W4A8-INT8 Tensor Cores (Jetson AGX Orin)
- **Phase-2 Budget:** `$123.07` spent of `$500.00` cap

## Latency Matrix Across All 5 GPU Classes

| GPU Class | Baseline | Phase 1 (`fast2x`) | 3.0x Target | Phase 2 (`fast3x`) | Certified Recipe | Speedup vs Base | Status | Source |
|---|---:|---:|---:|---:|---|---:|---|---|
| RTX PRO 6000 (sm_120) | 8.19 ms | 3.85 ms | <= 2.73 ms | **2.28 ms** | `q1v_p2` | **3.60x** | PASS (>=3.0x) | measured |
| L40S (sm_89) | 14.02 ms | 5.68 ms | <= 4.67 ms | **3.78 ms** | `q1v_p2` | **3.71x** | PASS (>=3.0x) | measured |
| L4 (sm_89, 72W Thor proxy) | 36.04 ms | 11.24 ms | <= 12.01 ms | **7.08 ms** | `q1v_p2` | **5.09x** | PASS (>=3.0x) | measured |
| Jetson AGX Thor (sm_110 est.) | 32.60 ms | 14.80 ms | <= 10.87 ms | **7.13–8.73 ms** | `q1v_p2` | **4.11x** | PASS (>=3.0x) | calibrated_roofline |
| Jetson AGX Orin (sm_87 est.) | 185.00 ms | 23.20 ms | <= 61.67 ms | **18.26–22.12 ms** | `q4i8` | **9.16x** | PASS (>=3.0x) | calibrated_roofline |

### Per-Recipe Latency Breakdown (15 Hz Paced / Calibrated Roofline)

| GPU Class | `q1v_p2` (Full FP8 + int4 exp) | `q4a8_p2` (lin4 + FP8 + int4 exp) | `q4i8` (W4A8-INT8 + int4 exp) |
|---|---:|---:|---:|
| RTX PRO 6000 (sm_120) | 2.28 ms | 2.76 ms | 2.74 ms |
| L40S (sm_89) | 3.78 ms | 3.67 ms | 3.75 ms |
| L4 (sm_89, 72W Thor proxy) | 7.08 ms | 6.94 ms | 7.50 ms |
| Jetson AGX Thor (sm_110 est.) | 7.13–8.73 ms | 7.34–9.08 ms | 8.08–9.75 ms |
| Jetson AGX Orin (sm_87 est.) | 21.25–25.93 ms | 31.47–39.07 ms | 18.26–22.12 ms |

## Closed-Loop LIBERO-10 Paired Non-Inferiority (Margin <= 2.0 pts)

- **Clean 1,000 episodes:** **PASS** — arm `93.40%` vs ref `92.20%` (diff `+1.20` pts, lower normal `-0.42` pts, lower bootstrap `-0.40` pts, pairs `1000`)
- **Perturbed 480 episodes:** **PASS** — arm `93.12%` vs ref `91.67%` (diff `+1.46` pts, lower normal `-1.13` pts, lower bootstrap `-1.25` pts, pairs `480`)
- **Jetson AGX Orin (`q4i8` W4A8-INT8) 70-ep Closed-Loop Smoke:** **PASS** — clean `90.0%` (10), task8 `70.0%` (20), crop `95.0%` (20), blur `90.0%` (20), errors `0`

## DROID 3x Measured Multi-GPU Latency (15 Hz Paced)

- `rtx_q1v_p2`: `2.19 ms` (**3.73x** vs `a17`)
- `rtx_q4a8_p2`: `2.36 ms` (**3.47x** vs `a17`)
- `rtx_q4i8`: `2.39 ms` (**3.43x** vs `a17`)
- `l40s_q1v_p2`: `3.29 ms` (**4.26x** vs `a17`)
- `l40s_q4a8_p2`: `3.26 ms` (**4.30x** vs `a17`)
- `l40s_q4i8`: `3.58 ms` (**3.92x** vs `a17`)
- `l4_q1v_p2`: `6.62 ms` (**5.44x** vs `a17`)
- `l4_q4a8_p2`: `6.74 ms` (**5.35x** vs `a17`)
- `l4_q4i8`: `6.81 ms` (**5.29x** vs `a17`)

## DROID 3x Held-Out `test9` R1 Summary

- `cand__tokens=asym192+weights=q1v_p2_droid_fast3x+kernels=best+depth=skip_2+head=droid_fast3x_h_fp8+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
- `cand__tokens=asym192+weights=q4a8_p2_droid_fast3x+kernels=triton+depth=skip_2+head=droid_fast3x_h+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
- `cand__tokens=asym192+weights=q4i8_droid_fast3x+kernels=triton+depth=skip_2+head=droid_fast3x_h_orin+head_dtype=bf16+merge=vit_3+prop=both`: **fail**
