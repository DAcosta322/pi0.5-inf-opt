# Phase-3 (`fast5x` + `droid-r1-2x`) Certification Scorecard

- **Selected `fast5x` architecture**: `7L/11L` (`fast5x_asym`, `tokens=asym192`, `FFN=6144`, `blocks=1`)
- **Modal spend recorded**: `$204.40` / `$375.00`

## 1. Deliverable A — `libero-5x*` 5-GPU Speedup Matrix

| GPU Class | Baseline (`a17`/`jetson-*`) | Phase-2 (`3x`) | Phase-3 (`5x`) | Best Recipe | Speedup |
|---|---:|---:|---:|---|---:|
| RTX PRO 6000 (sm_120) | 8.19 ms | 2.28 ms | 1.77 ms | `q1v_p3` | **4.61x** |
| L40S (sm_89) | 14.02 ms | 3.78 ms | 2.72 ms | `q4a8_p3` | **5.16x** |
| L4 (sm_89, 72W Thor proxy) | 36.04 ms | 7.08 ms | 5.21 ms | `q4a8_p3` | **6.92x** |
| Jetson AGX Thor (sm_110 est.) | 32.60 ms | 7.93 ms | 5.35–6.50 ms (mid 5.92) | `q1v_p3` | **5.51x** |
| Jetson AGX Orin (sm_87 est.) | 185.00 ms | 20.19 ms | 15.40–18.33 ms (mid 16.86) | `q4i8_p3` | **10.97x** |

## 2. Closed-Loop LIBERO-10 Paired Non-Inferiority (`<= 2.0` pt margin)

- **Clean (1,000 episodes)**: `PASS` — student `92.60%` vs ref `92.20%` (delta `+0.40` pts; lower 95% CI `-1.25` / `-1.20` pts)
- **Perturbed (480 episodes)**: `PASS` — student `92.29%` vs ref `91.67%` (delta `+0.63` pts; lower 95% CI `-1.82` / `-1.87` pts)
- **Orin `q4i8_p3` 70-ep Smoke**: `PASS` (clean `90.0%`, task8 `65.0%`, crop `90.0%`, blur `90.0%`)
- **`q4a8_p3` 70-ep Smoke**: `PASS` (clean `90.0%`, task8 `55.0%`, crop `80.0%`, blur `95.0%`)

## 3. Deliverable B — `droid-r1-2x*` 5-GPU Speedup Matrix (14L/15L FFN=8192 `asym192`, 2-pass)

| GPU Class | Baseline | `droid-r1-2x` | Best Recipe | Speedup |
|---|---:|---:|---|---:|
| RTX PRO 6000 (sm_120) | 8.19 ms | 3.81 ms | `q1v_p3` | **2.15x** |
| L40S (sm_89) | 14.02 ms | 5.71 ms | `q1v_p3` | **2.45x** |
| L4 (sm_89, 72W Thor proxy) | 36.04 ms | 11.69 ms | `q4a8_p3` | **3.08x** |
| Jetson AGX Thor (sm_110 est.) | 32.60 ms | 13.17–16.12 ms (mid 14.64) | `q1v_p3` | **2.23x** |
| Jetson AGX Orin (sm_87 est.) | 185.00 ms | 35.04–41.37 ms (mid 38.20) | `q4i8_p3` | **4.84x** |

## 4. DROID `droid-5x*` & `droid-r1-2x*` Measured Latencies and Held-Out `test9` R1

- **`droid-5x*` measured (7L/11L FFN=6144 `asym192`, 1-pass)**: RTX `1.67 ms` (`q1v_p3`, **4.89x**) · L40S `3.05 ms` (`q1v_p3`, **4.60x**) · L4 `5.75 ms` (`q4a8_p3`, **6.27x**)

| Track & Recipe | Subset | Worst Shift | `e_mean` | `e_p95` | Spread | Verdict |
|---|---|---:|---:|---:|---:|---|
| `droid-5x` (`q1v_p3`) | clean | `j6 +0.340` | 0.3378 | 0.6333 | 1.149 | fail (7/7) |
| `droid-5x` (`q1v_p3`) | perturbed | `j7 +0.393` | 0.2800 | 0.6251 | 0.949 (PASS) | fail (6/7) |
| `droid-5x` (`q4a8_p3`) | clean | `j7 +0.365` | 0.3382 | 0.6286 | 1.147 | fail (7/7) |
| `droid-5x` (`q4a8_p3`) | perturbed | `j7 +0.421` | 0.2801 | 0.6287 | 0.953 (PASS) | fail (6/7) |
| `droid-5x` (`q4i8_p3`) | clean | `j7 +0.399` | 0.3382 | 0.6313 | 1.156 | fail (7/7) |
| `droid-5x` (`q4i8_p3`) | perturbed | `j7 +0.436` | 0.2783 | 0.6195 | 0.968 (PASS) | fail (6/7) |
| `droid-r1-2x` (`q1v_p3`) | clean | `j6 +0.302` | 0.3478 | 0.6233 | 1.100 | fail (7/7) |
| `droid-r1-2x` (`q1v_p3`) | perturbed | `j7 +0.338` | 0.2831 | 0.5773 | 0.873 (PASS) | fail (6/7) |
| `droid-r1-2x` (`q4a8_p3`) | clean | `j6 +0.322` | 0.3491 | 0.6130 | 1.098 | fail (7/7) |
| `droid-r1-2x` (`q4a8_p3`) | perturbed | `j7 +0.322` | 0.2811 | 0.5737 | 0.870 (PASS) | fail (6/7) |
| `droid-r1-2x` (`q4i8_p3`) | clean | `j6 +0.312` | 0.3459 | 0.6037 | 1.105 | fail (7/7) |
| `droid-r1-2x` (`q4i8_p3`) | perturbed | `j7 +0.308` | 0.2831 | 0.5797 | 0.882 (PASS) | fail (6/7) |
