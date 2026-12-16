# pi0.5 (pi05_droid) on vLLM 0.31: results

RTX PRO 6000 Blackwell Server Edition (SM120), batch 1.

## Latency per action chunk (in-process engine, batch 1, ms)

| configuration | wall p50 | wall p90 | vision | prefix | denoise (10 steps) | host |
|---|---|---|---|---|---|---|
| torch.compile + piecewise CUDA graphs (prefix), one CUDA graph for the 10 steps | 54.645 | 54.832 | 16.508 | 9.572 | 20.39 | 8.175 |
| + SigLIP encoder CUDA graph | 41.141 | 41.246 | 4.369 | 9.408 | 20.349 | 7.015 |
| + fused gated residual + adaRMSNorm (Triton) | 33.104 | 33.209 | 4.375 | 9.414 | 12.415 | 6.9 |
| + weight-streaming skinny GEMMs for the expert (Triton) | 30.31 | 30.705 | 4.358 | 9.418 | 9.991 | 6.543 |
| + Triton expert attention, vLLM fused GeluAndMul kernel (server-side resize) | 29.36 | 29.748 | 4.364 | 9.412 | 9.023 | 6.561 |
| same, images resized client-side (as the openpi DROID client does) | 27.052 | 27.8 | 4.345 | 9.464 | 8.985 | 4.258 |
| + gate_up GEMM and GeluAndMul fused in one skinny kernel | 26.388 | 27.195 | 4.147 | 9.416 | 8.526 | 4.299 |
| + programmatic dependent launch, L2 prefetch of each GEMM's weights before its wait | 25.676 | 26.563 | 4.128 | 9.392 | 7.905 | 4.251 |
| + side-stream L2 prefetch of the next layer's weights (default) | 24.586 | 25.369 | 4.126 | 9.267 | 7.099 | 4.094 |
| opt-in FP8 prefix (fp8_per_channel), fails the quality gate | 21.059 | 21.596 | 4.127 | 5.73 | 7.102 | 4.1 |

## Baselines on the same GPU (ms)

| implementation | Policy.infer p50 | p99 | model only p50 (synced) | first call (s) |
|---|---|---|---|---|
| openpi JAX (XLA) | 51.892 | 54.152 | 45.233 | 22.9 |
| openpi PyTorch (torch.compile max-autotune) | 42.012 | 43.234 | 39.0 | 261.7 |

## Serving, client round trip (same node, 224x224 images sent, ms)

| server | p50 | p90 | p99 | actions/s at p50 |
|---|---|---|---|---|
| pi05_vllm websocket | 25.6 | 26.327 | 27.364 | 585.9 |
| vllm serve /pooling | 31.045 | 31.938 | 32.994 | 483.2 |
| openpi JAX websocket | 52.985 | 53.786 | 55.818 | 283.1 |

## Parity with openpi JAX (same noise; normalized actions)

vs fp32: distance of ours / of JAX bf16 to an fp32-compute JAX reference. bit-exact: identical actions to the configuration before it (the timing-only options must not change a bit).

| run | tokens equal | image max diff | rel-L2 mean | rel-L2 max | cosine min | gripper agree | ours vs fp32 | JAX bf16 vs fp32 | bit-exact |
|---|---|---|---|---|---|---|---|---|---|
| synthetic, bf16, Triton attention (vs the FA2 path: not bit-exact) | True | 0 | 0.0071 | 0.0105 | 0.99995 | 1.000 | 0.0033 | 0.0057 | False |
| synthetic, bf16 + fused GELU + PDL | True | 0 | 0.0071 | 0.0105 | 0.99995 | 1.000 | 0.0033 | 0.0057 | True |
| synthetic, bf16, final default (+ side-stream prefetch) | True | 0 | 0.0071 | 0.0105 | 0.99995 | 1.000 | 0.0033 | 0.0057 | True |
| DROID frames, bf16 | True | 0 | 0.0026 | 0.0054 | 0.99999 | 1.000 | 0.0014 | 0.0020 | - |
| synthetic, FP8 prefix | True | 0 | 0.0471 | 0.0854 | 0.99641 | 1.000 | 0.0466 | 0.0057 | False |
| DROID frames, FP8 prefix | True | 0 | 0.0297 | 0.0334 | 0.99990 | 0.997 | 0.0286 | 0.0020 | - |
| openpi PyTorch vs openpi JAX (reference gap) | - | - | 0.0070 | 0.0125 | - | - | - | - | - |

## Fast lane and single levers, ms per action chunk (in-process, batch 1)

Latency only: whether a lossy row may be used is decided by the R1 gate below. All rows keep bf16 weights unless the spec says otherwise.

| configuration | output change | wall p50 | wall p99 | vision | prefix | denoise |
|---|---|---|---|---|---|---|
| vLLM plugin, `LLM.encode` (reference) | none | 24.04 | 24.48 | - | - | - |
| fast lane, one CUDA graph | none | 19.27 | 19.37 | 3.73 | 8.38 | 7.07 |
| fast lane, `schedule=euler5` | lossy | 15.75 | 15.86 | 3.72 | 8.37 | 3.55 |
| fast lane, `schedule=euler3` | lossy | 14.35 | 14.44 | 3.73 | 8.37 | 2.14 |
| fast lane, `schedule=euler2` | lossy | 13.62 | 13.75 | 3.73 | 8.38 | 1.44 |
| fast lane, `patches=letterbox` | lossy | 15.79 | 15.96 | 2.72 | 6.03 | 6.97 |
| fast lane, `schedule=euler5,patches=letterbox` | lossy | 12.32 | 12.40 | 2.71 | 6.01 | 3.50 |
| fast lane, `schedule=euler3,patches=letterbox` | lossy | 10.93 | 11.07 | 2.71 | 6.03 | 2.11 |
| fast lane, `patches=letterbox,tokens=random:128` | lossy | 13.56 | 13.74 | 2.72 | 3.94 | 6.72 |
| fast lane, `tokens=random:64` | lossy | 14.30 | 14.38 | 3.74 | 3.76 | 6.69 |
| fast lane, `tokens=camera0` | lossy | 16.62 | 16.73 | 3.74 | 5.94 | 6.86 |
| C1: `schedule=euler5,patches=letterbox,weights=q1a,kernels=vllm` | lossy | 11.60 | 11.85 | 2.83 | 4.86 | 3.46 |
| S1: `schedule=euler5` | lossy | 15.80 | 15.90 | 3.74 | 8.39 | 3.55 |
| S2: `schedule=parz3,weights=q1a,kernels=best` | lossy | 13.04 | 13.13 | 3.41 | 5.09 | 4.39 |
| S3: `schedule=parz2,weights=q1a,kernels=best` | lossy | 11.59 | 11.72 | 3.40 | 5.10 | 2.93 |
| S4: `schedule=parz2,weights=q1a,kernels=best,depth=skip:1` | lossy | 11.31 | 11.41 | 3.41 | 4.82 | 2.93 |
| S3v: `schedule=parz2,weights=q1a,kernels=vllm` | lossy | 12.71 | 12.82 | 3.75 | 5.87 | 2.93 |
| S5: `schedule=euler5,weights=q1a,kernels=best` | lossy | 12.30 | 12.43 | 3.41 | 5.09 | 3.65 |
| S6: `schedule=euler5,weights=q1a,kernels=best,depth=skip:1` | lossy | 12.05 | 12.21 | 3.41 | 4.82 | 3.68 |

## Quality gate R1 (scripts/dist_gate.py; clean / perturbed frames)

Open loop and distributional: 512 clean DROID test frames from 128 episodes and 128 frames under each of six perturbations, 64 chunks per frame. Pass: |mean shift| <= 0.05 seed-std in every action dimension, energy distance <= 0.03, out-of-cloud excess <= 3 points, spread ratio 0.95-1.05 (0.8-1.05 for fewer flow steps), gripper rows <= 1 point; each on the one-sided 95% episode-bootstrap bound. The table shows point estimates. R1 screens and ranks, it does not certify.

| arm | R1 | energy distance | largest shift | out-of-cloud excess | spread ratio | failing rows | anchor |
|---|---|---|---|---|---|---|---|
| `depth=skip_1` | PASS | 0.000 / -0.000 | 0.02 | -0.3 / -0.3 | 1.00 / 0.99 | - | - |
| `schedule=parz3` | PASS | 0.001 / 0.001 | 0.04 | -0.2 / -0.2 | 0.99 / 0.99 | - | - |
| `weights=q1` | PASS | 0.001 / 0.001 | 0.01 | 0.1 / 0.1 | 1.00 / 1.00 | - | must pass: ok |
| `weights=rtn4e` | PASS | 0.001 / 0.000 | 0.03 | 0.0 / 0.1 | 1.00 / 1.00 | - | must fail: **contradicted** |
| `weights=q1a` | PASS | 0.002 / 0.001 | 0.01 | 0.2 / 0.1 | 1.01 / 1.00 | - | - |
| `schedule=parz3+weights=q1a` | PASS | 0.003 / 0.002 | 0.04 | -0.1 / -0.0 | 0.99 / 0.99 | - | - |
| `schedule=euler5` | PASS | 0.005 / 0.005 | 0.03 | -3.6 / -3.5 | 0.86 / 0.86 | - | must pass: ok |
| `schedule=euler5+weights=q1a` | PASS | 0.007 / 0.006 | 0.02 | -3.5 / -3.4 | 0.86 / 0.86 | - | - |
| `schedule=euler5+weights=q1a+depth=skip_1` | PASS | 0.008 / 0.007 | 0.02 | -3.7 / -3.5 | 0.85 / 0.86 | - | - |
| `schedule=par3` | fail | 0.003 / 0.004 | 0.09 | -0.3 / -0.4 | 0.98 / 0.98 | shift | - |
| `schedule=parz2` | fail | 0.012 / 0.011 | 0.05 | 1.0 / 0.3 | 0.93 / 0.93 | shift | - |
| `schedule=parz2+weights=q1a` | fail | 0.014 / 0.013 | 0.05 | 1.0 / 0.4 | 0.93 / 0.93 | shift | - |
| `schedule=parz2+weights=q1a+depth=skip_1` | fail | 0.016 / 0.014 | 0.07 | 1.1 / 0.3 | 0.92 / 0.93 | shift | - |
| `schedule=euler3` | fail | 0.024 / 0.023 | 0.04 | -4.8 / -5.0 | 0.69 / 0.70 | shift, spread, switch | - |
| `depth=skip_2` | fail | 0.028 / 0.020 | 0.14 | 4.3 / 3.0 | 1.03 / 1.01 | e_mean, ooc, shift | - |
| `schedule=euler2` | fail | 0.068 / 0.069 | 0.15 | -4.9 / -5.0 | 0.51 / 0.52 | e_mean, e_p95, grip, shift, spread, switch | - |
| `depth=skip_3` | fail | 0.133 / 0.098 | 0.30 | 26.9 / 19.4 | 1.13 / 1.07 | e_mean, e_p95, ooc, shift, spread, switch | - |
| `wrong_prompt` | fail | 0.166 / 0.163 | 0.48 | 32.5 / 34.4 | 1.25 / 1.24 | e_mean, e_p95, grip, ooc, shift, spread, switch | must fail: ok |
| `schedule=euler1` | fail | 0.176 / 0.217 | 0.48 | 11.4 / 9.6 | 0.29 / 0.24 | e_mean, e_p95, grip, ooc, shift, spread, switch | must fail: ok |
| `tokens=random_64` | fail | 0.233 / 0.207 | 0.45 | 57.3 / 47.8 | 1.38 / 1.30 | e_mean, e_p95, grip, ooc, shift, spread, switch | must fail: ok |
| `patches=letterbox` | fail | 0.282 / 0.257 | 0.26 | 57.7 / 43.6 | 1.10 / 0.95 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q1` | fail | 0.283 / 0.257 | 0.27 | 57.9 / 43.8 | 1.10 / 0.95 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q1a` | fail | 0.283 / 0.258 | 0.27 | 58.1 / 43.7 | 1.10 / 0.95 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q2` | fail | 0.284 / 0.258 | 0.25 | 58.6 / 44.2 | 1.11 / 0.96 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q2r` | fail | 0.284 / 0.258 | 0.29 | 58.5 / 43.8 | 1.11 / 0.95 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q3r` | fail | 0.285 / 0.258 | 0.28 | 59.3 / 44.4 | 1.12 / 0.96 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=contrast_128` | fail | 0.298 / 0.276 | 0.29 | 61.8 / 47.4 | 1.14 / 0.96 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=coverage_128` | fail | 0.298 / 0.272 | 0.35 | 64.2 / 48.5 | 1.22 / 1.03 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=stride_128` | fail | 0.300 / 0.268 | 0.37 | 64.1 / 48.3 | 1.21 / 1.04 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=random_128` | fail | 0.304 / 0.280 | 0.38 | 65.7 / 50.4 | 1.24 / 1.03 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=contrast_128+tokens=coverage_128` | fail | 0.305 / 0.280 | 0.37 | 65.8 / 50.4 | 1.23 / 1.02 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=stride_128` | fail | 0.306 / 0.271 | 0.27 | 64.5 / 50.1 | 1.19 / 1.03 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=coverage_128_75` | fail | 0.308 / 0.276 | 0.40 | 67.8 / 52.0 | 1.31 / 1.09 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=stride_128+tokens=coverage_128` | fail | 0.316 / 0.275 | 0.33 | 67.8 / 52.5 | 1.27 / 1.09 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=coverage_128_25` | fail | 0.319 / 0.289 | 0.37 | 66.7 / 51.5 | 1.21 / 1.02 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `tokens=camera0` | fail | 0.319 / 0.262 | 0.66 | 78.4 / 62.1 | 1.96 / 1.59 | e_mean, e_p95, grip, ooc, shift, spread, switch | must fail: ok |
| `patches=letterbox+tokens=pool2` | fail | 0.329 / 0.292 | 0.50 | 71.6 / 54.4 | 1.35 / 1.11 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+tokens=coverage_64` | fail | 0.331 / 0.297 | 0.47 | 71.0 / 54.7 | 1.35 / 1.11 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q2ra` | fail | 0.382 / 0.331 | 0.86 | 78.7 / 59.7 | 1.47 / 1.21 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `patches=letterbox+weights=q3ra` | fail | 0.388 / 0.337 | 0.86 | 77.8 / 60.3 | 1.44 / 1.22 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |
| `depth=skip_6` | fail | 0.417 / 0.346 | 0.90 | 70.7 / 54.8 | 1.09 / 1.05 | e_mean, e_p95, grip, ooc, shift, spread, switch | - |

## Toward 10 ms with frozen weights

Each row is one ladder rung (`bench/ladder.py`: 1,000 calls, fresh noise per call) with the kernel flags `bench/lane_flags.py` chose in that job. Stages are CUDA-event times of each stage graph. Rebuilding the same configuration moves p50 by up to 0.15 ms (S6: 10.17 and 10.32 ms in job 1385).

| configuration | p50 ms | p99 ms | vision | prefix | denoise |
|---|---|---|---|---|---|
| S6: 5 Euler steps, 8-bit MLPs (`kernels=best`), last full prefix layer K/V only (job 1353) | 12.01 | 12.13 | 3.41 | 4.81 | 3.64 |
| + split-K expert GEMVs, tuned expert tiles (`PI05_SPLITK`, `PI05_TUNED_STEP`) | 11.27 | 11.39 | 3.41 | 4.82 | 2.89 |
| + Triton SigLIP GEMMs (`PI05_VIT_TRITON`, job 1354) | 10.73 | 10.97 | 2.61 | 4.95 | 2.89 |
| same kernels, job 1358 (prefix Triton GEMMs off) | 10.46 | 10.57 | 2.61 | 4.81 | 2.88 |
| + RoPE and the K/V stash write in the split-K qkv GEMM (`PI05_SPLITK_ROPE`) | 10.36 | 10.47 | 2.61 | 4.81 | 2.78 |
| + retuned expert attention tiles (`results/tuned_step_attn.json`, job 1361) | 10.19 | 10.68 | 2.61 | 4.81 | 2.59 |
| same kernels, job 1382 | 10.20 | 10.69 | 2.62 | 4.81 | 2.59 |
| + Triton SigLIP attention (`PI05_VIT_ATTN`) | 10.17 | 10.63 | 2.58 | 4.81 | 2.62 |
| + FP8 SigLIP qkv projection (`weights=q1v`, job 1384) | 10.14 | 10.65 | 2.39 | 4.83 | 2.59 |
| C4: 4 steps on the warped grid `warp4s070` from 1.03 x the noise (`noise=1.03`, job 1385) | 9.63 | 10.08 | 2.38 | 4.82 | 2.12 |
| H2: C4's prefix, then 2 expert passes and the trained sampler head `t1c_k2` instead of 4 steps (`weights=q1v,kernels=best,depth=skip:1,head=t1c_k2`, job 1474; C4 9.52 in that job) | 8.95 | 9.44 | 2.39 | 4.82 | 1.29 |

## Gate R1 with the real kernels

The same gate, for arms sampled on the fast lane's real 8-bit kernels instead of `kernels=fake`, one block per GPU job (each job ran the kernel flags of its date, so the same arm can appear twice). Point estimates as above; the verdict uses the bootstrap bounds.

| arm | kernels | R1 | energy distance | largest shift | out-of-cloud excess | spread ratio | failing rows |
|---|---|---|---|---|---|---|---|
| `schedule=euler5+weights=q1a+kernels=best+depth=skip_1` | job 1353: split-K expert step (PI05_SPLITK, tuned tiles) | PASS | 0.008 / 0.007 | 0.022 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=euler5+weights=q1a+kernels=best+depth=skip_1` | job 1354: + Triton SigLIP GEMMs (PI05_VIT_TRITON) | PASS | 0.008 / 0.007 | 0.022 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=euler4+weights=q1a+kernels=best+depth=skip_1` | job 1355: as job 1354 | fail | 0.014 / 0.013 | 0.042 | -4.4 / -4.3 | 0.79 / 0.80 | shift, spread |
| `schedule=euler5+weights=q1b+kernels=best+depth=skip_1` | job 1355: as job 1354 | PASS | 0.008 / 0.007 | 0.020 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=parz3s10+weights=q1a+kernels=best+depth=skip_1` | job 1358: + RoPE in the split-K qkv GEMM (PI05_SPLITK_ROPE) | PASS | 0.004 / 0.003 | 0.022 | -0.8 / -0.7 | 0.98 / 0.98 | - |
| `schedule=euler5+weights=q1a+kernels=best+depth=skip_1` | job 1381: + split-K rows tiles (PI05_SPLITK_ROWS, PI05_SPLITK_ROWS_ROPE) | PASS | 0.008 / 0.007 | 0.021 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=parz3s10+weights=q1a+kernels=best+depth=skip_1` | job 1381: + split-K rows tiles (PI05_SPLITK_ROWS, PI05_SPLITK_ROWS_ROPE) | PASS | 0.004 / 0.003 | 0.022 | -0.8 / -0.7 | 0.98 / 0.98 | - |
| `schedule=euler5+weights=q1a+kernels=best+depth=skip_1` | jobs 1382-1383: + Triton SigLIP attention (PI05_VIT_ATTN), FP8 SigLIP qkv tiles | PASS | 0.008 / 0.007 | 0.021 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=euler5+weights=q1a+kernels=group+depth=skip_1` | jobs 1382-1383: + Triton SigLIP attention (PI05_VIT_ATTN), FP8 SigLIP qkv tiles | PASS | 0.008 / 0.006 | 0.021 | -3.6 / -3.5 | 0.85 / 0.86 | - |
| `schedule=euler5+weights=q1v+kernels=best+depth=skip_1` | jobs 1382-1383: + Triton SigLIP attention (PI05_VIT_ATTN), FP8 SigLIP qkv tiles | PASS | 0.008 / 0.007 | 0.019 | -3.7 / -3.5 | 0.85 / 0.86 | - |
| `schedule=euler5+weights=q1v+kernels=group+depth=skip_1` | jobs 1382-1383: + Triton SigLIP attention (PI05_VIT_ATTN), FP8 SigLIP qkv tiles | PASS | 0.008 / 0.007 | 0.019 | -3.6 / -3.5 | 0.85 / 0.86 | - |
| `schedule=warp4s070+weights=q1a+kernels=best+depth=skip_1+noise=1.03` | job 1384: as jobs 1382-1383 | PASS | 0.009 / 0.009 | 0.030 | -3.7 / -3.6 | 0.82 / 0.82 | - |
| `schedule=warp4s070+weights=q1a+kernels=best+depth=skip_1+noise=1.05` | job 1384: as jobs 1382-1383 | fail | 0.008 / 0.008 | 0.043 | -3.3 / -3.1 | 0.84 / 0.84 | shift |
| `schedule=warp4s070+weights=q1v+kernels=best+depth=skip_1+noise=1.03` | job 1384: as jobs 1382-1383 | PASS | 0.009 / 0.009 | 0.031 | -3.7 / -3.6 | 0.82 / 0.82 | - |
| `schedule=warp4s070+weights=q1v+kernels=best+depth=skip_1+noise=1.05` | job 1384: as jobs 1382-1383 | fail | 0.008 / 0.008 | 0.041 | -3.3 / -3.1 | 0.84 / 0.84 | shift |

## Closed loop on LIBERO (job 1468)

PolaRiS does not run on this node (Isaac Sim crashes at renderer start), so the closed-loop check uses the fallback from the plan: `pi05_libero` through the same fast lane (`checkpoints/pi05_libero_vllm`), 4 suites x 10 tasks x 50 trials = 2,000 episodes per arm, action horizon 10 with replanning every 5 actions, 10 MuJoCo workers on EGL against one server (`bench/libero_pilot_job.sh`).
- **ref:** lossless fast lane.
- **C4L:** C4's recipe on this checkpoint, `schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03`. Only the 8-bit weights are new: `q1a_libero` calibrated on 768 frames recorded by the ref arm (512 clean), and `q1v_libero` derived from it as `q1v` was. The step grid, noise scale and layer skip were fitted on DROID and are used unchanged.
- **A/A:** lossless again with other request seeds, which gives the noise floor of a paired difference.
- C4L pairs with ref on the same initial states and request seeds.

Success rate by suite, %:

| suite | openpi published | ref | A/A | C4L |
|---|---|---|---|---|
| libero_spatial | 98.8 | 98.6 | 99.0 | 99.2 |
| libero_object | 98.2 | 98.6 | 98.8 | 98.6 |
| libero_goal | 98.0 | 97.8 | 97.8 | 98.0 |
| libero_10 | 92.4 | 92.4 | 92.0 | 94.0 |
| mean | 96.85 | 96.85 | 96.90 | 97.45 |

Paired difference against ref, using `bench/ni_analysis.py`'s estimator: an equal-weight mean over the 40 tasks, with the normal and the stratified-bootstrap one-sided 95% lower bounds (they agree to 0.01 points). The plan's LIBERO margin is 2 points.

| arm | difference, points | one-sided 95% lower bound | discordant pairs (only ref succeeds / only arm succeeds) | at a 2-point margin |
|---|---|---|---|---|
| C4L | +0.60 | -0.10 | 30 / 42 | non-inferior |
| A/A | +0.05 | -0.70 | 41 / 42 | (noise floor) |

- **No loss in any suite.** C4L's per-suite differences are +0.6 (spatial), 0.0 (object), +0.2 (goal) and +1.6 (libero_10) points. In episodes where both arms succeed, C4L needs 1.0 fewer steps on average (148.5 against 149.5; the A/A run needs 0.2 fewer).
- **Latency on this checkpoint** (`results/libero_parity_c4.json`, in-process): lossless 20.25 ms p50, C4L 9.69 ms (vision 2.39, prefix 4.78, denoise 2.12). In the server under 10 concurrent workers, the median server time per call went from 23.9 to 11.7 ms, and the mean episode took 5.1 s instead of 8.0 s.
- **Resolution.** From the A/A differences, 23 pairs per task give 90% power at a 2-point margin. The 50 pairs per task run here resolve about 1.3 points.
- **Limits.**
  - LIBERO is near its ceiling (96.85%), so most of the information is in libero_10.
  - The checkpoint has no state tokens in its prompt and its frames have no letterbox padding, so it does not exercise either. C4 uses neither lever, so this does not affect the C4 result; it matters for the token add-ons.
  - The perturbed-image variant ran as job 1482 (next section).
- **The same-noise comparison does not predict this result.** At identical noise, C4L differs from lossless by a relative L2 of 0.028-0.22 on the 8 parity frames, and this comparison played no part in the verdict.

## Closed loop on LIBERO: perturbed images and sensitivity (job 1482)

**Perturbed images.** The six R1 image perturbations (`pi05_vllm/perturb.py`, applied at the server) x 40 tasks x 10
trials = 2,400 pairs, lossless against C4L, with the analysis fixed before the data (`bench/libero/ni_libero.py`,
2-point margin). The perturbations barely touch the lossless policy: 96.83% success against 96.85% on clean frames.

| perturbation | ref, % | C4L, % | difference, points |
|---|---|---|---|
| blur | 97.00 | 97.50 | +0.50 |
| brightness | 96.75 | 98.25 | +1.50 |
| contrast | 97.75 | 97.25 | -0.50 |
| crop | 95.75 | 96.50 | +0.75 |
| jpeg | 96.75 | 96.50 | -0.25 |
| noise | 97.00 | 97.25 | +0.25 |
| **all** | **96.83** | **97.21** | **+0.38** (one-sided 95% lower bound -0.25; 38 / 47 discordant pairs) |

- **C4L is non-inferior on perturbed images too.** By suite: libero_10 +2.0, goal +0.8, object -0.2, spatial -1.2
  points (10 pairs where only ref succeeds, 3 where only C4L does).

**Sensitivity.** Four clean arms (2,000 pairs each, against job 1468's ref) with levers that fail R1 on DROID, each
on top of C4L's other levers:

| arm | R1 on DROID | success, % | difference, points | lower bound | at a 2-point margin |
|---|---|---|---|---|---|
| `schedule=euler2` (2 Euler steps) | fail (spread) | 97.00 | +0.15 | -0.55 | non-inferior |
| `depth=skip:2` | fail (energy, shift) | 97.65 | +0.80 | +0.15 | non-inferior |
| `tokens=pool2` | fail | 95.65 | -1.20 | -2.10 | not shown (libero_10: 89.0 against 92.4) |
| `tokens=random:64` (must-fail anchor) | fail | 72.20 | -24.65 | -26.15 | inferior |

- **LIBERO success is a weaker detector than R1.** It catches the anchor and, narrowly, pool2. It does not catch
  2 Euler steps or a two-layer skip, both of which R1 rejects on DROID. So R1 stays the binding gate: a LIBERO pass
  does not overrule an R1 failure, and LIBERO agreed with R1 wherever it flagged anything.
- The usual caveats apply: another checkpoint (`pi05_libero`), no state tokens or letterbox, simpler scenes, and
  success near its ceiling, where libero_10 carries most of the signal.
- Server time per call under 10 workers: C4L 11.7 ms, `depth=skip:2` 11.5, `euler2` 10.5, `pool2` 9.1,
  `random:64` 8.6 ms.

## Trained add-ons, round 1 (job 1467)

π0.5 stays frozen. Each add-on is distilled from openpi's 10-step sampler on 41,168 DROID training frames (`pi05_train/`), then run in the fast lane with C4's other levers (`weights=q1v,kernels=best,depth=skip:1`).
- **H1:** a sampler head after one expert pass. It replaces C4's 4-step grid and noise scale.
- **P22:** a token compressor that turns all 512 SigLIP tokens into 128 (2x2 cells).
- **LB22:** the same on the 320 letterbox content patches (80 tokens).
- **LP:** untrained 2x2 pooling on the letterbox lane.

**Latency** (`bench/ladder.py`, 1,000 calls):

| arm | p50 ms | p99 ms | vision | prefix | denoise |
|---|---|---|---|---|---|
| C4 (same job) | 9.46 | 9.89 | 2.38 | 4.81 | 2.09 |
| H1 | 8.10 | 8.28 | 2.39 | 4.82 | 0.63 |
| P22 | 8.94 | 9.57 | 4.08 | 2.67 | 1.99 |
| LB22 | 8.67 | 9.15 | 3.83 | 2.41 | 2.05 |
| LP | 7.50 | 7.98 | 2.54 | 2.41 | 2.09 |

- **Compressor cost.** It ran with fp32 parameters and added 1.3-1.7 ms to the vision stage. That is about what fewer prefix tokens save. It now runs with bf16 parameters, and its lever digest records the dtype.
- **Prefix floor.** The prefix costs about 2 ms at any count under about 200 rows (weights and kernels), against 4.8 ms at 570.

**Gate R1** (point estimates, clean / perturbed):

| arm | R1 | energy distance | largest shift | out-of-cloud excess | spread ratio | failing rows |
|---|---|---|---|---|---|---|
| H1 | fail | 0.050 / 0.045 | 0.13 | 15.7 / 11.3 | 0.83 / 0.82 | shift, e_mean, ooc; switch (clean); spread* |
| P22 | fail | 0.104 / 0.093 | 0.05 / 0.10 | 9.5 / 10.0 | 0.91 / 0.91 | shift, e_mean, e_p95, ooc |
| LB22 | fail | 0.236 / 0.216 | 0.11 / 0.15 | 51 / 41 | 1.12 / 0.99 | all but spread (perturbed) |
| LP | fail | 0.365 / 0.324 | 0.34 / 0.47 | 70 / 52 | 1.10 / 0.92 | all |
| `weights=q2r` (4-bit `gate_up` and SigLIP `fc1` weights, rotated; full patch grid) | **PASS** | 0.008 / 0.007 | 0.014 / 0.026 | 1.3 / 1.3 | 1.02 / 1.02 | - |
| `weights=q3r` (4-bit MLPs and expert) | fail | 0.014 / 0.012 | 0.020 / 0.031 | 2.6 / 2.3 | 1.04 / 1.03 | shift (perturbed bound 0.056) |
| `weights=q2ra`, `q3ra` (4-bit activations too) | fail | 0.32-0.33 / 0.27-0.28 | 0.7-0.9 | 81-82 / 69-70 | 1.86-1.96 / 1.68-1.72 | all |

\* In job 1467 the gate scored H1 with the 0.95-1.05 spread band. A head replaces the 10 steps with K passes, so `scripts/dist_gate.py` now applies the step-reduction band (0.80-1.05) to `head=` arms, as it does to `schedule=` arms. H1 fails on the other rows either way.

**Training evals** (`--eval-frames 128`, 16 noises, euler10 on the same noise; first 8 actions, robot dimensions):

| run | steps | mse (start -> end) | spread | largest shift | notes |
|---|---|---|---|---|---|
| C4's sampler | - | 0.0016 | 0.82 | - | the bar a head has to reach |
| `t1_k1` (1 pass, head 512 wide) | 1,471 (50 min cap) | 0.0273 -> 0.0106 | 0.25 -> 0.76 | 0.15 | the learning rate was still high at the cap |
| `t1_k2` (2 passes, learned grid) | - | - | - | - | out of memory |
| `t2_p22` | 4,000 | 0.0387 -> 0.0139 | 1.21 -> 1.13 | 0.09 | flat after 2,000 steps |
| `t2_lb22` | 4,000 | 0.0855 -> 0.0482 | 1.30 -> 1.40 | 0.15 | |

**Failures and fixes**
- **`t1_k2` out of memory.** With gradients through the expert, `scaled_dot_product_attention(..., enable_gqa=True)` with a mask fell back to the math backend. That backend copies the single key/value head to all 8 query heads in fp32 and keeps the copies for the backward pass. `pi05_train/model.py` now folds the query heads into rows (`mqa`), which is exact (CPU check: identical outputs, gradients within 4e-6).
- **`screen_t1` failed** because it needed `t1_k2`'s head. The engine screen above covers the same arms.
- **Training speed.** `pi05_train/teacher_cache.py` now stores the teacher's 10 velocities per frame and noise once (8 noises, 3.2 GB), so training runs no teacher passes.
- **Learning-rate schedule.** Runs stopped at `--max-minutes` with the cosine schedule half done. The schedule now ends at whichever comes first, the step budget or the time cap.

**Why training-free padding drops fail** (CPU probes on dev frames, same noise; d = distance to the full model's chunk over the reference spread, about 2 for independent samples)
- Dropping the letterbox padding tokens after SigLIP (d 1.7-4.5) is as harmful as dropping them before it (3.8), so Gemma reads information from them, not just an attention sink.
- None of these replaces them:

| replacement for the padding tokens | d |
|---|---|
| the 16 highest-norm padding tokens per camera | 0.56 |
| 8 or 16 random ones | 0.8-0.9 |
| pooled padding | 1.3-1.5 |
| two sink tokens with a log-count bias | 2.1 |
| `depth=skip:2`, for scale | 0.23 |

- The padding tokens have no outlier "register" norms: the largest is only 20-45% above the median.
- Next: round 2 (`bench/t2_job.sh`, job 1474) trains compressors that keep the content tokens and learn summary tokens for the padding (lever `tokens=learned`).

## Trained add-ons, round 2 (job 1474)

The same setup as round 1, with these changes:
- **Teacher cache.** The teacher's 10 velocities for 41,168 training frames x 8 noises took 14.2 min to compute (2.94 GiB). Training no longer runs the teacher, which made it 4-5x faster in frames per second.
- **Sampler heads.** Two blocks at width 1024. `t1c_k2` takes 2 expert passes on a learned grid, and it fits without running out of memory now that `mqa` is used.
- **Compressors.** They keep the content tokens and replace the letterbox padding with learned summary tokens:
  - `t2c_c1` (layout `c1x1p3x2`): all 160 content tokens plus 16 padding summaries per camera, 352 image tokens;
  - `t2c_c2` (layout `c1x2p3x4`): content in 1x2 cells plus 8 padding summaries per camera, 176 image tokens.
- **bf16 compressor.** P22 was rerun with a bf16 compressor to check whether bf16 changes its quality.

**Training evals** (128 dev frames, as in round 1):

| run | steps (90-100 min) | mse (start -> end) | spread | largest shift | notes |
|---|---|---|---|---|---|
| C4's sampler | - | 0.0016 | 0.82 | 0.015 | the bar |
| `t1c_k1` (1 pass) | 13,830 | 0.0274 -> 0.0073 | 0.25 -> 0.86 | 0.041 | improving slowly at the end (0.0079 at 8,000 steps) |
| `t1c_k2` (2 passes; second pass at t = 0.502, noise x 1.131) | 11,060 | 0.0082 -> 0.0018 | 0.52 -> 0.96 | 0.021 | |
| `t2c_c1` (352 tokens) | 11,261 | 0.0350 -> 0.0067 | 1.11 -> 1.05 | 0.049 | flat from step 4,000 (0.0059-0.0070) |
| `t2c_c2` (176 tokens) | 16,344 | 0.0531 -> 0.0089 | 1.20 -> 1.09 | 0.056 | |

**Gate R1** (point estimates, clean / perturbed). Every arm runs with `weights=q1v,kernels=best,depth=skip:1`. Compressor arms without a head also use C4's `schedule=warp4s070,noise=1.03`.

| arm | R1 | energy distance | largest shift | out-of-cloud excess | spread ratio | failing rows |
|---|---|---|---|---|---|---|
| `head=t1c_k2` | **PASS** | 0.011 / 0.009 | 0.040 / 0.034 | 1.7 / 1.2 | 0.97 / 0.96 | - |
| `head=t1c_k1` | fail | 0.035 / 0.029 | 0.052 / 0.042 | 11.2 / 7.4 | 0.92 / 0.93 | shift, e_mean, ooc; ooc (perturbed) |
| `compress=t2c_c1` | fail | 0.050 / 0.052 | 0.081 / 0.103 | 0.4 / 1.1 | 0.85 / 0.86 | shift, e_mean; e_p95 (perturbed) |
| `compress=t2c_c1,head=t1c_k2` | fail | 0.045 / 0.046 | 0.083 / 0.083 | 8.1 / 8.0 | 1.01 / 1.00 | shift, e_mean, ooc |
| `compress=t2c_c1,head=t1c_k1` | fail | 0.065 / 0.064 | 0.089 / 0.100 | 17.2 / 15.0 | 0.95 / 0.96 | shift, e_mean, e_p95, ooc |
| `compress=t2c_c2` | fail | 0.078 / 0.076 | 0.100 / 0.129 | 4.9 / 6.1 | 0.88 / 0.88 | shift, e_mean, e_p95, ooc; grip (perturbed) |
| `compress=t2c_c2,head=t1c_k2` | fail | 0.071 / 0.069 | 0.090 / 0.117 | 14.1 / 14.0 | 1.04 / 1.03 | shift, e_mean, e_p95, ooc; spread (clean) |
| `compress=t2c_c2,head=t1c_k1` | fail | 0.091 / 0.088 | 0.113 / 0.146 | 23.3 / 19.7 | 0.97 / 0.97 | shift, e_mean, e_p95, ooc |
| P22, bf16 compressor | fail | 0.109 / 0.100 | 0.104 / 0.145 | 10.8 / 12.2 | 0.91 / 0.91 | shift, e_mean, e_p95, ooc |

**Latency** (`bench/ladder.py`, 1,000 calls; the denoise stage includes the head):

| arm | p50 ms | p99 ms | vision | prefix | denoise |
|---|---|---|---|---|---|
| C4 (same job) | 9.52 | 10.07 | 2.38 | 4.81 | 2.09 |
| `head=t1c_k2` | **8.95** | 9.44 | 2.39 | 4.82 | 1.29 |
| `head=t1c_k1` | 8.39 | 8.86 | 2.40 | 4.81 | 0.78 |
| `compress=t2c_c1` | 10.31 | 10.56 | 3.32 | 4.29 | 2.03 |
| `compress=t2c_c1,head=t1c_k2` | 9.36 | 9.85 | 3.32 | 4.28 | 1.29 |
| `compress=t2c_c1,head=t1c_k1` | 8.70 | 8.91 | 3.32 | 4.29 | 0.77 |
| `compress=t2c_c2` | 8.62 | 9.28 | 3.17 | 3.31 | 2.00 |
| `compress=t2c_c2,head=t1c_k2` | 7.91 | 8.33 | 3.17 | 3.31 | 1.25 |
| `compress=t2c_c2,head=t1c_k1` | 7.40 | 7.68 | 3.16 | 3.31 | 0.76 |
| P22, bf16 compressor | 8.05 | 8.72 | 3.14 | 2.67 | 2.00 |

- **New fastest configuration that passes R1:** `weights=q1v,kernels=best,depth=skip:1,head=t1c_k2`, at 8.95 ms against C4's 9.52 in the same job.
  - Its R1 rows match C4's except the largest mean shift, 0.040 against 0.031.
  - Its spread ratio is closer to 1 (0.97 against 0.82): two passes plus the head keep the 10-step sampler's spread, which C4's 4-step grid shrinks.
  - The head costs about 0.25 ms of the 1.29 ms denoise stage. C4 spends about 0.52 ms per expert step, so the two passes take about 1.04 ms and the rest is the head.
- **The 1-pass head** improved on round 1 (energy distance 0.050 -> 0.035, out-of-cloud excess 15.7 -> 11.2) but still fails.
- **Summarising only the padding fails too.** `t2c_c1` keeps every content token and still has energy distance 0.050 and shift 0.08-0.10. Its training eval was flat from step 4,000, so the limit is the design or the objective (the final velocity only), not the number of steps.
- **The compressor is still too slow.** In bf16 it adds 0.8-0.9 ms to the vision stage. It is two cross- and self-attention blocks at width 1024, as unfused PyTorch modules, and that costs more than `t2c_c1` saves in the prefix (0.52 ms).
- **bf16 does not change compressor quality:** P22 has energy distance 0.109 in bf16 against 0.104 in fp32.
- **Wall time against GPU time.** The gap between a rung's p50 and its single-graph GPU time varies between rungs,
  from 0.01 ms (`compress=t2c_c2`) to 0.37 ms (`head=t1c_k1`); C4 has 0.08 ms. The host path is the same for every
  rung, so this is probably contention on the shared GPU and node, not the configuration. On GPU time alone, H2 is
  0.82 ms faster than C4 (8.62 against 9.44 ms), while their p50 gap is 0.57 ms. Differences under about 0.3 ms in
  p50 between rungs of one job need the GPU column to confirm them (`stages_ms.total` in `results/ladder_t2.json`).
- **Checks.** `t2_check` matched the JAX golden set as before (relative L2 0.003-0.010 on 7 frames). Gradients through the prefix are finite.

## Token reductions, CPU study on dev frames (bench/token_study.py)

Same noise as the lossless run, so small samples resolve small effects; a screen for what to build, not a gate result. Variants are `<siglip plan>/<prefix plan>`, explained in the script.

| variant | SigLIP tokens | prefix image tokens | energy distance | p95 | largest shift | spread ratio | frames x samples |
|---|---|---|---|---|---|---|---|
| `full/same@q1a` | 512 | 512 | 0.002 | 0.004 | 0.01 | 1.01 | 32 x 16 |
| `full/same@q1a~parz3` | 512 | 512 | 0.003 | 0.007 | 0.04 | 1.00 | 32 x 16 |
| `full/same@q1a~parz2` | 512 | 512 | 0.011 | 0.035 | 0.04 | 0.92 | 32 x 16 |
| `full/same@q2r~parz2` | 512 | 512 | 0.019 | 0.049 | 0.04 | 0.94 | 32 x 16 |
| `full/same@q2ra:siglip_fc1=fp8_token,prefix_mlp_in=fp8_token` | 512 | 512 | 0.025 | 0.053 | 0.05 | 0.99 | 16 x 16 |
| `pad:48/same` | 416 | 416 | 0.027 | 0.070 | 0.06 | 0.97 | 32 x 16 |
| `pad:48/same@q1a~parz2` | 416 | 416 | 0.041 | 0.097 | 0.07 | 0.91 | 32 x 16 |
| `full/same@q2ra:prefix_mlp_in=fp8_token` | 512 | 512 | 0.045 | 0.091 | 0.12 | 1.08 | 32 x 16 |
| `full/same+c2` | 512 | 272 | 0.046 | 0.142 | 0.26 | 1.09 | 32 x 16 |
| `mid12:128/same` | 256 | 256 | 0.047 | 0.137 | 0.09 | 1.10 | 32 x 16 |
| `full/pad:48` | 512 | 416 | 0.054 | 0.122 | 0.11 | 1.01 | 32 x 16 |
| `mid12:96/same` | 192 | 192 | 0.057 | 0.160 | 0.08 | 1.07 | 32 x 16 |
| `full/reg:48` | 512 | 416 | 0.060 | 0.125 | 0.21 | 1.01 | 32 x 16 |
| `mid12:128/same@q1a~parz2` | 256 | 256 | 0.061 | 0.157 | 0.12 | 1.01 | 32 x 16 |
| `mid6:128/same` | 256 | 256 | 0.062 | 0.195 | 0.15 | 1.06 | 32 x 16 |
| `full/same@q2ra:siglip_fc1=fp8_token,prefix_mlp_in=nvfp4@12-16` | 512 | 512 | 0.064 | 0.174 | 0.29 | 1.06 | 16 x 16 |
| `full/same+all:192` | 512 | 192 | 0.065 | 0.232 | 0.11 | 1.12 | 32 x 16 |
| `full/same+tome:128` | 512 | 320 | 0.066 | 0.246 | 0.21 | 1.12 | 32 x 16 |
| `full/same+all:256` | 512 | 256 | 0.066 | 0.201 | 0.16 | 1.11 | 32 x 16 |
| `full/same+c2n` | 512 | 272 | 0.082 | 0.219 | 0.38 | 1.14 | 32 x 16 |
| `full/pad:24` | 512 | 368 | 0.084 | 0.187 | 0.19 | 1.07 | 32 x 16 |
| `full/same+tome:64` | 512 | 256 | 0.090 | 0.314 | 0.25 | 1.11 | 32 x 16 |
| `full/reg:24` | 512 | 368 | 0.094 | 0.183 | 0.24 | 1.00 | 32 x 16 |
| `pad:24/same` | 368 | 368 | 0.096 | 0.208 | 0.18 | 1.06 | 32 x 16 |
| `mid6:96/same` | 192 | 192 | 0.097 | 0.250 | 0.30 | 1.09 | 32 x 16 |
| `full/same+all:128` | 512 | 128 | 0.109 | 0.252 | 0.25 | 1.12 | 32 x 16 |
| `full/reg:8` | 512 | 336 | 0.123 | 0.252 | 0.29 | 1.01 | 32 x 16 |
| `full/padn:24` | 512 | 368 | 0.127 | 0.246 | 0.29 | 1.08 | 32 x 16 |
| `mid2:128/same` | 256 | 256 | 0.135 | 0.410 | 0.34 | 1.04 | 32 x 16 |
| `mid12:64/same` | 128 | 128 | 0.142 | 0.356 | 0.31 | 1.18 | 32 x 16 |
| `full/same@q2ra:siglip_fc1=fp8_token,prefix_mlp_in=nvfp4@6-11` | 512 | 512 | 0.153 | 0.237 | 0.60 | 1.95 | 16 x 16 |
| `reg:48/same` | 416 | 416 | 0.158 | 0.404 | 0.31 | 1.05 | 32 x 16 |
| `full/same+all:64` | 512 | 64 | 0.167 | 0.360 | 0.28 | 1.12 | 32 x 16 |
| `full/pad:8` | 512 | 336 | 0.171 | 0.347 | 0.38 | 1.09 | 32 x 16 |
| `mid2:96/same` | 192 | 192 | 0.171 | 0.357 | 0.32 | 1.11 | 32 x 16 |
| `reg:24/same` | 368 | 368 | 0.177 | 0.433 | 0.25 | 1.01 | 32 x 16 |
| `mid6:64/same` | 128 | 128 | 0.202 | 0.341 | 0.41 | 1.22 | 32 x 16 |
| `full/pad:2` | 512 | 324 | 0.217 | 0.420 | 0.35 | 1.15 | 32 x 16 |
| `pad:8/same` | 336 | 336 | 0.217 | 0.469 | 0.33 | 1.05 | 32 x 16 |
| `full/drop` | 512 | 320 | 0.236 | 0.453 | 0.32 | 1.19 | 32 x 16 |
| `full/same@q2ra:siglip_fc1=fp8_token,prefix_mlp_in=nvfp4@0-5` | 512 | 512 | 0.237 | 0.508 | 0.49 | 1.61 | 16 x 16 |
| `drop/same` | 320 | 320 | 0.239 | 0.436 | 0.30 | 1.16 | 32 x 16 |
| `full/same@q2ra:siglip_fc1=fp8_token` | 512 | 512 | 0.297 | 0.500 | 1.12 | 1.82 | 32 x 16 |

## Late exit of image rows, CPU probe on dev frames

From prefix layer L on, the frozen rows only project K/V, from the residual stream that layer L-1 left them. The expert
still reads every row at every layer, but those rows skip the queries, attention output and MLP of the remaining layers.

The reference is the full model's 10-step chunk at the same noise (fp32 on the CPU, 8 noises per frame). d2 is the
mean squared distance to it, in units of the reference's own spread. On this scale `depth=skip:2`, which fails R1
narrowly (energy distance 0.028), has d2 0.18-0.28. These are two scratch runs: the first on 8 dev frames, the second
on 12. The second probe found the layer boundary; the lever is `freeze=img:L` in `pi05_vllm/lossy.py`.

| rows frozen | from layer | d2 mean | d2 median | frames |
|---|---|---|---|---|
| all 512 image rows | 6 | 22.0 | 16.7 | 8 |
| | 9 | 17.2 | 11.4 | 8 |
| | 12 | 6.5 | 3.7 | 8 |
| | 13 | 0.37 | 0.35 | 12 |
| | 14 | 0.27 | 0.23 | 12 |
| | 15 | 0.030 / 0.009 | 0.007 / 0.003 | 8 / 12 |
| | 16 | 0.0005 | 0.0004 | 12 |
| the 192 letterbox padding rows | 2 | 15.7 | 10.3 | 8 |
| | 6 | 8.4 | 4.9 | 8 |
| | 12 | 0.49 | 0.55 | 8 |
| | 14 | 0.13 | 0.10 | 12 |
| | 16 | 0.0002 | 0.0001 | 12 |
| `depth=skip:2` (scale anchor) | | 0.28 / 0.18 | 0.12 / 0.04 | 8 / 12 |

- **The image rows need layer 14 and not much after it.** Freezing them from layer 15 moves the actions a ninth
  (8 frames) to a twentieth (12 frames) as much as `depth=skip:2` on the same frames. Freezing from layer 14 moves them more than `skip:2` does.
- **Earlier exits fail.** Even the padding rows still carry information through the middle layers: frozen from
  layer 12, they move the actions nearly twice as much as `skip:2`.
- **Expected gain.** With `depth=skip:1`, `freeze=img:15` takes the image rows out of layer 15 only. By the prefix cost
  model (0.33 us per row and layer) that is about 0.17 ms.
- **Next.** Round 3 (job 1493) first checks the fast lane against the reference model (`bench/freeze_check.py`), then
  runs R1 and the ladder for `img:15` and `img:14`.

## Layer removal, CPU probe on dev frames (for the student's layers)

Each variant removes layers from the full model, without training, and is compared with the full model's 10-step
chunk at the same noises (8 frames, 8 noises each; d2 as in the late-exit probe above). Removing Gemma layer i also
removes expert layer i, which reads its K/V. SigLIP layers go three at a time. For scale, `depth=skip:2` has d2
0.18-0.28.

| Gemma + expert layer removed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d2 mean | 147 | 10.3 | 2.1 | 2.3 | 5.7 | 8.5 | 12.5 | 5.6 | 4.3 | 3.9 | 4.6 | 3.2 | 4.0 | 7.8 | 12.1 | 5.7 | 11.8 | 2.0 |
| d2 median | 94 | 5.6 | 1.5 | 1.8 | 6.6 | 8.7 | 8.2 | 4.2 | 2.9 | 3.3 | 2.5 | 2.1 | 2.2 | 4.3 | 10.0 | 1.2 | 10.2 | 1.9 |

| SigLIP layers removed | 0-2 | 3-5 | 6-8 | 9-11 | 12-14 | 15-17 | 18-20 | 21-23 | 24-26 |
|---|---|---|---|---|---|---|---|---|---|
| d2 mean | 29.4 | 2.8 | 3.9 | 3.0 | 3.0 | 1.6 | 1.3 | 2.9 | 8.7 |
| d2 median | 20.0 | 2.4 | 2.7 | 1.3 | 1.7 | 0.4 | 1.1 | 1.3 | 9.2 |

- **No layer can go without training.** Removing any single layer moves the actions by more than their own spread,
  a far larger change than `skip:2` makes.
- **The ends matter most.** Gemma layer 0 and SigLIP's first three layers are indispensable. Without Gemma layer 17
  (the expert's last), the samples collapse to about a quarter of the reference spread.
- **The most harmful Gemma removals after layer 0** are 6, 14, 16, 1 and 5. The least harmful are 2, 3, 11 and 9.
- **SigLIP's least harmful stretch** is layers 15-20.
- **What changed.** The first student (job 1503) was to keep every third layer, which would have dropped Gemma layers
  1, 5, 14 and 16 and SigLIP layers 1, 2 and 25. It now keeps Gemma and expert layers 0, 1, 5, 6, 10, 14, 16 and 17,
  and SigLIP layers 0, 1, 2, 7, 10, 13, 22, 24, 25 and 26.

## Pooling inside SigLIP and proportional attention, CPU probes on dev frames

Both probes compare with the full model's 10-step chunk at the same noises (8 frames, 8 noises each; d2 as above).
All variants send pool2's 128 image tokens into Gemma at pool2's positions. `vit:K` (lever `merge=vit:K`) averages
each camera's 2x2 patch cells before SigLIP layer K instead of after layer 26, so layers K-26 run on 64 tokens per
camera. Token nmse is the merged tokens' squared error relative to pool2's tokens.

| variant | pool2 | vit:26 | vit:24 | vit:20 | vit:16 | vit:13 | vit:9 | vit:6 | vit:3 | vit:1 | vit:0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d2 mean | 7.45 | 5.24 | 8.36 | 12.7 | 12.4 | 12.8 | 10.3 | 16.6 | 37.9 | 25.9 | 23.4 |
| d2 median | 4.31 | 2.86 | 3.92 | 6.85 | 7.25 | 4.38 | 4.21 | 4.57 | 27.3 | 22.2 | 24.2 |
| token nmse | 0 | 0.005 | 0.011 | 0.019 | 0.021 | 0.022 | 0.020 | 0.022 | 0.045 | 0.067 | 0.069 |

Proportional attention (as in ToMe): a pooled key stands for 4 patches, so +log 4 on its attention logits gives it
the attention mass its 4 patches had. Shift is the largest per-dimension mean shift in seed-std units and spread the
ratio of sample spreads, both against the full model.

| variant | d2 mean | d2 median | shift | spread |
|---|---|---|---|---|
| pool2 | 7.45 | 4.31 | 3.87 | 1.92 |
| pool2, bias in Gemma's self-attention | 4.19 | 2.43 | 3.00 | 1.71 |
| pool2, bias in the expert's attention to the prefix | 6.93 | 3.27 | 3.32 | 1.70 |
| **pool2, bias in both** | **3.45** | **1.65** | **2.09** | **1.47** |
| vit:6 | 16.6 | 4.57 | 6.02 | 2.30 |
| vit:6, bias in both | 14.6 | 5.49 | 4.95 | 1.84 |

- **Averaging inside SigLIP from layer 6 on costs, at the median, about what pool2 alone costs** (4.6 against 4.3),
  with a heavier tail (mean 16.6 against 7.5). Before layer 6 it is far worse (d2 23-38). At full depth, `vit:6` would
  save about 1.2 ms of vision.
- **Proportional attention halves pool2's error without training** (median 4.3 to 1.65, mean 7.5 to 3.5), mostly
  through Gemma's self-attention. It does not help `vit:6`, whose tokens differ more from pool2's.
- Neither probe makes a training-free lever pass: `depth=skip:2`, which fails R1, has d2 0.18-0.28. Both levers are
  for trained models (jobs d1 and s2).

## Gemma MLP width, CPU probes on dev frames (for the student s2)

Pruning without training (`--ffn-keep`). Every Gemma layer that runs an MLP (0-16) keeps N of its 16,384 channels:
the most important by mean |input of `down_proj`| x the norm of its column (16 training frames), or N at random.
d2, shift and spread are against the full model's 10-step chunk at the same noises (8 dev frames, 8 noises each), as
in the probes above. The refit rows replace the kept `down_proj` columns by least squares against the full MLP's
output on 48 training frames (26,897 rows per layer, ridge 0.01 toward zero).

| channels kept | share of importance kept | d2 mean | d2 median | shift | spread |
|---|---|---|---|---|---|
| 12,288 by importance | 0.89 | 6.21 | 3.07 | 3.45 | 1.73 |
| 8,192 by importance | 0.71 | 30.0 | 25.7 | 11.2 | 3.47 |
| 8,192 at random | 0.50 | 24.9 | 16.7 | 13.2 | 2.90 |
| 4,096 by importance | 0.48 | 37.8 | 34.0 | 18.3 | 3.91 |
| 12,288 by importance, refit | | 6.14 | 5.65 | 3.13 | 1.79 |
| 8,192 by importance, refit | | 21.0 | 12.0 | 7.48 | 2.57 |
| 8,192 at random, refit | | 29.3 | 21.5 | 14.6 | 3.78 |
| 4,096 by importance, refit | | 30.1 | 28.3 | 15.6 | 4.00 |

Relative error of a pruned MLP's output, tr(D S D^T) / tr(W S W^T) with D the change in `down_proj` and S the
second moment of its input, on the fitting rows (48 training frames) / on held-out rows (16 dev frames, 9,029 rows);
8,192 channels kept by importance:

| layer | no refit | least squares, ridge 0.01 toward zero | toward the original columns, lambda 0.1 | lambda 1 | lambda 10 |
|---|---|---|---|---|---|
| 2 | 0.113 / 0.136 | 0.008 / 0.154 | 0.011 / 0.112 | 0.022 / **0.101** | 0.049 / 0.107 |
| 8 | 0.164 / 0.188 | 0.026 / 0.292 | 0.032 / 0.211 | 0.055 / 0.171 | 0.100 / **0.169** |
| 12 | 0.048 / 0.048 | 0.013 / 0.068 | 0.015 / 0.049 | 0.023 / **0.041** | 0.035 / 0.042 |

(lambda in units of the mean diagonal of the kept channels' second moment; with 12,288 channels the pattern is the
same: least squares 0.028-0.133 on held-out rows against 0.014-0.071 without refit.)

- **Pruning Gemma's MLPs without training moves the actions a lot.** Keeping 75% of the channels moves them about
  as much as pool2 (d2 6.2 against 7.45), and keeping half moves them four times as much (d2 30). The student s2v
  is trained after pruning, as SPAR (#218) does for π0.5 at half width.
- **Least squares overfits.** The refit reproduces the fitting rows 4-16 times better, but on held-out frames it is
  worse than no refit (layer 8: 0.29 against 0.19). The rows of one frame are strongly correlated, so 48 frames
  hold far fewer independent samples than their 26,897 rows suggest. Shrinking toward the original columns
  (lambda about 1) is 9-26% better than no refit on held-out rows. `--ffn-ls` uses that form; job s2 does not use
  it, since training starts from either.
- With 8 frames, importance against random selection is not resolved: random is better without the refit (d2 25
  against 30), importance with it (21 against 29).
- One row dominates the MLP's output only in layer 0, where the first prompt token holds 71% of the squared output;
  in the other layers the largest row holds 1-7%.

## Move to Modal (2026-12-15): parity checks (bench/modal_check_job.sh)

From 2026-12-15 every job runs on Modal (README, "Where jobs run"): the same RTX PRO 6000 Blackwell Server Edition
model as the Slurm node (188 SMs, driver 620.70.10 there against 615) for evaluation, a B200 for training. The image
installs `.venv`'s exact packages.

| check | result |
|---|---|
| CPU suite (`tests/test_cpu.py`) | 53 passed |
| GPU suite (`tests/test_ops_gpu.py`) | 118 passed |
| C4 latency, 1,000 calls (`results/ladder_modal_check.json`) | p50 9.93 ms, p99 10.47 (Slurm: 9.52-9.63); vision 2.39, prefix 4.82, denoise 2.08 ms |
| H2 latency, 1,000 calls | p50 8.72 ms, p99 9.01 (Slurm: 8.95); vision 2.40, prefix 4.82, denoise 1.29 ms |
| kernel selection (`bench/kernel_flags.sh`) | the same flags as on Slurm: split-K, Triton SigLIP and its attention, FA2 prefix attention |
| B200 training | a1_k1's LoRA command: 40 steps, then `--resume` to 60; the resumed run's step-40 evaluation equals the original's exactly (MSE 0.026006262749) |
| LIBERO smoke arm, Mesa rendering | 4 of 4 episodes succeed, 16 s per episode, round trip p50 23 ms |

- **Latency:** the stage times match the Slurm node's. The wall-clock p50s differ by a few percent, in opposite
  directions for C4 and H2, so latency measured on Modal stays comparable with the earlier numbers.
- **Throughput:** the full-depth student w1 trains at 66 frames per second on the B200; s1, a smaller student, ran at
  33 on the Slurm RTX.
- **Renderer:** Modal's containers have NVIDIA's compute libraries but not its EGL ones, so LIBERO renders with Mesa
  on the CPU (`LIBERO_EGL_VENDOR=Mesa`). Closed-loop pairs therefore never mix Modal and Slurm arms: job l1m reruns
  the lossless reference on Modal.
- **Saved paths:** artifacts made on Slurm store absolute paths of its project root. `pi05_vllm/quant_apply.py`
  resolves a missing one inside the current root, and containers link the old root to theirs.

## Student s1 in training (job 1503), and why it plateaus: CPU probes on its step-15,000 weights

s1 keeps 8 of 18 Gemma/expert layers and 10 of 27 SigLIP layers, with 128 pooled image tokens. The trainer's dev
evaluation uses 128 R1-style dev frames, 16 noises, R1's energy coefficient and openpi's 10 steps. R1 passes
e_mean <= 0.03.

| step | energy coef. mean / p95 | spread | largest shift | same-noise MSE | train velocity loss (preceding 3,000 steps) |
|---|---|---|---|---|---|
| 0 | 0.438 / 0.656 | 1.48 | 1.67 | 0.265 | - |
| 3,000 | 0.340 / 0.562 | 1.77 | 0.57 | 0.130 | 0.111 |
| 6,000 | 0.336 / 0.544 | 1.59 | 0.57 | 0.111 | 0.092 |
| 9,000 | 0.322 / 0.501 | 1.76 | 0.42 | 0.116 | 0.081 |
| 12,000 | 0.324 / 0.532 | 1.72 | 0.31 | 0.118 | 0.081 |
| 15,000 | 0.317 / 0.536 | 1.78 | 0.51 | 0.121 | 0.077 |
| 18,000 | 0.305 / 0.495 | 1.82 | 0.39 | 0.122 | 0.069 |
| 21,000 | 0.306 / 0.511 | 1.85 | 0.38 | 0.127 | 0.057 |

Training stopped at step 21,000 of about 70,000. The node's load average reached about 11,000 and training froze at
20:25; Slurm marked the job NODE_FAIL at 21:49 and requeued it. The requeued job exports the step-21,000 weights
and runs s1's R1 arms and latency instead of retraining (`--resume --export-only`).

The training loss kept falling while the dev numbers stalled, which looked like overfitting. Three probes on the
step-15,000 weights say otherwise. Each uses 8 noises per frame, euler10, robot dims and the first 8 actions.

| probe | frames | arm | energy coef. mean | MSE | spread |
|---|---|---|---|---|---|
| generalisation | 12 training frames, the cache's noises (trajectories s1 trained on) | student | 0.287 | 0.092 | 1.66 |
| | the same frames, fresh noises | student | 0.288 | 0.093 | 1.66 |
| | 12 dev frames, fresh noises | student | 0.280 | 0.104 | 1.84 |
| exposure bias | 12 training frames, the cache's noises | student's own trajectory | 0.287 | 0.092 | 1.66 |
| | | student's velocities on the teacher's trajectory, summed (no compounding) | 0.273 | 0.048 | 1.44 |
| padding dims | 8 dev frames | student | 0.294 | - | 2.38 |
| | | student, teacher's velocity in the 24 padding dims | 0.299 | - | 2.33 |
| | | teacher, the noise as velocity in the padding dims (what the dims were trained toward) | 0.202 | - | 3.89 |

- **Not overfitting.** s1 is as far from the teacher on frames and noises it trained on as on new ones. More frames,
  augmentation or fresh noise would not close the gap by themselves.
- **Not mainly compounding.** Following its own trajectory doubles the MSE. Without compounding, the energy coefficient
  is still 0.273. On the teacher's own trajectory, s1's velocity misses by 4.4-6.9% in squared norm at every one of
  the 10 points (about 25% RMS).
- **Not the padding dims.** The training loss covers the 8 robot dims only, so the student's velocity in the 24 padding
  dims is untrained (46% off the teacher's). Giving it the teacher's padding velocity changes nothing. The dims do
  matter to the teacher, though: its own padding trajectory is not the noise it was trained toward, and its robot
  dims depend on it.
- **Spread evenly.** On the training frames, s1's squared error is 2.6-6.2 times π0.5's seed variance in every
  robot dim (gripper 4.6) and about 4 times in each of the 8 actions. 48-78% of it, by dim, is the per-frame mean
  being displaced. So reweighting the loss by dim or action (R1 whitens by the seed std) has nothing to aim at.
  The student reproduces the policy's conditional mean imprecisely everywhere.
- **So it is a fit limit.** 8 layers with pooled tokens cannot reproduce the policy's velocity closely, even on their
  training frames. To reach R1 the endpoint error variance would have to fall about 16-fold, so the per-step error
  about 4-fold in RMS. For comparison, the frozen full-depth model with a trained token compressor ended at
  0.050-0.104 in R1 (128-352 image tokens, rounds 1 and 2). s2 therefore tests width pruning at full depth (w1)
  instead of compressing s1 further.
- Probe scripts: `pad_probe.py`, `gen_probe.py` and `tf_probe.py` in the session scratchpad (not kept).

## Flow samplers, CPU study on dev frames (bench/sampler_study.py)

Distance to the 10-step output from the same noise. `passes` is the number of sequential expert passes. A pass should cost about the same at 15 and 150 rows, because streaming the weights dominates; on the GPU this is measured up to 64 rows only (bench/parallel_denoise.py measures the rest). `fitz:P` is the fast lane's `schedule=parz<P>`, `fit:P` its `par<P>`.

| sampler | passes | rel-L2 median | energy distance | p95 | largest shift | spread ratio | gripper switch, points |
|---|---|---|---|---|---|---|---|
| `fitz:1` | 1 | 0.278 | 0.1619 | 0.355 | 0.211 | 0.561 | -0.98 |
| `fitz:2` | 2 | 0.098 | 0.0098 | 0.031 | 0.040 | 0.920 | -0.78 |
| `fitz:2` | 2 | 0.097 | 0.0113 | 0.045 | 0.031 | 0.916 | -0.78 |
| `fitz:2:s10` | 2 | 0.098 | 0.0125 | 0.036 | 0.035 | 0.907 | -0.78 |
| `fitz:2:s100` | 2 | 0.099 | 0.0134 | 0.035 | 0.037 | 0.905 | -0.78 |
| `fit:2` | 2 | 0.113 | 0.0232 | 0.061 | 0.173 | 0.898 | -0.78 |
| `picard:2` | 2 | 0.167 | 0.0420 | 0.122 | 0.275 | 0.984 | -0.39 |
| `euler:2` | 2 | 0.198 | 0.0685 | 0.132 | 0.086 | 0.514 | -0.59 |
| `fitz:3` | 3 | 0.035 | 0.0010 | 0.003 | 0.040 | 0.994 | -0.20 |
| `fitz:3:s10` | 3 | 0.036 | 0.0011 | 0.003 | 0.016 | 0.990 | -0.20 |
| `fitz:3:s100` | 3 | 0.036 | 0.0011 | 0.003 | 0.015 | 0.990 | -0.20 |
| `fitz:3` | 3 | 0.036 | 0.0011 | 0.003 | 0.037 | 0.997 | -0.20 |
| `fit:3` | 3 | 0.047 | 0.0047 | 0.015 | 0.084 | 0.984 | -0.39 |
| `euler:3:g1.2` | 3 | 0.092 | 0.0163 | 0.037 | 0.230 | 0.894 | +0.98 |
| `picard:3` | 3 | 0.081 | 0.0194 | 0.081 | 0.217 | 0.955 | -0.20 |
| `euler:3` | 3 | 0.128 | 0.0238 | 0.049 | 0.028 | 0.693 | -0.98 |
| `euler:3:g1.3` | 3 | 0.129 | 0.0255 | 0.068 | 0.379 | 1.042 | +1.95 |
| `picard:4` | 4 | 0.028 | 0.0023 | 0.010 | 0.069 | 1.003 | +0.00 |
| `warp:4:0.7:g1.08` | 4 | 0.059 | 0.0044 | 0.009 | 0.074 | 0.885 | -0.39 |
| `warp:4:0.7:g1.05` | 4 | 0.071 | 0.0051 | 0.012 | 0.045 | 0.852 | -0.59 |
| `warp:4:0.5` | 4 | 0.085 | 0.0073 | 0.014 | 0.025 | 0.780 | -0.59 |
| `warp:4:0.7` | 4 | 0.089 | 0.0077 | 0.016 | 0.024 | 0.801 | -0.59 |
| `euler:4:g1.12` | 4 | 0.059 | 0.0077 | 0.019 | 0.134 | 0.916 | +0.78 |
| `warp:4:0.6` | 4 | 0.099 | 0.0080 | 0.015 | 0.050 | 0.781 | -0.59 |
| `euler:4:g1.08` | 4 | 0.058 | 0.0080 | 0.022 | 0.094 | 0.873 | -0.20 |
| `euler:4:g1.05` | 4 | 0.068 | 0.0088 | 0.025 | 0.067 | 0.843 | -0.59 |
| `warp:4:0.4` | 4 | 0.103 | 0.0093 | 0.021 | 0.043 | 0.746 | -0.39 |
| `euler:4` | 4 | 0.091 | 0.0114 | 0.028 | 0.029 | 0.796 | -0.59 |
| `euler:5` | 5 | 0.060 | 0.0055 | 0.016 | 0.013 | 0.860 | -0.59 |

## Closed-form stand-ins for layers, CPU study on dev frames (bench/linear_study.py)

Ridge regressions fitted on frames of other episodes replace prefix or SigLIP MLPs (`lin`, `seq`, `prn`, `vlin`) or the read-out of skipped layers (`cut`, `vcut`); `skip` is the unfitted version.

| variant | energy distance | p95 | largest shift | spread ratio | fit frames |
|---|---|---|---|---|---|
| `cut:15` | 0.016 | 0.064 | 0.09 | 1.01 | 200 |
| `vcut:25` | 0.038 | 0.109 | 0.08 | 1.06 | 200 |
| `vlin:22-26` | 0.043 | 0.129 | 0.11 | 1.03 | 200 |
| `lin:14-16` | 0.077 | 0.272 | 0.12 | 0.98 | 200 |
| `vlin:14-26` | 0.081 | 0.235 | 0.19 | 1.10 | 200 |
| `cut:14` | 0.085 | 0.228 | 0.13 | 0.99 | 200 |
| `vcut:23` | 0.131 | 0.344 | 0.29 | 1.22 | 200 |
| `cut:13` | 0.171 | 0.358 | 0.22 | 1.03 | 200 |
| `seq:12-16` | 0.188 | 0.439 | 0.29 | 1.00 | 200 |
| `vcut:20` | 0.221 | 0.490 | 0.38 | 1.33 | 200 |
| `vlin:7-26` | 0.227 | 0.460 | 0.37 | 1.22 | 200 |
| `vcut:16` | 0.229 | 0.496 | 0.37 | 1.42 | 200 |
| `cut:11` | 0.303 | 0.559 | 0.72 | 1.15 | 200 |
| `cut:9` | 0.351 | 0.559 | 0.38 | 1.27 | 200 |
| `seq:6-16` | 0.357 | 0.566 | 0.47 | 1.35 | 200 |
| `lin:12-16` | 0.376 | 0.626 | 1.22 | 0.97 | 200 |
| `vlin:0-26` | 0.382 | 0.761 | 1.33 | 1.85 | 200 |
| `lin:9-16` | 0.470 | 0.710 | 0.71 | 1.05 | 200 |
| `lin:6-16` | 0.507 | 0.800 | 0.79 | 1.08 | 200 |
| `lin:0-16` | 0.544 | 0.844 | 0.89 | 1.02 | 200 |

## Parallel-in-time expert passes on the GPU (bench/parallel_denoise.py)

One pass over 10 timesteps against `step()` one timestep at a time, same inputs: relative L2 0.0030 (worst timestep 0.0033); timesteps independent: True.

GPU ms per pass in a CUDA graph, by timesteps per pass (15 rows each; `step()`: one Euler step on the skinny kernels):

| tiles | step() | 1 | 2 | 3 | 5 | 6 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| starting tiles | 0.8021 | 1.1806 | 1.2333 | 1.2091 | 1.2726 | 1.4213 | 1.559 | 2.2324 | 2.2811 |

Whole chunks through the fast lane (bf16; distance: relative L2 to 10 Euler steps under the same noise, median over dev frames):

| schedule | wall p50 | denoise | distance |
|---|---|---|---|
| `euler10` | 19.30 | 7.06 | 0.0000 |
| `euler5` | 15.75 | 3.54 | 0.0425 |
| `euler3` | 14.34 | 2.14 | 0.0938 |
| `euler2` | 13.64 | 1.44 | 0.1332 |

Sections that failed: `sweep`, `cost_tuned_ms`, `exact_tuned`, `lanes/picard3`, `lanes/picard10`, `lanes/par2`, `lanes/par3`, `lanes/parz1`, `lanes/parz2`, `lanes/parz3`.

## Best measured GEMM time per layer, and per stage (bench/calib_gemm.py)

Sum over qkv, o and the two MLP GEMMs of the fastest existing kernel for each, without attention, norms, activations or activation quantisation: a floor for each stage with today's kernels.

| stage | bf16 | 8-bit | 4-bit |
|---|---|---|---|
| prefix, 192 rows | 194 us, 3.32 ms | 107 us, 1.82 ms | 115 us, 1.96 ms |
| prefix, 384 rows | 281 us, 4.79 ms | 170 us, 2.91 ms | 128 us, 2.18 ms |
| siglip, 320 rows | 62 us, 1.68 ms | 36 us, 0.99 ms | 44 us, 1.18 ms |
| siglip, 512 rows | 83 us, 2.24 ms | 45 us, 1.23 ms | 45 us, 1.21 ms |

## Expert GEMMs by row count (bench/gemm_split_k.py)

Sum over qkv, o, gate_up and down for one layer, us, weights streamed from DRAM (a parallel pass over R timesteps has 15 R rows; 18 layers per pass):

| provider | 16 rows | 48 rows | 80 rows | 160 rows |
|---|---|---|---|---|
| torch_bf16 | 44.1 | 42.5 | 54.2 | 55.8 |
| torch_fp8 | 31.0 | 31.4 | 37.2 | 38.3 |
| vllm_fp8 | 27.5 | 33.6 | 38.7 | 37.1 |

## FP8 validation gate (robot-space actions, identical noise; thresholds fixed in the plan)

Pass iff mean rel-L2 <= 0.25 x the reference's seed-to-seed spread, min cosine >= 0.99 and gripper agreement >= 99%. Rows with a lossless candidate (JAX bf16, ours bf16) apply the same thresholds to two exact implementations: they calibrate the criterion itself.

| frames | candidate | reference | mean rel-L2 | error / spread | min cosine | cos < 0.99 | median cosine | gripper | gate | encode p50 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| dev (76 frames x 4 seeds) | openpi JAX bf16 (lossless reference) | jax_fp32 | 0.0076 | 0.023 | 0.9970 | 0/304 | 0.99999 | 0.9993 | PASS | - |
| dev | ours bf16 | jax_fp32 | 0.0064 | 0.019 | 0.9932 | 0/304 | 0.99999 | 0.9989 | PASS | - |
| dev | ours FP8, all prefix linears | jax_fp32 | 0.0425 | 0.127 | 0.8928 | 5/304 | 0.99958 | 0.9941 | fail | - |
| dev | ours FP8, all prefix linears | bf16 | 0.0411 | 0.123 | 0.9273 | 5/304 | 0.99959 | 0.9934 | fail | - |
| dev | FP8 qkv_proj only | bf16 | 0.0345 | 0.103 | 0.9685 | 1/304 | 0.99966 | 0.9943 | fail | 27.60 |
| dev | FP8 o_proj only | bf16 | 0.0109 | 0.033 | 0.9766 | 1/304 | 0.99998 | 0.9963 | fail | 26.97 |
| dev | FP8 gate_up_proj only | bf16 | 0.0181 | 0.054 | 0.9874 | 1/304 | 0.99992 | 0.9954 | fail | 24.75 |
| dev | FP8 down_proj only | bf16 | 0.0149 | 0.045 | 0.9101 | 2/304 | 0.99996 | 0.9976 | fail | 26.14 |
| held-out (108 frames x 4 seeds) | ours bf16 | jax_bf16 | 0.0131 | 0.026 | 0.9535 | 1/432 | 0.99997 | 0.9992 | fail | 27.37 |
| held-out | ours FP8, all prefix linears | jax_bf16 | 0.0559 | 0.113 | 0.9017 | 22/432 | 0.99931 | 0.9958 | fail | 24.02 |
| held-out | ours FP8, all prefix linears | bf16 | 0.0536 | 0.109 | 0.9185 | 17/432 | 0.99937 | 0.9960 | fail | 24.02 |

## One denoise step in a CUDA graph (bench/microbench_step.py, us)

| run | variant | us/step | DRAM floor |
|---|---|---|---|
| step | base | 860.8 | 347.6 |
| step | gelu | 840.6 | 347.6 |
| step | pdl | 860.3 | 347.6 |
| step | gelu+pdl | 831.4 | 347.6 |
| step | gelu+pdl+prefetch | 810.9 | 347.6 |
| step | side64 | 821.6 | 347.6 |
| step_combos | base | 856.5 | 347.6 |
| step_combos | gelu | 844.8 | 347.6 |
| step_combos | gelu+pdl+prefetch | 802.3 | 347.6 |
| step_combos | gelu+side64 | 738.2 | 347.6 |
| step_combos | gelu+pdl+prefetch+side64 | 741.5 | 347.6 |
| step_combos | gelu+pdl+prefetch+side32 | 826.4 | 347.6 |
| step_side | gelu | 835.6 | 347.6 |
| step_side | gelu+side48 | 725.4 | 347.6 |
| step_side | gelu+side64 | 732.8 | 347.6 |
| step_side | gelu+side96 | 740.9 | 347.6 |
| step_side | gelu+side128 | 764.1 | 347.6 |
| step_side | gelu+pdl+prefetch+side96 | 731.6 | 347.6 |
