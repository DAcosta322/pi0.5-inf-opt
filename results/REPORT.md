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

## Trained add-ons, round 3, and round 3 on the engine (Modal, 2026-12-15 and 16)

Jobs `t3e`, `t3h`, `d2a`, `d2k`, `s2`, `a2`, `a3` and `l1m`. Training ran on a B200, everything else on the RTX
PRO 6000. R1 values are one-sided 95% bounds, clean / perturbed frames (limits: energy mean 0.03, out-of-cloud
excess 3 points, shift 0.05, spread 0.95-1.05). Latency is p50 over 1,000 calls; each job re-measured H2 alongside
(8.66, 9.05 and 8.77 ms in t3e, t3h and d2k), so compare within a job.

**Engine variants of H2 and C4 (no training).**

| arm | p50 ms | energy mean | out-of-cloud | largest shift | spread | R1 |
|---|---|---|---|---|---|---|
| H2 with the head in bf16 (`head_dtype=bf16`) | 8.58 | 0.0106 / 0.0092 | +1.72 / +1.13 | 0.041 / 0.034 | 0.968 / 0.961 | **pass** |
| H2 with FP8 expert attention (`weights=q1vb`) | 8.68 | 0.0106 / 0.0092 | +1.77 / +1.13 | 0.042 / 0.035 | 0.968 / 0.961 | **pass** |
| H2 with the image rows frozen after layer 15 (`freeze=img:15`) | 8.53 | 0.0120 / 0.0114 | +2.15 / +2.08 | 0.043 / **0.105** | 0.974 / 0.969 | fail |
| H2, `freeze=img:14` | 8.38 | **0.041** / **0.041** | **+11.4** / **+10.2** | **0.101** / **0.273** | **1.075** / 1.046 | fail |
| H2 with int4 expert weights (`weights=q1v4e`) | 8.97 | 0.0116 / 0.0107 | +2.19 / +1.84 | **0.066** / **0.070** | 0.973 / 0.967 | fail |
| H2 with all three (`q1v4e`, bf16 head, `img:15`) | 8.77 | 0.0136 / 0.0132 | +2.85 / +2.73 | **0.076** / **0.121** | 0.977 / 0.974 | fail |
| C4 with int4 expert weights | 10.13 | 0.0114 / 0.0110 | -3.30 / -3.17 | **0.069** / **0.070** | **0.827** / **0.829** | fail |
| C4, `freeze=img:15` | 9.34 | 0.0125 / 0.0152 | -2.94 / -2.59 | **0.072** / **0.162** | **0.827** / **0.829** | fail |

- The bf16 head and FP8 expert attention pass with H2's own statistics; neither saves measurable time (H2: 8.66 ms in the
  same job). int4 expert weights are slower than FP8 at 192 rows and shift the mean.
- Freezing image rows: one layer (`img:15`) fails only the perturbed shift; two layers (`img:14`) fail everywhere.
  C4's failures on spread are those of C4's own 4-step schedule (R1 allows 0.80-1.05 for step reduction).

**Distilled models.**

| model | what is trained | p50 ms (arm) | energy mean | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|---|
| `a1_k1` (d2) | LoRA r32 on the expert, one Euler pass onto the teacher's 10-step samples | 7.98 (FP8, 1 pass) | 0.0159 / 0.0122 | **+8.13** / **+5.52** | **1.088** / **1.065** | fail |
| `t1d_k1` (t3) | one-pass sampler head on H2's prefix | 8.45 | 0.0289 / 0.0236 | **+6.45** / **+4.63** | 0.953 / 0.958 | fail (shift 0.052 clean) |
| `a1_pool` (d1), deployable | LoRA r32 on SigLIP, Gemma, expert; 128 pooled image tokens | about 7.45 (C4 schedule) | **0.0444** / **0.0395** | +0.21 / +0.83 | **0.880** / **0.876** | fail (shift) |
| `a1_pool`, bf16 at noise 0.96 (a2) | the same weights; noise scale fitted on dev frames | - | **0.0345** / 0.0301 | **+3.49** / **+3.84** | 1.015 / 1.010 | fail (shift 0.054 / 0.074) |
| `a1_pp` (d1) | `a1_pool` with proportional attention | - | **0.0375** / **0.0347** (bf16) | **+7.36** / **+7.63** | **1.075** / **1.063** | fail |
| `a1_merge6` (d1) | `a1_pool` with SigLIP token merging after layer 6 | - | **0.0555** / **0.0506** (bf16) | **+10.4** / **+10.4** | **1.099** / **1.079** | fail |
| `a3_r64` (a3) | `a1_pool` at rank 64, 240 min on the B200 (71,814 steps) | 7.45 | **0.0439** / **0.0386** (bf16) | **+10.9** / **+10.5** | **1.151** / **1.122** | fail |
| `a5_r32` (a5), deployable | `a1_pool`'s recipe, 240 min on the B200 at lr 1e-4 (45,151 steps) | 7.40 (C4 schedule) | **0.0422** / **0.0345** | -0.34 / -0.12 | 0.864 / 0.869 | fail (shift 0.052 / 0.060) |
| `a5_r32`, bf16 with 10 steps | the same weights | - | **0.0303** / 0.0244 | **+4.80** / **+5.02** | 1.046 / 1.047 | fail (shift 0.041 / 0.060) |
| `a5_pk1` (a5) | 128 pooled tokens and one pass, LoRA r32 on all three towers, old energy loss (56,197 steps) | 6.05 (FP8, 1 pass) | **0.0537** / **0.0448** | **+19.5** / **+16.2** | **1.165** / **1.135** | fail (shift 0.073 / 0.098) |
| `w1` (s2) | full-depth student, Gemma MLPs halved to 8,192, pooled tokens, SigLIP merge after layer 6 | 5.87 | **0.258** / **0.209** (bf16) | **+81.9** / **+67.4** | **1.556** / **1.347** | fail |

- **`a1_k1`** is the most accurate distilled model (energy bound 0.014-0.016, half of `a1_pool`'s) and fails only
  on dispersion: its samples are 7-9% too wide, so too many fall outside the reference cloud.
- **Noise fit for `a1_k1` (job a4):** dev frames chose 0.93 (spread 1.00 / 0.98, out-of-cloud bound +2.93).
  - On the test frames, the spread was fixed: 0.999 / 0.977 deployable, 0.995 / 0.975 bf16. The energy stayed
    0.017 / 0.013.
  - Out-of-cloud fell to +3.44 / +1.22 deployable, still over the limit on clean frames. The bf16 arm reached +2.96.
  - **The gripper shifted:** its mean moved from -0.003 to -0.080 on perturbed frames (bound 0.100 against 0.05). The
    joints stayed within 0.048, so both arms fail on shift.
  - The dev frames showed the cause before the test run: the gripper's perturbed shift bound rose steadily from
    0.047 at noise 1 to 0.097 at 0.90, while the joints' moved by 0.007.
  - With one trained pass, a smaller start moves the near-binary gripper command between its modes rather than
    narrowing it. Job a4b repeats the fit with the gripper's noise unscaled (`noisekeep=7`).
- **Joints-only fit (job a4b, `noisekeep=7`):** dev frames chose 0.90, the only scale with out-of-cloud at most 3
  and spread in range.
  - On the test frames both arms pass every row on clean frames. Deployable: energy 0.0177, out-of-cloud +2.61,
    spread 0.978, largest shift 0.050.
  - Perturbed frames still fail the shift row: the gripper moved by -0.070 (bound 0.090), the joints by up to 0.052.
  - The gripper shifts even with its own noise unscaled: with one pass, the joints' noise scale moves it too.
- **The noise lever is exhausted for `a1_k1`.** R1's test frames have now scored three variants of it, so a later
  pass by a fourth would need the closed-loop check before it counts. Jobs a6e and a6r instead address the
  dispersion in training.
- **Retraining did not narrow it (jobs a6e and a6r, 120 minutes each on a B200, deployable arms):**

  | model | change from `a1_k1` | p50 ms | energy mean | out-of-cloud | spread | R1 |
  |---|---|---|---|---|---|---|
  | `a6_e3` | energy weight 0.3 instead of 0.1 | 8.25 | 0.0163 / 0.0124 | **+9.60** / **+6.75** | **1.114** / **1.090** | fail |
  | `a6_r64` | rank 64 at lr 1e-4 | 7.95 | 0.0160 / 0.0121 | **+8.43** / **+5.58** | **1.091** / **1.067** | fail |

  The same one-pass layout measures 7.84-8.25 ms p50 across jobs, because export merges the adapter into the
  weights and the compute is identical.
- **The cause was a bias in the training loss.**
  - The endpoint objective's energy term (`train_distill.energy_distance`) compared each model sample with all 8 of
    the frame's cached teacher samples, including the one from its own noise.
  - That matched pair is not an independent draw. It made the cross term about 12% too low, while the repulsion
    term between the model's own samples stayed unbiased.
  - At the teacher's own samples, the loss therefore had a net outward gradient, which the MSE term only partly
    held back.
  - The prediction fits the data: a higher energy weight gave wider samples (1.085 at 0.1, 1.110 at 0.3), and more
    rank did not help.
  - R1 itself is unaffected: `scripts/dist_gate.py` already skips matched pairs, and its arms use independent
    noises. The trainer's dev energy coefficient also skipped them.
- **Fixed on 2026-12-16:** the cross term now leaves out each sample's own pair.
  - On 4,000 Gaussian frames, the old loss averaged -0.56 at the paired solution with an outward gradient; the
    fixed one averages 0.005 with no outward gradient (`tests/test_cpu.py`).
  - Every one-pass adapter so far was trained with the biased loss. Job a8 retrains `a1_k1`'s recipe with the fix,
    at energy weights 0.1 and 0.3.
- **The fix works on the spread, not yet on R1 (job a8, deployable arms, clean / perturbed):**
  - `a8_k1` (weight 0.1): 8.16 ms; energy 0.0169 / 0.0128, spread 0.997 / 0.982, largest shift 0.041 / 0.043,
    out-of-cloud **+3.86** / +2.00. It fails only clean out-of-cloud (limit +3).
  - `a8_e3` (weight 0.3): 7.92 ms; energy 0.0172 / 0.0130, spread 1.006 / 0.988, out-of-cloud **+5.08** / +2.77.
  - The bf16 arms are close: `a8_k1` +3.65, `a8_e3` +4.88. The energy weight no longer widens the samples.
  - **Where `a8_k1`'s out-of-cloud excess comes from** (deployable, clean, point +3.36). Each check replaces part of its
    samples with the null arm's samples for the same noises; the statistic is R1's:
    - its gripper replaced: +2.77, so the gripper adds about 0.6;
    - each frame's mean offset removed: +2.16, so mean offsets add about 1.2;
    - its spread matched per coordinate: +3.36, so the spread adds nothing.
    - The rest is the shape of the joints' per-frame distributions. Its samples are smoother along the horizon than
      the reference's, not noisier.
    - Excess is spread over many frames: the median frame has 7.8% of samples outside against the null's 6.2%, and
      4.9% of frames have more than a quarter outside.
- **A second R1 test set (job r1t2, 2026-12-16):** R1's test frames have now scored eight variants of the one-pass
  expert adapter, so a pass among them would be selected on those frames.
  - `data/droid101_test2.npz` holds 4 frames per episode from DROID 1.0.1 shards 128, 641, 1151 and 1664, which no
    other split uses. It has R1's own ref and null arms (`results/r1_test2`).
  - From now on such a pass counts only once it also passes there, with the same thresholds
    (`R1_REF_DIR=results/r1_test2 bash bench/score_r1_dir.sh <dir>`).
  - H2 is scored there too, as a check that a known pass still passes.
  - The set: 532 frames from 133 episodes. R1 uses the first 512 (128 episodes, as on the original test frames).
  - **H2 fails it narrowly, on the clean shift row only** (job r1t2): joint 6's bound is 0.051 against 0.05 (point
    0.037). Every other row passes: energy 0.0118 / 0.0089, out-of-cloud +1.40 / +0.64, spread 0.962 / 0.964, perturbed
    shift 0.043.
  - On the original test frames H2's joint 6 had point 0.019 (bound 0.031), and joint 2 moved from 0.012 to 0.031.
    Its small systematic shift depends on the scenes. Each set draws its episodes from 4 shards, and R1's episode
    bootstrap does not cover variation between sets of shards, so a verdict within about 0.01 of the shift limit
    is not robust.
  - H2 passed the gate fixed in advance on the original frames; this result is reported beside it, not in place of it.
- **`a8_k1` with a noise fit passes R1 on the test frames, provisionally** (job p_nf_a8k1; dev frames chose
  `noise=0.98,noisekeep=7`):
  - Deployable arm, clean / perturbed: shift 0.042 / 0.044, energy 0.0174 / 0.0133, out-of-cloud +2.85 / +1.08,
    spread 0.977 / 0.962. The bf16 arm passes too.
  - On the dev frames the same arm misses the shift row (0.054 against 0.05; 0.052 without the fit).
  - Rule fixed before scoring the second test set (job r1t2b): the pass counts only if the deployable arm passes every
    R1 row on both subsets there, against `results/r1_test2`. This arm is scored on that set once.
  - **Not confirmed on the second test set** (job r1t2b, `results/r1_test2_a8_k1n`):
    - Deployable arm, clean / perturbed: largest shift **0.061** (joint 7) / 0.044; energy 0.0175 / 0.0143;
      out-of-cloud **+3.24** / +2.44; spread 0.970 / 0.959.
    - bf16 arm: shift **0.060** / 0.036, out-of-cloud +2.97 / +2.16.
    - Clean frames fail the shift row, and the deployable arm fails out-of-cloud as well. Perturbed frames pass.
      The dev frames had warned of the shift (0.054).
    - So no one-pass adapter passes R1 yet. H2 also misses this set's clean shift row narrowly (above).
- **`a8_k1`'s shift is systematic** (shift points of its deployable arm, clean frames; perturbed frames agree in sign):

  | frame set | j1 | j3 | j4 | j5 | j6 | j7 |
  |---|---|---|---|---|---|---|
  | dev | +0.000 | +0.011 | +0.010 | -0.013 | +0.033 | +0.038 |
  | test | -0.019 | +0.023 | +0.017 | -0.020 | +0.015 | +0.022 |
  | second test set (noise fit) | -0.015 | +0.016 | +0.015 | -0.022 | +0.022 | +0.046 |

  - `scripts/bias_correct.py` removes it: one pass is exactly `x = noise - v`, so the mean (`a8_k1` - null) joint
    offset on the dev frames, folded into `expert.action_out_proj.bias`, moves every sample back by that amount.
    `checkpoints/a8_k1b` differs from `a8_k1` only in that bias and reuses its FP8 artifact.
  - **A third test set** (`data/droid101_test3.npz`, `scripts/merge_frames.py`) takes 8 episodes from each of 16
    shards no other split uses (64, 192, ..., 1984), so R1's 128 episodes span 16 shards instead of 3-4.
  - **Rule, fixed before any of its frames is scored (job a8b):** dev frames pick `a8_k1b`'s arm (unscaled, or
    `noise=0.98,noisekeep=7`, by `bench/pick_noise.py`). That arm passes R1 only if it passes every row on both
    subsets of the third set, scored once. H2 is scored there too. The same arm on the first two test sets is
    reported for information.
  - **Result (jobs a8b and a8b2): `a8_k1b` fails the third set narrowly.**
    - Dev frames picked `noise=0.98,noisekeep=7`: out-of-cloud +2.56, against +3.58 unscaled.
    - Third set, clean / perturbed: largest shift 0.034 / **0.053** (joint 4), energy 0.0159 / 0.0115, out-of-cloud
      +2.59 / +0.54, spread 0.971 / 0.958.
    - The fit removed joint 7's offset. Joint 4's shift was near zero on the dev frames, so it was left uncorrected,
      and it is what remains.
    - For information, the same arm passes R1's original test frames (shift 0.036, out-of-cloud +2.82). It fails
      the second set's clean out-of-cloud row (+3.30).
    - **H2 passes the third set:** shift 0.037 / 0.037, energy 0.0102 / 0.0078, out-of-cloud +0.92 / +0.26. It
      passes two of the three test sets and misses the second by 0.001.
    - H2 (8.6 ms) therefore stays the fastest configuration that passes R1. The one-pass adapters sit at the
      limits of the shift and out-of-cloud rows, with energy at half its limit.
    - In job a8b, two steps ran in containers that did not yet see files their previous step had written, so it
      was rerun as a8b2. `scripts/modal_app.py` now reloads the volume in every step.
- **Adapters on the prefix as well (job a10, `a10_kp`) made the one-pass model worse.** It was stopped at 50 of 180
  minutes. The dev energy coefficient was 0.033 at step 3,000 and 0.037 at 6,000 and 9,000, with shifts up to 0.12.
  `a8_k1` (expert only) was at 0.023-0.025 at those steps. The learning rate was 2e-4, the default; Gemma's adapters
  may need a lower one.
- **a11 (`a11_ak1`, started 2026-12-17 02:13; `bench/a11_job.sh`): `a8_k1` trained on with augmented frames.**
  - `a8_k1` learned from a cache of clean frames only, and `a8_k1b` failed the third set's perturbed shift row.
  - Here the teacher's samples are computed on each step's frames. Half of the frames are augmented as openpi trains
    pi0.5. The trainer gained this for the one-pass objective (`--targets online --objective endpoint`).
  - Otherwise `a8_k1`'s recipe, from its adapters at lr 1e-4, 110 minutes on a B200.
  - As for `a8_k1b`, the dev offset is folded into the output bias, and the noise scale is picked on dev frames.
  - It is judged on a fourth test set: 8 episodes from each of 16 more unused shards (`data/droid101_test4.npz`).
  - Rule, fixed before any of those frames is scored: the picked arm passes R1 only if it passes every row on both
    subsets of the fourth set, scored once. H2 is scored there to check the set. The first three sets are reported
    for information.
  - **Result (job a11): `a11_ak1b` fails the fourth set, on the clean out-of-cloud row.**
    - Training ran 25,835 steps in 110 minutes: 63 frames/s against `a8_k1`'s 173, because the teacher samples every
      step's frames. The dev energy coefficient ended at 0.0150, where `a8_k1` had ended (0.0151).
    - Dev frames picked `noise=0.98,noisekeep=7` again: out-of-cloud +2.50, against +3.56 unscaled.
    - Fourth set, clean / perturbed: out-of-cloud **+3.11** (point +2.68) / +1.36, largest shift 0.041 / 0.040,
      energy 0.0174 / 0.0125, spread 0.972 / 0.961. Every other row passes.
    - For information, the same arm passes the original test frames. It fails the second set's clean out-of-cloud row
      (+3.18) and the third set's perturbed joint 4 shift (0.054; `a8_k1b` had 0.053). Augmented training did not
      move the row it was meant to fix.
    - **H2 passes the fourth set:** shift 0.049 / 0.036, energy 0.0106 / 0.0085, out-of-cloud +1.11 / +0.32. It
      passes three of the four test sets and misses the second by 0.001.
    - `a11_ak1b` takes 7.92 ms p50 (`bench/ladder.py`, 1,000 calls; vision 2.38, prefix 4.87, denoise 0.55 ms),
      about 0.7 ms less than H2 in other Modal jobs (8.6-8.7 ms).
    - Neither the bias correction (a8b) nor augmented frames (a11) moved the one-pass adapter off R1's limits: it
      fails three of the four test sets, each time by a small margin on a different row.
- **`a1_pool`**: the deployable arm is too narrow (0.88) where the bf16 arm is too wide (1.066). C4's warped 4-step
  schedule and `noise=1.03` were tuned on the original weights. A noise scale (a2: 0.96, fitted on dev frames) fixes
  the bf16 arm's spread but not its energy or shift.
- **Rank 64 is worse than rank 32** at the same learning rate (dev energy coefficient 0.047 against 0.033). Its dev
  error jumped at step 9,000 and never returned to rank 32's level; job a5 retrains rank 32 for longer at half the rate.
- **Longer training helps `a1_pool`'s layout only a little (job a5, `a5_r32`).**
  - 240 minutes at half the rate took the dev energy coefficient from 0.033 to 0.028, flat after step 30,000.
  - With openpi's 10 steps the bf16 arm reaches the energy limit (bound 0.0303 clean, 0.0244 perturbed). It still
    fails out-of-cloud (+4.8 / +5.0) and the perturbed shift (0.060).
  - Under C4's 4-step schedule the energy rises to 0.042 (7.40 ms). That schedule was tuned on the original weights,
    and the velocity objective trains for no sampler in particular.
  - With 10 steps its samples are 4.6% too wide, although the velocity objective has no energy term: fit error
    alone widens them.
- **`a5_pk1`** (pooled tokens and one pass from scratch, old energy loss) is the widest adapter so far: spread 1.165,
  energy 0.054, out-of-cloud +19.5, and the largest shifts (0.073 / 0.098). 6.05 ms.
- **Job a9** starts from `a5_r32`'s adapters and trains them for the deployed sampler with the corrected loss (below):
  one pass (`a9_pk1`, about 5.8 ms) and two passes (`a9_pk2`, about 6.3 ms), energy weight 0.3, 240 minutes each.
  - **Both were stopped at about 85 of 240 minutes** (19:05), on their dev curves:
    - `a9_pk1`: energy coefficient flat at 0.055-0.057 from step 3,000 to 24,000, spread 1.02-1.08, largest shift
      about 0.1.
    - `a9_pk2`: rising from 0.043 to 0.051, spread up to 1.11.
    - Starting from `a5_r32` did no better than `a5_pk1` (0.057). Pooled tokens with one or two trained passes stay
      at about twice R1's limit, even with the corrected loss.
- **`w1` did not learn the policy's distribution.** Its dev energy coefficient stayed at 0.26-0.29 from step 0 to
  step 91,201 while its velocity MSE fell from 0.185 to 0.065, with spread near 1.41. s1 (8 of 18 layers) plateaued at
  0.28-0.31. Removing a third to half of the weights, by depth or by width, costs about ten times R1's limit at this
  data scale (126,624 frames). Adapters on the full model stay within 1.5 times it.
- **Training speed on the B200** (frames per second): `t1d_k1` 207, `a1_k1` 181, `a3_r64` 80, `w1` 67.5. On the
  Slurm RTX, `a1_pool` ran at 32.

**Token layouts for one-pass adapters (job lb_probe, original weights, `schedule=euler1,weights=q1v,kernels=best,depth=skip:1`; `results/ladder_lb_probe.json`).**

| image tokens | p50 ms | p99 ms | vision | prefix | denoise |
|---|---|---|---|---|---|
| all 512 (`a1_k1`'s layout) | 7.84 | 7.95 | 2.37 | 4.79 | 0.54 |
| `patches=letterbox`: 320 content patches through SigLIP and the prefix | 7.15 | 7.39 | 2.53 | 3.81 | 0.52 |
| `tokens=pool2`: 128 pooled tokens (`a5_pk1`'s layout) | 5.79 | 5.96 | 2.38 | 2.67 | 0.53 |
| letterbox under C4's schedule | 8.67 | 9.38 | 2.53 | 3.81 | 2.01 |

- Letterbox frames ran SigLIP on the fast lane's fallback encoder: vision took 2.53 ms despite 37% fewer patches.
- **The Triton SigLIP path now takes letterbox frames** (`_vit_triton(content_rows=True)`, 2026-12-16). Attention runs
  on FA2 there, because `vit_attention` needs a power-of-two length per image. It does not help
  (`results/vit_letterbox_check.json`, `results/ladder_lb2.json`):
  - The vision stage takes 2.69 ms on the Triton path, against 2.64 on vLLM's modules; the full grid takes 2.38.
  - The image tokens differ from vLLM's modules by up to 0.012 rel L2, against 0.0076 on the full grid.
  - Letterbox with pool2 (80 content tokens) runs at 5.85 ms p50, against 5.77 for pool2 alone.
- **SigLIP's time follows its layer count, not its rows:** at these sizes each of its 27 layers costs about 90 us
  whether it holds 320 or 512 rows. Vision (2.4 ms) becomes the largest stage once the prefix is pooled, and only
  fewer SigLIP layers would shorten it.

**SigLIP layers dropped (`vitdrop=A:B`, job vd_probe, original weights, `tokens=pool2,weights=q1v,kernels=best,depth=skip:1,schedule=euler1`; `results/ladder_vd_probe.json`).**

| SigLIP layers | p50 ms | p99 ms | vision | prefix | denoise |
|---|---|---|---|---|---|
| all 27 | 6.01 | 6.15 | 2.48 | 2.68 | 0.54 |
| 21 (`vitdrop=15:21`) | 5.33 | 5.49 | 1.88 | 2.67 | 0.53 |
| 15 (`vitdrop=12:24`) | 4.81 | 4.96 | 1.37 | 2.67 | 0.53 |

- Each dropped SigLIP layer saves about 0.1 ms.
- Run to run, the same pooled one-pass layout measured 5.77-6.01 ms p50 across three jobs (vision 2.38-2.48).
- Untrained, removing any three SigLIP layers moves the actions far more than R1 allows (REPORT.md, "Layer
  removal"). Jobs a7 (`vitdrop=15:21`) and a7b (`12:24`) trained pooled one-pass adapters with the drop.
- **Both were stopped at about half their 240 minutes:**
  - a7: dev energy coefficient 0.089 at step 39,000.
  - a7b: 0.21 at step 24,000.
  - The pooled one-pass adapter without the drop (a5_pk1) was at 0.06. All three trained with the biased energy
    loss above, but a correction of their spread could not close gaps of three to seven times R1's limit.

**l1 on LIBERO (job l1m, 2,000 paired episodes per arm, both arms against a lossless reference rerun on Modal).**

| arm | success | reference | difference | one-sided 95% lower bound (bootstrap) | non-inferior at 2 points |
|---|---|---|---|---|---|
| `l1` (student), bf16, 10 steps, 128 pooled tokens | 94.55% | 96.70% | -2.15 points | -3.05 | no |
| `l1` deployable (C4's schedule, `q1v_l1`, `kernels=best`) | 94.60% | 96.70% | -2.10 points | -3.05 | no |

- The lossless reference rendered with Mesa on Modal succeeds in 96.70% of episodes (Slurm, GPU rendering: 96.85%).
- `l1` is s1's LIBERO twin (`pi05_libero` distilled into 8 of 18 Gemma and expert layers, 10 of 27 SigLIP layers and
  128 pooled tokens, on 2,000 rollouts of the lossless policy). The deployable engine adds nothing to the bf16 arm's loss.
- On DROID frames s1 misses R1's energy limit about tenfold (dev coefficient 0.31), yet its LIBERO twin loses only
  2.1 points of success. LIBERO's success rate is much less sensitive than R1's distribution checks, and a LIBERO
  result does not override R1.

## Side-by-side SigLIP layers (lever `vitpar=A:K`), CPU probes and timing (2026-12-16)

SigLIP layers from A on run in groups of K on the same input, their updates summed (True Depth of LLMs, arXiv
2502.02790). 27 steps become 15 (`3:2`) or 11 (`3:3`). Untrained, on the original weights: squared change in actions
relative to seed noise, DROID-100 frames, 512 image tokens, 10 steps. These rank ideas; they do not predict R1.

| change | mean / median | frames |
|---|---|---|
| `depth=skip:2`, for scale | 0.184 / 0.099 | 15 |
| SigLIP pairs `3:2` | 0.727 / 0.331 (updates computed as whole layers: 1.255 / 0.281) | 15 |
| SigLIP pairs from layer 1; threes `3:3` | 16.6 / 2.1; 27 / 15.6 | 15 |
| SigLIP layers 15-20 dropped; 12-23 dropped (`vitdrop`) | 2.20 / 1.36; 21.4 / 8.4 | 9 |
| SigLIP threes; sixes; twelves, each layer's input corrected from the frame 1/15 s earlier | 0.075 / 0.015; 0.254 / 0.021; 0.426 / 0.038 | 9 |
| SigLIP threes, corrected from a frame 8/15 s earlier | 1.21 / 0.17 | 9 |
| whole prefix 1/15 s old; 8/15 s old | 0.73 / 0.10; 14.8 / 7.4 | 9 |
| Gemma layers in pairs, best variant | 37 / 11 | 15 |
| action expert pairs `5:17` | 0.75 / 0.39 | 15 |

Timing (jobs `vitpar`, RTX PRO 6000; `results/vitpar_check.json`, `results/ladder_vitpar.json`), pooled tokens, one pass:

| rung | vision ms | p50 / p99 ms |
|---|---|---|
| PK1 | 2.38 | 5.74 / 5.87 |
| PK1 + `vitpar=3:2` | 1.92 | 5.37 / 5.65 |
| PK1 + `vitpar=3:3` | 1.83 | 5.22 / 5.37 |
| K1 + `vitpar=3:2` (512 tokens) | 1.91 | 7.54 / 7.74 |

- **No-go for training with pairs.** The rule fixed beforehand was 125 us or less per pair; a pair takes about 138 (two
  layers one after the other: 176). The saving, 0.37-0.46 ms, is what `vitdrop=15:21` gives without new kernels.
- Gemma layers cannot be paired without training.
- Grouping is nearly free in actions when each layer's input is corrected from a recent frame. That needs the GPU to work
  between calls, so it belongs to the "prepared" results only.

## What limits the prefix's GEMMs at 176 rows (2026-12-16)

Jobs `w4a8`, `prefetch`, `nv4`; `bench/w4a8_bench.py`, `bench/prefix_prefetch.py`; us per call inside a CUDA graph over
streaming weight copies, activations already quantised.

| kernel | `gate_up` | `down` | note |
|---|---|---|---|
| FP8, CUTLASS (the lane's choice), 176 rows | 67.0 | 35.8 | |
| FP8, cuBLAS, 176 rows | 59.4 | 63.8 | in the lane no gain: prefix 2.71 against 2.67-2.74 ms |
| FP8, Triton with 64-row tiles and split-K (`ops/w4a8.fp8_gemm`), 176 rows | 69.8 | 37.5 | best of 54 and 133 tiles |
| FP8, CUTLASS, 192 rows, weights in DRAM / already in L2 | 63.8 / 63.6 | 36.1 / 36.9 | |
| 4-bit weights, 8-bit activations (`lin4`, `ops/w4a8.py`), 192 rows | 59.8 | 47.0 | weight error 0.090 (NVFP4 0.088-0.094) |

- **The FP8 GEMMs are limited by arithmetic, not by memory:** they take the same time with their weights already in L2.
  So smaller weights alone do not help (`lin4`), and neither does prefetching: a side stream that reads each layer's MLP
  weights while its attention runs gave 2.74 ms at best against 2.67-2.74, and up to 6.3 ms with too few CTAs. Neither is
  in the engine.
- **4-bit arithmetic does help, less than the kernel timings suggest.** In the real lane (PK1 layout, prefix stage): FP8
  2.80 ms; NVFP4 `gate_up` with FP8 `down` 2.83; NVFP4 for both with QuACK 3.31, with split-K 4 on `down`
  (`PI05_NVFP4_SPLITK=4:PARALLEL`) **2.59**. The kernel timings left out quantising the activations, which takes several
  kernels per GEMM here. These artifacts (`q2ra`, `q3ra`) fail R1 untrained, and their SigLIP runs on vLLM's kernels
  (4.5-5.0 ms of vision), so only the prefix column is comparable.

**FP8 for the prefix's qkv projections (artifact `q1p`, job `q1p`) fails R1 on the frozen model.** H2 with it, 512 test
frames and their perturbations (limits: shift 0.05, energy mean 0.03, out-of-cloud +3, spread 0.95-1.05):

| arm | largest shift | energy mean | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|
| H2 with `weights=q1p`, clean / perturbed | **0.133** / **0.130** | 0.0197 / 0.0182 | **+5.72** / **+4.34** | 0.971 / 0.955 | fail |

| rung (job `q1p`) | prefix ms | p50 / p99 ms | p50 / p99 at 15 Hz |
|---|---|---|---|
| H2 | 4.82 | 9.00 / 9.27 | 9.18 / 9.38 |
| H2 with `q1p` | 4.74 | 8.68 / 9.07 | 9.20 / 9.51 |
| PK1 | 2.77 | 5.86 / 6.04 | 6.26 / 6.55 |
| PK1 with `q1p` | 2.55 | 5.71 / 5.91 | 5.97 / 6.44 |

- The error is mostly a shift of the mean, so adapters trained with these projections quantised could absorb it. It would
  save 0.15-0.2 ms with pooled tokens, little with all 512.
- **Calls paced at 15 Hz are 0.2-0.5 ms slower than back-to-back calls** (`bench/ladder.py --pace-hz 15`). All other
  latencies in this report are back to back.

## Fewer full Gemma layers, more tokens, and a B200 (2026-12-16)

**K/V-only Gemma layers (`depth=kv:A.B.C`, job `kvonly`, `results/ladder_kvonly.json`).** Pooled tokens, one pass,
`q1p`, original weights: speed only, these layouts need training. `kv:16` equals `skip:1` exactly on the GPU.

| full Gemma layers | SigLIP layers dropped | vision / prefix / expert ms | p50 / p99 ms |
|---|---|---|---|
| 16 (`skip:1`) | 0 | 2.50 / 2.57 / 0.54 | 5.77 / 5.91 |
| 13 | 0 | 2.41 / 2.04 / 0.53 | 5.33 / 5.48 |
| 9 | 0 | 2.40 / 1.49 / 0.52 | 4.70 / 4.83 |
| 7 | 0 | 2.40 / 1.21 / 0.52 | 4.30 / 4.45 |
| 9 | 6 | 1.89 / 1.48 / 0.52 | 4.08 / 4.21 |
| 7 | 12 | 1.38 / 1.21 / 0.52 | 3.29 / 3.44 |

- Untrained, the change is large with many layers reduced (`bench/kvonly_probe.py`, CPU). With 7 full layers, reducing
  a layer to K/V does about half the damage of removing it from both towers, as `s1` does (12 frames: 3.9 against 8.1).
- That probe's scores depend on its frames: the first 8 dev frames have almost no gripper variance, which inflates them
  up to 15 times. Compare arms only on the same frames.

**Prefix time against rows (`bench/rows_sweep.py`, real lane, `q1v`, 48 text rows included):**

| rows | 128 | 176 | 192 | 208 | 240 | 256 | 272 | 384 |
|---|---|---|---|---|---|---|---|---|
| prefix ms, faster of CUTLASS and cuBLAS `gate_up` | 2.47 | 2.65 | 2.77 | 3.08 | 2.98 | 2.98 | 3.84 | 3.91 |

**Token layouts (`bench/layout_probe.py`, CPU, original weights untrained, 24 dev frames x 16 samples, the trainer's
energy coefficient; weighted = log(patches per token) added to the attention logits):**

| image cells, padding cells | image tokens | energy | energy, weighted |
|---|---|---|---|
| `pool2` (2x2 over the whole grid) | 128 | 0.188 | 0.117 |
| 2x2, 1x4 (aligned with the letterbox) | 128 | 0.184 | 0.116 |
| 2x2, 3x4 | 96 | 0.306 | 0.216 |
| 2x2, none | 80 | 0.338 | - |
| 2x2, 1x2 | 176 | **0.118** | **0.088** |
| 1x2, 1x4 | 208 | 0.149 | - |
| 2x2, all padding patches | 272 | **0.059** | **0.038** |
| 2x1, 1x4 | 208 | 0.144 | 0.093 |
| exterior 1x1, wrist 2x2, 3x8 | 208 | 0.307 | 0.278 |
| exterior 2x2, wrist 1x1, 3x8 | 208 | 0.309 | - |
| 1x1, 3x4 | 336 | 0.228 | - |

- **Padding tokens matter more than image detail.** Full image resolution with 8 padding tokens per camera is worse than
  2x2 pooling with 24. Weighting removes part of the loss, so part of it is lost attention mass.
- The next pooled adapter to try is 2x2 image cells with 1x2 padding cells: 224 rows, about 0.3 ms over `pool2`.
  This ranks untrained layouts; training may change the order.

**`p1` was stopped at step 18,000.** It continued `a5_pk1` with the corrected energy loss and weight averaging. Its dev energy
went from 0.056 to 0.062-0.065 and never improved. Trained, all 512 tokens with one pass reach 0.016 on dev (`a8_k1`),
pooled tokens with several passes 0.028 (`a5_r32`), and both together 0.056.

**B200, for reference (`bench/b200_latency.sh`; tile tables tuned on the RTX PRO 6000):**

| | H2 | K1 | PK1 | S1K1 (`s1`, fails R1) |
|---|---|---|---|---|
| p50 / p99 ms, back to back | 6.58 / 6.65 | 5.57 / 5.64 | 4.53 / 4.58 | 1.91 / 1.95 |
| p50 / p99 ms, 15 Hz | 6.72 / 7.04 | 5.78 / 6.02 | 4.70 / 5.01 | 2.03 / 2.10 |

## The prepared track: Gemma on the frame before the newest one (2026-12-16)

**What it is.** The GPU may work on the 15 Hz frames between calls. The full SigLIP and Gemma run there, on the frame 1/15 s
before the newest one. A call then runs only what depends on the newest frame. **Gemma never sees the newest frame**, so
these results are kept apart from every other latency in this report.

**How much an old prefix costs (`bench/stale_probe.py`, original weights, 10 steps, DROID-100).** Energy coefficient, for
scale against R1's cap of 0.03. On time, 40 frames; the late rows use 72 frames, where `stale` scores 0.039 / 0.101:

| computed on the newest frame | 1/15 s old | 2/15 s old |
|---|---|---|
| nothing (`stale`) | 0.051 | 0.109 |
| the prompt's rows | 0.039 | 0.079 |
| image-token change added to every layer's stored input | 0.050 | 0.108 |
| a linear map of that change per layer, fitted on other episodes | 0.047 | 0.109 |
| Gemma layers 0-8, then their change added to the rest | 0.039 | 0.086 |
| SigLIP in threes from the old frame's inputs, full Gemma | 0.015 | 0.032 |
| nothing, chunk read one (two) steps late, 72 frames | **0.024** | **0.050** |

- Reading the old chunk late removes most of the error for free: the chunk was planned one step earlier.
- Corrections that look at each token alone hardly help. Extrapolating from two earlier frames is worse.

**The same without any trained network on R1's dev frames (512 + 768 perturbed, job `stale_r1`, PyTorch):**

| arm | clean: shift / energy / out-of-cloud | perturbed | R1 |
|---|---|---|---|
| one pass (`a8_k1`) on the newest frame | 0.041 / 0.0145 / +3.48 | 0.038 / 0.0101 / +2.24 | fail (out-of-cloud) |
| one pass, old frame, read late | 0.082 / 0.0433 / +6.81 | 0.089 / 0.0375 / +5.55 | fail |
| 10 steps, old frame, read late | 0.072 / 0.0310 / +3.16 | 0.099 / 0.0303 / +3.52 | fail |

**The network (`pi05_train/bridge.py`, trainer `pi05_train/train_bridge.py`, engine `pi05_vllm/prepared.py`).** On a call, a
trained copy of SigLIP's first 8 layers reads the newest images. A 4-layer network (width 1024, 128 cells and a state token)
compares them with the old frame and corrects the stored K/V of the image rows in all 18 layers. The expert runs once.

Latency of a call on the RTX PRO 6000 (`bench/prepared_bench.py`, random network weights, kernels not tuned for it):

| expert weights | SigLIP copy / network / expert ms | p50 / p99 | p50 / p99 at 15 Hz | work between calls |
|---|---|---|---|---|
| `q1v` | 0.90 / 0.64 / 0.55 | **2.09 / 2.29** | **2.28 / 2.48** | 8.3 ms |
| bf16 | 0.90 / 0.65 / 0.96 | 2.63 / 2.72 | 2.77 / 3.06 | 11.8 ms |

With tiles tuned for 128 rows (`bench/bridge_tune.py`), the SigLIP copy in FP8, and the `q1v` expert (random network weights):

| network | p50 / p99 | p50 / p99 at 15 Hz |
|---|---|---|
| as above (state token, 129 rows) | 1.91 / 1.98 | 2.07 / 2.32 |
| state added to every cell (128 rows, Triton attention) | **1.69 / 1.72** | **1.78 / 2.05** |
| the same, SigLIP copy in bf16 | 1.80 / 1.81 | 1.96 / 2.20 |
| 128 rows, network of 8 layers | 1.91 / 1.97 | 2.09 / 2.45 |
| 128 rows, 12 SigLIP layers, network of 6 | 2.14 / 2.24 | 2.34 / 2.57 |
| 128 rows, 14 SigLIP layers | 2.20 / 2.23 | 2.40 / 2.73 |
| 128 rows, 2 expert passes | 2.22 / 2.30 | 2.37 / 2.75 |

These are speeds only: no network in this table is trained.

- With a zero network, 16 of 16 calls equal the normal lane on the old frame bit for bit. With random outputs that move the
  actions by 22%, the bf16 engine differs from PyTorch by 1.7%.
- No network has passed R1 yet.

**`b1`, the first trained network, levelled off.** Trained on the action loss alone, one pass, all 18 layers corrected. Dev
energy (128 clean frames) was 0.0407 at the start and 0.0346-0.0351 from step 5,000 to 15,000. With the newest frame hidden from
the network it was 0.0365-0.0371, so the newest frame was worth only 0.002. Stopped after about 35 of 120 minutes, without an R1 run.

**Why (`bench/bridge_oracle.py`, 96 clean dev frames).** Parts of the old K/V replaced by the true K/V of the newest frame;
energy, original expert with 10 steps, or the one-pass expert of `a8_k1`. "Late" reads the chunk one step late:

| K/V the expert reads | 10 steps, on time | 10 steps, late | one pass, on time | one pass, late |
|---|---|---|---|---|
| all old | 0.041 | 0.024 | 0.052 | 0.037 |
| image rows exact | 0.019 | 0.013 | 0.031 | 0.026 |
| image rows 70% corrected | 0.025 | 0.014 | 0.036 | 0.028 |
| newest state in the prompt, old images | 0.024 | 0.019 | 0.038 | 0.033 |
| newest state in the prompt, image rows exact | **0.007** | 0.010 | 0.021 | 0.025 |
| image rows exact in layers 0-5 / 6-11 / 12-17 only | - | - | 0.052 / 0.050 / 0.033 | 0.036 / 0.035 / 0.027 |
| image rows + a wrong change of 10% / 30% of the variance | - | - | 0.033 / 0.041 | 0.028 / 0.036 |
| all new | reference | - | 0.015 | 0.029 |

- The robot's state, written in the prompt, matters as much as the images. `b1` never corrected those rows.
- Gemma layers 12-17 carry nearly all of the gain from the image rows.
- A correction with 30% of the variance wrong is worth nothing, so the network needs to be trained on the K/V directly.
- One pass read late cannot get below 0.025 here even with exact K/V; its expert was not trained for late reading.

**Predicting the state costs no latency.** Continuing the last motion (`openpi_compat.predict_state`) puts the prompt's state 0.25
bins off on average, against 0.94 for the old state; 98% of the values are within one bin (76 frames of DROID-100, 8 values
each). The prompt prepared between calls can hold that state. `scripts/fetch_droid_hist.py` fetches the states it needs.

On R1's 628 dev frames the prediction is 0.27 bins off, against 1.04.

**`b2`** combines these: predicted state in the prepared prompt, layers 12-17 corrected, K/V error in the loss, two passes.

- Latency (random network weights, `q1v` expert): **2.15 / 2.17 ms** p50 / p99 back to back, 2.29 / 2.66 at 15 Hz. 16 of 16 calls
  with a zero network equal the normal lane bit for bit.
- Starting point (job `b2_start`, about 190 steps): dev energy 0.035 from `a8_k1`'s one-pass adapter, 0.041 from the original
  expert. `b2` starts from `a8_k1`'s adapter (job `b2`, submitted 19:54).

**`b2` fails R1, and it hardly uses the newest frame.** 34,900 steps in 120 minutes on a B200. Dev energy fell from 0.064 to 0.0215
(0.0251 with the newest frame hidden from the network) and was flat from about step 15,000. The corrected layers still had **97% of
the K/V change left over** (98% in layer 12, 95% in layer 17). So most of the gain over `b1` comes from the predicted state, the
second pass and the expert's training, not from the correction network.

R1 on dev (512 clean + 768 perturbed frames, PyTorch; upper bounds; limits 0.05 / 0.03 / 0.15 / +3):

| arm | frames | shift | energy mean / p95 | out-of-cloud | spread | fails |
|---|---|---|---|---|---|---|
| `b2` | clean | 0.049 | 0.0248 / 0.086 | +3.78 | 1.02 | out-of-cloud |
| `b2`, both frames perturbed alike | perturbed | 0.055 | 0.0235 / 0.085 | +3.86 | 0.99 | shift, out-of-cloud |
| **`b2`, only the newest frame perturbed ("news")** | perturbed | **0.126** | **0.0736 / 0.321** | **+5.93** | 0.91 | all but the gripper |
| `b2`, starting noise x 0.98 (gripper's kept) | clean / perturbed | 0.052 / 0.055 | 0.0252 / 0.0239 | +2.88 / +3.16 | 1.00 / 0.97 | shift / shift, out-of-cloud |
| `b2`, starting noise x 0.96 (gripper's kept) | clean / perturbed | 0.054 / 0.062 | 0.0257 / 0.0245 | +2.11 / +2.33 | 0.98 / 0.95 | shift / shift, spread |

- On the standard arms `b2` is at R1's limits, but those arms barely test the newest frame: 1/15 s changes little. The news arm does,
  and fails. Passing the standard arms alone would mean "a policy on images 67 ms old with the newest joint state".

**Why (`bench/bridge_fit.py`, job `b_fit`): matching Gemma's K/V is the wrong target.** The network alone, trained 35 minutes on the
newest frame's true K/V, without the action loss. All variants saw the same batches. "Left over" is the share of the K/V change
still missing in layers 12-17. Energy is the original expert's, 10 steps read late, on 128 clean dev frames and 96 with only the
newest frame perturbed ("news"); its absolute values do not compare with R1's.

| network | left over, clean / news | with changed training frames | energy clean | energy news | energy news, changed training frames |
|---|---|---|---|---|---|
| no correction | 1 / 1 | | 0.0245 | 0.124 | |
| `b2`'s network, SigLIP copy frozen | 0.92 / 0.92 | 0.90 / 0.85 | 0.0240 | 0.120 | 0.113 |
| **`b2`'s network as trained in `b2`** | 0.91 / 0.92 | 0.88 / 0.83 | **0.0246** | 0.121 | **0.113** |
| input after 26 SigLIP layers instead of 8 | 0.81 / 0.82 | 0.80 / 0.76 | 0.0228 | 0.109 | 0.100 |
| the same, 12 blocks instead of 4 | 0.81 / 0.82 | 0.79 / 0.75 | 0.0232 | 0.110 | 0.101 |
| the same, 4 blocks on single patches instead of 2x2 cells | 0.74 / 0.75 | 0.74 / 0.70 | 0.0226 | 0.107 | 0.094 |
| Gemma's true input of layer 12 (not available on a call) | 0.46 / 0.44 | 0.46 / 0.42 | 0.0205 | 0.087 | 0.083 |
| the exact K/V of layers 12-17 | 0 / 0 | | 0.0174 | 0.057 | |

- It is not a bug: on 64 fixed pairs the same network gets to 0.15. It is not randomness either: a change of one pixel level causes
  about 3% of the K/V change (median, clean frames).
- What helps is more SigLIP layers and finer tokens, not depth. Both cost more time than a 2.5 ms call has: 26 SigLIP layers alone take
  about 2.3 ms. Even from Gemma's own layer-12 input the network leaves 46%. A likely reason is its width: 1,024 numbers per cell
  have to give 4 patches x 512 K/V values in each of 6 layers.
- The correction that fits in the time gains nothing in the actions on clean frames. Exact K/V in these layers would gain 0.007, and
  on news frames would still leave 0.057, because the prompt rows and layers 0-11 stay old.

**Sudden changes go to the full model instead (2026-12-17; `pi05_vllm/change.py`, `PreparedLane.call_or_full`).** One number per
camera, the mean absolute Laplacian (how sharp the image is), is compared with the earlier frame's. Above a limit the call runs H2
on the newest frame. `bench/fallback_probe.py` compared this check with others on `b2`'s dev samples: mean pixel difference and
per-patch brightness miss blur, which causes most of the large errors. The limits were chosen on these dev frames.

R1 on dev **as the engine serves it** (FP8, tuned kernels, real H2 fallback; `scripts/r1_sample_prepared.py`, job `b_engine_r1`):

| `b2` in the engine | frames | sent to H2 | shift | energy mean / p95 | out-of-cloud | R1 |
|---|---|---|---|---|---|---|
| no fallback | clean | 0 | 0.049 | 0.0271 / 0.094 | +3.86 | fail |
| | both frames perturbed alike | 0 | 0.053 | 0.0248 / 0.088 | +4.07 | fail |
| | only the newest perturbed | 0 | 0.127 | 0.0739 / 0.330 | +6.09 | fail |
| limit 0.08 | clean | 2.1% | 0.049 | 0.0254 / 0.091 | +3.43 | fail (out-of-cloud) |
| | both frames perturbed alike | 2.3% | 0.052 | 0.0192 / 0.068 | +2.50 | fail (shift) |
| | only the newest perturbed | 85% | 0.044 | 0.0130 / 0.050 | +1.16 | pass |
| limit 0.05 | clean | 5.5% | 0.049 | 0.0247 / 0.087 | **+3.24** | fail (out-of-cloud) |
| | both frames perturbed alike | 6.0% | 0.049 | 0.0187 / 0.068 | +2.39 | pass |
| | only the newest perturbed | 87% | 0.045 | 0.0127 / 0.050 | +1.11 | pass |
| H2 on every frame | clean / perturbed | 100% | 0.047 / 0.043 | 0.0111 / 0.0089 | +1.29 / +0.65 | pass |

- The engine costs little against the PyTorch arms above (clean energy 0.0271 against 0.0248, out-of-cloud +3.86 against +3.78).
- The check does not see a change that keeps the image equally sharp, such as an object that jumps. R1's perturbations change the
  whole image, so the "only the newest" arm says nothing about that case.

Latency with `b2`'s trained weights beside H2 (`bench/fallback_job.sh`, 500 calls back to back, 200 at 15 Hz):

| call | p50 / p99 | p50 / p99 at 15 Hz |
|---|---|---|
| normal, with the check running | **2.22 / 2.33** | **2.42 / 2.60** |
| sent to H2 (the fast call, then H2) | 10.8 / 11.0 | 11.5 / 11.7 |

- The check takes about 0.2 ms on the CPU while the GPU already computes the call, and adds nothing measurable.
- With 2-5% of the calls sent to H2 the p99 over all calls is H2's 11-12 ms; only the median is at 2.2-2.4 ms.
- H2's actions are bit-identical with the prepared policy loaded beside it (16 of 16 frames).

**`b3` fails R1 too (`bench/b3_job.sh`, 2026-12-17, 120 minutes on a B200).** The same network and latency, trained on the actions
alone from `b2`'s weights. Half of the newest frames were changed (exposure, contrast, noise, shift, a covered patch), with the
original model's actions on the changed images as targets. 30% of the earlier frames came from 4 steps back. Dev energy went from 0.0215
to 0.0228 on clean frames, and from 0.109 to 0.088 on frames where only the newest was perturbed, flat from step 5,000 on.

| arm (R1 on dev, PyTorch, no fallback) | frames | shift | energy mean / p95 | out-of-cloud | spread | fails |
|---|---|---|---|---|---|---|
| `b3` | clean | 0.051 | 0.0258 / 0.080 | +4.42 | 1.03 | shift, out-of-cloud |
| `b3`, both frames perturbed alike | perturbed | 0.045 | 0.0244 / 0.080 | +4.02 | 0.98 | out-of-cloud |
| `b3`, only the newest frame perturbed | perturbed | 0.078 | 0.0562 / 0.217 | +8.30 | 0.98 | shift, energy, out-of-cloud |

It uses the newest frame more than `b2` (0.0562 against 0.0736) and pays for it on clean frames. The correction network is too small for the
job, as `bridge_fit.py` said. The bridge design ends here; the difference policy below replaces it.

## The difference policy: finished actions moved by a small model (2026-12-17)

**What it is (a second kind of prepared result).** Between calls the original model runs all 10 steps on the frame 1/15 s before the
newest one, from noise drawn in advance and with the predicted state in its prompt: `x_old`, read one step late. A cheaper complete
policy S runs one expert pass on that frame too. On a call only S runs, on the whole newest frame (SigLIP, Gemma, expert):

    x = x_old + S(newest) - S(earlier),   S(f) = x_t - t v_S(x_t, t, f),   x_t = (1 - t) x_old + t noise

What S gets wrong on both frames cancels. An unchanged frame still moves the actions a little, since S reads the same action one row apart
on the two frames (an earlier version of this section said it would not). **The original model does not
see the newest frame; S does.** A call costs what S costs with one pass: about 5.7 ms for `a1_pool`'s layout, 2.5 ms for `s1`'s.

**Untrained, existing checkpoints (`bench/warm_probe.py`, `bench/diff_probe.py`; 128 clean dev frames and 72 with only the newest frame
perturbed, "news"; energy coefficient, not R1's bound):**

| correction | clean | news |
|---|---|---|
| none (`x_old`) | 0.023 | 0.129 |
| `b2`, trained (the bridge design above) | 0.022 | 0.115 |
| `b2`'s corrected K/V read by the original expert, t = 0.6 | 0.024 | 0.127 |
| S = `s1`, t = 0.3 | 0.022 | 0.115 |
| S = `s1`, t = 0.7 | 0.032 | 0.114 |
| S = `a1_pool`, t = 0.7 | **0.011** | **0.044** |
| S = the original model with pooled tokens, t = 0.7 | 0.030 | 0.120 |
| S = the original model, t = 0.7 (about 8 ms) | 0.0046 | 0.026 |
| `a1_pool` alone, one pass / 10 steps | 0.205 / 0.034 | 0.226 / 0.025 |

**R1 on dev, S = `a1_pool`, t = 0.7, untrained for this (PyTorch, `scripts/r1_sample_diff.py`, job `b_diff_r1`).** The rows with a
fallback are simulated from saved samples of H2 (change limit 0.05):

| frames | fallback | shift | energy mean / p95 | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|---|
| clean | none | 0.054 | 0.0145 / 0.054 | +2.11 | 1.00 | fail (shift) |
| both frames perturbed alike | none | 0.053 | 0.0164 / 0.064 | +2.83 | 0.97 | fail (shift) |
| only the newest perturbed | none | 0.080 | 0.0348 / 0.144 | +3.34 | 0.94 | fail |
| clean | 5.5% to H2 | 0.053 | 0.0135 / 0.049 | +1.71 | 0.99 | fail (shift) |
| both frames perturbed alike | 6.0% to H2 | 0.051 | 0.0138 / 0.051 | +1.40 | 0.97 | fail (shift) |
| only the newest perturbed | 87% to H2 | 0.044 | 0.0105 / 0.040 | +0.76 | 0.96 | pass |

**`f1`: `s1` trained for this job fails R1 (`pi05_train/train_diff.py`, `bench/f1_job.sh`, 2026-12-17).** Every weight, loss on the
corrected actions, gradients through both frames, 13,031 steps in 120 minutes on a B200. Dev energy went from 0.030 to 0.0206 by step
2,000 and stayed at 0.020; on frames where only the newest was perturbed it went from 0.114 to 0.101.

| arm (R1 on dev, PyTorch) | to H2 (simulated) | shift | energy mean / p95 | out-of-cloud | spread | fails |
|---|---|---|---|---|---|---|
| clean | none | 0.050 | 0.0268 / 0.109 | +7.06 | 1.04 | shift, out-of-cloud, spread |
| both frames perturbed alike | none | 0.079 | 0.0273 / 0.082 | +5.91 | 1.00 | shift, out-of-cloud |
| only the newest perturbed | none | 0.124 | 0.0740 / 0.302 | +9.75 | 0.94 | all but the gripper rows |
| clean | 5.5% | 0.038 | 0.0241 / 0.078 | +6.44 | 1.04 | out-of-cloud |
| both frames perturbed alike | 6.0% | 0.076 | 0.0225 / 0.071 | +4.57 | 1.00 | shift, out-of-cloud |

`s1` cannot see enough of the change: it removes 11% of the training loss that the earlier frame's actions leave (8% in the first 3,000 steps, 15% in the
last 3,000). `a1_pool`, untrained for this, scores better on every row except the shift on clean frames. The run cost $27, of which about $6 was a machine that took 49 minutes
to load the data; `--load-limit` now ends such a run.

**`f2`: training every weight of `a1_pool` the same way made it worse; stopped after 15 minutes of training.** Lr 2.5e-5, 16 frames a
step. Dev energy went from 0.0104 to 0.0157 in 1,000 steps, and from 0.0465 to 0.0902 on frames where only the newest was perturbed, while
the training loss rose. `a1_pool` itself was trained with rank-32 adapters. `train_diff.py --rank` now does that (`bench/f3_job.sh`).

**A cheaper call by reusing layers across frames (`pi05_train/reuse.py`, `bench/reuse_probe.py`; untrained `a1_pool`).** S runs in full
on the earlier frame between calls and stores what each layer added to its rows. On a call only some layers run on the newest frame, and
each skipped one adds its stored amount again; skipped Gemma layers still project K/V. An unchanged frame gives S's own prefix exactly.
128 clean frames, 72 with only the newest perturbed; ms are estimates from measured stages, not timings:

| layers that run on a call | est. ms | clean | news |
|---|---|---|---|
| all (27 SigLIP, 16 Gemma) | 5.8 | **0.0112** | **0.0444** |
| first 14 SigLIP, all Gemma | 4.7 | 0.0182 | 0.1067 |
| every 2nd SigLIP, all Gemma | 4.7 | 0.0208 | 0.1138 |
| all SigLIP, every 2nd Gemma | 4.5 | 0.0229 | 0.1171 |
| every 2nd of both | 3.4 | 0.0258 | 0.1289 |
| every 3rd of both | 2.7 | 0.0268 | 0.1335 |
| every 2nd of both, skipped layers removed instead of reused | 3.4 | 0.3729 | 0.3972 |
| nothing (the earlier frame's actions) | - | 0.0234 | 0.1287 |

Untrained, skipping half of either tower already loses most of what S sees of the change. But training would start at 0.026, not at 0.37
as it does when layers are removed.

**20-minute trials with rank-32 adapters (`bench/f3_job.sh`, lr 5e-5, RTX PRO 6000, 14 frames/s).** Dev energy, 128 clean frames and 72 news:

| run | layers on a call | est. ms | clean, before -> after | news, before -> after |
|---|---|---|---|---|
| `f3_start` (1,047 steps) | all | 5.8 | 0.0105 -> 0.0116 | 0.0467 -> 0.0445 |
| `f4_start` (993 steps) | every 2nd of both | 3.4 | 0.0247 -> **0.0193** | 0.1199 -> 0.1119 |

**`f3_start` is the first prepared arm that passes every row of R1 on dev with the fallback** (PyTorch; the H2 fallback is simulated from
H2's saved samples; change limit 0.08, chosen earlier for `b2`):

| frames | to H2 | shift | energy mean / p95 | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|---|
| clean | none | 0.050 | 0.0139 / 0.058 | +2.02 | 1.00 | pass |
| both frames perturbed alike | none | 0.042 | 0.0163 / 0.075 | +3.20 | 0.98 | fail (out-of-cloud) |
| only the newest perturbed | none | 0.064 | 0.0305 / 0.123 | +3.66 | 0.97 | fail |
| clean | 2.1% | 0.050 | 0.0134 / 0.057 | +1.72 | 1.00 | pass |
| both frames perturbed alike | 2.3% | 0.041 | 0.0140 / 0.054 | +1.88 | 0.98 | pass |
| only the newest perturbed | 84.5% | 0.038 | 0.0104 / 0.039 | +0.80 | 0.96 | pass |

The clean shift (joint 4, +0.028) sits on its limit: with the change limit at 0.05 it is 0.049, at 0.04 it is 0.054 and fails. So this is
a narrow pass on dev, not yet a result. Two longer runs on the RTX followed, both with half of the changed newest frames changing the earlier
frame alike (`--aug-both 0.5`): `f3` (120 minutes), which passes on dev, and `f4` (every 2nd layer, 150 minutes, lr 2e-4), which fails; below.

**The engine path works (`pi05_vllm/difference.py`, job `b_diff_bench`, RTX PRO 6000).** Two engines in one process, the second with its
own K/V stash and the schedule `once070`; no new kernels. `bench/diff_bench.py`, 16 dev frames, then 500 calls (200 at 15 Hz):

| S | vision / prefix / expert ms | call p50 / p99 | at 15 Hz | work between calls | against PyTorch, mean / max | S's effect on the actions |
|---|---|---|---|---|---|---|
| `s1` | 1.01 / 1.25 / 0.25 | **2.47 / 2.51** | 2.77 / 2.94 | 23 ms | 1.9% / 5.3% | 8.4% |
| `a1_pool` | 2.40 / 2.78 / 0.52 | 5.78 / 5.91 | 6.05 / 6.23 | 26 ms | 2.8% / 8.9% | 9.0% |

These are speeds with weights that do not pass R1. The change check and the fallback to H2 are not in these times.

**`f3` (6,472 steps, 2 hours on the RTX, $8) passes R1 on dev with the fallback, with more margin than `f3_start`** (PyTorch, fallback
simulated; limit 0.08). Dev energy 0.0105 -> 0.0096, news 0.0467 -> 0.0421.

| frames | to H2 | shift | energy mean / p95 | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|---|
| clean | none | 0.044 | 0.0115 / 0.047 | +2.61 | 1.02 | pass |
| both frames perturbed alike | none | 0.032 | 0.0144 / 0.058 | +3.74 | 1.00 | fail (out-of-cloud) |
| only the newest perturbed | none | 0.049 | 0.0264 / 0.110 | +4.22 | 0.98 | fail (out-of-cloud) |
| clean | 2.1% | 0.045 | 0.0112 / 0.046 | +2.32 | 1.01 | pass |
| both frames perturbed alike | 2.3% | 0.030 | 0.0120 / 0.044 | +2.50 | 1.00 | pass |
| only the newest perturbed | 84.5% | 0.038 | 0.0098 / 0.038 | +0.98 | 0.97 | pass |

It also passes with the limit at 0.05 and at 0.04. The fallback model hardly matters: H2, H2 with the head `a13_h` and the original model give
the same numbers within 0.002, because the shift comes from the frames that do not fall back.

**`f3` in the engine, on dev (job `e_f3`, every sample from the real lanes, fallback to the real H2): it passes R1 at both limits.**

| frames | limit | to H2 | shift | energy mean / p95 | out-of-cloud | spread |
|---|---|---|---|---|---|---|
| clean | 0.08 | 2.1% | 0.035 | 0.0125 / 0.050 | +2.41 | 1.01 |
| both frames perturbed alike | 0.08 | 2.3% | 0.033 | 0.0134 / 0.044 | +2.71 | 1.00 |
| only the newest perturbed | 0.08 | 84.5% | 0.037 | 0.0100 / 0.039 | +1.03 | 0.97 |
| clean | 0.05 | 5.5% | 0.034 | 0.0122 / 0.049 | +2.29 | 1.01 |
| both frames perturbed alike | 0.05 | 6.0% | 0.032 | 0.0120 / 0.040 | +2.47 | 1.00 |
| only the newest perturbed | 0.05 | 86.8% | 0.039 | 0.0100 / 0.039 | +1.01 | 0.97 |

Without the fallback it fails on out-of-cloud when both frames changed (+3.89). A call at 15 Hz with the change check takes 5.63 / 5.89 ms p50 /
p99, one that falls back 14.1 / 14.5 ms, the work between calls 26 ms (with `PI05_VIT_FC2_PAD=1`).

**On held-out frames `f3` fails R1 (job `e_f3_test3`, frame set `test3`, scored once, limit 0.05 chosen on dev beforehand).**

| frames | to H2 | shift | energy mean / p95 | out-of-cloud | spread | R1 |
|---|---|---|---|---|---|---|
| clean | 6.4% | 0.034 | 0.0112 / 0.041 | +1.84 | 1.00 | pass |
| both frames perturbed alike | - | **0.063 (gripper)** | 0.0114 / 0.047 | +1.51 | 0.99 | **fail (shift)** |
| only the newest perturbed | - | 0.042 | 0.0097 / 0.035 | +0.70 | 0.97 | pass |

The gripper is closed or opened a little off in lastingly changed images; dev did not show it for `f3` (0.032), but showed it for the derivative policy
(0.085). H2 alone passes on the same frames (0.037). `f3` is therefore not a result.

**`f4` (every 2nd layer of each tower on the newest frame, 8,636 steps, $13) fails R1.** Dev energy stalled at 0.017. Clean: energy 0.0226,
out-of-cloud +5.23, spread 1.05; with the fallback at 0.08: +4.79. Both changed: shift 0.065, out-of-cloud +3.50 with the fallback.

**Engine with the change check and the fallback (`DifferenceLane.call_or_full`, `bench/diff_engine_job.sh`, `f3_start`'s weights):** the check
runs on the CPU during the GPU's work and adds nothing: 5.75 / 5.87 ms p50/p99 with it, 5.74 / 5.90 without. A call that falls back pays for
both models: 14.4 ms.

**Why the 2.5 ms model fails (`f1`, dev samples, CPU).** Not a wrong mean per frame: taking each frame's mean offset away (an oracle) only
lowers the out-of-cloud excess from +7.05 to +6.17. It is noise per sample, in the frames where the original model is nearly certain (+14.2
points in the quarter of frames with the narrowest spread, +1.7 in the widest). Averaging the correction over several noises removes most
of it (x_old approximated by `stale10`, whose prompt holds the old state instead of the predicted one):

| correction averaged over | clean: shift / energy / out-of-cloud | both changed |
|---|---|---|
| 1 noise (as trained) | 0.050 / 0.0268 / +7.05 | 0.080 / 0.0271 / +5.87 |
| 8 noises | 0.050 / 0.0280 / +3.78 | 0.080 / 0.0277 / +4.02 |
| 8 noises, 80% of it, limit 0.08 | 0.050 / 0.0249 / +3.01 | 0.078 / 0.0221 / +2.26 |
| the true mean change (oracle) | 0.000 / 0 / +2.39 | 0.000 / 0.0014 / +2.78 |

`f1`'s mean change explains only 6% of the true one (21% when the calm frames weigh more); `f3_start`'s explains 40% (58%). `g1` and `g2` (25
minutes from `f1`, RTX) trained for that mean directly (`--mean input`: one pass on the mean input; `--mean avg`: 8 passes), with calm frames
weighted up (`--calm 0.1`) and lasting changes (`--aug-both 0.5`). **They did not improve on dev**: energy 0.0211 -> 0.0213, out-of-cloud
+2.70 -> +2.83 (`g1`), against 0.0218 and +2.50 for the earlier frame's actions alone. A model of `s1`'s size does not see what changes
between two frames, whatever the loss.

### The derivative policy: Gemma's answer to the newest frame, prepared as a derivative (2026-12-17)

**The idea.** Between calls the original model can be differentiated on the earlier frame: J = d(actions) / d(hidden state before SigLIP layer k),
for the next call's own noise, through all 10 steps. A call then runs only SigLIP's first k layers on the newest frame:

    x = X(earlier) + cap( J (h(newest) - h(earlier)) + state terms )

X(earlier) is read at the same rows, not one step late: the correction is the change of the model's own output for that noise, and reading
late as well counts the motion twice (512 clean dev frames, mean energy 0.0105 at the same rows, 0.0236 one step late).

The state terms correct the predicted robot state in the prepared prompt: one slope per state entry, times the bins it is off (1.5 of 8
entries are off on average). cap() shortens a sample's correction beyond 5 std of the original model's own noise. Nothing is trained.
**Every report must say that only SigLIP's first layers see the newest frame; the rest of the model is replaced by its derivative.**

**Probe on 128 clean dev frames (`bench/linear_full_probe.py`, J by central differences in fp32, 32 samples).** "Left": the share of the true mean
change that is not explained.

| on a call | energy mean / p95 | out-of-cloud | left |
|---|---|---|---|
| the earlier frame's actions, one step late | 0.0232 / 0.074 | +2.25 | 1.00 |
| all layers on the newest frame, prepared prompt | 0.0034 / 0.010 | +0.39 | 0.25 |
| 4 SigLIP layers + derivative + state terms | 0.0163 / 0.060 | +3.59 | 0.66 |
| 9 SigLIP layers + derivative + state terms | 0.0098 / 0.039 | +2.49 | 0.41 |
| **14 SigLIP layers + derivative + state terms** | **0.0080 / 0.031** | +2.15 | 0.30 |
| the same, capped at 5 | 0.0084 / 0.030 | **+1.32** | 0.35 |
| the same without the state terms, no cap | 0.0132 / 0.045 | +2.69 | 0.85 |
| all 27 SigLIP layers + derivative + state terms | 0.0097 / 0.026 | +2.34 | 0.31 |

- On these measures 14 layers do better than `f3`, which runs a whole model on the newest frame.
- A sudden change is not linear: with only the newest frame perturbed the derivative explains nothing, so the fallback stays.
- The same with a small model's derivative (`bench/linear_probe.py`, `f3_start`, 160 clean frames, no state terms): 0.0187, and 0.0152 / +1.36
  with 70% of the correction; the model itself on the newest frame: 0.0109.

**The derivative ages within a few frames** (`scripts/r1_sample_derivative.py`, `bench/derivative_score.py`; 192 clean dev frames, 64 samples, cap
5, R1's bounds; the correction always starts from the frame before the newest):

| derivative taken | shift | energy mean / p95 | out-of-cloud |
|---|---|---|---|
| (no correction) | 0.075 | 0.0309 / 0.102 | +3.81 |
| 1 frame before the newest | 0.051 | 0.0108 / 0.059 | +2.60 |
| 4 frames | 0.054 | 0.0265 / 0.097 | +5.40 |
| 7 frames | 0.059 | 0.0327 / 0.097 | +6.15 |

**Time for J in plain PyTorch, bf16, RTX PRO 6000 (`bench/jacobian_time.py`):** the original model 440 ms for 8 output directions and 585 ms for
16, the small model (`f3`, one pass, 128 tokens) 90 and 135 ms. Applying J on a call: 0.04 ms.

Two frames before the newest is already too old (192 clean frames, cap 5: shift 0.062, energy 0.0181, out-of-cloud +4.73), so J has to be
computed within one frame period, 67 ms.

**Full R1 on dev (job `deriv_r1`, PyTorch fp32, J one frame back, H2 fallback simulated at limit 0.05): it fails on the mean shift only.**

| frames | cap | to H2 | shift | energy mean / p95 | out-of-cloud | R1 |
|---|---|---|---|---|---|---|
| clean | 8 | 5.5% | 0.053 | 0.0121 / 0.061 | +2.31 | fail (shift) |
| both frames perturbed alike | 8 | 6.0% | **0.085** | 0.0111 / 0.038 | +2.20 | fail (shift, gripper) |
| only the newest perturbed | 8 | 86.8% | 0.052 | 0.0103 / 0.036 | +0.81 | fail (shift) |
| clean | none, earlier frame's actions | - | 0.072 | 0.0324 / 0.140 | +3.27 | fail |

- The clean miss is within the noise of the gate (0.023 +- 0.013 per joint). The gripper's, when both frames changed, is systematic.
- Fitted on dev across episodes (5 folds, so an estimate, not a result): a linear correction from three numbers about the gripper in the earlier
  actions gives 0.048 clean (passes) and 0.057 changed, at cap 8 and limit 0.08. More features overfit on 1,280 frames.
- The state's part limited to the gripper entry, or left out: 0.051 / 0.084 and 0.051 / 0.095. One fixed table of slopes for all frames explains only
  4% of the state's part.
- The derivative through 4 steps (`warp4s070`) instead of 10 is as good: clean, 192 frames, cap 5: shift 0.053, energy 0.0113, out-of-cloud +2.40.

**Training the small model's derivative (`train_diff.py --derivative 14`, from `f3`, 25 minutes each, RTX).** `h1`: capped energy 0.0157 -> 0.0147,
out-of-cloud +2.72 -> +3.30; `h2` (calm frames weighted up): 0.0157 -> 0.0147, +2.72 -> +2.61. Too slow to reach the original model's 0.0084.

**J by hand (`pi05_train/fast_vjp.py`, `bench/fast_vjp_bench.py`; equals autograd to 0.2% in fp32, tests/test_cpu.py).** The forward pass keeps
what the backward pass needs, the expert's gradient is taken for all 64 actions at once, and only the R combinations that depend most on the
K/V go back through Gemma and SigLIP. Errors are against central differences in fp32 (64 frames, 8 noises):

| R | error, 10 steps | error, 4 steps | Gemma + SigLIP backward, ms (bf16, eager) |
|---|---|---|---|
| 64 | 0.04 | 0.11 | - |
| 16 | 0.09 | 0.15 | 195 |
| 8 | 0.21 | 0.27 | 97 (autograd: 448) |
| 4 | 0.40 | 0.49 | 49 |

Plus forward and expert backward: 101 + 90 ms for 10 steps, 50 + 36 ms for 4, eager (4 steps as CUDA graphs: 34 + 34).

**Cheaper backward passes cost accuracy (64 clean frames, 8 noises, 4 steps, cap 5; energy of the images' part alone).** Gemma's MLPs are most of the
cost, so the cotangents can go through only the MLP units that matter most on the frame; and 180 of the 512 image rows are black padding.

| R | MLP units | rows | energy | ms (8 directions unless noted) |
|---|---|---|---|---|
| - | no correction | | 0.0400 | |
| exact | | | 0.0178 | |
| 16 | all | all | 0.0181 | 197 |
| 8 | all | all | 0.0197 | 97 |
| 4 | all | all | 0.0223 | 49 |
| 8 | half | all | 0.0215 | 74 |
| 8 | a quarter | all | 0.0285 | 57 |
| 8 | all | without the padding | 0.0291 | 70 |

The padding rows carry information (dropping them loses 73% of the correction). The state's part cannot be read from the prompt rows' gradients
(cosine 0.30 with the true one). **So the original model's derivative does not fit in 67 ms on this GPU, and it fails R1 even when exact.**

### The small model's derivative (2026-12-17, in progress)

The same policy with J from `f3`'s model (128 pooled tokens, one expert pass), which is cheap enough and can be trained for it. Between calls, ms on
the RTX in plain bf16 PyTorch as CUDA graphs (`bench/small_vjp_bench.py`): forward 13.6, expert backward 7.2, choosing the directions 1.9, backward 42
for 8 directions (79 for 16); with the original model's 10 steps about 79 in all, without any FP8 kernel yet. 8 directions lose 22% of a
sample's correction, 16 lose 11%.

- `--rows same` reads the original's actions at the same rows, so the small model's derivative only has to stand in for the original's.
- `--extra` adds the newest robot state (a trained vector in the expert's input, part of the derivative) and a small trained correction from the
  states and the earlier actions.
- `--derivative-step 0` trains with forward-mode differentiation. Central differences with step 0.5 in bf16 are 28% off the derivative that a robot
  would apply (rounding noise and curvature), the exact mode 2.7%.

25-minute trials from `f3`, 128 clean dev frames (energy / out-of-cloud excess / largest shift; before training 0.0162 / +2.44 / 0.032):

| run | changes | energy | out-of-cloud | shift |
|---|---|---|---|---|
| `i1` | `--rows same` | 0.0156 | +2.51 | 0.035 |
| `i2` | + `--extra` | 0.0138 | +3.55 | 0.025 |
| `i3` | + lr 3e-4 | 0.0173 | +4.17 | 0.035 |
| `i4` | + `--calm 0.3` (at 600 steps) | 0.0140 | +2.48 | 0.031 |

**These four were trained and scored with the difference at step 0.5, which flatters them: with the derivative a robot would apply, `f3` starts at
0.0191, not 0.0162.** Later runs use `--derivative-step 0`. How many SigLIP layers run on the call hardly matters: 14, 20 and 27 give 0.0191, 0.0189
and 0.0187.

With the exact derivative (start 0.0191 / +2.44 / 0.040):

| run | changes | energy | out-of-cloud | shift |
|---|---|---|---|---|
| `i5` | `i4`'s settings (at 800 steps) | 0.0158 | +2.77 | 0.040 |
| `i6` | + `--extra image`, a small transformer on the call's SigLIP states (at 600 steps) | 0.0172 | +3.58 | 0.039 |

**R1 on dev for `i5`, 25 minutes of training (`scripts/r1_sample_small_derivative.py`, exact derivative with all directions, so better than the lane).**
With H2 taking over when the images change by more than 0.05, clean frames pass (shift 0.042, energy 0.0175, out-of-cloud +2.51) and so does
"only the newest frame changed" (0.048 / 0.0113 / +0.76; 87% of those calls go to H2). "Both frames changed" fails on one number, the gripper's shift:
bound 0.067, limit 0.05. The average shift there is only -0.017; one episode of 128 contributes -0.024. It is a real weakness all the same: where the
original changes its gripper action between the frames, the policy follows 48% of the change on clean frames and 22% on changed ones. A derivative
cannot flip a decision.

**A second fallback rule: also send a call to H2 when its own correction is large** (root sum of squares over the 8 x 8 actions in units of the original's
std across noises; known after the 1.4 ms, so such a call takes 9.6 ms with A17 as the fallback). Limits come from the sizes on clean dev frames. `i5`, dev:

| size limit | clean / both changed, calls to H2 | worst shift, clean / both changed | R1 |
|---|---|---|---|
| none | 5.5% / 6.0% | 0.042 / 0.067 | fails |
| 3.58 | 9.8% / 9.4% | 0.028 / 0.057 | fails |
| 2.69 | 14.4% / 12.9% | 0.026 / 0.053 | fails |
| 1.85 | 23.6% / 22.2% | 0.027 / 0.047 | passes |
| 1.34 | 32.4% / 34.6% | 0.029 / 0.040 | passes |

**These limits were tried on dev, so this is not a result yet:** it needs the lane's own samples and a fresh frame set. With a quarter of the calls at
9.6 ms, the median is 1.4 ms but the mean about 3.4 ms, and both must be reported. `i7` (2 hours, same settings) is to need fewer fallbacks.

**The engine lane against the exact derivative** (`scripts/r1_sample_derivative_lane.py`, job `dr1_i5`: every 4th dev frame, 128 clean and 192 changed, same
noises, bf16 prefix). 8 directions in FP8 cost little; on so few frames only the difference between the two means anything, not the bounds:

| size limit | energy, clean: exact / lane | out-of-cloud, clean | energy, both changed | out-of-cloud, both changed |
|---|---|---|---|---|
| none | 0.0135 / 0.0139 | +1.18 / +1.40 | 0.0097 / 0.0100 | +0.53 / +0.67 |
| 2.69 | 0.0101 / 0.0103 | +0.93 / +1.17 | 0.0073 / 0.0074 | +0.36 / +0.41 |
| 1.85 | 0.0083 / 0.0089 | +0.81 / +1.00 | 0.0062 / 0.0064 | +0.26 / +0.34 |

**Rule for `i7`, written at 15:50 on 2026-12-17, before any of its results:** lane samples on all dev frames, 8 directions, the original's prefix in FP8,
image-change limit 0.05. The size limit is the largest of none, 3.58, 2.69, 1.85 and 1.34 with which every row of R1 passes in all three arms and every
shift bound is at most 0.045 (verdicts within about 0.01 of the limit have not held up on new frames). If none does, the design has failed on dev. If one
does, it is scored once on `test6` with exactly these settings.

**Amended at 15:55, still before any result of `i7`: the fallback is A17 instead of H2** (the strict line's new best, 8.23 ms p50, "Strict 5 ms,
confirmation"). Compared on `i5`'s dev samples at all five limits: the failing arm, both frames changed, comes out the same (0.067 / 0.067 without a
size limit, 0.047 / 0.047 at 1.85), and with only the newest frame changed the worst shift is 0.033-0.035 with A17 against 0.042-0.048 with H2. A17's
energy and out-of-cloud are slightly higher (at most +0.002 and +0.6 points). It has passed one held-out set so far, H2 several.

**The lane with exactly these settings (`DerivativeLane.call_or_full`, job `dl_i5a`, `i5`'s weights, RTX, 15 Hz):** a call that does not fall back 1.38 ms
p50, 1.59 p99; one that falls back 9.6 / 10.0, whether for the images or for the correction's size; preparing 53.8 / 58.9. The size is measured with the
scorer's std (`results/derivative_size_sd.json`); the lane's own scale differed by up to 26% per joint and would have decided 1-3% of the calls otherwise.

**`i7` (120 min, `i5`'s settings), the exact derivative first** (PyTorch, 64 directions, bf16 prefix, all dev frames: 512 clean and 768 changed per arm;
A17 as fallback, image-change limit 0.05). This is for information; the rule above is decided by the lane's samples. Worst shift bound in each arm,
with the share of calls that fall back:

| size limit | clean | both frames changed | only the newest changed | every row passes, shift <= 0.045 |
|---|---|---|---|---|
| none | 0.058 (j4), 5.5% | 0.066 (gripper), 6.0% | 0.035, 86.8% | no |
| 3.58 | 0.050 (j4), 9.0% | 0.047, 8.7% | 0.035, 87.2% | no |
| 2.69 | 0.048 (j4), 13.5% | 0.029, 12.4% | 0.034, 88.3% | passes, shift above 0.045 |
| 1.85 | 0.041, 22.0% | 0.032, 21.7% | 0.035, 90.6% | yes |
| 1.34 | 0.032, 31.8% | 0.036, 32.9% | 0.036, 93.0% | yes |

At 1.85 the energy bound is 0.0097 / 0.0081 / 0.0115 and out-of-cloud +1.31 / +0.83 / +1.26. Without a size limit the gripper, both frames changed, is as far off as
`i5`'s (0.066 against 0.067), but the size limit now removes it (0.029 at 2.69, where `i5` had 0.053); in exchange joint 4 moved on clean frames
(bound 0.058 without a size limit, against 0.042 for `i5`). Dev evaluation
during training: energy 0.0191 at step 0, 0.0146 at 2000, 0.0149 at 4219 (the end); out-of-cloud +2.44, +3.00, +3.02.

**`i7` from the lane, the rule's test** (job `dr1_i7`, `scripts/r1_sample_derivative_lane.py`, 8 directions in FP8, the original's prefix with
`weights=q1v,kernels=best,schedule=euler10`, all dev frames, A17 as fallback; scored with `bench/derivative_lane_score.py results/r1_lane_i7`):

| size limit | clean | both frames changed | only the newest changed | every row passes | shift <= 0.045 too |
|---|---|---|---|---|---|
| none | 0.052 (j4), 5.5% | 0.071 (gripper), 6.0% | 0.036, 86.8% | no | no |
| 3.58 | 0.047 (j4), 8.8% | 0.052 (gripper), 8.5% | 0.036, 87.2% | no | no |
| 2.69 | 0.047 (j4), 12.9% | 0.036, 11.8% | 0.035, 88.0% | yes | no |
| **1.85** | **0.042 (j4), 21.1%** | **0.032, 20.9%** | **0.035, 90.2%** | **yes** | **yes** |
| 1.34 | 0.029, 30.6% | 0.035, 31.6% | 0.036, 92.6% | yes | yes |

**The rule picks 1.85: `i7` passes dev.** There the energy bound is 0.0118 / 0.0093 / 0.0117 (p95 0.049 / 0.039 / 0.043), out-of-cloud +1.53 /
+1.12 / +1.27 points, spread 0.980-1.003 / 0.966-0.980 / 0.958-0.972, and every gripper row passes. The lane is slightly worse than the exact
derivative (clean energy 0.0118 against 0.0097, out-of-cloud +1.53 against +1.31), as on `i5`. The size scale makes no difference on dev: the scorer's
and the lane's sizes agree to 2e-5 and decide all 81,920 samples the same way at 1.85. With 21% of calls falling back (9.6 ms) and the rest at 1.38 ms,
the median call is 1.4 ms and the mean about 3.1 ms on unchanged frames; when only the newest frame changes, 90% fall back to A17 by design.

**Fixed at 18:10 on 2026-12-17, before `test6` exists:** exactly the settings above (`checkpoints/i7`, 8 directions, FP8 SigLIP layers 0-13, the
original's prefix in FP8, image change 0.05, size 1.85 on `results/derivative_size_sd.json`'s scale, A17 as fallback). `test6` is built by
`bench/test6_job.sh prep`, the lane's samples by `bench/test6_job.sh pick i7 --full-levers weights=q1v,kernels=best,schedule=euler10`, and it is scored
once with `bench/derivative_lane_score.py results/r1_test6_lane_i7 --ref results/r1_test6 --fallback results/r1_test6_a17/cand__*.npz --limits 1.85`.
It passes if every R1 row passes in all three arms at the gate's own limits (the 0.045 cushion was only for choosing on dev). H2's and A17's own
`test6` scores are reported beside it.

### The derivative policy on `test6`: `i7` passes (2026-12-17, scored once)

`data/droid101_test6.npz`: 512 frames, 8 episodes from each of 16 DROID 1.0.1 shards that no other split and no training set uses (16, 144, 272,
400, 528, 656, 784, 912, 1040, 1168, 1296, 1424, 1552, 1680, 1808, 1937; checked against the training shards on the volume by the job itself), with
the frame 1/15 s before each and the robot's earlier states; its own lossless ref and null arms (job `test6`). Lane samples from job `test6_pick`
(`scripts/r1_sample_derivative_lane.py --data data/droid101_test6.npz`), A17's samples from job `test6`, every setting as fixed at 18:10, scored
once by `bench/derivative_lane_score.py` at 19:17:

| arm | falls back | largest shift bound | e_mean | e_p95 | ooc | spread | gripper cmd / switch | R1 |
|---|---|---|---|---|---|---|---|---|
| clean | 19.1% | 0.025 (j7) | 0.0105 | 0.044 | +1.39 | 0.979-0.994 | 0.28 / 0.55 | **PASS** |
| both frames changed | 14.2% | 0.035 (j7) | 0.0091 | 0.038 | +0.55 | 0.971-0.986 | 0.24 / 0.59 | **PASS** |
| only the newest changed | 90.3% | 0.042 (j1) | 0.0110 | 0.038 | +1.01 | 0.963-0.977 | 0.18 / 0.59 | **PASS** |

On the same frames A17 alone passes (largest shift bound 0.029 clean, 0.044 perturbed) and H2 fails (0.051 perturbed, j6); see "Strict 5 ms,
confirmation". **This is the project's first prepared result with a held-out R1 pass.** What it is and is not:
- Prepared, not strict: on a call only SigLIP's first 14 layers see the newest frame. Everything after them, and the original model's actions, come
  from the frame before, through a derivative taken between the two frames. The derivative is the small model's (`i7`), not the original's.
- About one call in five on unchanged frames, and nine in ten when the newest frame changes suddenly, falls back to A17 and runs the whole strict model.
- Latency with `i7`'s own weights (job `dl_i7`, RTX, 15 Hz, both checks on): a call that does not fall back 1.47 ms p50 / 1.66 p99 (1.43 / 1.47
  back to back); one that falls back to A17 9.75 / 10.0, for the images or for the size alike. So the median call takes 1.5 ms and the mean about
  3.0 ms on unchanged frames (19% fall back) and 2.7 ms when both frames change (14%); with a sudden change it is A17's latency. `dl_i5a` (`i5`'s
  weights, same shapes) had measured 1.38 / 1.59 and 9.6 / 10.0 in another container.
- The preparation (54.4 ms p50, 59.7 p99, job `dl_i7`: the original's 10 steps 12.7, S's first layers 1.3, S forward and expert backward 17.3,
  eigenvectors 0.35, prefix backward 21.6) must finish within the 67 ms between frames; at 30 Hz it would not.
- 8 directions in the lane are 0.043 from the exact PyTorch derivative (64 directions: 0.026) for a correction of size 0.215.
- One held-out set; dev was used to choose the size limit 1.85 among five, and `i5` and `i7` among the runs tried.

**The engine lane (`pi05_vllm/derivative_lane.py`, `bench/derivative_lane_bench.py`, job `dl_f3`, RTX, `f3`'s weights, 8 directions).** SigLIP's 14 layers
in FP8 and J's product in one CUDA graph, the rest in NumPy on the CPU:

| | call p50 / p99, ms |
|---|---|
| back to back | 1.42 / 1.54 |
| after a pause for the frame rate | 1.43 / 1.58 |
| the same with the change check | 1.43 / 1.50 |
| a call that falls back to H2 | 9.97 / 10.18 |

**The backward pass on FP8 kernels (`bench/small_vjp_bench.py --fp8`, job `jac_fp8`, CUDA graphs).** Only its large products are FP8; the result is
4.5% (median) off the bf16 one.

| directions | bf16, ms | FP8, ms | error from keeping that many, median |
|---|---|---|---|
| 8 | 41.7 | 33.1 | 22% |
| 12 | 60.7 | 51.0 | 16% |
| 16 | 79 | 64.9 | 12% |

A profile (job `jac_prof`) put 42% of the pass in the FP8 products and about a third in unfused fp32 elementwise work. Three changes followed (ms):

| change | 8 directions | 12 | 16 |
|---|---|---|---|
| FP8 products | 33.1 | 51.0 | 64.9 |
| + elementwise steps fused by `torch.compile` (`fast_vjp.compiled_ops`, job `jac_fused`) | 31.5 | 41.8 | 53.4 |
| + tuned tiles (`bench/tune_back.py`, identical output), FP8 attention projections, multiplying and quantising in one kernel (`pi05_vllm/ops/back_kernels.py`; job `jac_tuned`) | 21.4 | 34.0 | 41.3 |

The tiles matter most: the default ones ran Gemma's backward products at 340-440 TFLOPS, the tuned ones reach 690-730.

**In the lane with all of this in CUDA graphs (job `dl_i5`, `i5`'s weights, 8 directions), preparing takes 61.0 ms p50 and 66.3 p99**, down from 90; it
fits between two frames 67 ms apart, with almost nothing to spare. Of that, the original's 10 steps take 20.1 ms (bf16 prefix), S's first layers 1.3, its
forward and expert backward 17.3, the prefix backward 21.6. With the original's prefix on FP8 weights (`weights=q1v,kernels=best,schedule=euler10`, job
`dl_i5q`) its 10 steps take 12.6 ms and preparing 53.7 p50, 58.7 p99; R1 has not been run with that yet. The call (bf16 prefix): 1.34 / 1.42 ms p50 / p99 back to back, 1.37 / 1.59 at 15 Hz with the change
check, 9.82 / 10.08 when the change check sends it to H2. The lane's actions differ from PyTorch's by 10% of the correction with all 64 directions, 18%
with 8.

## Strict 5 ms, stage 0: measurements at the prefix's real 560-576 rows (job a12, 2026-12-17)

The strict line computes everything from the newest frame: 512 image tokens plus a 48- or 64-row text bucket, so Gemma
sees 560 or 576 rows. `bench/a12_probe.py` times kernels inside CUDA graphs with weights streamed from DRAM;
`bench/ladder.py` times the lane (500 calls per rung, one job, one GPU).

**FP8 GEMMs (us per call; gate_up 2048 -> 32768, down 16384 -> 2048).** vLLM's CUTLASS kernel runs 128-row tiles above
256 rows. Its 64-row SM120 configuration (`VLLM_BATCH_INVARIANT=1`) is slower, and so is every Triton tile in a sweep
of 64/128-row tiles with split-K.

| rows | gate_up: CUTLASS | cuBLAS | best Triton | CUTLASS, 64-row | down: CUTLASS | cuBLAS (the lane's) | best Triton |
|---|---|---|---|---|---|---|---|
| 512 | 109.3 | 108.8 | 116.6 | 152.1 | 119.5 | 67.4 | 70.2 |
| 560 | 127.4 | 120.0 | 161.9 | 171.9 | 119.3 | 70.6 | 74.4 |
| 576 | 127.5 | 128.4 | 135.9 | 170.6 | 115.6 | 70.1 | 72.9 |
| 640 | 120.5 | 120.0 | 140.3 | 188.4 | 120.0 | 79.3 | 71.5 |

gate_up runs at about 590 TFLOPS at 560-576 rows, and no provider or tile does better. Splitting 560 rows into 512 plus
the rest costs more (167 us). Going from 512 to 560 rows costs 18 us per layer (about 0.3 ms over 17 layers), which only
fewer rows would recover.

**Prefix attention (8 query heads, 1 K/V head, head dim 256, us per layer).** FlashAttention-2 (the lane's) 24.3 at 560
rows. FA4's SM120 kernel takes 23.7 with 64x64 tiles; 64x128 and 128x64 do not launch, and 128x32 takes 1,014.
SDPA takes 27.7. FlashInfer needs nvcc, which the image does not have. All have the same error against fp32 (0.0022).

**The lane (ms; vision, prefix, denoise from the stage profile; wall p50 / p99 over 500 calls).**

| rung | vision | prefix | denoise | p50 | p99 |
|---|---|---|---|---|---|
| H2 (`weights=q1v,kernels=best,depth=skip:1,head=t1c_k2`) | 2.39 | 4.81 | 1.29 | 8.61 | 8.85 |
| H2, depth=skip:2 | 2.38 | 4.54 | 1.30 | 8.38 | 8.72 |
| H2, depth=skip:3 | 2.38 | 4.26 | 1.28 | 8.10 | 8.51 |
| H2, depth=skip:5 | 2.38 | 3.72 | 1.28 | 7.54 | 7.81 |
| H2, kernels=group | 2.44 | 4.81 | 1.28 | 8.70 | 8.93 |
| K1 (one pass, `schedule=euler1`) | 2.38 | 4.81 | 0.54 | 7.88 | 8.00 |
| NVFP4 MLPs, QuACK, split-K 4 (`q3ra`) | 4.58 | 4.38 | 0.67 | 9.84 | 10.08 |
| NVFP4 MLPs, vLLM (`q3ra`) | 4.71 | 5.91 | 0.67 | 11.29 | 11.35 |
| NVFP4 gate_up, vLLM (`q2ra`) | 4.32 | 5.58 | 0.54 | 10.51 | 10.85 |

The skip rungs time the layout only: their weights are untrained, and their quality is stage 3's question. Each K/V-only
Gemma layer saves 0.27 ms. NVFP4 MLPs save at most 0.44 ms of prefix (QuACK with split-K; SigLIP should then stay FP8),
and vLLM's NVFP4 kernel costs 1.1 ms more than FP8.

**H2 on the dev frames (the stage-2 baseline).** Real kernels: clean largest shift bound 0.047 (j6, point +0.034), perturbed
0.043 (gripper); e_mean 0.0111 / 0.0089, ooc 1.29 / 0.65, spread 0.968 / 0.962: PASS. The fake-quantised lane is the same
within noise (clean 0.049).

**Decisions (rule fixed in the plan before the job).**
- No lossless item saves 0.1 ms: row-aware FP8 tiles, the FA4 or FlashInfer attention, and `kernels=group` are not built.
  Stage 1 had only SigLIP's GEMMs left to check (job `a12b`, below).
- NVFP4 is not funded: 0.44 ms is below the 0.8 ms threshold.
- The NVFP4 quality screen (`q2f`, `q2g`) did not run: calibrating with `depth=skip:1` never runs layer 16's MLP, so
  GPTQ had no statistics for it. Rerun in `a12b` (below).
- Stage 2 (`a13`) and stage 3 go ahead as planned; stage 3's gain is 0.27 ms per K/V-only layer.

**Follow-up (job a12b).** SigLIP's FP8 GEMMs at 512 rows (us; the lane uses the tuned Triton kernel `triton_vit`; its
o_proj is bf16, 9.1 us):

| projection | CUTLASS | cuBLAS | lane's Triton | best Triton tile (split-K) |
|---|---|---|---|---|
| qkv (1152 -> 3456) | 12.3 | 12.3 | 13.0 | 12.8 |
| o (1152 -> 1152), if FP8 | 12.0 | 8.1 | 6.2 | 6.1 |
| fc1 (1152 -> 4304) | 12.6 | 12.6 | 13.3 | 12.9 |
| fc2 (4304 -> 1152) | 34.6 | 19.9 | 20.5 | - (K = 16 x 269 allows no split) |
| fc2, K padded to 4352 | 34.0 | 19.6 | 17.3 | 15.6 (128x64 tiles, split 2) |

Padding fc2's K with zero columns (fc1 writes zeros there) and splitting it in two saves about 4.9 us per layer, 0.13 ms
over 27 layers: just above the 0.1 ms bar. It changes only the summation order and needs the SigLIP fast path changed, so
it waits behind stages 2 and 3. An FP8 o_proj would save 0.08 ms and changes numerics: not funded.

NVFP4 for Gemma's MLPs without the fold and rotation (`q2fv`: gate_up and down; `q2gv`: gate_up only; GPTQ weights,
dynamic NVFP4 activations, calibrated with `schedule=euler1`, scored on the same dev frames, with H2's head):

| arm | clean e_mean | clean ooc | clean largest shift | perturbed e_mean | perturbed ooc | R1 |
|---|---|---|---|---|---|---|
| H2 (FP8, real kernels; a12) | 0.0111 | 1.29 | 0.047 | 0.0089 | 0.65 | PASS |
| `q2fv` | 0.0276 | 4.39 | 0.041 | 0.0213 | 2.96 | fail (clean ooc) |
| `q2gv` | 0.0224 | 3.63 | 0.045 | 0.0178 | 2.11 | fail (clean ooc) |

Without rotation NVFP4 is far closer than `q2ra` / `q3ra` were (energy about 0.3), but it still fails untrained, and the
lane saves at most 0.44 ms with it. It stays out of the strict line unless trained under its numerics (stage 4).

## Strict 5 ms, stage 1: SigLIP's MLP on zero-padded operands (jobs a16, a16b, 2026-12-17)

SigLIP's fc2 has K = 4304 = 33.6 x 128, so the lane's Triton GEMM runs a masked K tail. `PI05_VIT_FC2_PAD=1`
(`pi05_vllm/fastpath.py` `_vit_triton`, `_vit_padded`) pads fc1's output rows and fc2's input columns to 4352 with
zeros (fc1 bias 0, scale 1; GELU(0) = 0, so the padded codes are 0) and runs fc2 with tile 64x64x128, 5 stages.
`bench/a16_probe.py`, one MLP block at 512 rows, 27 layers' own weights, in CUDA graphs (us per block):

| path | block | vs lane's output |
|---|---|---|
| lane (K 4304, masked tail) | 50.8 | - |
| K padded to 4352 | 44.4 | bit-equal |
| K padded, fc2 split-K 2 (`vit_gemm(split=2)` + a fixed-order sum and epilogue kernel) | 45.7 | 1e-5 of elements differ by 1 bf16 ulp |

The fc2 sweep (166 tiles x 1, 2 or 4 pieces) puts unsplit 64x64x128 (5 stages) first at 15.4 us, against 20.8 for the lane's
fc2; the best split-K tile reached 16.3. a12b's 15.6 us for split-K had no bias / residual epilogue.

- **Actions:** H2 on the dev frames with the flag on is bit-identical to the flag off (max |difference| 0 over all 1,280
  samples; job a16b). The split-K version changed actions (mean |difference| 0.006) but R1 stayed within noise (clean
  shift 0.048, e_mean 0.0114; perturbed 0.040, 0.0087), so the lane uses padding alone.
- **Latency (ladder, H2, off / on / off / on in one container):** p50 8.64 / 8.50 / 8.65 / 8.50 ms, p99 9.06 / 8.78 / 8.91 /
  8.76; vision 2.38 -> 2.23 ms; 754 graph nodes either way. **-0.14 ms.**
- On in `bench/kernel_flags.sh` since 2026-12-17 12:15; latencies measured before then ran
  without it (`PI05_VIT_FC2_PAD=0` restores that).

## Strict 5 ms, stage 2: H2's head retrained under the deployed numerics (job a13, 2026-12-17)

`a13_h` has H2's head design (`t1c_k2`: 2 expert passes, learned grid, hidden 1024, 2 blocks), trained with
`pi05_train/train_sampler.py --weights q1v --skip 1`: the training model runs q1v's dequantised FP8 weights and per-token
FP8 activations (`pi05_train/fakequant.py`, straight-through gradients; 294 weights, 189 quantised inputs) and the prefix
at `skip:1`, as the lane does. Targets are the original model's 8-sample teacher caches on all 126,624 frames (`t1c_k2`
had 41,168). B200, batch 32, lr 3e-4, 16,264 steps in 90 minutes (`t1c_k2`: 11,060).

Dev R1 (real kernels, `weights=q1v,kernels=best,depth=skip:1`; same dev frames and reference as a12):

| head | subset | largest shift bound | e_mean | e_p95 | ooc | spread | R1 |
|---|---|---|---|---|---|---|---|
| `t1c_k2` (H2) | clean | 0.047 (j6, pt +0.034) | 0.0111 | 0.038 | 1.29 | 0.968 | PASS |
| `t1c_k2` (H2) | perturbed | 0.043 (grip, pt -0.023) | 0.0089 | 0.034 | 0.65 | 0.962 | PASS |
| `a13_h` | clean | **0.026** (j2, pt +0.010) | 0.0103 | 0.033 | 1.55 | 0.973 | PASS |
| `a13_h` | perturbed | **0.025** (j1, pt -0.010) | 0.0083 | 0.031 | 1.18 | 0.962 | PASS |

- **Go rule met** (fixed in the job header): the shift bound is 0.021 / 0.018 below H2's (rule: at least 0.01), and
  energy is lower on both subsets. Stage 3 (`a14`) started.
- The largest point shift halves (0.034 -> 0.010). ooc rises a little (1.29 -> 1.55, limit 3); spread is unchanged.
- Latency is H2's: ladder p50 8.75 ms against H2's 8.69 ms in the same job (stages 2.39 / 4.88 / 1.30 ms), since only
  the head's weights changed.
- The training dev metric agreed: `shift_max` fell from 0.039 (step 12k) to 0.031 at the end, still falling at 90
  minutes. This is dev only; `a13_h` has not been scored on a test set.

## Strict 5 ms, stage 3: trained K/V-only Gemma layers (job a14, 2026-12-17)

SwiftKV-style (arXiv 2410.03960): under `depth=skip:S` the S layers before the last project K/V from the residual stream
the last full layer leaves. `train_distill.py --mode lora --towers kv --rank 256` trains a LoRA on exactly those layers'
k and v (full rank for their 256 outputs) against the original model's 8-sample velocity caches on all 126,624 frames,
from the original weights; 75 minutes each on a B200 side by side (batch 16, about 58k steps), merged on export. FP8
artifacts recalibrated per checkpoint (`q1v_a14_s2`, `q1v_a14_s4`). Dev R1 (same reference as a12/a13):

| arm | clean shift / e_mean / ooc | perturbed shift / e_mean / ooc | R1 |
|---|---|---|---|
| a14_s2, bf16, H2's head | 0.033 / 0.0129 / 2.09 | 0.036 / 0.0101 / 1.14 | PASS |
| a14_s2, q1v_a14_s2 + kernels=best, H2's head | 0.031 / 0.0152 / 2.43 | **0.0405** / 0.0112 / 1.34 | PASS |
| a14_s2, q1v_a14_s2 + kernels=best, `a13_h` | 0.041 / 0.0150 / **3.64** | 0.043 / 0.0112 / 2.56 | fail (clean ooc) |
| a14_s4, bf16, H2's head | 0.070 / 0.0815 / 15.7 | 0.119 / 0.0587 / 11.0 | fail |
| a14_s4, deployable, either head | 0.076-0.084 / 0.081-0.083 / 16-18 | 0.121-0.125 / 0.060 / 11-13 | fail |

- **skip:2 trains to the gate; skip:4 does not.** Untrained skip:2 failed R1 (shift 0.14); trained, it passes even with
  FP8, at 0.27 ms less than H2. skip:4's training dev energy went from 0.73 to 0.18 in 75 minutes, still far from
  0.03.
- **Stage 3's go rule (every shift bound at most 0.04) is missed by 0.0005** (perturbed, H2's head), so a14_s2 does
  not go to the test set as is.
- **Heads do not transfer between stacks.** `a13_h` lowered skip:1's shift bound by 0.02 but fails on a14_s2: it
  learned skip:1's own FP8 offsets. Job a17 retrains the head on a14_s2 under its numerics (`--weights q1v_a14_s2
  --skip 2`).

**Job a17: the head for the a14_s2 stack.** a13's recipe on `checkpoints/a14_s2` (`--weights q1v_a14_s2 --skip 2`,
teacher caches from the original model), 16,517 steps in 90 minutes on a B200. Dev R1, deployable arm
`weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h`:

| subset | largest shift bound | e_mean | e_p95 | ooc | spread | R1 |
|---|---|---|---|---|---|---|
| clean | 0.032 (j2, pt +0.013) | 0.0151 | 0.052 | 2.15 | 0.969 | PASS |
| perturbed | 0.037 (j1, pt -0.009) | 0.0112 | 0.041 | 1.25 | 0.963 | PASS |

Stage 3's go rule (every shift bound at most 0.04) is met. Latency (ladder, one container, `PI05_VIT_FC2_PAD` on):
H2 8.50 ms p50 / 8.99 p99 (prefix 4.84 ms); A17 **8.21 / 8.47** (prefix 4.56 ms). The arm goes to the fifth test set
once (job a15p).

## Strict 5 ms, confirmation: A17 on the fifth test set (job a15p, 2026-12-17)

`data/droid101_test5.npz`: 512 frames, 8 episodes from each of 16 DROID 1.0.1 shards no other split uses (32, 160, 287,
416, 544, 672, 800, 928, 1056, 1184, 1312, 1440, 1568, 1696, 1824, 1952); its own lossless ref and null arms (job a15).
Rule, written into `bench/a15_job.sh` before any of these frames was scored: the picked arm passes only if it passes every
row on both subsets, scored once. Picked on dev: **A17** = `checkpoints/a14_s2` with
`weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h` (K/V-only layers 15-17 with trained k / v, FP8, H2's head design
retrained for this stack).

| arm | subset | largest shift bound | e_mean | e_p95 | ooc | spread | R1 |
|---|---|---|---|---|---|---|---|
| H2 (set check) | clean | 0.048 (j6, pt +0.034) | 0.0107 | 0.037 | 1.56 | 0.967 | PASS |
| H2 (set check) | perturbed | 0.044 (j2, pt +0.029) | 0.0098 | 0.036 | 1.09 | 0.972 | PASS |
| **A17** | clean | 0.033 (j7, pt -0.021) | 0.0147 | 0.049 | 2.17 | 0.969 | **PASS** |
| **A17** | perturbed | 0.039 (grip, pt +0.023) | 0.0123 | 0.048 | 1.38 | 0.968 | **PASS** |

**A17 passes the fifth test set.** Latency in the same job (bench/ladder.py, 1,000 calls, `PI05_VIT_FC2_PAD` on for both):
H2 8.53 ms p50 / 8.78 p99; **A17 8.23 / 8.48** (vision 2.23, prefix 4.59, denoise 1.31 ms). Against H2 as confirmed before
today (8.64 ms without the fc2 padding) the strict line is 0.41 ms faster. A17 trades a little energy (e_mean 0.015 /
0.012 against 0.011 / 0.010) and ooc (2.2 against 1.6, limit 3) for a much lower shift bound (0.033 / 0.039 against
0.048 / 0.044), the row that limited H2 on every set. A17 has not been scored on test, test2, test3 or test4.

**A second held-out set: the sixth test set `test6` (job test6, 2026-12-17 evening).** 512 frames, 8 episodes from each of
16 more unused shards (16, 144, 272, 400, 528, 656, 784, 912, 1040, 1168, 1296, 1424, 1552, 1680, 1808, 1937), its own
lossless ref and null arms. A17 was fixed before the set existed; nothing was tuned on it. Scored in job test6, which
built the set for the derivative policy (`results/r1_test6_a17/scored/table.json`, `results/r1_test6_h2/scored/table.json`):

| arm | subset | largest shift bound | e_mean | e_p95 | ooc | spread | R1 |
|---|---|---|---|---|---|---|---|
| H2 | clean | 0.047 (j6) | 0.0111 | 0.043 | 1.49 | 0.973 | PASS |
| H2 | perturbed | **0.051** (j6) | 0.0085 | 0.032 | 0.71 | 0.970 | fail (shift) |
| **A17** | clean | 0.029 (j4) | 0.0136 | 0.052 | 2.05 | 0.974 | **PASS** |
| **A17** | perturbed | 0.044 (j1) | 0.0110 | 0.038 | 1.11 | 0.970 | **PASS** |

**A17 passes both held-out sets it has been scored on (test5, test6).** H2 misses test6's perturbed shift row narrowly, as it
missed test2's clean one; it now passes 4 of 6 sets.

**What the strict plan bought (stages 0-3, about $64):** 8.64 -> 8.23 ms. Measured but not worth building: 64-row FP8
tiles, FA4 / FlashInfer prefix attention, group scales (none saves 0.1 ms at 560-576 rows); NVFP4 MLPs (0.44 ms at most on
this card; untrained recipes fail R1); skip:4 (0.8 ms, training far off). Remaining strict levers with their measured
ceilings: NVFP4 MLPs trained under their numerics (-0.44 ms), a one-pass expert (about -0.6 ms; a11 failed narrowly
before numerics-aware training), skip:3 (-0.27 ms). Together about 6.9 ms; 5 ms strict would also need far fewer image
tokens or a smaller SigLIP / Gemma, and every trained version of those failed R1 here (pooling 0.03-0.1 energy, the s1
student 0.25).

## Strict 5 ms, stage 4: a one-pass expert and skip:3 under the deployed numerics (job a18, 2026-12-17 evening)

Both levers were trained on A17's stack (`checkpoints/a14_s2`, FP8 artifact `q1v_a14_s2`) under its deployed numerics:
`train_distill.py --weights q1v_a14_s2` (new) installs `pi05_train/fakequant.py` on the trained model, as
`train_sampler.py` does for heads. The teacher views, the eval's reference (the original model, `--cache-model`) and the
export use the reference weights. `bench/a18_check.py` checked one smoke export: all 685 tensors outside the expert equal
a14_s2's bit for bit, and only the 126 adapted expert tensors changed. Targets were the original model's 8-sample caches
on 126,624 frames, with two B200s side by side.

- `a18_k1`: one expert pass, LoRA r32 on the expert, endpoint objective, energy weight 0.1, starting from a11_ak1's
  adapters, at skip:2. It would save about 0.7 ms.
- `a18_s3`: depth=skip:3, LoRA r256 on the k and v of the K/V-only layers 14-16, starting from a14_s2. It would save
  0.27 ms.

**Training dev metric** (`train_distill` eval: 128 dev frames, 16 samples, the trained sampler against the original's
euler10; e_coef is R1's energy coefficient, whose mean R1 caps at 0.03):

| run | sampler | step 0 | 3,000 | 12,000 | spread at 12,000 |
|---|---|---|---|---|---|
| `a18_k1` (one pass, FP8) | euler1 | 0.0248 | 0.0254 | 0.0235 | 0.98 |
| `a18_s3` (skip:3, FP8) | euler10 | 0.098 | 0.035 | 0.032 | 1.07 |
| a14_s2 (skip:2), probe, FP8 | euler10 | 0.0066 | | | 1.01 |
| a14_s2 (skip:2), probe, bf16 | euler10 | 0.0046 | | | 1.01 |
| a11_ak1 (one pass, bf16, skip:1, original model), its end | euler1 | | | 0.0150 | |

- **The one-pass expert does not improve on A17's stack.** In 12,000 steps it stayed at 0.024-0.025, against 0.015 for
  a11_ak1 in its own setting. a11_ak1 and its predecessors failed three test sets by small margins at that level (ooc,
  shift), so a18_k1 would fail R1's ooc and e_mean rows. Its errors on this stack come from the prefix's K/V under skip:2
  and FP8. A17's two passes plus a head absorb them; one expert pass with r32 adapters does not.
- **skip:3 plateaus five times above skip:2.** Under the same FP8 metric a14_s2 scores 0.0066, so FP8 itself accounts
  for only about 0.002. a18_s3 levelled off at 0.032 from step 6,000 on, with samples 7% too wide. A head cannot absorb
  that: A17's head took a stack at 0.0066 to R1 e_mean 0.015.
- **Stopped at 35 of 60-70 minutes (19:52)** on these curves, before the FP8 calibration and R1 arms, to save budget.
  The adapters are saved at step 12,000 (`results/train/a18_k1`, `results/train/a18_s3`). Neither was exported. The go
  rules in the job header were not reached, and no test frames were used.
- **NVFP4 MLPs were not run.** They save at most 0.44 ms on this card, untrained they fail clean ooc (4.4 against 3), and
  QAD of Gemma's MLPs (weights trained through NVFP4 rounding, then re-quantised) did not fit the budget.

**Where the strict line ends:** A17, 8.23 ms p50, which passed test5 and test6. Each remaining lever on this model is
small or fails R1:
- wavefront expert pass: about 0.1-0.2 ms, lossless, not built;
- NVFP4 MLPs: at most 0.44 ms, fails untrained;
- one-pass expert, skip:3 and above: train short of the gate;
- fewer image tokens, students: fail R1 by 2-10 times.

Strict 5 ms on one RTX PRO 6000 would need a much smaller model trained to the original's distribution, which this
project's budget did not reach. The low-latency result is the prepared derivative policy (REPORT, "The prepared track"),
which does not compute everything from the newest frame.

## A17 the default, the derivative policy an opt-in: fixes and checks (plan of 2026-12-19)

Decided on 2026-12-19: **A17 is the production default** (`scripts/serve_openpi_ws.py --preset a17`). The derivative policy `i7` becomes an
opt-in mode for one robot on its own GPU, which answers from A17 whenever the setting it was validated in does not hold (the call's frame
exactly one frame after the prepared one, at 15 Hz, the prepare finished in time). The fixes: the frame-identity rule and the deadline rule
(`pi05_vllm/derivative_rules.py`), the image-change check decided before the call with a compiled sharpness check that gives the same
values (`pi05_vllm/change.py`), a leaner prepare, the per-patch change of SigLIP's states recorded on every call, the server's
`--engine derivative` and its client (`pi05_vllm/derivative_serve.py`, `pi05_vllm/stream_client.py`), the frame-clock harness
(`bench/derivative_clock.py`), the roofline (`bench/roofline.py`), runs on L4 and L40S, and the checks below. Results follow the rules.

### Rules written before the data (2026-12-19, 08:57)

**The scene arms and the scene fallback.** Two new dev arms show the policy changes in *what is in the scene*, which the image-change
check cannot see (`pi05_train/train_bridge.scene_pairs`; apart from the six gate kinds, so every earlier result stands):
- **jump**: 128 dev frames (every 4th clean frame, the first 128); the prepare runs on the frame 7 steps (0.47 s) before the newest
  (`data/droid101_dev_prev7.npz`) as if it were the frame just before. Its states, prompt and prediction are the clean pair's, so the
  scene jumps and the robot's state does not. Reference, null and A17 samples: R1's clean ones of the newest frame.
- **paste**: the same 128 frames, the newest with a crop of a frame half the set away from another episode pasted into one camera (chosen
  by seed; a third of the height, a quarter of the width, from a random place to a random place; `pi05_vllm/perturb.paste_observation`),
  the earlier frame unchanged. Its own lossless reference, null and A17 samples (`scripts/r1_sample.py --kinds paste --no-clean`).
- `i7` with its fixed rules (image change 0.05, size 1.85, A17 as the fallback) is scored on both. **If every R1 row passes and every
  shift bound is at most 0.045 in both** (the cushion its size limit was chosen with), no scene fallback is added.
- Otherwise a scene fallback is chosen on dev as the size limit was: statistic `max`, `top8` or `mean` of the per-patch ratio
  |h(newest) - h(earlier)| / |h(earlier)| at SigLIP layer 14 of the call (`derivative_rules.scene_stat`, the larger camera's value);
  limit at the 99th, 98th, 95th, 90th, 85th or 80th percentile of that statistic on the clean dev frames. The pick is the combination
  with the fewest extra fallbacks on clean frames for which every R1 row passes in all five arms (clean, both changed, only the newest
  changed, jump, paste) and every shift bound is at most 0.045, at size limit 1.85 (`bench/derivative_lane_score.py --scene-stats
  max,top8,mean --scene-limits p99,p98,p95,p90,p85,p80`). The statistic of the three existing arms comes from a one-sample pass of the
  lane over the same frames (`--scene-from`; the change of the states depends on the images only, not on the noise).
- If none qualifies, there is no scene fallback, and README states the blind spot. If the pick adds more than 10 points of fallbacks on
  clean frames, that is reported: a learned failure predictor (the plan's option B) is not part of this plan.

**LIBERO, the design with the exact derivative** (`pi05_vllm/derivative_libero.py`, `bench/libero_deriv_job.sh`):
- The policy: at each replan, `pi05_libero`'s own 10 steps on the observation one step earlier plus its exact derivative times the change
  of SigLIP's state before layer 14 (`pi05_train/derivative.py`: fp32, central differences). LIBERO's prompt has no state tokens, so
  there are no state terms. Fallback: C4L (`schedule=warp4s070,weights=q1v_libero,kernels=best,depth=skip:1,noise=1.03`, LIBERO's gated
  lane) when the image change exceeds 0.05 (decided first) or the correction's size (its norm over the 5 executed actions and the 7
  robot dims, normalized units) exceeds the limit. The client sends the earlier observation with the replan's request; in LIBERO the
  simulator waits for the policy, so preparing a step earlier would change only the timing.
- Size limit: from 50 libero_10 episodes from random placements (`--random-init`, seed base 100; never the evaluation's initial states)
  with no size fallback, the limit at which the share of calls that fall back for either reason is 21.1%, `i7`'s share on clean dev
  frames (`bench/libero/size_limit.py`).
- Arms: a new lossless reference (Modal, Mesa renderer, seed base 0) and the derivative arm with that limit, paired on libero_10's 10 tasks
  x 50 trials = 500 pairs (the same initial states and request seeds). `bench/libero/ni_libero.py`, margin 2 points: the estimate is the
  mean over tasks of the paired difference in success (derivative - reference). **PASS** if both one-sided 95% lower bounds (normal and
  bootstrap) are above -2 points; **FAIL** if the estimate itself is below -2 points; otherwise **INCONCLUSIVE** (500 pairs resolve about
  2.5 points). If budget remains after the held-out sets, trials 50-99 (LIBERO's initial states again, new request seeds) are added
  whatever the first 500 show, and the 1,000 pairs are the result. Per task, and the gripper's open/close switches per episode, are
  descriptive only.
- What it does not show: `i7` itself (its derivative comes from a small model and is worse than the exact one); the state terms (LIBERO
  has none); camera frames (LIBERO renders). LIBERO has missed failures that R1 catches.

**The held-out sets `test7` and `test8`.** Built only after every setting is frozen on dev, each from 16 DROID 1.0.1 shards no other split
uses (checked against every training set and test-test6), 512 frames as `test6`, with the frames 7 steps earlier for the jump arm. A17
passes a set if every R1 row passes on its clean and perturbed subsets. The opt-in passes a set if every R1 row passes in every arm (clean,
both changed, only the newest changed, jump, paste) with its frozen rules (written here before the sets are built). Each set is scored
once, and both results are reported whatever they show.

### Amendment to the rules (2026-12-19, 13:05, before any 512-frame sample)

**Why.** At 128 frames, R1's bounds are too wide for its limits. On the two scene arms the null (the lossless model against itself,
other noise) fails the mean-shift row (jump 0.061, paste 0.053), and so does A17 alone (0.065, 0.070); see Phase 3 below. The rule of
08:57 could therefore not be met by anything. The user chose to rebuild both scene arms on all 512 frames, the size R1's limits were set
for.

**The scene arms, 512 frames** (`scripts/r1_sample_derivative_lane.py --scene-frames 512`):
- **jump:** all 512 clean dev frames, otherwise as written at 08:57. Reference, null and A17: R1's clean samples of the newest frame, the
  clean arm that A17 passes.
- **paste:** the same 512 frames, each with its own paste. The seed is the frame's index, as before, so the first run's 128 frames have
  the same images. New reference, null and A17 samples (`scripts/r1_sample.py --kinds paste --no-clean --per-kind 512 --stride 1`).
- **Scoring:** `i7` with its fixed rules is scored on both, then the scene fallback is chosen exactly as written at 08:57, with these
  arms in place of the 128-frame ones. The 128-frame results stay in this report as the first run.
- **Descriptive only:** the null and A17 alone on the paste set (the floor), and the opt-in against A17 on both arms.
- **If A17 alone fails a row on the 512-frame paste set,** that is a finding about the production default and is reported to the user.
  It does not change A17's held-out rule.

**The held-out sets.** As written at 08:57, except that the jump and paste arms use all 512 frames of each set.
- A17 passes a set if every R1 row passes on its clean and perturbed subsets; its jump and paste results are reported, descriptive only.
- The opt-in passes a set if every R1 row passes in all five arms.

### Frozen settings for the held-out sets (2026-12-19, 13:38, before `test7` and `test8` exist)

Nothing below changes after this point; each set is scored once with it (`bench/heldout_job.sh`).
- **A17, the production default:** `checkpoints/a14_s2` with `weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h` and the kernel
  flags of `bench/kernel_flags.sh`, unchanged since 2026-12-17. Scored by `bench/score_r1_dir.sh` on its clean and perturbed subsets.
- **The derivative opt-in, `i7`:**
  - `checkpoints/i7`, 8 directions; the original model's lane `weights=q1v,kernels=best,schedule=euler10`; A17 as the fallback.
  - Fallbacks, in order: "age" (no prepare on the frame just before, captured at most 1.5 periods earlier), "prompt"; then after the
    call: "change" (image change above 0.05), "size" (correction size above 1.85, in `results/derivative_size_sd.json`'s units), "scene"
    (`top8` above 0.784670233156407; `pi05_vllm/derivative_rules.SCENE_STAT`, `MAX_SCENE`).
  - Scored by `bench/derivative_lane_score.py --limits 1.85 --scene-stats top8 --scene-limits 0.784670233156407` on five arms: clean,
    both frames changed, only the newest changed (R1's frames), and jump and paste on all 512 frames.
- **Pass rules:** as written at 08:57 and amended at 13:05. A17: every R1 row on its clean and perturbed subsets; its paste set,
  descriptive. The opt-in: every R1 row in all five arms.
- **Commands:** `scripts/modal_jobs.sh submit <set> bash bench/heldout_job.sh <set> prep`, then
  `scripts/modal_jobs.sh submit <set>_pick bash bench/heldout_job.sh <set> pick i7 --scene-stats top8 --scene-limits 0.784670233156407`.

### Results, phases 1, 2 and 4 (2026-12-19)

**Phase 1: the opt-in at a 15 Hz frame clock** (job `clock`, `bench/clock_job.sh`, RTX PRO 6000). `bench/derivative_clock.py` sends the
frames of six DROID-100 episodes on a 15 Hz clock, each arriving |N(0, 2 ms)| late, 1% dropped, with bursts of forced image-change
fallbacks. The worker is the server's own (`DerivativeService`). Latency runs from a frame's arrival to its answer and includes any
wait behind a prepare. Timing only: DROID-100 may overlap training episodes.

| Run | Minutes | Answers | p50 | p90 | p99 | p99.9 | Max | Mean | Derivative answers | GPU busy |
|---|---|---|---|---|---|---|---|---|---|---|
| A17 alone, a call every frame | 15 | 13,373 | 8.84 | 9.15 | 9.38 | 9.68 | 17.54 | 8.89 | - | 13% |
| Opt-in, rules before 2026-12-19, every frame | 15 | 13,373 | 1.60 | 2.00 | 10.14 | 10.49 | 11.67 | 2.19 | 93.1% | 82% |
| Opt-in, new rules, every frame | 45 | 40,104 | 2.04 | 2.29 | 10.43 | 10.72 | 25.03 | 2.54 | 92.1% | 82% |
| Opt-in, new rules, a call every 8 frames | 15 | 1,670 | 2.20 | 9.08 | 10.97 | 28.98 | 100.77 | 3.04 | 89.1% | 11% |

*Milliseconds from arrival.*

- **Fallbacks.** Under the new rules, at a call every frame, the p50 from arrival by reason is:
  - derivative 2.00 ms;
  - "age" 8.79 ms;
  - "change" 8.84 ms (9.98 under the old rules: deciding the check first saves 1.1 ms);
  - "prompt" 8.75 ms;
  - "size" 10.27 ms.
- **Skipped prepares and overruns.** In 45 minutes:
  - the deadline rule skipped 38 prepares;
  - 392 were skipped because the frame before had been dropped;
  - 0.32% of prepares were still running when the next frame arrived (overrun p50 0.79 ms, max 23.1 ms).
- **The every-8 run's 100.8 ms maximum** is an answer that waited 99 ms behind a prepare that took 164 ms.
  - Its prepares take 56.7 ms p50, against 53.7 ms when the GPU is busy every frame.
- **The old benchmark's mode** (`--sanity`), as a cross-check:
  - call 1.38 ms p50; job `dl_i7` measured 1.47 ms;
  - call with both checks and no fallback: 1.42 ms;
  - an image-change fallback decided first: 8.37 ms;
  - prepare: 53.4 ms p50 and 54.8 ms p99.
- **Derivative answers are 0.41 ms slower under the new rules** (2.00 against 1.59 ms p50).
  - The sanity mode puts the change check, which now runs before the call, at 0.04 ms.
  - The compiled check released the GIL to other threads; it now keeps it, and answers are timed part by part. Job `verify`, below,
    shows where the rest goes: the check now runs before the call instead of beside it.
- **GPU clock.**
  - At a call every frame: 2,355-2,385 MHz, at most 63 °C, 420 W mean.
  - The two mostly idle runs (A17 alone, every 8 frames) report a throttle reason on every one-second sample, at 2,310-2,347 MHz. Which reason was not recorded; the harness now records the masks.

**The server end to end** (job `clock`, `bench/serve_e2e.py`; client and server in one container).
- **A17 (`--preset a17`):**
  - openpi's `WebsocketClientPolicy` receives the in-process lane's actions bitwise, for the same noise.
  - At 15 Hz the round trip takes 9.51 ms p50, 10.50 ms p99 and 12.6 ms max (the server's part: 8.66 ms p50, 9.06 ms p99). **Pass.**
- **Derivative: failed.**
  - The 13 answers of the equality pass were bitwise equal to the in-process lane's. The first answer's reason differed, though: "prompt" served against "age" in process, because the label depended on what an earlier stream had left behind. `why_stale` now checks frame identity before the prompt.
  - The 15 Hz pass answered all 600 calls from A17, and the check did not look at that. Seldom prepares (one every 1.6 s in the equality pass) take longer, and they had pushed the deadline rule's median up. From then on, the prepare after every fallback was skipped, so the next call fell back too, and no prepare ran to bring the median down.
  - The rule now uses the 10th percentile of its window. After a deadline skip, the next prepare runs if one started on its frame's arrival would fit (`derivative_rules.PrepClock`). A GPU whose prepare never fits within a period is never forced.
  - The check now requires at least 80% derivative answers in the 15 Hz pass. Job `verify` re-checks all of these changes (below).

**The lane's reproducibility.**
- **The failure.** Job `clock`'s `lane_equal` failed. On 4 dev frames the base actions were bitwise equal to job `dr1_i7`'s, but the
  correction `lin1` was up to 0.0044 off, at a scale of 0.415.
- **The bisect** (`bench/lane_repro.py`, the lane run as the R1 sampler runs it):
  - the code at commit 5bbda6c reproduces `dr1_i7` bitwise, twice in one process;
  - the new code does too once `change.warm()`, the Numba compile added to `DerivativeLane.__init__` that morning, is made a no-op.
  - In the R1 sampler itself, though, removing the line changed nothing: job `verify`'s samples were bitwise the same as job `clock`'s.
    So the history that reproduces `dr1_i7` is more than "no Numba compile before the first capture", and was not found.
- **How large the effect is.** The graph's `J` depends on the process's history.
  - In a process whose first prepare is on frame 0, the graph's `J` equals an eager computation's bitwise (`bench/lane_sensitivity.py`).
    When frame 3 comes first, the two differ by 0.5% in the sum of |J| (`bench/lane_trace.py`).
  - Moving one of `h1`'s 589,824 entries by one bf16 step changes all but 2 of `J`'s 4.7 million entries. The largest change is 5-6% of
    `J`'s largest entry, and the sum of |J| moves by 0.1-0.2%.
  - The differences between histories are of that size: up to 0.15% in the sum of |J| per frame.
  - They are therefore the FP8 prefix backward's rounding, not a read of stale memory. Filling every free block of the pools and of
    ordinary memory with 0xFF before each prepare and call changed nothing (`bench/lane_poison.py`). The prepare, the call and the original
    model's graph replay in order on one stream.
- **In R1's terms the effect is negligible.** Against `dr1_i7`'s samples:
  - the action samples' mean (base + lin1, 64 per frame) moves by at most 0.26% of their spread (median 0.004%);
  - their spread changes by at most 0.35%;
  - R1's own mean shift (`scripts/dist_gate.py`: over the 8 executed rows, in units of the pooled sample sd) moves by at most 0.0009 on any
    frame and 0.0002 over the 4 frames, against its 0.05 limit. The R1 results stand; they were not re-run.
- **What changed.**
  - `bench/lane_equal.py` now requires the base actions bitwise equal, and `lin1` bitwise equal or within 1% of the action samples' spread.
    Job `verify`'s samples pass.
  - `change.warm()` stays in `__init__`; it does not settle the history. The server against an in-process lane, on the same 13 answers:
    bitwise equal in job `clock` (with the line), 1.2e-4 apart in job `verify` (without it), 1.2e-3 apart in a re-run (with it again).
  - `bench/serve_e2e.py` now requires A17's answers within 1e-3 and the derivative's within 0.01 (robot units), and saves both. A wrong
    noise or prepare moves an answer by 0.05 or more.

**The afternoon fixes, re-checked** (job `verify`, `bench/verify_job.sh`, 12:16-12:37).
- **CPU tests:** 92 passed.
- **End to end: PASS.**
  - The reasons of the 13 equality-pass answers match the in-process lane's, and the actions agree within 1.2e-4 (tolerance 1e-3; this
    run was without `change.warm()`).
  - At 15 Hz, 565 of 600 answers came from the derivative (94.2%), against 0 before. The rest fell back: 2 "age", 6 "change", 2
    "prompt", 25 "size".
  - The server's part takes 1.85 ms p50, 10.32 ms p99 and 10.87 ms max; the round trip 3.41 ms p50 and 11.92 ms p99.
  - The server logged 616 prepares, none skipped for the deadline and none forced.
- **Clock, new rules, a call every frame, 15 minutes:**
  - from arrival: p50 1.99 ms, p90 2.26, p99 10.46, p99.9 10.73, max 19.8;
  - 92.4% derivative answers, at 1.93 ms p50;
  - 5 deadline skips, no forced prepare, overruns on 0.27% of frames;
  - NVML: no throttle reason on any of 900 samples, 2,340-2,385 MHz.
- **Where a derivative answer's time goes** (p50): the checks before the call 0.127 ms, the call 1.50 ms, the scene statistic 0.016 ms.
  - The service's own work and the wait add about 0.3 ms. That part was not traced further.
- **Keeping the GIL in the change check** brought derivative answers from 2.00 to 1.93 ms p50.
- **The check decided first (fix 4A) does not pay for itself.**
  - It saves 1.1 ms on image-change fallbacks: 8.84 ms against 9.98 ms under the old rules, on 1.7% of answers.
  - It costs 0.127 ms on every answer that runs the call: derivative answers and size fallbacks. The plan estimated 0.05 ms.
  - Under the new rules the opt-in's p99 is 10.46 ms and its mean 2.50 ms, against 10.14 and 2.19 under the old rules. The p99 lies among
    the size fallbacks, which no check before the call can catch.
  - The decisions are the same either way, so R1 is unaffected. Reported to the user, who chose to revert it: the check runs beside the
    call again (`pi05_vllm/derivative_lane.py`, `call_or_full`), re-timed below.

**The revert of fix 4A, re-checked** (job `verify2`, `bench/verify_job.sh 15 revert4a`, 13:06-13:23). The change check runs on the CPU
while the GPU runs the call again; the decisions are the same.
- CPU tests: 92 passed. End to end (`bench/serve_e2e.py`): PASS. The reasons match, A17's answers are bitwise equal to the in-process
  lane's, the derivative's differ by 1.2e-4 at most, and the 15 Hz pass answers 93.5% from the derivative (server total 1.92 ms p50,
  10.34 ms p99).
- Clock, new rules, a call every frame, 15 minutes (`results/clock/new_every1_revert4a.json`), against the same run before the revert:

| Answers | Share | Before: p50 / p99 / max | After: p50 / p99 / max |
|---|---|---|---|
| All, from arrival | 100% | 1.99 / 10.46 / 19.8 (p99.9 10.73, mean 2.50) | **1.63 / 10.27 / 12.4** (p99.9 10.62, mean 2.29) |
| Derivative | 92.3% | 1.93 / 2.33 / 19.8 | 1.63 / 2.11 / 6.1 |
| Image-change fallback | 1.6% | 8.86 / 9.26 / 10.5 | 10.04 / 11.62 / 12.4 |
| Size fallback | 3.8% | 10.25 / 10.85 / 13.4 | 10.01 / 10.65 / 11.3 |
| Age fallback | 1.9% | 8.78 / 9.15 / 11.6 | 8.66 / 9.11 / 9.8 |

  - A derivative answer is 0.31 ms faster (p50) in this run, but only the check's 0.12 ms is dependable. The rest varies from run to
    run: across the three runs of the afternoon, the call takes 1.42-1.51 ms p50 and the untraced rest of the answer 0.18-0.30 ms
    (job `verify3`, below, has the revert too and 1.86 ms).
  - The opt-in is back at its old rules' numbers (1.60 / 10.14 / 10.49 ms, mean 2.19) with the new rules' safety: frame identity, the
    deadline rule, and A17 as the fallback.
  - The GPU is 82% busy, the prepares take 53.7 ms p50 and 55.9 ms at most, 5 prepares were skipped by the deadline rule, none forced,
    and 0.28% of frames overran (at most 4.6 ms). NVML: no throttle reason in 900 samples, 2,347-2,385 MHz.
- `lane_equal` **failed** (`bench/lane_equal.py`): the base actions are bitwise equal, but `lin1`'s effect on the 4 frames' action samples
  is 0.024 of their spread, against the check's 0.01. In R1's own units the drift is 0.026 on a frame and 0.0065 over the 4 frames, where
  job `verify` had 0.0009 and 0.0002 with the same sampler code. See "The lane's run-to-run drift" below.

**The opt-in as frozen, timed** (job `verify3`, `bench/verify_job.sh 15 frozen`, 13:41-13:58; the scene fallback on, `top8` above
0.784670). CPU tests: 92 passed. End to end: PASS (reasons match; A17 and the derivative both bitwise equal to the in-process lanes this
time; 94.2% derivative answers at 15 Hz, server total 1.99 ms p50). `lane_equal`: PASS.

| Answers | Share | p50 | p99 | Max |
|---|---|---|---|---|
| All, from arrival | 100% | **1.90** | **10.45** | **12.8** (p90 2.23, p99.9 10.81, mean 2.47) |
| Derivative | 92.2% | 1.86 | 2.26 | 4.3 |
| Image-change fallback | 1.6% | 10.21 | 11.30 | 12.8 |
| Size fallback | 3.8% | 10.22 | 10.81 | 12.6 |
| Scene fallback | 0.06% | 10.15 | 10.62 | 10.6 |
| Age / prompt fallback | 2.0% / 0.3% | 8.86 / 8.74 | 9.19 / 9.14 | 9.3 / 9.2 |

- The scene statistic costs 0.046 ms p50 (`top8` sorts each camera's patches; `max` took 0.015). The rest of the 0.24 ms against job
  `verify2` is the run-to-run variation above (call 1.51 ms, untraced rest 0.30 ms).
- GPU 83% busy; prepares 54.0 ms p50, 55.7 ms at most; 16 deadline skips, none forced; 0.34% of frames overran. NVML: no throttle
  reason, 2,377 MHz p50, 423 W mean.

**The lane's run-to-run drift** (job `drift`, `bench/drift_job.sh`, 13:27-13:31). In each of 4 RTX containers: `bench/lane_repro.py` with
the lane committed at 5bbda6c (`head`) and with today's (`new`, twice in one process), on `lane_equal`'s 4 dev frames. All 4 hosts
had driver 620.70.10 (two VBIOS versions).
- **Within a process the lane is repeatable:** today's lane gave bitwise the same samples twice in every container.
- **Across processes it is not, with the old code or the new:**
  - `lin1` lands in one of a few states, the same for both versions: 0.0019 off `dr1_i7`'s in 6 of the 8 runs and 0.0044 off in 2
    (one `head`, one `new`). `new` and `head` in the same container agree bitwise in 2 containers and differ by 0.003 in the other 2.
  - Neither version reproduces `dr1_i7` bitwise on these hosts. The earlier bisect's bitwise reproduction (above) held on its own host
    only.
  - The drift is therefore the lane's history and host dependence, not a change made today.
- **Its size in R1's units, over every run so far** (the per-frame mean over samples and the 8 executed rows, over the pooled sd):
  - 10 of 11 runs (jobs `clock` and `verify`, and the 8 of job `drift`): at most 0.00095 on a frame and 0.0002 over the 4 frames;
  - job `verify2`: 0.026 on a frame and 0.0065 over the 4 frames, R1's limit being 0.05.
  - How often a process lands that far off, and what that does over 512 frames, was not measured. A shift of 0.0065 on every frame
    would use 13% of R1's margin. The held-out sets are sampled in new processes, so their results include this variation.
- `bench/lane_equal.py` keeps its rule. It fails in a run like `verify2`; `bench/drift_job.sh` tells such a run from a code change.

**Phase 3: the scene arms on dev** (job `scene`, `bench/scene_job.sh`, 12:40-12:49). `i7` with its fixed rules (image change 0.05, size
1.85, A17 as the fallback), 64 samples per frame:

| Arm | Frames | Fallback | Largest shift bound | Energy bound (mean / p95) | Out-of-cloud bound | Failed rows |
|---|---|---|---|---|---|---|
| Clean | 512 | 21.1% | 0.042 (j4) | 0.0118 / 0.049 | +1.53 | - |
| Both frames changed | 768 | 20.9% | 0.032 (j1) | 0.0093 / 0.039 | +1.12 | - |
| Only the newest changed | 768 | 90.2% | 0.035 (j1) | 0.0117 / 0.043 | +1.27 | - |
| Jump | 128 | 78.6% | 0.078 (j4) | 0.0146 / 0.062 | +1.92 | mean shift |
| Paste | 128 | 67.9% | 0.075 (j3) | 0.0222 / 0.128 | +2.47 | mean shift, spread |

- **No scene fallback qualifies.** None of the 18 combinations of statistic (`max`, `top8`, `mean`) and limit (p99 to p80) passes
  jump and paste. At `mean`'s 80th percentile, 10.7 points more of the clean frames fall back, and both arms still fail. Under the rule
  written at 08:57 there is therefore no scene fallback.
- **The rule could not be met by anything: my error in writing it.** At 128 frames, R1's bounds are about twice as wide as at the 512
  frames its limits were set for (`bench/subset_gate.py`, `results/check/{jump,paste}_gate_{null,a17}.json`):
  - the null (the lossless model against itself, other noise) fails the mean-shift row on both arms: jump 0.061 (grip), paste 0.053 (j6);
  - A17 alone fails it too: jump 0.065 (j2), paste 0.070 (j3). (On paste its spread ratio, 0.954, failed the 0.95 limit as first
    scored; A17's own rule as a sampler head, 0.80-1.05 (`--step-reduction`, as R1's tables apply it), passes it. Corrected at 14:10.)
- **Against A17 on the same frames, the opt-in is worse where the scene changes.** This is the blind spot:
  - pasted objects: energy p95 bound 0.128 against A17's 0.053, out-of-cloud +2.47 against +1.31 points. The image-change check passes
    32% of these calls to the derivative;
  - jumps: shift 0.078 against 0.065, out-of-cloud +1.92 against +1.55.
- **A17 on pasted objects** narrows the action distribution (spread ratio 0.954, where the null gives 1.000), as it does on clean frames
  (0.96-0.97). Its own spread rule as a sampler head (0.80-1.05) allows that.
- **What the held-out rule needs.** The opt-in's rule for `test7` and `test8` (every R1 row in all five arms) inherits the same flaw: on
  128-frame scene arms it fails whatever the opt-in does. Amended before any 512-frame sample (above, 13:05): both arms are rebuilt on
  all 512 frames.

**Phase 3, second run: 512-frame scene arms** (job `scene512`, `bench/scene_job.sh i7 512`, 13:06-13:19, under the amendment of 13:05).

`i7` with its fixed rules (image change 0.05, size 1.85, A17 as the fallback), no scene fallback:

| Arm | Frames | Fallback | Largest shift bound | Energy bound (mean / p95) | Out-of-cloud bound | Failed rows |
|---|---|---|---|---|---|---|
| Clean | 512 | 21.1% | 0.042 (j4) | 0.0118 / 0.049 | +1.53 | - |
| Both frames changed | 768 | 20.9% | 0.032 (j1) | 0.0093 / 0.039 | +1.12 | - |
| Only the newest changed | 768 | 90.2% | 0.035 (j1) | 0.0117 / 0.043 | +1.27 | - |
| Jump | 512 | 79.4% | 0.033 (j2) | 0.0214 / 0.076 | **+3.28** | out of cloud |
| Paste | 512 | 70.7% | **0.050** (j2) | 0.0251 / 0.094 | +2.01 | - (shift at the limit) |

- **At 512 frames the gate works as intended.** On the paste set, the null passes (shift 0.026, energy 0.0006 / 0.015) and so does
  A17 alone (shift 0.037, energy 0.015 / 0.053, out-of-cloud +1.81, spread 0.968 within [0.959, 0.977]). On the jump frames, A17 alone
  also passes (shift 0.031, energy 0.015 / 0.052, out-of-cloud +2.15). The 128-frame first run's failures of the null and of A17 were
  its size. A17's spread ratio, 0.954 there, is 0.968 here; it passes both A17's own rule as a sampler head (0.80-1.05) and the 0.95
  limit.
- **Without a scene fallback the opt-in fails jump** (out-of-cloud +3.28 against the limit of 3 points), and its paste shift bound sits
  at the limit. Against A17 on the same frames it is clearly worse on both: energy p95 0.076 and 0.094 against 0.052 and 0.053.
- **The scene rule's choice** (as written at 08:57): `top8` (the mean of the 8 patches whose SigLIP layer-14 state changed most,
  relative to the earlier frame's, the larger camera's value) above **0.784670**, its 98th percentile on the clean dev frames. It adds
  0.29% fallbacks on clean frames. Of the 18 combinations, 15 pass every row in all five arms and 11 of those also keep every shift
  bound at or under 0.045; this is the one of the 11 with the fewest extra fallbacks. With it:

| Arm | Fallback | Largest shift bound | Energy bound (mean / p95) | Out-of-cloud bound | Spread interval | R1 |
|---|---|---|---|---|---|---|
| Clean | 21.4% | 0.042 (j4) | 0.0117 / 0.049 | +1.51 | [0.980, 1.003] | PASS |
| Both frames changed | 21.2% | 0.031 (j1) | 0.0093 / 0.039 | +1.12 | [0.966, 0.980] | PASS |
| Only the newest changed | 90.3% | 0.035 (j1) | 0.0117 / 0.043 | +1.27 | [0.958, 0.972] | PASS |
| Jump | 86.2% | 0.029 (j2) | 0.0175 / 0.058 | +2.36 | [0.966, 0.983] | PASS |
| Paste | 96.9% | 0.039 (j1) | 0.0149 / 0.052 | +1.77 | [0.959, 0.977] | PASS |

- **What the scene fallback does.** It sends 96.9% of the paste calls and 86.2% of the jump calls to A17, against 70.7% and 79.4% with
  the image-change and size checks alone, at 0.29% more fallbacks on unchanged frames. The opt-in then has no remaining dev blind spot
  among these arms, but only because most scene changes go to A17: where the scene changes, it is A17.
- **The choice is not robust.** The results are not monotone in the limit. `top8` at its 95th percentile (1.9% extra) passes every row
  but has a shift bound over 0.045, while its 98th and 90th percentiles qualify. `mean` fails a row at its 98th percentile and passes at
  its 99th. The held-out sets judge the pick as it is.

**Phase 2: L4 and L40S** (job `proxy`, `bench/proxy_job.sh`, both sm_89). Latency in ms, p50, 500 back-to-back calls. "Tuned" means the
kernel flags of `bench/kernel_flags.sh`; their tiles were tuned on the RTX PRO 6000. The fast lane is the lossless baseline. `bench/aot_check.py` compiles every Triton kernel for sm_89.

| GPU | A17, tuned | A17, plain | Fast lane, tuned | Fast lane, plain | A17 stages, tuned (vision / prefix / denoise) |
|---|---|---|---|---|---|
| RTX PRO 6000 (job `a17_h`) | 8.21 | - | - | - | 2.23 / 4.56 / 1.29 |
| L40S | 21.34 | 24.71 | 31.75 | 29.26 | 2.99 / 15.95 / 2.29 |
| L4 | 62.06 | 73.90 | 127.25 | 115.87 | 9.62 / 47.14 / 6.41 |

- **On sm_89, A17's FP8 prefix is no faster than the bf16 prefix** of the fast lane (L40S 15.95 ms against 14.3-14.6 ms).
  - The flags help A17 (-3.4 ms and -11.8 ms) but slow the fast lane (+2.5 ms and +11.4 ms).
- **Only A17 with the tuned flags fits the L4's 15 Hz frame period.**
  - Paced at 15 Hz, A17 tuned had no late starts.
  - A17 plain and the fast lane started late on 198 or 199 of 200 frames.
- **The derivative on the L40S.**
  - Calls take 2.0 ms p50, and prepares 98 ms (tuned flags) to 101 ms (plain), more than the 66.7 ms period.
  - Under the deadline rule every prepare is therefore skipped, and every call goes to A17 (23.4 ms at 15 Hz in the benchmark's fallback mode).

**The roofline** (`bench/roofline.py`, `results/roofline.json`; run on a Modal CPU).
- **Method.** Weight bytes and FLOPs per call come from the checkpoint's headers and the quantization artifacts. For each stage, the larger of bytes ÷ bandwidth and FLOPs ÷ peak is taken, and the stages are summed.
- **A17's work.** It reads 3.12 GB of weights, 2.34 GB of them in FP8, and does 2.1 TFLOP in FP8 and 0.27 in bf16.
- **A17's floor:**
  - RTX PRO 6000: 3.16 ms (measured 8.21 ms, efficiency 0.385);
  - L40S and L4: efficiency 0.216 and 0.222;
  - Jetson AGX Thor T5000 (273 GB/s): 11.4 ms, or 17.2 ms counting activations;
  - Orin 64GB, which has no FP8: 62.3 ms.
- **Estimates from the measured efficiencies:** A17 on Thor 28.5-51.3 ms, on Orin 158-312 ms.
- **The derivative's prepare**, scaled from the RTX by the ratios of compute and of bandwidth:
  - L40S 73-98 ms (measured 98 ms);
  - L4 220-282 ms;
  - Thor 103-310 ms.
  - It fits within the 15 Hz period only on the RTX PRO 6000.
- **The lossless floor** on the RTX PRO 6000 is 9.37 ms.
- **4 ms on a Jetson** would need a model that reads about 1 GB per call, and this project has none.

**Phase 4: LIBERO, the design with the exact derivative** (job `libderiv`, `bench/libero_deriv_job.sh`, Modal, Mesa renderer).
- **Setup.**
  - The smoke test passed 4 of 4.
  - The size limit, from 50 random-placement episodes (2,808 calls, 165 image-change fallbacks), is 0.2921: 21.1% of calls fall back for either reason, `i7`'s share.
- **Result on libero_10 (500 pairs): PASS.**
  - The reference succeeds in 92.8% of episodes and the derivative arm in 93.2%: +0.4 points, standard error 1.27.
  - The one-sided 95% lower bounds are -1.69 points (normal) and -1.6 points (bootstrap), both above the -2-point margin.
  - In 19 pairs only the reference succeeds; in 21, only the derivative arm.
- **Per task, successes out of 50 (reference / derivative):** 49/48, 49/50, 47/48, 48/49, 48/49, 50/49, 45/46, 49/50, 34/30, 45/47.
- **Calls:** of 28,183 calls, 79.6% were answered by the derivative, 14.3% fell back on size and 6.1% on image change.
- **Descriptive only:**
  - The gripper switches 5.89 times per episode under the derivative, against 5.09 for the reference.
  - Episodes average 279.0 steps, against 275.9.
- **Speed.** The server takes 219.6 ms per call with the fp32 exact derivative, against the reference's 20.8 ms: this is a closed-loop test, not a fast server.
- **What it does not test:** `i7` itself, the state terms, or camera frames. See the rules above.

### Results, phase 5: the held-out sets `test7` and `test8` (2026-12-19)

Jobs `test7` and `test8` (`bench/heldout_job.sh <set> prep`, 13:38-14:01) built the sets after the settings were frozen at 13:38: 512
frames each from 16 shards that no training set and none of the 7 existing sets use. Jobs `test7_pick` and `test8_pick` (14:07-14:33)
sampled the opt-in's lane in 8 new processes per set and scored it once. Nothing was tuned on either set.

**A17, the production default** (its rule: every R1 row on the clean and perturbed subsets; `bench/score_r1_dir.sh`):

| Set | Subset | Largest shift bound | Energy bound (mean / p95) | Out-of-cloud bound | Spread (interval) | R1 |
|---|---|---|---|---|---|---|
| test7 | clean | 0.028 (j4) | 0.0147 / 0.050 | 1.64 | 0.963 [0.955, 0.971] | PASS |
| test7 | perturbed | 0.043 (grip) | 0.0097 / 0.035 | 0.73 | 0.956 [0.947, 0.965] | PASS |
| test8 | clean | 0.036 (j1) | 0.0145 / 0.048 | 1.59 | 0.966 [0.958, 0.974] | PASS |
| test8 | perturbed | 0.046 (j1) | 0.0116 / 0.043 | 0.81 | 0.963 [0.953, 0.973] | PASS |

- **A17 passes both.** It has now passed all four held-out sets it was scored on (test5 to test8), each scored once.
- **On the 512-frame paste sets** (descriptive), the null passes both. A17 passes both under its own spread rule as a sampler head
  (0.80-1.05, `--step-reduction`), as it passes dev's. Under the 0.95 limit for configurations that keep all 10 steps, `test7`'s interval
  (0.957, [0.9485, 0.966]) would miss by 0.0015; that check was first run without the flag, by my error, and corrected at 14:10.

**The derivative opt-in `i7`, frozen settings** (`bench/derivative_lane_score.py --limits 1.85 --scene-stats top8 --scene-limits
0.784670233156407`; its rule: every R1 row in all five arms):

| Arm | test7: fallback, largest shift bound, energy (mean / p95), out-of-cloud, spread interval | R1 | test8: the same | R1 |
|---|---|---|---|---|
| Clean | 20.1%, 0.020 (j5), 0.0110 / 0.044, +1.18, [0.970, 0.984] | PASS | 23.6%, 0.042 (grip), 0.0111 / 0.043, +1.10, [0.973, 0.988] | PASS |
| Both frames changed | 19.4%, 0.033 (grip), 0.0089 / 0.035, +0.80, [0.958, 0.972] | PASS | 19.9%, 0.028 (j1), 0.0087 / 0.035, +0.49, [0.965, 0.981] | PASS |
| Only the newest changed | 90.8%, 0.041 (grip), 0.0100 / 0.036, +0.82, [0.950, 0.967] | PASS | 89.5%, 0.046 (j1), 0.0122 / 0.043, +0.74, [0.955, 0.973] | PASS |
| Jump | 85.0%, 0.040 (j2), 0.0193 / 0.067, +2.07, [0.956, 0.975] | PASS | 85.5%, 0.033 (grip), 0.0152 / 0.055, +1.66, [0.962, 0.979] | PASS |
| Paste | 96.5%, 0.035 (j4), 0.0150 / 0.046, +1.56, **[0.9483, 0.966]** | **fail (spread)** | 96.8%, 0.041 (grip), 0.0149 / 0.056, +1.59, [0.957, 0.975] | PASS |

The scene fallback added 0.3% (test7) and 0.6% (test8) fallbacks on clean frames.

- **The opt-in fails `test7` and passes `test8`.** On `test7` one row of 35 fails: the paste arm's spread, whose interval reaches 0.9483
  against the limit of 0.95.
- **The failure is its fallback's.** A17 answers 96.5% of those calls and narrows the spread by itself (0.957, [0.9485, 0.966] alone).
  The opt-in is judged with the 0.95 limit, A17 with 0.80. Where the opt-in falls back most, its spread is A17's: `test7`'s
  only-the-newest arm (90.8% fallback) sits exactly at 0.950 too.
- **Its record on held-out sets:** `test6` passed (three arms, before the scene fallback), `test8` passed and `test7` failed by 0.0017 on
  one row. The rules stay as frozen; nothing is re-scored.
- **The run-to-run drift** of the lane (above) is part of these results: each set's lane samples came from 8 new processes.

### The production table (2026-12-19)

RTX PRO 6000. Latency runs from a frame's arrival at a 15 Hz clock (`bench/derivative_clock.py`, 15 minutes) where the clock measured it.
Lossless and H2 were not run on the clock; their rows give the engine's own timing (`bench/ladder.py`, 1,000 calls) instead. GPU time per
answer includes the opt-in's prepares. Robots per GPU is a throughput bound from GPU time alone: `floor(66.7 ms / GPU ms per answer)`
for a call every frame, and `floor(8 x 66.7 ms / GPU ms)` on openpi's 8-step schedule. With k robots on one GPU, an answer can also wait
behind up to k - 1 other robots' calls; no run here measured that.

| Mode | p50 | p99 | p99.9 | Max | GPU ms per answer | GPU busy, every frame | GPU busy, every 8 frames | Robots per GPU (every frame / every 8) | Held-out R1 (each scored once) | Closed loop |
|---|---|---|---|---|---|---|---|---|---|---|
| Lossless | 24.6 (engine) | - | - | - | about 24.6 | about 37% | about 5% | 2 / 21 | the reference | LIBERO's reference |
| H2 | 8.53 (engine) | 8.78 (engine) | - | - | about 8.5 | about 13% | about 2% | 7 / 62 | 4 of 6 sets; misses test2 (clean) and test6 (perturbed) by 0.001 | not tested |
| **A17, the default** | 8.84 | 9.38 | 9.68 | 17.5 | 8.8 | 13% | about 2% | 7 / 60 | **test5, test6, test7, test8: all pass** | not tested |
| Opt-in `i7`, frozen settings, a call every frame | 1.90 | 10.45 | 10.81 | 12.8 | 55.7 | 83% | - | 1, by design | test6 PASS (three arms, before the scene fallback); test7 fail (1 of 35 rows: the paste arm's spread, A17's); test8 PASS | its design passes LIBERO (the exact derivative, not `i7`; 93.2% vs 92.8% over 500 pairs) |
| Opt-in, a call every 8 frames (rules of 13:00, no scene fallback) | 2.20 | 10.97 | 28.98 | 100.8 | 59.2 | - | 11% | 1 | as above | as above |

- **What A17 needs:** a GPU of this class. It takes 21.3 ms p50 on an L40S and 62.1 ms on an L4, and the roofline puts it at 28-51 ms
  on a Jetson AGX Thor (Phase 2).
- **What the opt-in needs:** one robot on its own RTX PRO 6000, 15 Hz, and a call on the frame right after a prepare. Where that does not
  hold it answers with A17: on an L40S, where a prepare takes 98 ms, every call goes to A17.
- **The opt-in's tail is A17's plus its own work.** p99 and above are its fallbacks: the call (1.5 ms) and A17 (8.4 ms) both ran. On the
  8-step schedule a call can also wait behind a slow prepare (99 ms once in 15 minutes).

## Standalone zero-vLLM EdgeEngine, multi-arch kernels, and production hardening (2026-12-20)

Replaced the vLLM-coupled runtime with a standalone zero-vLLM edge engine (`pi05_vllm/edge/`, `vllm_imported: false` across every GPU
and recipe), added multi-architecture Triton ops and profiles (`sm_87`, `sm_89`, `sm_110`, `sm_120`; 0 AOT failures and 0 B register
spills), fixed the low-SM cooperative barrier deadlock in `ops/expert_attn.py::coop_ok()`, switched host synchronization to
`torch.cuda.Event(blocking=True)` (`99% -> 2-9%` CPU), added GPU-side bilinear resize and zero-copy POSIX shared-memory IPC
(`pi05_vllm/ipc_shm.py`), hardened `scripts/serve_openpi_ws.py` (single-session lock `1013`, drop-stale latest-frame queue, `/readyz`,
optional `--auth-token`, payload/shape/finite validation), and retired `i7` to deprecated opt-in status.

### Key kernel & latency findings (EdgeEngine, 15 Hz paced, `vllm_imported: false`)

Switching `sm89_l4`, `sm89_l40s`, and `sm110_thor` from `torch._scaled_mm` (cuBLAS) to our split-K `TritonFp8Op` (`ops/w4a8.py::fp8_gemm`)
eliminated the SM89 FP8 bottleneck, accelerating strict FP8 `A17` by **2.35x on L4** (`84.74 -> 36.04 ms`, `0/150` overruns at 15 Hz) and
**2.06x on L40S** (`28.82 -> 14.02 ms`, beating the legacy vLLM L40S run of `21.3 ms`). On RTX PRO 6000, `QuackNvfp4Op` with deterministic
`split_k=4` (`SERIAL`) on hybrid `q4nv_h` reached **7.63 ms GPU / 7.96 ms wall p50** (`11.4%` GPU busy at 15 Hz).

| Preset / Mode | Deployed weights | RTX PRO 6000 GPU / Wall / WS p50 (busy) | L40S paced p50 (busy) | L4 (72W Thor BW proxy) paced p50 (overruns) | Calibrated Thor / Orin est. |
|---|---|---|---|---|---|
| **`a17` / `jetson-thor`** (`q1v`, FP8 + split-K `TritonFp8Op`) | 3.12 GB | 8.19 / 8.51 / 9.71 ms (12.3%) | 14.02 ms (21.1%) | 36.04 ms (0/150, max 37.28) | 27.6-37.6 ms (Thor) |
| **`a17-w4a8`** (`q4a8_s3`, 12x `lin4` + 18x `int4_g128` + selective FP8) | 2.52 GB | 8.64 / 8.93 / 10.36 ms (13.0%) | 14.21 ms (22.0%, 15.27 WS) | 37.90 ms (0/150, 40.07 WS) | 24.7-31.8 ms (Thor) |
| `a17-nvfp4` (`q4nv_h`, experimental opt-in) | 2.43 GB | 7.63 / 7.96 ms (11.4%) | - | - | ~28.3 ms (Thor) |
| `jetson-orin` (`q4w16`, W4A16 no-FP8 fallback) | 1.93 GB | - | - | 68.83 ms | ~185 ms / 5.4 Hz (Orin) |

### Co-located GPU contention at 15 Hz (`bench/contention_bench.py`, `results/j1_eval/contention_*.json`)

Competing perception workload bursts (`810-2,589` bursts per window, verified `19-46%` actual GPU duty) on a separate CUDA stream while
pi0.5 answers every frame at 15 Hz (`66.7 ms` deadline):

| GPU | Preset | 0% Load p50 / p99 (missed) | ~20% Actual Load p50 / p99 (missed) | ~40% Actual Load p50 / p99 (missed) |
|---|---|---|---|---|
| RTX PRO 6000 | `a17` | 8.72 / 9.18 ms (0/200) | 9.87 / 10.22 ms @ 19.3% (0/200) | 10.95 / 11.42 ms @ 37.6% (0/200) |
| RTX PRO 6000 | `a17-w4a8` | 9.25 / 9.81 ms (0/200) | 10.39 / 10.79 ms @ 19.4% (0/200) | 11.43 / 12.06 ms @ 36.4% (0/200) |
| RTX PRO 6000 | `a17-nvfp4` | 8.28 / 8.77 ms (0/200) | 9.43 / 9.82 ms @ 19.3% (0/200) | 10.44 / 10.81 ms @ 37.2% (0/200) |
| L40S | `a17` | 13.94 / 14.39 ms (0/150) | 15.34 / 17.28 ms @ 21.9% (0/150) | 18.30 / 18.62 ms @ 41.2% (0/150) |
| L40S | `a17-w4a8` | 14.01 / 14.40 ms (0/150) | 15.87 / 17.24 ms @ 21.9% (0/150) | 17.74 / 18.58 ms @ 40.6% (0/150) |
| L4 (72W TDP) | `a17` | 36.08 / 41.93 ms (0/150) | 49.45 / 53.34 ms @ 26.0% (0/150) | 65.54 / 70.30 ms @ 41.4% (39/150) |
| L4 (72W TDP) | `a17-w4a8` | 36.93 / 38.67 ms (0/150) | 49.55 / 52.01 ms @ 23.4% (0/150) | 71.29 / 76.06 ms @ 45.9% (147/150) |

### Fresh held-out DROID `test9` (16 disjoint shards, scored once) & LIBERO closed-loop (1,480 pairs)

- **DROID `test9` (`results/r1_test9_j1/scored/table.json`, `EdgeEngine`, `head_dtype=bf16`):**
  - **`a17`**: **PASS** (5/5 held-out sets `test5`-`test9`; clean `shift +0.038, e_mean 0.0141, ooc +1.75, switch 0.760`; perturbed `shift +0.028, e_mean 0.0106, ooc +0.63, switch 0.867`; 0 fails).
  - **`a17-w4a8`** (passed dev R1 with 0 fails via exact-numerics BF16-Attn LoRA + selective FP8 `[2, 6, 11]`): clean **PASS** (`shift +0.042, e_mean 0.0194, ooc +2.19, switch 0.797`); perturbed 6/7 PASS (`shift +0.037, e_mean 0.0156, ooc +0.92`, missing only `switch` by `0.019` pts: `1.019` vs `1.000`).
  - **`a17-nvfp4`** (experimental diagnostic): FAIL (`clean shift +0.068, ooc +3.14`; `perturbed shift +0.054`).
- **LIBERO-10 paired non-inferiority (`--preset libero-w4a8`, standalone 4-bit `q4a8_f` `EdgeEngine`, Mesa renderer, `-2.0` pt margin):**
  - **Clean (1,000 pairs, `results/j1_libero/ni_clean_1000.json`):** **PASS** — `93.40%` vs `92.20%` lossless (`+1.20` pts, `SE 0.93%`, lower bounds `-0.33` / `-0.30` pts, 49 arm-only vs 37 ref-only wins, `0` errors).
  - **Perturbed (480 pairs across all 6 `perturb.py` kinds, `results/j1_libero/ni_perturbed_480.json`):** **PASS** — `94.79%` vs `91.67%` lossless (`+3.13` pts, `SE 1.27%`, lower bounds `+1.03` / `+1.04` pts, 27 arm-only vs 12 ref-only wins, `0` errors).
- **End-to-end WebSocket parity (`bench/serve_e2e.py edge`, `results/j1_eval/e2e_*.json`):** **PASS** (`max_abs_diff = 0.0`, `bitwise_equal: true`) across RTX (`a17` 9.71 ms / `a17-w4a8` 10.36 ms RTT p50), L40S (15.27 ms RTT p50), and L4 (40.07 ms RTT p50).
- **Preset manifest:** versioned in `results/manifest.json` (`pi05_vllm/manifest.py`) with SHA-256 digests; `a17` / `jetson-thor` are the formally-gated defaults, `a17-w4a8` and `a17-nvfp4` are opt-in.

## Where s1 loses its accuracy (bench/student_swap.py, CPU, 2026-12-16)

Parts of a near-teacher with the same image tokens (`a1_pool`) swapped into `s1`; 24 dev frames, 16 noises, R1's energy
coefficient against the original model.

| SigLIP | Gemma | expert | energy mean / p95 | spread |
|---|---|---|---|---|
| near-teacher | near-teacher | near-teacher | 0.033 / 0.076 | 1.10 |
| s1 | s1 | s1 | 0.276 / 0.494 | 2.14 |
| near-teacher | s1 | s1 | 0.264 / 0.437 | 2.06 |
| near-teacher | near-teacher | s1 | 0.255 / 0.380 | 2.31 |
| s1 | near-teacher | near-teacher | 0.372 / 0.611 | 1.88 |

- **No single part is to blame.** A near-teacher's vision and prefix do not rescue s1's 8-layer expert (0.255), and s1's
  10-layer SigLIP spoils an otherwise accurate model (0.372).
- s1's parts were trained together, so each swap also measures their mismatch. The test rules out "only the prefix needs
  to be better"; it does not prove that an 8-layer expert cannot be accurate.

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
