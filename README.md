# π0.5 (`pi05_droid`) on vLLM 0.31

An out-of-tree vLLM 0.31 plugin that serves Physical Intelligence's π0.5 vision-language-action model (openpi
`pi05_droid` checkpoint), optimized for one robot at batch size 1, with openpi-identical inputs and outputs.

RTX PRO 6000 Blackwell Server Edition (SM120), same GPU and same observations for every row:

| | p50 latency per 15-action chunk | actions/s |
|---|---|---|
| **ours, in-process engine, bf16 (lossless)** | **24.6 ms** (vision 4.1, prefix 9.3, denoise 7.1, host 4.1) | 610 |
| ours, openpi websocket server, client round trip | 25.6 ms (p99 27.4) | 586 |
| ours, `vllm serve` `POST /pooling` (JSON), client round trip | 31.0 ms | 483 |
| openpi JAX `Policy.infer` / its websocket server round trip | 51.9 / 53.0 ms | 283 |
| openpi PyTorch (`torch.compile` max-autotune) `Policy.infer` | 42.0 ms | 357 |
| ours, opt-in FP8 prefix (**fails the quality gate**, off by default) | 21.1 ms | 712 |

Actions match openpi JAX to within bf16 noise: on real DROID frames, normalized-action relative L2 is 0.0026 with
the same noise, and our actions are *closer* to an fp32 JAX reference than JAX's own bf16 run (0.0014 vs 0.0020).
Full tables: [`results/REPORT.md`](results/REPORT.md) (regenerate with `python bench/report.py`).

## Quick start

```bash
scripts/setup_envs.sh                 # .venv (vLLM 0.31.0 cu129 + this plugin), .venv-openpi (openpi JAX/PyTorch)
scripts/download_assets.sh            # public gs://openpi-assets pi05_droid checkpoint + PaliGemma tokenizer (HTTPS)
scripts/convert_checkpoint.sh         # -> checkpoints/pi05_droid_vllm (config.json, safetensors, tokenizer, norm stats)
scripts/gpu_run.sh python scripts/smoke_test.py --model checkpoints/pi05_droid_vllm
```

GPU commands go through `scripts/gpu_run.sh` (Slurm, one GPU, project-local vLLM compile cache). The first engine
start compiles and captures graphs (about 1–2 min); later starts reuse the AOT cache.

**Where jobs run (since 2026-12-15): Modal.** Every job and test runs on Modal (`scripts/modal_app.py`,
`scripts/modal_jobs.sh`):
- **RTX PRO 6000 Blackwell Server Edition** (the same card as the old Slurm node): evaluation, latency, R1, the closed
  loop and the test suites.
- **B200:** training (`python -m pi05_train.train_*` and `teacher_cache`).
- **Data:** the Modal volume `pi05-vol`, in the project's layout (`data/`, `checkpoints/`, `results/` at its root).
  `scripts/modal_jobs.sh pull <path>` copies results back. The first upload (2026-12-15, 96 GB at 160 MB/s) left out
  `checkpoints/openpi`, the JAX originals.
- **Image:** `.venv`'s exact packages (`envs/modal-requirements.txt`, its `uv pip freeze`, installed with `--no-deps`),
  the plugin's vLLM entry points, and LIBERO's Python 3.8 env.
- **Client:** Modal 1.7.0, in `.venv` and as a uv tool (`~/.local/bin/modal`). Authenticate once with `modal setup`
  or `modal token set`; the token is stored in `~/.modal.toml`.
- **Checked against the Slurm node** (`results/REPORT.md`, "Move to Modal"): both test suites pass; C4 measures 9.93 ms
  p50 and H2 8.72 ms, with the same stage times as on Slurm; a resumed B200 training run reproduces its saved state
  exactly.
- **LIBERO renders with Mesa on Modal** (`LIBERO_EGL_VENDOR=Mesa`), because its containers carry no NVIDIA EGL
  libraries, so closed-loop pairs never mix Modal and Slurm arms.
- **Saved paths:** artifacts made on Slurm store absolute paths of its project root.
  `pi05_vllm/quant_apply.py:project_path` resolves them inside the current root, and containers link the old root to
  `/root/pi0.5`.

**In-process (lowest latency):**

```python
from pi05_vllm.engine import make_llm

llm = make_llm("checkpoints/pi05_droid_vllm")          # pooling runner, io_processor_plugin="pi05_droid", graphs on
obs = {
    "observation/exterior_image_1_left": ext,           # uint8 [H, W, 3]; 224x224 already resized like openpi's client
    "observation/wrist_image_left": wrist,              # uint8 [H, W, 3]
    "observation/joint_position": q,                    # [7]
    "observation/gripper_position": g,                  # [1]
    "prompt": "put the marker in the cup",
    # optional: "seed": int, or "noise": [15, 32] float (exact initial noise)
}
actions = llm.encode({"data": obs}, pooling_task="plugin")[0].outputs["actions"]   # [15][8], unnormalized DROID
```

**Serving:**

```bash
scripts/gpu_run.sh python scripts/serve_openpi_ws.py --port 8000   # openpi protocol: openpi_client works unchanged
scripts/gpu_run.sh scripts/serve.sh --port 8000                    # vllm serve: POST /pooling {"model": "pi05_droid", "data": obs}
python bench/client.py --ws ws://HOST:8000                         # or --http http://HOST:8000 --model pi05_droid
```

The websocket server speaks openpi's msgpack-numpy protocol (metadata frame, `server_timing`, `/healthz`), so
openpi's DROID example connects to it as-is. Over HTTP, arrays may be JSON lists or `{"b64", "shape", "dtype"}`.

## How π0.5 maps onto vLLM

π0.5 generates no text: each request is one forward pass over a ~570-token bidirectional prefix (2 × 256 SigLIP
image tokens + the prompt with the discretized state), then 10 Euler steps of a 300M action expert over 15 action
tokens that attend to the prefix's per-layer K/V. In vLLM terms:

- **Pooling model** (`--runner pooling`, task `token_embed`), with the vision tower as vLLM multimodal input
  (`[IMG]` → 256 placeholder tokens; `--limit-mm-per-prompt '{"image": 2}'`).
- **Prefix** = Gemma-2B built from vLLM layers under `@support_torch_compile`, with `EncoderOnlyAttention`
  (`is_causal: false`: no paged KV cache, no chunked prefill). A custom op, `pi05::rope_stash`, applies RoPE
  in fp32 (vLLM's RoPE rounds cos/sin to bf16; openpi does not) and writes the post-RoPE K and V of every
  layer into a model-owned buffer `[18, 1040, 512]`. Layer 17 only produces K/V.
- **Denoising** runs in the **pooler**: all 10 steps are captured as one CUDA graph that reads the prompt length
  from device memory, so one graph serves every prompt length.
- **IOProcessor plugin** `pi05_droid` reproduces openpi's DROID transforms exactly: quantile normalization,
  256-bin state digitization, the prompt format, truncation to 200 tokens, and `resize_with_pad`. On the output
  side it unnormalizes and keeps 8 dims. Masked openpi tokens are dropped (exact, since openpi computes positions
  as `cumsum(mask) - 1`), which shortens the prefix from 968 to about 570 tokens.
- The checkpoint is converted from openpi's JAX params. The 37 adaRMS conditioning layers and the time MLP are
  folded into a `[10, 37, 3, 1024]` table at load time, matching JAX's rounding.

## Optimizations

Every arm was A/B measured and parity checked. Latency is in-process p50; the full ladder is in `results/REPORT.md`.

| step | p50 | what |
|---|---|---|
| eager | 103.6 ms | functional baseline |
| graphs | 54.6 ms | `torch.compile` + piecewise CUDA graphs for the prefix (16 capture sizes, 528–768), one graph for the denoise loop |
| SigLIP encoder graph | 41.1 ms | vLLM's encoder CUDA graph (`SupportsEncoderCudaGraph`, budgets 256/512) |
| fused adaRMSNorm | 33.1 ms | Triton: gated residual + adaptive RMSNorm in one kernel (was about 14 kernels) |
| skinny GEMMs | 30.3 ms | Triton weight-streaming GEMM for M = 15 (16-column tiles; 5.1 µs vs cuBLAS 13.6 µs for o_proj) |
| expert attention | 29.4 ms | Triton: 120 query rows sharing the single KV head, split-KV, in-kernel combine |
| client-side resize | 27.1 ms | images arrive at 224×224, as openpi's DROID client sends them |
| fused GELU | 26.4 ms | gate_up GEMM + GeluAndMul in one skinny kernel, bit-identical to the unfused pair |
| PDL | 25.7 ms | programmatic dependent launch; each GEMM prefetches its weights into L2 before waiting |
| side-stream prefetch | **24.6 ms** | a second stream pulls layer i+1's 34.6 MB of weights into L2 while layer i runs |

The last three are timing-only: actions are bit-identical (checked by `scripts/parity.py --compare-actions` and
`bench/microbench_step.py`). What remains:

- **Prefix:** about 2.1 TFLOP of cutlass bf16 GEMMs.
- **Denoise:** 10 × 18 layers of latency-bound small kernels. The per-step DRAM floor is 0.35 ms; we run at about 0.7 ms.
- **Host:** about 4 ms of vLLM request processing.

## Quality

- **Parity ladder:**
  - Tokens and preprocessed images are identical to openpi.
  - Per-layer prefix K/V is closer to an fp32 reference than JAX bf16 is, at all 18 layers. The worst V cosine
    against JAX bf16 is 0.9988, just under the plan's 0.999 target: both runs differ from fp32 by bf16 rounding.
  - Final actions with the same noise:
    - Synthetic observations: relative L2 0.0071 (max 0.0105). The openpi PyTorch port is at 0.0070 (max 0.0125) from JAX.
    - Real DROID frames: 0.0026, with cosine ≥ 0.99999 and 100% gripper agreement.
- **FP8 tier** (`--quantization fp8_per_channel`: W8A8 on the prefix linears; the expert stays bf16). It gains
  3.5 ms but **fails the pre-registered gate** (`scripts/fp8_gate.py`).
  - Setup: 76 dev frames and 108 held-out frames from unseen DROID-100 episodes, 4 noise seeds each.
  - It passes two of the three checks: error / seed spread is 0.11–0.12 (threshold ≤ 0.25), and gripper
    agreement is 99.3–99.6% (threshold ≥ 99%).
  - It fails minimum cosine ≥ 0.99: worst samples are 0.92–0.93. 5/304 dev and 17/432 held-out samples fall below 0.99.
  - FP8 moves actions about 4–7× more than bf16 rounding does, and most of it comes from `qkv_proj`, which feeds the
    K/V the expert reads.
  - No single-layer-type FP8 scope passes either.
  - `fp8_per_block` crashes in vLLM 0.31 on SM120 during graph capture.
  - Caveat on the criterion: on held-out frames, even ours-bf16 vs JAX-bf16 has one bimodal sample at cosine 0.954
    (1/432). Minimum cosine is driven by rare frames where the policy can go either way, so you may want a
    count-based criterion instead. The thresholds were fixed in advance, and the verdict stands.

## Toward 2.5 ms per chunk (in progress)

Measured so far on the RTX PRO 6000 (wall time per chunk, p50 over 200 to 1,000 calls). The gate is R1, below.

**Status (2026-12-14): 8.95 ms p50 passing R1 (job 1474)**, with the π0.5 weights frozen and a trained 2-pass
sampler head: H2, `weights=q1v,kernels=best,depth=skip:1,head=t1c_k2` ("Trained add-ons" below). The work toward
2.5 ms now trains smaller and faster models ("Distilled models" and "Papers 182-306" below).

**Student, evening of 2026-12-14:** the first student s1 (8 of 18 layers, 128 image tokens; job 1503, stopped at
step 21,000 by a node failure) has an energy coefficient of about 0.3 against R1's 0.03. CPU probes on its weights show this is a
fit limit, not overfitting: it is as far from π0.5 on its own training frames as on new ones, and its per-step
velocity is about 25% off even on π0.5's own trajectory (`results/REPORT.md`, "Student s1 in training"). A
2.5 ms student passing R1 now looks out of reach at this training scale. The adapters (job d1, about 6.4-7.1 ms
if they pass) run next, then the LIBERO student l1, which tests in closed loop whether a student that misses R1
still succeeds.

**R1 results, 2026-12-15 (jobs 1503 and 1502; e_mean bound on clean frames, R1 allows 0.03):**
- **s1, the student:** fails every row: 0.295 in bf16, 0.320 deployable.
- **Adapters, bf16 arms:**
  - `a1_pool` (128 image tokens, LoRA on all three towers) comes closest of any token reduction so far:
    - e_mean bound 0.033, and 0.029 on perturbed frames, where it passes;
    - largest-shift bound 0.051, against 0.05;
    - out-of-cloud excess 6.0 points, against 3;
    - spread 1.066, against 1.05: its samples are about 7% too dispersed.
  - `a1_pp` (proportional attention) reaches 0.037, and `a1_merge6` (2x2 averaging inside SigLIP) 0.056.
- **The adapters' FP8 artifacts failed to build in d1.** `bench/distill_common.sh` calibrated under `depth=skip:1`,
  so layer 16's MLP never ran and had no statistics. It now calibrates without the depth lever, as C4's q1v was.
  Job d2 starts by building the artifacts and sampling the three deployable arms.

**Status (2026-12-12): 9.63 ms p50 (p99 10.08 ms) with frozen weights, passing R1 with the real kernels.** That is
configuration C4, `schedule=warp4s070,weights=q1v,kernels=best,depth=skip:1,noise=1.03`, measured in two separate
builds (9.632 and 9.635 ms, job 1385). Stages: vision 2.38, prefix 4.82, denoise 2.12 ms. `results/REPORT.md` lists
every step from 12.0 ms ("Toward 10 ms with frozen weights") and every real-kernel R1 arm.

| configuration | p50 | gate R1 |
|---|---|---|
| vLLM request path | 24.0 ms | reference |
| **fast lane, lossless** | **19.3 ms** (vision 3.7, prefix 8.4, denoise 7.1, host 0.1) | lossless |
| **fast lane, 5 Euler steps** | **15.8 ms** | **pass** |
| fast lane, 3 / 2 Euler steps | 14.4 / 13.6 ms | fail |
| fast lane, letterbox padding dropped | 15.8 ms | fail |
| letterbox, 5 steps, 8-bit prefix and SigLIP MLPs | 11.6 ms | fail (because of the letterbox) |
| `parz2`, 8-bit MLPs, last prefix layer skipped | 11.3 ms | fail (mean shift) |
| **S6: 5 steps, 8-bit MLPs (`kernels=best`), last prefix layer skipped** | 12.05 ms, **10.17 ms** with the kernel work below | **pass** |
| P6: `parz3s10`, same weights and depth | 11.34 ms | pass (spread 0.98) |
| S6 with `euler4` | 10.12 ms | fail (spread 0.79, shift) |
| **C4: 4 steps on `warp4s070` from 1.03 x the noise, FP8 SigLIP qkv (`q1v`)** | **9.63 ms** | **pass** (spread 0.82) |
| the same with 1.05 x the noise | 9.59 ms | fail (gripper shift on perturbed frames) |

Since job 1353, every R1 arm is sampled on the lane's real 8-bit kernels with that job's kernel flags, not on the
`kernels=fake` simulation.

What the measurements changed:

- **The letterbox padding is load-bearing.** The 96 black padding patches per camera enter SigLIP identical in every
  frame, but carry image-dependent information once SigLIP has processed them. Dropping them moves the actions almost as
  much as removing the wrist camera (mean energy distance 0.28 against 0.32; the limit is 0.03), and replacing them with
  constants fails too. An independent CPU implementation (`bench/cpu_ref.py`) reproduces this, so it is the model and not
  the lane.
- **Few Euler steps narrow the action distribution** (2 steps halve its spread). Refining the whole trajectory in two or
  three parallel-in-time passes does much better; see `schedule=parz<P>`.
- **Fused expert epilogues are slower** (0.89 against 0.74 ms per step), so `PI05_FUSED_EPILOGUES` stays off. Low-bit
  expert weights work without it.
- **vLLM's 8-bit kernel is slower than bf16 on the widest layers** (prefix `down`: 121 against 78 us at 378 rows), so
  `kernels=best` uses cuBLAS there. That saves 1.1 ms against vLLM's kernels alone.
- **A parallel-in-time pass costs about two Euler steps**: 1.47 ms at 150 rows, against 0.73 ms per step. That is with
  cuBLAS for 129 to 256 rows; the earlier Triton tiles took 2.28 ms. `parz2` saves 0.7 ms against 5 steps, and `parz3` is
  slower than 5 steps.
- **`parz2` fails R1 on the mean shift**: joints 3 and 7 move by about 0.05 seed-std. Penalising the per-joint mean error
  on the fit set (`fitz:2:s10`, exported as `parz2s10`) removes those two shifts on the CPU screen, but joint 2 and the
  gripper move instead (0.035), so the largest shift does not improve. With three passes the same penalty cuts it from
  0.040 to 0.016 (`parz3s10`).
- **Skipping the last full prefix layer passes. Skipping two fails** (energy 0.028, shift 0.14).
- **The round-to-nearest 4-bit expert passes R1**, although the plan listed it as a must-fail anchor. No threshold
  separates it from the must-pass 8-bit arm (energy 0.001 for both). The anchor is wrong for this model; the thresholds
  are not.
- **8-bit expert weights do not speed up the lane's expert step.** Denoise takes 3.65 ms with them against 3.55 ms in
  bf16, and 8-bit attention projections (`q1b`) change nothing either (job 1355). Charging each kernel only for the time
  it advances the stream under dependent launch (job 1385's profile), an expert layer costs 28 us: attention 7.1, the qkv,
  o, gate_up and down GEMVs 5.2, 3.6, 5.8 and 3.9, the two adaRMS kernels 2.3. The GEMVs move about 1 TB/s while the
  next layer's weights stream into L2 on a side stream, so they wait on latency, not bytes.
- **A wider start rescues four steps.** `euler4` fails R1 (spread 0.79). openpi's grid warped toward the data end
  (`warp4s070`) and started from 1.03 x the noise passes (spread 0.82, largest shift 0.03). At 1.05 x the spread is 0.84,
  but the gripper shift on perturbed frames reaches 0.057 on its bound (limit 0.05).
- **FP8 SigLIP qkv passes** (`q1v`, vision 2.58 to 2.39 ms). **Group-scaled FP8 for SigLIP's fc2 input** (one scale per
  token and 128 channels, written by fc1's epilogue; `kernels=group`) passes too, but the pair of GEMMs is slower (46.1
  against 45.1 us per layer), so it stays off.
- **Our SigLIP attention kernel beats FA2** (10.1 against 11.6 us per layer, `PI05_VIT_ATTN`). **Our prefix attention
  does not** (29.9 against 24.2 us), so the prefix keeps FA2.
- **Rebuilding the same configuration moves p50 by up to 0.15 ms** (S6: 10.17 and 10.32 ms within job 1385), so
  smaller differences between jobs are not real.
- **PolaRiS does not start on this node.** Isaac Sim 5.1 segfaults in its RTX renderer (`librtx.scenedb.plugin.so`)
  while creating the first stage, before any PolaRiS code runs. Both earlier attempts crashed the same way, so the missing
  `libGLU` (now supplied by `setup_polaris.sh syslibs`) was not the cause. NVIDIA staff attribute this crash to drivers
  newer than the validated 580 branch (reports with 595.x and 610.x). This node runs 615.71.10.

What the CPU screens say about combinations that have not run on the GPU (energy distance on 32 dev frames; the gate
limits are 0.03 mean and 0.15 at the 95th percentile):

| configuration | mean | p95 |
|---|---|---|
| 8-bit MLPs | 0.002 | 0.004 |
| 8-bit MLPs, `parz3` | 0.003 | 0.007 |
| **8-bit MLPs, `parz2`** | **0.011** | **0.035** |
| 4-bit weights with bf16 activations, `parz2` | 0.019 | 0.049 |
| 4-bit activations in the prefix MLPs | 0.297 | 0.500 |
| 8-bit MLPs, `parz2`, padding averaged down to 48 tokens per camera | 0.041 | 0.097 |
| 8-bit MLPs, `parz2`, 128 tokens per camera merged inside SigLIP | 0.061 | 0.157 |
| last two full prefix layers skipped, K/V corrected by a fitted linear map | 0.016 | 0.064 |
| MLPs of the last three full prefix layers replaced by fitted linear maps | 0.077 | 0.272 |

- 8 bits and two or three parallel-in-time passes are safe together.
- 4-bit activations are not, even in only a third of the prefix layers (0.06 to 0.24). 4-bit weights with 8-bit activations
  stay near the limit (0.025), but run no faster than 8-bit weights.
- No training-free token reduction passes once it is combined with the other levers.
- Linear stand-ins for layers fail. Only the two-layer skip comes close, and its largest mean shift (0.09) is above the
  0.05 limit.

`bench/budget.py` turns measured kernel times into estimates: 10 to 11 ms for 8-bit MLPs with `parz2` on all tokens.
The ladder measured 11.6 ms: vision and prefix came within 0.15 ms of the estimate, and the parallel passes were slower. The
prefix's arithmetic alone takes 2.6 ms at the best 8-bit rate measured on this GPU with all 570 tokens, so a 2.5 ms total
needs fewer tokens or a smaller prefix, not only faster kernels.

**Fast lane** (`pi05_vllm/fastpath.py`). Built inside vLLM's worker through `LLM.apply_model`, it reuses the loaded
weights and owns one CUDA graph per text bucket (vision, prefix, denoise) behind a single pinned staging buffer,
skipping vLLM's per-request path (about 4 ms). `LLM.encode` stays the lossless reference.

```python
from pi05_vllm.fastpath import FastDroidPolicy, Pi05FastPath
from pi05_vllm.io_processor import Pi05DroidCodec

fast = Pi05FastPath.from_llm(llm, lossy="schedule=euler5")                      # lossy=None: lossless
policy = FastDroidPolicy(fast, Pi05DroidCodec(model_path, llm.llm_engine.model_config.hf_config))
actions = policy.infer(obs)                                                     # same obs dict as above
```

`scripts/serve_openpi_ws.py --engine fast [--lossy SPEC]` serves it over the openpi protocol.

**Levers** (`pi05_vllm/lossy.py`). A spec is `lever=value,...`, and every configuration has a digest that names its gate results:

| lever | values | what it does |
|---|---|---|
| `schedule` | `euler10` (default), `euler<N>` | uniform flow steps, one expert pass each |
| | `parz2`, `parz3`, `par2`, `par3`, `picard<P>` | parallel in time: every pass evaluates up to 10 timesteps at once and fitted weights combine them (`bench/sampler_study.py`); `parz*` also start from 10 timesteps |
| | `fit2`, `fit3` | fitted non-uniform steps with velocity reuse (`scripts/calibrate_sampler.py`; not fitted yet) |
| | `warp<N>s<SSS>` | N steps on openpi's grid warped by t = S u / (1 + (S - 1) u), S = SSS / 100; S < 1 takes a larger first step |
| `noise` | `1` (default), a scale in [0.5, 2] | the flow starts from that multiple of the drawn noise, which offsets the spread few steps lose |
| `patches` | `all`, `letterbox`, `stride:K`, `contrast:K` | SigLIP input patches per camera; `letterbox` drops the 96 padding patches of 180×320 frames |
| `tokens` | `all`, `camera0`, `random:N`, `stride:N[:S]`, `pool2`, `coverage:N[:S]` | image tokens kept after SigLIP, at their original RoPE positions (`S`: exterior share, %) |
| `merge` | `none`, `vit:K` (needs `tokens=pool2`) | SigLIP averages each camera's 2x2 patch cells before its layer K instead of after its last layer, so layers K-26 run on 64 tokens per camera; the 128 tokens enter Gemma at pool2's positions (`bench/merge_check.py` checks the fast lane against `pi05_train/model.py`) |
| `prop` | `none`, `prefix`, `expert`, `both` (needs `tokens=pool2`) | proportional attention, as in ToMe: each pooled token stands for 4 patches, so log 4 (rounded to bf16, as a bf16 mask adds it) goes on its attention logits in Gemma's self-attention, in the expert's attention to the prefix, or both. The prefix then runs on our Triton attention kernel, since FA2 takes no per-key bias. Untrained, `both` halves pool2's change to the actions; `bench/merge_check.py --prop M` checks the lane |
| `weights` | `bf16`, or an artifact of `scripts/calibrate_quant.py` or `scripts/derive_artifact.py` (`q1a`, `q1v`, `q2ra`, ...) | low-bit MLP weights, optionally low-bit activations; `q1v` adds FP8 SigLIP qkv; `q1vb` adds FP8 expert attention projections to `q1v`; `q1v4e` is `q1v` with every expert linear in int4 (group-128 scales, round to nearest) |
| `kernels` | `fake`, `vllm`, `cublas`, `best`, `quack`, `group` | `fake`: bf16 GEMMs on dequantised weights; else real low-bit kernels on the same codes. `best` picks the faster 8-bit kernel per layer; `group` is `best` with group-scaled FP8 between SigLIP's fc1 and fc2 |
| `depth` | `full`, `skip:N` | the N prefix layers before the last one only project K/V |
| `freeze` | `none`, `img:L` | from prefix layer L on, the image rows only project K/V (from the residual stream layer L-1 left them) while the text rows run every layer; `bench/freeze_check.py` checks the fast lane against `pi05_train/model.py` |

**Quality gate R1** (`scripts/dist_gate.py`). Open loop and distributional, on 512 clean DROID test frames (128
episodes) plus 128 frames under each of six image perturbations, with 64 action chunks per frame and arm:

```bash
scripts/gpu_run.sh python scripts/r1_sample.py --arms ref,null                     # once
scripts/gpu_run.sh python scripts/r1_sample.py --configs "weights=q1a;schedule=parz2,weights=q1a"
.venv/bin/python -I scripts/dist_gate.py table --out results/r1/table.json        # every arm, plus the anchors
```

**CPU studies.** `bench/cpu_ref.py` is an fp32 reimplementation that shares no code with the lane. The studies built on it
screen ideas without the GPU queue, with R1's statistics on 32 dev frames. For the Euler arms that both measured, they
agree with R1 to within 0.001 in mean energy distance; for the dropped padding they read lower (0.24 against 0.28). They
rank ideas; they do not replace the gate.

```bash
export CUDA_VISIBLE_DEVICES=
.venv/bin/python bench/token_study.py --variants "full/same@q1a~parz2;pad:48/same"   # token plans, low-bit weights, samplers
.venv/bin/python bench/sampler_study.py                                              # few-step and parallel-in-time samplers
.venv/bin/python bench/linear_study.py --variants "cut:14;prn:12-16:2048"            # closed-form stand-ins for layers
```

**Jobs** (`bench/*_job.sh`) run on Modal since 2026-12-15, several at once:

```bash
scripts/modal_jobs.sh submit d2a bash bench/d2_job.sh adapters    # detached: survives a closed shell
scripts/modal_jobs.sh out d2a                                      # the job's output so far
scripts/modal_jobs.sh log calib_a1_pool                            # one step's log
scripts/modal_jobs.sh sh rtx 'python bench/ladder.py ...' 40m      # one command, its output here
scripts/modal_jobs.sh list; scripts/modal_jobs.sh stop <app id>
scripts/modal_jobs.sh pull results/r1_a1_pool/scored               # results back into the project
```

How a job runs:
- **Orchestrator:** the job script runs unchanged in a small non-preemptible CPU container.
- **Steps:** `run()` (`bench/job_common.sh`) sends each step to a fresh container:
  - training to a B200;
  - CPU-only steps (`env CUDA_VISIBLE_DEVICES=`, R1 scoring, `ni_libero.py`) to a CPU container;
  - everything else to the RTX PRO 6000.
  `RUN_GPU=<rtx|b200|cpu>` overrides the choice for one step.
- **Parallel copies:** `run_shards S` runs S copies of a step at once. Each gets `SHARD=s/S`, which
  `bench/libero_job.sh` uses to split an arm's episodes over S containers.
- **Code version:** a job runs the code as it was when it was submitted.
- **Preemption:** GPU containers can be preempted, and Modal then reruns the step. A rerun
  `pi05_train.train_distill` step resumes from its last save (`--resume`); other steps start over.
- **Before 2026-12-15:** jobs went through Slurm (`scripts/gpu_submit.sh`, `bench/chain_job.sh`), one at a time.

| job | measures |
|---|---|
| `phase0` | GEMM rates per precision, fixed cost per kernel, L2 and streaming, stream co-run, capture smoke tests, fast-lane parity and host time |
| `phase2` | fused-epilogue exactness per kernel, parity, latency; FP8 and int4 expert-weight step timings |
| `phase3`, `phase3b` | sampler fits, R1 reference and anchors, single levers, token and patch selectors |
| `phase3c` | parallel-in-time expert passes (exactness, cost, tile sweep), wide-K GEMMs, R1 arms on full tokens |
| `phase4`, `phase4k` | quantisation calibration and its R1 arms; real low-bit kernels and the FP8 producer kernels (`ops/act_quant.py`) against fake quantisation |
| `phase6r1` | R1 arms for `depth=skip:N` |
| `ladder` | latency of every candidate configuration (`bench/ladder.py`) |
| `polaris <arm>` | gate R2, closed loop in PolaRiS (after `scripts/setup_polaris.sh`): `smoke` (install check, vLLM engine), `ref`, `aa`, or a lossy spec |
| `libero_smoke` | `pi05_libero`: JAX golden set, engine parity, 2 tasks x 2 trials closed loop with videos |
| `libero_pilot` | `pi05_libero` gate R2: smoke arm (stops the job unless 2 of 4 episodes succeed), reference arm (2,000 episodes, records frames), LIBERO-calibrated C4 weights, C4 and A/A arms |
| `libero_perturb` | the same gate on perturbed images: reference and C4 arms on the six `pi05_vllm/perturb.py` kinds x 40 tasks x 10 trials (2,400 pairs), after a smoke run, then `bench/libero/ni_libero.py`; then four clean arms with levers that fail R1 on DROID (`tokens=pool2`, `depth=skip:2`, `schedule=euler2`, `tokens=random:64`), to see whether LIBERO success detects them |
| `t1` | trained add-ons: sampler heads and token compressors, their R1 screens, then the same in the fast lane (R1, latency) |
| `t2` | round 2: teacher cache, 1- and 2-pass heads, compressors on the cell layouts, their arms in the fast lane (R1, latency) |
| `d1` | distillation round 1, adapters: teacher cache for `data/droid_train2` if missing, `bench/merge_check.py` (`merge=vit:6` and `vit:3`), then LoRA with `tokens=pool2` (`a1_pool`), with `tokens=pool2,prop=both` (`a1_pp`, if its lanes pass the check) and with `tokens=pool2,merge=vit:6` (`a1_merge6`, which replaced `depth=skip:4`) on all training frames, each exported, FP8-calibrated and scored in R1 (each lever's model only if its lane passed the check); latency of the lever combinations |
| `s1` | distillation round 1, student: 8 of 18 Gemma and expert layers, 10 of 27 SigLIP layers (chosen by a layer-removal probe), `tokens=pool2`, on all training frames (builds the `data/droid_train2` cache if d1 did not); R1, and latency with C4's schedule and with 1 and 2 Euler passes. The first run's node failed at step 21,000 (dev energy coefficient flat at 0.31 since step 3,000), so the requeued job exports those saved weights instead of retraining |
| `d2` | distillation round 2, fewer expert passes (`--objective endpoint`): every weight of `checkpoints/s1` fine-tuned for one pass (`s1_k1`) and for two (`s1_k2`), only if s1's bf16 R1 arm has a worst-subset e_mean bound of at most 0.15; an expert-only LoRA on `pi05_droid` for one pass (`a1_k1`); R1 and latency |
| `s2` | student round 2. If s1's bf16 R1 arm has a worst-subset e_mean bound of at most 0.15 (as d2's gate): `s2v`, s1 with half-width Gemma MLPs (`--ffn-keep 8192`) and `merge=vit:4`, retrained, and `s2_k1`, s2v trained for one pass. Otherwise (expected: s1 is at about 0.3) the full-depth student `w1`: all layers, half-width Gemma MLPs, `tokens=pool2,merge=vit:6,depth=skip:1`, which asks whether cutting width keeps the policy better than cutting depth; R1 and latency |
| `l1` | the LIBERO twin of s1, for closed-loop evidence on a student: the lossless `pi05_libero` drives 40 tasks x 50 trials from random initial placements (never the evaluation's fixed ones) and every request is recorded (`libero_job.sh collect`); a teacher cache; a student with s1's layers and `tokens=pool2`; its FP8 artifact on LIBERO frames; then 2,000 closed-loop episodes each in bf16 (10 steps) and deployable (C4's schedule), paired with job 1468's lossless reference at the 2-point margin |
| `t3` | round 3 on the 2-pass head: `freeze_check`, then R1 and latency for int4 expert weights (`q1v4e`), FP8 expert attention (`q1vb`), a bf16 head, `freeze=img:14` and `img:15`, and their combination; then a 4-block 1-pass head and its arm |
| `modal_check` | Modal setup checks (2026-12-15): the CPU and GPU suites; C4 and H2 latency against the Slurm node's; LIBERO's smoke arm rendered with Mesa; a B200 training smoke with `--resume` |
| `l1m` | the rest of `l1` on Modal: `q1v_l1`, a lossless LIBERO reference arm rerun on Modal (Mesa rendering), then l1's bf16 and deployable arms against it, each split over 8 RTX containers (`run_shards`, `SHARD=s/S`) |
| `a3` | a1_pool retrained with rank 64 for 240 minutes on a B200 (about 2.5 times its steps; its dev score had flattened as the learning rate reached zero), then R1 and latency |
| `a2` | a1_pool's over-dispersion (spread 1.066 in R1) corrected with the noise lever: R1's ref and null arms on the dev split (`results/r1_dev`), a1_pool at noise 1, 0.90, 0.92, 0.94 and 0.96 there, and the best scale on R1's test frames |

**On Modal since 2026-12-15, at once** (Slurm jobs `d2` 1508, `s2` 1509 and `t3` 1493 never started there; `l1` 1531
stops on Slurm when its training ends, around 00:10 on 2026-12-16):
- **B200 training first, then R1 and latency on the RTX:** `s2` (the full-depth student w1), `d2k` (`d2_job.sh k1`:
  a1_k1) and `t3h` (`t3_job.sh head`: t1d_k1).
- **RTX only:** `d2a` (`d2_job.sh adapters`: the deployable arms of d1's three adapters), `t3e` (`t3_job.sh engine`)
  and `a2` (a1_pool's noise scale, fitted on the dev split).
- **Also B200 then RTX:** `a3` (a1_pool at rank 64, trained longer).
- **After l1's training:** `l1m`, the rest of l1. Its closed loop is split over 8 RTX containers and paired with a
  reference arm rerun on Modal (Mesa rendering).
- **Setup checks:** `modal_check` (`bench/modal_check_job.sh`).

Earlier queue (Slurm, 2026-12-14), in this order: `libero_perturb` (job 1482, done), `s1` (1503, done), `d1` (1502,
done), `l1` (1531), `d2` (1508), `s2` (1509), `t3` (1493). The adapters (d1) moved ahead of the LIBERO student on the evening of
2026-12-14: s1 plateaued near energy coefficient 0.3, ten times R1's limit, and CPU probes show a fit limit rather
than overfitting (`results/REPORT.md`, "Student s1 in training"). That makes the adapters the likeliest route to a
gated latency gain, while l1 still answers whether a student that misses R1 keeps closed-loop success.

### Closed loop on LIBERO (gate R2 fallback)

PolaRiS's Isaac Sim does not start on this node's driver, so closed-loop testing runs on LIBERO with openpi's
`pi05_libero` checkpoint (same architecture; 7-d actions, 10-step chunks, no state tokens):

```bash
scripts/setup_envs.sh libero                                        # envs/libero/.venv (Python 3.8, MuJoCo 3.2.3, robosuite 1.4.1)
scripts/download_assets.sh pi05_libero && scripts/convert_checkpoint.sh pi05_libero \
    --asset-id physical-intelligence/libero --action-horizon 10 --robot-action-dim 7 \
    --discrete-state-input 0 --observation-format libero            # -> checkpoints/pi05_libero_vllm
scripts/gpu_submit.sh --time 12:00:00 --name libero bash bench/libero_job.sh "ref;aa;<lossy spec>" [--suites ...] [--trials N]
python3 -I bench/libero/summarize.py results/r2_libero/ref results/r2_libero/<arm>        # paired difference, cluster bootstrap
python bench/libero/ni_libero.py results/r2_libero/ref results/r2_libero/<arm> --margin 0.02  # the gate: stratified non-inferiority
```

`bench/libero/libero_eval.py` is openpi's `examples/libero/main.py` loop plus what a paired design needs: per-request
seeds from (seed base, suite, task, trial, chunk), the environment re-seeded per trial, resumable episode files,
optional image perturbations (`--perturb` takes several kinds and runs every trial once per kind; `OUT_ROOT` puts
such arms in their own folder), and (reference arm, clean images only) recorded observations that calibrate LIBERO's own quantisation
artifacts (`scripts/libero_frames.py`, `scripts/calibrate_quant.py --source libero --suffix _libero`). Artifacts hold
one checkpoint's weights; `quant_apply` refuses an artifact built from another checkpoint. For training sets,
`--random-init` starts each trial from a new random placement (seeded per trial) instead of LIBERO's fixed initial
states, and `--record-jpeg Q` stores the recorded images as JPEG; `scripts/libero_train_shards.py` packs such episodes
into `data/droid_train`'s shard layout, which `pi05_train` reads for `pi05_libero` (`train_frames`, `eval_frames` in
`pi05_train/data.py`).

Rendering uses EGL on the job's GPU. robosuite would take the value of `CUDA_VISIBLE_DEVICES` as an index in EGL's
own device order, so `bench/libero_job.sh` first runs `bench/libero/egl_device.py`, which initialises the EGL devices
in order (each in a subprocess) and exports `MUJOCO_EGL_DEVICE_ID` for the first NVIDIA one; the job stops if there
is none rather than rendering on Mesa's software rasteriser (about 0.3 s per step instead of about 15 ms of physics).

**Results** (`results/REPORT.md`, jobs 1468 and 1482; 2-point margin, paired episodes):

- **C4 is non-inferior in closed loop**: 97.45% success against 96.85% for the lossless lane on clean images
  (2,000 pairs), and 97.21% against 96.83% under the six R1 image perturbations (2,400 pairs).
- **LIBERO success is a weaker detector than R1.** Of four levers that fail R1 on DROID, it rejects the random-token
  anchor (72.2%) and, narrowly, `tokens=pool2` (95.65%, lower bound -2.1 points), but passes `schedule=euler2` and
  `depth=skip:2`. R1 therefore stays the binding gate.

### Trained add-ons (frozen π0.5)

`pi05_train/` trains small modules against the frozen policy, in PyTorch with the checkpoint's own weights
(`model.py`, checked against the JAX golden set by `check.py`), on DROID frames from training shards that the R1
gate's episodes never come from (`scripts/fetch_droid_train.py`). The modules live in `pi05_vllm/addons.py` and run in
the fast lane through two levers:

| lever | module | trained by |
|---|---|---|
| `head=<run>` | sampler head: K = 1-2 expert passes, then a small transformer (`--blocks`) over the 15 action rows maps the last pass's hidden state, the sample and the noise to where openpi's 10 Euler steps land from the same noise | `python -m pi05_train.train_sampler --passes 1\|2 [--learn-grid] [--hidden N --blocks N] --out results/train/<run>` |
| `compress=<run>` (with `tokens=pool2`) | token compressor: 2x2-cell mean pooling of each camera's SigLIP tokens plus a learned cross-attention refinement, so 128 (or, with `patches=letterbox`, 80) image tokens enter Gemma | `python -m pi05_train.train_tokens [--letterbox] --out results/train/<run>` |
| `tokens=learned,compress=<run>` | the same refinement on a cell layout `c<h>x<w>p<h>x<w>` over all 256 patches per camera: h x w cells in the letterbox content rows and in each padding band, e.g. `c1x1p3x2` keeps every content token and adds 16 learned summaries of the padding per camera (352 image tokens) | `python -m pi05_train.train_tokens --layout c1x1p3x2 --out results/train/<run>` |

The fast lane runs a compressor with bf16 parameters and a head in fp32 (`head_dtype=bf16`: bf16 parameters). Both trainers take `--teacher-cache DIR` from
`python -m pi05_train.teacher_cache --out DIR`, which stores openpi's 10 velocities per training frame and noise once
(8 noises: 3.2 GB, about 40 GPU minutes), so training runs no teacher passes. `python -m pi05_train.screen_r1` writes
R1 candidate arms from the training model; `bench/score_r1_dir.sh <dir>` scores any directory of arms against the
engine's lossless reference and null arms.

### Distilled models: adapters and students

`python -m pi05_train.train_distill` trains, against the original `pi05_droid` as the teacher, either LoRA
adapters on its frozen weights (`--mode lora --towers prefix,expert[,siglip] --rank R`) or a layer-pruned student
with every weight trained (`--mode student --keep-text 0,1,5,...,17 --keep-vit 0,1,2,...`). It trains with the fast
lane's levers switched on (`--tokens pool2`, `--skip N`), on cached teacher velocities (one `--teacher-cache` per
`--train` directory, comma-separated). `--export DIR` writes a checkpoint in the converter's layout: adapters
merged into the weights, students with their own layer counts. The engine, `scripts/calibrate_quant.py` and
`scripts/r1_sample.py --model DIR` load it like any checkpoint. `bench/distill_common.sh` holds the per-checkpoint
evaluation: an FP8 artifact `q1v_<name>`, then R1 for the bf16 model with its levers and for the deployable
configuration. The plan and its estimates are in `results/DISTILL_PLAN.md`.

| option | what it does |
|---|---|
| `--merge-vit K` (with `--tokens pool2`) | trains under `merge=vit:K` |
| `--prop M` (with `--tokens pool2`) | trains under `prop=M` |
| `--ffn-keep N` (`--mode student`) | keeps N of each Gemma MLP's 16,384 channels: the teacher's most important, by the mean absolute input of `down_proj` times the norm of its column, over `--ffn-calib` training frames (64), with the teacher run under the levers it was trained with |
| `--ffn-ls` (with `--ffn-keep`) | also refits the kept `down_proj` columns toward the full MLP's output on those frames' rows, regularised toward the original columns (`ffn_ls_down` in `pi05_train/distill.py`). Not used by the jobs: on held-out frames it is 9-26% closer to the full MLP per layer than plain pruning, and unregularised least squares overfits (worse than no refit; `results/REPORT.md`) |
| `--objective endpoint --passes K` | trains for K Euler passes (deploy with `schedule=euler<K>`): from each cached noise, K passes must land on the teacher's 10-step sample for the same noise |
| `--energy-weight W` | with `endpoint`: adds W times the energy distance between each frame's samples and its 8 cached teacher samples (first 8 actions, robot dims), so the samples keep their spread; one frozen pass gives only their mean |
| `--targets online` | the velocity targets come from the teacher during training instead of the cache: its euler10 trajectories from fresh noise on each step's frames (one teacher prefix per frame, which the K/V term computes anyway, plus about 8 expert passes). No `--teacher-cache` needed. Not used by the queued jobs: s1's gap is not overfitting (`results/REPORT.md`) |
| `--augment P` (with `online`) | augments a share P of the frames as openpi trains π0.5 (exterior camera: 95% crop at a random position, resized back, rotated within 5 degrees; every camera: brightness, contrast and saturation factors in [0.7, 1.3], [0.6, 1.4], [0.5, 1.5]); student and teacher see the same frames |
| `--on-policy F` (with `online`) | a share F of each frame's samples follows the trained model's own euler10 trajectory (no gradient through it); the targets stay the teacher's velocity at the points visited (DAgger-style, against compounding: following its own trajectory doubles s1's MSE) |
| `--resume PT` (`--mode student`) | starts from a `student.pt` this trainer saved, for the same layers and pruning: its weights replace the initial ones and the step count continues (fresh optimizer and schedule) |
| `--export-only` (with `--resume`) | no training: evaluates the saved weights on the dev frames and writes `--export` exactly as a finished run would (same note and levers) |
| `--cache-model DIR` | the checkpoint the teacher caches were built with (default `--model`), so `--model` can be a trained student: `--mode student --model checkpoints/s1 --keep-text all --keep-vit all` fine-tunes all of s1 on the original's targets. The K/V and token terms then come from s1 run under the levers it was trained with (its `config.json` note), and cover the image rows too when both models pool them. The dev evaluation in the training log compares with the original, as R1 does (before 2026-12-14 it compared with `--model` on all image tokens) |

`--export` records the levers the model was trained for in its `config.json` (`distilled.levers`), and a student
of a student keeps its base's record (`distilled.teacher_distilled`).

Rough estimates from measured per-layer costs, plus 0.25-0.45 ms outside the three stages (conservative: C4's wall
p50 is 0.08 ms above the sum of its stages, `results/ladder_t2.json`; H2's is 0.33 ms with its head outside them): the
student s1 with C4's 4 steps 3.2-3.4 ms; with one pass (`s1_k1`) 2.5-2.7 ms; with SigLIP averaging after its 5th
layer and half-width Gemma MLPs too (`s2_k1`), 1.9-2.1 ms. The per-layer costs are in `results/REPORT.md`.

### Papers 182-306 (second reading list)

Four sub-agents read the 125 new papers of `vla_inference_papers.md` for one-step generation, pruning, kernels and
tokens, and depth. Numbers are the papers' `###` entries.

| idea | papers | what we did |
|---|---|---|
| one expert pass trained on the teacher's samples for the same noise | SnapFlow #222 (π0.5, one step), 1Step-WAM #231, APM #216 | `--objective endpoint`; job d2 (`s1_k1`, `s1_k2`, `a1_k1`) |
| keep the spread of one-step samples with an energy score | ESP #236; #281 (one-step π0.5 keeps success but loses diversity) | `--energy-weight`. It explains why our 1-pass head failed R1 on out-of-cloud samples: at t = 1 an untrained pass returns the noise minus the mean action, so one step gives only the mean |
| prune Gemma's MLP width, then fine-tune | SPAR #218 (π0.5: 50% of the channels kept, 97.4% LIBERO success against 96.8) | `--ffn-keep`; job s2 (`w1`) |
| fewer image tokens through the encoder | SmolVLA #284 (64 tokens per frame); VLA-Pruner #193 (pruning at Gemma layer 2 collapses) | lever `merge=vit:K`; CPU probe in `results/REPORT.md`; job d1 (`a1_merge6`) |
| proportional attention for pooled tokens (+log 4 on their logits, as in ToMe) | our probe | halves pool2's untrained error (`results/REPORT.md`); lever `prop`, `--prop`; job d1 (`a1_pp` against `a1_pool`) |
| choose a student's layers by how well they recover after training | LightDP #214, MoLe #298, SmolVLA #284 (the first 16 layers beat every other layer) | s1's layers come from a removal probe; a contiguous-layer student is a candidate for s2 |
| the expert reads a learned mix of the prefix layers' K/V | Faster-WAM #208, TurboWAM #215 | not yet: a candidate if the student's expert depth has to drop below its prefix depth |
| route layers or exit early per input | DySL #212, MoLe #298, DeeR #289 | not adopted: input-dependent control flow does not fit one captured CUDA graph |
| training-free layer and token cuts | EfficientVLA #291 | already covered: training-free token reduction fails R1 here, and `depth=skip:1` is the layer cut that passes |
| 4-bit weights once tokens are reduced | QuantVLA #201 (W4A8 on π0.5) | not pursued: at 192 rows the fastest 4-bit prefix GEMMs take 115 us per layer against 107 us for 8-bit (`bench/calib_gemm.py`), and 4-bit activations fail R1 |
| prune attention heads | RLRC #210 warns it breaks π0.5 | not adopted |

## "decode tok/s" for π0.5

π0.5 has no autoregressive decode: one request is one prefix pass plus 10 denoising steps that produce 15 actions
at once. Report **chunk latency** (p50/p90/p99; client round trip and server time), the per-phase breakdown
(`bench/profile_phases.py`: vision, prefix, denoise, host), and **actions/s = 15 × chunks/s** at batch 1. A robot
consumes the chunk at its control rate (DROID: 15 Hz), so latency is what matters.

## Configuration

Engine settings live in `pi05_vllm/engine.py` and `scripts/serve.sh`: `--max-num-seqs 1`, `--max-model-len 1024`,
`--mm-processor-cache-gb 0`, `--gpu-memory-utilization 0.3`, and compilation config
`{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [528, ..., 768], "cudagraph_mm_encoder": true}`.

Expert switches are environment variables; defaults are the fastest exact path:

| variable | default | effect |
|---|---|---|
| `PI05_FUSED_ADARMS` | 1 | fused gated residual + adaRMSNorm (0: PyTorch reference path) |
| `PI05_SKINNY_GEMM` | 1 | Triton skinny GEMMs (0: vLLM linear layers / cuBLAS) |
| `PI05_EXPERT_ATTN` | triton | `fa2`: FlashAttention-2 with 15 single-query sequences |
| `PI05_FUSED_GELU` | 1 | gate_up + GeluAndMul in one kernel |
| `PI05_PDL`, `PI05_PDL_PREFETCH` | 1, 1 | programmatic dependent launch and the in-kernel L2 weight prefetch (SM90+) |
| `PI05_L2_PREFETCH_CTAS` | 64 | side-stream L2 prefetch CTAs (0: off) |
| `PI05_DENOISE_CUDA_GRAPH` | 1 | capture the 10-step loop as one CUDA graph |

## Tests and reproduction

On Modal (since 2026-12-15) the GPU commands below run as `scripts/modal_jobs.sh sh rtx '<command>'` without the
`scripts/gpu_run.sh` prefix, e.g. `scripts/modal_jobs.sh sh rtx 'python -m pytest -q tests/test_ops_gpu.py'`, and the
CPU suite as `scripts/modal_jobs.sh sh cpu 'python -m pytest -q tests/test_cpu.py'`.

```bash
.venv/bin/python -m pytest -q tests/test_cpu.py                                       # tokens, prompt, images, wire formats, checkpoint layout
JAX_PLATFORMS=cpu .venv-openpi/bin/python -m pytest -q tests/test_openpi_compat.py   # our ports vs openpi's code
scripts/gpu_run.sh python -m pytest -q tests/test_ops_gpu.py                         # custom kernels vs references, graph replay, PDL bit-identity
CUDA_VISIBLE_DEVICES= .venv/bin/python bench/aot_check.py                            # compile the Triton kernels for sm_120 on the CPU (no GPU)

scripts/gpu_run.sh .venv-openpi/bin/python scripts/make_golden.py [--source droid] [--compute-dtype float32]
scripts/gpu_run.sh python scripts/parity.py [--golden ...] [--reference golden/..._fp32.npz] [--compare-actions saved.npz]
scripts/gpu_run.sh python bench/profile_phases.py --iters 500 [--quantization fp8_per_channel]
scripts/gpu_run.sh .venv-openpi/bin/python bench/openpi_baseline.py --backend jax|pytorch
scripts/gpu_run.sh python bench/microbench_step.py [--tune-gelu]                     # also microbench_gemm.py, microbench_attn.py
python3 -I scripts/fetch_droid_frames.py [--shards ...] [--raw DIR] [--out data/droid_frames.npz]
scripts/gpu_run.sh python scripts/fp8_gate.py run --tier bf16|fp8 [--frames-file ...] --out golden/gate_X.npz
python scripts/fp8_gate.py compare golden/gate_bf16.npz golden/gate_fp8.npz
python bench/report.py
```

## Layout

```
pi05_vllm/            the plugin
  config.py processor.py io_processor.py openpi_compat.py   config, multimodal processor, robot I/O (openpi transforms)
  model.py prefix.py expert.py pooler.py flow.py            model, Gemma prefix, action expert, denoise pooler, schedule
  fastpath.py lossy.py sampler.py token_select.py           fast lane, lever configuration, step grids, token selection
  quant_formats.py quant_fold.py quant_apply.py perturb.py  low-bit formats, exact folds, artifacts, R1 perturbations
  ops/                Triton kernels (rope_stash, expert_attn, dense_attn, fused_adarms, skinny_gemm, l2_prefetch,
                      prefix_kernels) and low-bit kernel adapters (quant_linear)
  addons.py           trained add-ons (sampler head, token compressor) and their artifacts
  engine.py samples.py msgpack_numpy.py
pi05_train/           training model, DROID training frames, add-on training and R1 screens (frozen pi0.5)
scripts/              environment setup, checkpoint download/convert, goldens, parity, FP8 gate, serving
bench/                phase profiler, client, openpi baselines, kernel microbenchmarks, report, job scripts
  libero/             LIBERO episode driver (Python 3.8 env) and paired analysis
tests/                CPU, openpi-compat and GPU tests
golden/  results/     reference outputs, parity/gate results, benchmark JSON and REPORT.md
data/                 DROID-100 frames (public sample) for the FP8 gate
```
