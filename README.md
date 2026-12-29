# π0.5 Inference Optimization (`pi05_vllm`)

High-throughput, low-latency inference and serving for Physical Intelligence's openpi **π0.5** Vision-Language-Action (VLA) models (`pi05_droid` and `pi05_libero`) at single-robot batch size 1.

- **Standalone zero-vLLM Edge Runtime (`pi05_vllm.edge`):** Direct `safetensors` + quantized weight loader, CUDA-graph capture per 16-token text bucket, GPU-side bilinear image resizing, zero-spin `cudaEventSynchronize` waits (2–9% CPU), and custom Triton FP8 / W4A8 (`lin4`) / W8A8 INT8 (`q8i4e`) / W4A8-INT8 (`q4i8`) / W4A16 (`int4_g128`) kernels verified AOT with **0 register spills** across `sm_87`, `sm_89`, `sm_110`, and `sm_120`.
- **Hardened OpenPI Policy Server (`pi05-serve`):** Single-session WebSocket server (compatible with `openpi_client.WebsocketClientPolicy`) plus optional zero-copy local POSIX shared-memory IPC (`<0.1 ms` transport), async startup warmup (`/healthz`, `/readyz`), Bearer authentication, Prometheus `/metrics`, JSON `/status`, and strict wire-protocol input/output safety guards.
- **vLLM Plugin & Distillation Stack:** Out-of-tree vLLM 0.31 pooling/IOProcessor plugin (`vllm serve`), PyTorch differentiable distillation/LoRA/QAT training (`pi05_train/`), and open-loop DROID R1 / closed-loop LIBERO quality gates.

```text
Camera RGB + Robot State + Prompt
   │
   ▼  Pi05DroidCodec / GPU Resize (224x224) + Fused Patch Embed
SigLIP Vision (12–27L, opt. asym192) ─► PaliGemma Prefix (9–18L, FFN 8192–16384, KV-only tail) ─► Action Expert (1–2 passes + SamplerHead)
   │                                                                                                   │
   └─────────────────────────────── Single Captured CUDA Graph (zero vLLM) ───────────────────────────▼
                                                                                            Robot Actions [H, 8]
                                                                                   (WebSocket / POSIX SHM / Python API)
```

---

## Presets & Benchmark Summary

All production presets run on the standalone zero-vLLM **`EdgeEngine`** (`vllm_imported: false`, `<4.3 GB` peak VRAM, 15 Hz robot pacing). Preset definitions and SHA-256 digests live in [`results/manifest.json`](results/manifest.json) (and are bundled in wheel builds).

### Available Presets (`pi05-manifest --list`)

| Preset | Target Hardware | Precision & Weights | Quality Certification | Status |
|---|---|---|---|---|
| **`a17`** | RTX PRO 6000 / L40S / L4 | Strict FP8 + 2-pass `SamplerHead` (`depth=skip:2`) | **PASS 5/5** held-out DROID R1 (`test5`–`test9`) | **Production default** |
| **`jetson-thor`** | Jetson AGX Thor (`sm_110`) | Same as `a17`, explicit split-K `TritonFp8Op` | **PASS 5/5** held-out DROID R1 (`test5`–`test9`) | **Production edge default** |
| **`a17-w4a8`** | Bandwidth-limited GPUs / Thor | 4.5-bit `lin4` W4A8 + `int4_g128` expert + selective FP8 (`2.52 GB`) | Dev R1 PASS; `test9` clean PASS, pert 6/7 (`switch` `1.019`) | Bandwidth-optimized opt-in |
| **`libero-3x`** | L40S / L4 / Jetson AGX Thor (`sm_89`, `sm_110`) | 9L/12L `fast3x_asym` (`FFN=8192`, `asym192`, `merge=vit:3`) + `q1v_p2` FP8 + 1-pass MeanFlow `SamplerHead(384,6,1)` | **PASS** 1,000 clean (`93.40%`, `+1.20` pts) & 480 perturbed (`93.12%`, `+1.46` pts) NI | **3.71–5.09× closed-loop certified** |
| **`libero-3x-rtx`** | RTX PRO 6000 Blackwell (`sm_120`) | 9L/12L `fast3x_asym` (`FFN=8192`, `asym192`, `merge=vit:3`) + `q1v_p2` FP8 + 1-pass MeanFlow `SamplerHead(384,6,1)` | **PASS** 1,000 clean (`93.40%`, `+1.20` pts) & 480 perturbed (`93.12%`, `+1.46` pts) NI | **3.60× (`2.28 ms` GPU) certified** |
| **`libero-3x-orin`** | Jetson AGX Orin (`sm_87`, no FP8) | 9L/12L `fast3x_asym` (`FFN=8192`) + native W4A8-INT8 (`q4i8`) + 1-pass MeanFlow `SamplerHead(384,6,1)` | **PASS** 70-ep closed-loop smoke (`clean 90%`, `crop 95%`, `0` errors) | **9.16× (`20.19 ms` cal., `7.50 ms` L4)** |
| `droid-3x` / `-rtx` / `-orin` | RTX / L40S / L4 / Thor / Orin | Matching 9L/12L `fast3x_asym` (`FFN=8192`, 1-pass MeanFlow) DROID student (`q1v_p2` / `q4i8`) | `e_mean = 0.352` clean / `0.265` pert on `test9` R1 (fails unpruned `<=0.03` gate) | Latency-verified (`3.73–5.44×`), experimental open-loop |
| **`libero-2x`** | L40S / L4 / Jetson AGX Thor (`sm_89`, `sm_110`) | 10L/14L `fast2x` (`asym192`, `merge=vit:3`) + `q4a8_v` (`0.934 GB`) + 2-pass `SamplerHead` | **PASS** 1,000 clean (`92.10%`, `-0.10` pts) & 480 perturbed (`93.75%`, `+2.08` pts) NI | **2.20–3.21× closed-loop certified** |
| **`libero-2x-rtx`** | RTX PRO 6000 Blackwell (`sm_120`) | 10L/14L `fast2x` (`asym192`, `merge=vit:3`) + `q1v` FP8 (`1.56 GB`) + 2-pass `SamplerHead` | Same QAT checkpoint as `libero-2x` | **2.13× (`3.85 ms` GPU)** |
| **`libero-2x-orin`** | Jetson AGX Orin (`sm_87`, no FP8) | 10L/14L `fast2x` + native W8A8 INT8 (`q8i4e`, `1.303 GB`) + 2-pass `SamplerHead` | Same QAT checkpoint as `libero-2x` | **7.97× (`23.20 ms` cal., `11.93 ms` L4)** |
| `droid-2x` / `-rtx` / `-orin` | RTX / L40S / L4 / Thor / Orin | Matching 10L/14L `fast2x` DROID student (`q4a8_v` / `q1v` / `q8i4e`) | `dev mse=0.077`, `spread ~1.00`; fails unpruned-model `test9` R1 `e_mean<=0.03` | Latency-verified (`2.17–3.05×`), experimental open-loop |
| **`libero-w4a8`** | LIBERO closed-loop (`sm_89`–`sm_120`) | 18L/27L 4-bit W4A8 (`q4a8_f_libero_s2`) | **PASS** 1,000 clean (`+1.20` pts) & 480 perturbed (`+3.13` pts) NI | Closed-loop certified (18L/27L) |
| `a17-nvfp4` | Blackwell (`sm_120` / `sm_110`) | NVFP4 + FP8 `down_proj` (`3.66 GB` peak VRAM) | `test9` FAIL (shift / ooc) | Experimental opt-in |
| `jetson-orin` | Jetson AGX Orin (`sm_87`, no FP8) | Pure-Triton `int4_g128` W4A16 (`2.99 GB` peak VRAM) | Untrained fallback (`~5.4 Hz` est.) | Best-effort fallback |
| `a17-fast` | x86_64 with vLLM installed | Legacy vLLM-loaded fast lane (`--engine fast`) | Matches `a17` | Legacy compatibility |

### Multi-GPU Latency (15 Hz Paced, Standalone Zero-vLLM `EdgeEngine`)

| Preset | RTX PRO 6000 (`sm_120`) | L40S (`sm_89`, 864 GB/s) | L4 (`sm_89`, 72W Thor proxy) | Jetson AGX Thor (`sm_110` cal.) | Jetson AGX Orin (`sm_87` cal.) |
|---|---|---|---|---|---|
| Lossless (`bf16`) | `24.6 ms` (`37%` busy) | — | — | `~100–130 ms` | — |
| **`a17` / `jetson-thor`** | **`8.19 ms` GPU** (`9.71 ms` WS, `12.3%` busy) | **`14.02 ms`** (`21.1%` busy) | **`36.04 ms`** (`0/150` overruns) | **`27.6–37.6 ms`** (`32.6 ms` mid) | `~185 ms` (`jetson-orin` W4A16) |
| **`a17-w4a8`** | `8.64 ms` GPU (`10.36 ms` WS) | `14.21 ms` (`15.27 ms` WS) | `37.90 ms` (`40.07 ms` WS) | `24.7–31.8 ms` | — |
| `a17-nvfp4` | `7.63 ms` GPU (`7.96 ms` wall) | — | — | `~28.3 ms` | — |
| **`libero-2x*` (`fast2x`)** | **`3.85 ms` GPU** (`q1v`, **`2.13×`**) | **`5.68 ms` paced** (`q4a8_v`, **`2.47×`**) | **`11.24 ms` paced** (`q4a8_v`, **`3.21×`**) | **`13.48–16.12 ms`** (`14.80 ms` mid, **`2.20×`**) | **`23.20 ms`** (`q8i4e` INT8, **`7.97×`**) |
| **`droid-2x*` (`fast2x`)** | **`3.78 ms` GPU** (`q1v`, **`2.17×`**) | **`5.66 ms` paced** (`q4a8_v`, **`2.48×`**) | **`11.81 ms` paced** (`q4a8_v`, **`3.05×`**) | *(same topology as `libero-2x`)* | *(same topology as `libero-2x-orin`)* |
| **`libero-3x*` (`fast3x`)** | **`2.28 ms` GPU** (`q1v_p2`, **`3.60×`**) | **`3.78 ms` paced** (`q1v_p2`, **`3.71×`**) | **`7.08 ms` paced** (`q1v_p2`, **`5.09×`**) | **`7.13–8.73 ms`** (`7.93 ms` mid, **`4.11×`**) | **`18.26–22.12 ms`** (`q4i8` W4A8-INT8, **`9.16×`**) |
| **`droid-3x*` (`fast3x`)** | **`2.19 ms` GPU** (`q1v_p2`, **`3.73×`**) | **`3.29 ms` paced** (`q1v_p2`, **`4.26×`**) | **`6.62 ms` paced** (`q1v_p2`, **`5.44×`**) | *(same topology as `libero-3x`)* | *(same topology as `libero-3x-orin`)* |

> Headline verification artifacts: [`results/fast3x/SCORECARD.md`](results/fast3x/SCORECARD.md), [`results/fast3x/ni_clean_1000.json`](results/fast3x/ni_clean_1000.json), [`results/fast3x/ni_perturbed_480.json`](results/fast3x/ni_perturbed_480.json), [`results/fast3x/roofline_fast3x.json`](results/fast3x/roofline_fast3x.json), [`results/fast2x/SCORECARD.md`](results/fast2x/SCORECARD.md), [`results/fast2x/ni_clean_1000.json`](results/fast2x/ni_clean_1000.json), [`results/fast2x/ni_perturbed_480.json`](results/fast2x/ni_perturbed_480.json), [`results/fast2x/roofline_fast2x.json`](results/fast2x/roofline_fast2x.json), [`results/r1_test9_j1/scored/table.json`](results/r1_test9_j1/scored/table.json), [`results/j1_libero/ni_clean_1000.json`](results/j1_libero/ni_clean_1000.json), [`results/j1_libero/ni_perturbed_480.json`](results/j1_libero/ni_perturbed_480.json), [`results/roofline.json`](results/roofline.json), and [`results/REPORT.md`](results/REPORT.md).

---

## Optimization Techniques

The `3.60×–9.16×` latency reductions (from `24.6 ms` lossless / `8.19 ms` `a17` down to **`2.19–2.28 ms`** on RTX PRO 6000, **`3.29–3.78 ms`** on L40S, **`6.62–7.08 ms`** on L4, **`7.13–8.73 ms`** on Jetson AGX Thor, and **`18.26–22.12 ms`** on Jetson AGX Orin) combine six stacked layers of systems, kernel, quantization, architecture, flow-matching, and distillation techniques:

### 1. Standalone Zero-vLLM Runtime, Serving, & Host/IPC Systems
- **Direct Packed `safetensors` Loader (`vllm_imported: false`):** Loads weights and quantization artifacts straight into packed GPU operands without allocating temporary `bf16` duplicates ([`pi05_vllm/edge/loader.py`](pi05_vllm/edge/loader.py)), keeping peak VRAM under `1.8–4.3 GB`.
- **Single Contiguous Pinned H2D Staging Buffer:** Packs `[pixels | text_ids | slot_len | noise]` into one pinned host buffer transferred in a single non-blocking DMA copy per inference ([`pi05_vllm/edge/runtime.py`](pi05_vllm/edge/runtime.py)).
- **Bucketed Full-Pipeline CUDA-Graph Capture:** Captures vision encoding, PaliGemma prefix, and Action Expert denoising into one CUDA graph per 16-token text bucket while keeping the true sequence length `slot_len` in device memory so attention masks padding dynamically without re-capture.
- **Zero-Spin OS-Futex Synchronization:** Uses `torch.cuda.Event(blocking=True)` (`wait_mode="event"`) instead of busy-polling, cutting host CPU usage to `2–9%` at 15 Hz.
- **GPU Image Preprocessing & Hardened Codec:** Performs aspect-preserving bilinear resize-with-pad directly on GPU ([`pi05_vllm/edge/preprocess.py`](pi05_vllm/edge/preprocess.py)), caches SentencePiece tokenization, and validates inputs/outputs with finite-action guards ([`pi05_vllm/codec.py`](pi05_vllm/codec.py), [`pi05_vllm/openpi_compat.py`](pi05_vllm/openpi_compat.py)).
- **Zero-Copy Local POSIX Shared-Memory IPC & Serialized Serving:** Optional local POSIX shared memory + UNIX domain socket transport (`<0.1 ms` overhead; [`pi05_vllm/ipc_shm.py`](pi05_vllm/ipc_shm.py)) alongside single-worker `StrictService` GPU serialization and latest-frame-wins `drop_stale` queueing ([`pi05_vllm/serve.py`](pi05_vllm/serve.py)).

### 2. Custom 0-Spill Triton & Tensor-Core Kernels
- **Split-K FP8, 4.5-Bit `lin4` W4A8, & 4.25-Bit W4A16 GEMMs:** Custom split-K Triton GEMMs (`fp8_gemm`, `lin4_gemm`, `int4_w4a16_gemm`) with small-`M` (`M <= 256`) split-K partitioning to keep 58–188 SM GPUs saturated on bandwidth-bound batch-1 shapes ([`pi05_vllm/ops/w4a8.py`](pi05_vllm/ops/w4a8.py)).
- **Native W8A8 INT8 & Universal W4A8-INT8 Tensor-Core GEMMs:** `int8_gemm` and `int4_w4a8_int8_gemm` unpack `int4_g128` weights to `int8` in registers and issue native `s8×s8→s32` MMA instructions across `sm_87`–`sm_120` ([`pi05_vllm/ops/int8_gemm.py`](pi05_vllm/ops/int8_gemm.py)), halving Jetson AGX Orin DRAM weight traffic while running on 85 dense TOPS INT8 Tensor Cores.
- **Skinny Split-K Action-Expert GEMMs:** Weight-streaming split-K GEMMs (`skinny_splitk`) tailored to the `H=10–15` row Action Expert (`bf16`, FP8, `int4_g128`) with fused GeGLU and row-permuted RoPE ([`pi05_vllm/ops/skinny_gemm.py`](pi05_vllm/ops/skinny_gemm.py)).
- **Single-Kernel Vision Patch Embed, 2-Camera Varlen FlashAttention, & Bit-Exact `fc2` Padding:** `patch_embed` fuses uint8 NHWC normalization + `14×14` patch conv + positional embedding into 1 kernel; `vit_attention_varlen` runs asymmetric `(64, 128)` 2-camera attention in a single launch; `FC2_PAD=4352` zero-pads SigLIP `fc1`/`fc2` (`4304 → 4352`) to eliminate masked K-tails ([`pi05_vllm/ops/vit_kernels.py`](pi05_vllm/ops/vit_kernels.py)).
- **Producer-Fused Activation Quantization & Adaptive RMSNorm:** `add_rmsnorm_fp8`/`_int8`, `gelu_mul_fp8`/`_int8`, `layer_norm` (+ FP8/INT8 token quantization), and `fused_adarms` (replacing ~14 elementwise launches per expert layer) eliminate standalone quantization passes ([`pi05_vllm/ops/act_quant.py`](pi05_vllm/ops/act_quant.py), [`pi05_vllm/ops/prefix_kernels.py`](pi05_vllm/ops/prefix_kernels.py), [`pi05_vllm/ops/fused_adarms.py`](pi05_vllm/ops/fused_adarms.py)).
- **In-Place RoPE K/V Stash & Norm-Folded Contiguous KV-Only Tail:** `rope_stash_direct` rotates and writes K/V directly into the flat stash; `rope_stash_kv_batch` folds RMSNorm weights into one concatenated `[3*512, 2048]` matrix so all 3 skipped tail layers execute in 1 GEMM + 1 kernel ([`pi05_vllm/ops/rope_stash.py`](pi05_vllm/ops/rope_stash.py)).
- **SM-Safe Cooperative Prefix & Expert Multi-Query Attention (`8 Q : 1 KV`):** Pure-Triton prefix/expert attention supporting two-tier `+log 4` / `+log 2` merged-token key biases and SM90+ Programmatic Dependent Launch (`PDL`; [`pi05_vllm/ops/dense_attn.py`](pi05_vllm/ops/dense_attn.py), [`pi05_vllm/ops/expert_attn.py`](pi05_vllm/ops/expert_attn.py)).
- **Side-Stream L2 Weight Prefetching:** Asynchronous `evict_last` L2 warming of upcoming Action Expert weights on discrete GPUs (`64` CTAs SM120, `32` L40S; disabled on shared-LPDDR5X Jetson Thor/Orin and L4; [`pi05_vllm/ops/l2_prefetch.py`](pi05_vllm/ops/l2_prefetch.py)).
- **Per-SM Autotuning & 4-Arch 0-Spill AOT Verification:** Hardware-tuned full-`M` and small-`M` (`M <= 256`) tile profiles ([`pi05_vllm/arch_profiles.py`](pi05_vllm/arch_profiles.py), [`bench/tune_edge.py`](bench/tune_edge.py), [`results/profiles/`](results/profiles)) verified AOT across `sm_87`, `sm_89`, `sm_110`, and `sm_120` with **0 register spills** ([`bench/aot_check.py`](bench/aot_check.py)).

### 3. Hardware-Matched Multi-Format Quantization & Calibration
- **Roofline-Matched Mixed-Precision Recipes:** `q1v` & full-coverage `q1v_p2` (`fp8_channel × fp8_token` across SigLIP/projector/Gemma + `int4_g128` expert, `~0.64 GB` on `fast3x`), `q4a8_*` & `q4a8_p2` (4.5-bit `lin4` E4M3-subgrid MLPs + FP8 attention/projector + `int4_g128` expert), `q8i4e` (W8A8 INT8 + `int4_g128` expert), `q4i8` (blockwise **GPTQ** `int4_g128 × int8_token` W4A8-INT8 + W8A8 INT8 attention/projector + `int4_g128` expert for SM87 Orin), `q4w16` (W4A16 fallback), and opt-in Blackwell `nvfp4` (W4A4; [`pi05_vllm/quant_formats.py`](pi05_vllm/quant_formats.py), [`pi05_vllm/quant_apply.py`](pi05_vllm/quant_apply.py), [`scripts/calibrate_quant.py`](scripts/calibrate_quant.py)).
- **Pre-Quantization Reparameterizations & Artifact Fingerprinting:** Supports norm folding, smooth scaling, and Hadamard rotation ([`pi05_vllm/quant_fold.py`](pi05_vllm/quant_fold.py)), and verifies `action_out_proj.weight` checkpoint identity at load time.

### 4. Structural Architecture & Token Compression
- **SwiftKV-Style Prefix Tail Skipping (`depth=skip:2`):** Skips Q/O/MLP on the final 3 PaliGemma prefix layers, projecting only K/V for the Action Expert ([`pi05_vllm/lossy.py`](pi05_vllm/lossy.py)).
- **Early Asymmetric ViT Token Merging (`tokens=asym192, merge=vit:3, prop=both`):** Runs 3 full-resolution (`512`-token) SigLIP layers, then pools the exterior camera `2×2 → 64` tokens (`+log 4` proportional key bias) while pooling the wrist camera `1×2 → 128` tokens (`+log 2` bias) to preserve 2× wrist horizontal precision (`512 → 192` image tokens; plus symmetric `pool2` `512 → 128`; [`pi05_vllm/token_select.py`](pi05_vllm/token_select.py)).
- **Progressive Strict-Subset Joint Layer Pruning:** Compresses PaliGemma/Expert and SigLIP along strict layer-subset hierarchies (`18L/27L → 10L/14L fast2x → 9L/12L fast3x_asym` / `8L/10L fast3x`) so smaller students warm-start cleanly from trained larger students ([`pi05_train/distill.py`](pi05_train/distill.py)).
- **Structured 50% Gemma SwiGLU FFN Width Pruning (`--ffn-keep 8192 --ffn-ls`):** Ranks the 16,384 intermediate MLP channels by activation × `down_proj` column norm on calibration frames and solves an fp64 ridge-regularized least-squares refit of `down_proj` to match unpruned MLP outputs.

### 5. Flow-Matching Acceleration & Compact Residual `SamplerHead`
- **Few-Step & 1-Pass MeanFlow Consistency (`10 → 2 → 1` Expert Pass):** Distills jointly against cached 10-step Euler velocities and single-step `t=1` MeanFlow endpoints (`x_0 = ε − v(ε, 1)`, `--meanflow-weight`), cutting Action Expert passes from `10` (`bf16`) to `2` (`a17`/`fast2x`) and **`1`** (`fast3x`; [`pi05_vllm/sampler.py`](pi05_vllm/sampler.py), [`pi05_train/train_distill.py`](pi05_train/train_distill.py)).
- **Unbiased Off-Diagonal Multimodal Energy-Distance Loss (`--energy-weight`):** Matches the full multimodal teacher action distribution without collapsing action spread (excluding matched-noise diagonal pairs).
- **Compact `SamplerHead` with Learned Grid & Per-Dim Noise Scaling:** Lightweight `1.77M`-param bf16 refinement head (`hidden=384, heads=6, blocks=1`) with learned flow schedule and per-action-dimension initial Gaussian noise vector `noise_scale_vec [32]` ([`pi05_vllm/addons.py`](pi05_vllm/addons.py), [`pi05_train/train_sampler.py`](pi05_train/train_sampler.py)).

### 6. Multi-Stage Distillation, Augmentation, WiSE-FT, & Two-Phase QAT
- **Multi-Granularity Distillation with EMA:** Combines robot-weighted velocity MSE, `t=1` MeanFlow MSE, off-diagonal energy distance, normalized per-layer K/V stash MSE (`--kv-weight`), and projected vision-token MSE (`--tok-weight`) with `0.999` EMA weight export ([`pi05_train/train_distill.py`](pi05_train/train_distill.py)).
- **Content-Box-Preserving Multi-Camera Online Augmentation (`--augment-mode multi_cam`):** Independent per-camera random crop `U(0.84, 1.00)`, separable `5×5` Gaussian focus blur, and photometric/sensor jitter preserving exact zero letterbox borders ([`pi05_train/data.py`](pi05_train/data.py)).
- **Tower-Aware Asymmetric WiSE-FT Merging:** Interpolates clean (`s1`) and augmented (`s1_aug`) checkpoints asymmetrically (`0.85` vision/projector for crop/blur invariance; `0.35` Gemma/Expert for sharp clean kinematics; `0.0` frozen token embeddings).
- **Two-Phase Straight-Through QAT with `--freeze-vision`:** Runs joint online STE fake-quant QAT (`--qat-recipe q1v_p2` / `q4a8_v`) followed by vision-frozen cached QAT (`--freeze-vision`) to preserve visual perturbation invariance while sharpening quantized Gemma/Expert kinematics, validated end-to-end by open-loop DROID R1 (`scripts/dist_gate.py`) and closed-loop LIBERO-10 paired non-inferiority (`bench/libero/ni_libero.py`).

---

## Installation

### Option A: Standalone Edge Runtime (Recommended — Zero vLLM)

Works on Jetson AGX Thor/Orin (ARM64/JetPack) and any x86_64 CUDA host where PyTorch + Triton are already installed:

```bash
pip install --no-deps -e .          # installs pi05-serve and pi05-manifest CLI entrypoints
pip install -e ".[dev]"             # or include runtime deps + pytest & ruff
pi05-manifest --list                # inspect available presets
```

### Option B: Full vLLM + OpenPI Conversion + Modal Workflow (x86_64 cu129)

For checkpoint conversion from JAX openpi, distillation training, or reference vLLM comparisons:

```bash
scripts/setup_envs.sh vllm
uv pip install --python .venv/bin/python modal==1.7.0
scripts/setup_envs.sh openpi
scripts/download_assets.sh
scripts/convert_checkpoint.sh       # writes checkpoints/pi05_droid_vllm (not tracked in git)
```

Optional closed-loop LIBERO environment: `scripts/setup_envs.sh libero`.

---

## Quick Start

### 1. Python API (`EdgePolicy`)

`EdgePolicy` accepts raw `uint8` RGB images (`[H, W, 3]`, resized on GPU using openpi's aspect-preserving bilinear pad), robot joint/gripper state, and a prompt string, returning unnormalized `[15, 8]` `float64` robot actions:

```python
from pi05_vllm.edge import EdgePolicy
from pi05_vllm.manifest import resolve_preset

preset = resolve_preset("a17")  # or "jetson-thor", "a17-w4a8", "libero-w4a8"
with EdgePolicy(preset["model"], lossy=preset["lossy"]) as policy:
    obs = {
        "observation/exterior_image_1_left": exterior_rgb,  # uint8 [H, W, 3]
        "observation/wrist_image_left": wrist_rgb,          # uint8 [H, W, 3]
        "observation/joint_position": joints,               # float [7]
        "observation/gripper_position": gripper,            # float [1]
        "prompt": "put the marker in the cup",
        # Optional: "seed": int, or "noise": float32 [15, 32]
    }
    out = policy.infer(obs)
    actions = out["actions"]  # float64 [15, 8], finite-checked
```

### 2. Hardened Policy Server (`pi05-serve`)

`pi05-serve` (also runnable as `python scripts/serve_openpi_ws.py`) speaks openpi's `msgpack_numpy` WebSocket protocol (`openpi_client.WebsocketClientPolicy` connects unchanged) and enforces single-robot safety defaults (loopback bind, single active session, 8 MB max frame size, drop-stale latest-frame queueing, clean `SIGINT`/`SIGTERM` shutdown).

```bash
# Production default on loopback:
pi05-serve --preset a17 --host 127.0.0.1 --port 8000

# Verify SHA-256 artifact digests before startup, with Bearer auth & JSON logs:
PI05_AUTH_TOKEN="secret-token" pi05-serve --preset jetson-thor \
  --verify-manifest --host 0.0.0.0 --port 8000 --log-format json

# Enable zero-copy local POSIX shared-memory IPC (<0.1 ms transport overhead):
pi05-serve --preset a17 --shm-socket /tmp/pi05.sock
```

#### Server Endpoints

| Endpoint | Auth Required | Behavior |
|---|---|---|
| `ws://<host>:<port>/` | If `--auth-token` set | OpenPI msgpack-numpy policy stream (closes with `1013` while warming or if another session is active). |
| `GET /healthz` | No | Liveness probe: `200 OK` while alive, `500` if background startup failed. |
| `GET /readyz` | No | Readiness probe: `503 WARMING` during weight load/CUDA-graph capture, `200 READY` once serving. |
| `GET /status` | If `--auth-token` set | JSON snapshot of readiness, uptime, active session, model metadata, and rolling latency quantiles (`p50`/`p95`/`p99`). |
| `GET /metrics` | If `--auth-token` set | Prometheus text exposition (`pi05_server_ready`, `pi05_active_session`, request counters, latency summary). |

#### Python Clients (WebSocket & Zero-Copy Shared Memory)

```python
# WebSocket client with receive timeouts, Bearer auth, and latency-compensated chunk index:
from pi05_vllm.stream_client import EdgeClient

with EdgeClient("127.0.0.1", 8000, auth_token="secret-token") as client:
    out = client.infer(obs)
    start_idx = out["client_timing"]["recommended_start_idx"]
    actions = out["actions"][start_idx:]

# Zero-copy local POSIX shared-memory client (same host as --shm-socket /tmp/pi05.sock):
from pi05_vllm.ipc_shm import ShmClient

with ShmClient("/tmp/pi05.sock") as client:
    out = client.infer(obs)
```

#### Key Environment Variables

| Variable | Purpose |
|---|---|
| `PI05_AUTH_TOKEN` | Default Bearer token for `pi05-serve`, `EdgeClient`, and `StreamClient`. |
| `PI05_ROOT` | Override checkout/artifact root directory (useful in non-editable wheel deployments). |
| `PI05_MANIFEST_PATH` | Explicit path to `manifest.json` (defaults to `<PI05_ROOT>/results/manifest.json` or bundled wheel data). |
| `PI05_PROFILES_DIR` | Override directory searched for per-SM tile JSON profiles (`sm89_l4.json`, `sm120_rtx.json`, etc.). |
| `PI05_EDGE_FP8_PROVIDER` | Override prefix FP8 GEMM provider (`triton` or `cublas`). |

### 3. Legacy vLLM & Experimental Servers

- **Legacy vLLM fast lane / lossless reference:** `pi05-serve --preset a17-fast` (`--engine fast`), `pi05-serve --engine vllm --model checkpoints/pi05_droid_vllm`, or `scripts/serve.sh --port 8000` (`vllm serve`, `POST /pooling` accepting JSON lists or `{"b64", "shape", "dtype"}`).
- **Experimental derivative mode (deprecated, RTX PRO 6000 only):** Retained behind explicit `--engine derivative` opt-in (`StreamClient`); see [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Testing & Verification

```bash
# 1. Repo-wide static lint
.venv/bin/ruff check pi05_vllm pi05_train scripts bench tests

# 2. Standalone CPU, edge-security, IPC, fast2x/fast3x pipeline, and CUDA-graph GPU tests
.venv/bin/python -m pytest -q tests/test_cpu.py tests/test_edge_cpu.py tests/test_edge_gpu.py tests/test_production_hardening.py tests/test_fast2x_pipeline.py tests/test_fast3x_pipeline.py

# 3. Multi-architecture Triton AOT compilation (0 failures, 0 register spills; no GPU required)
CUDA_VISIBLE_DEVICES= .venv/bin/python bench/aot_check.py --arches sm_87,sm_89,sm_110,sm_120 int8 w4a8 lane prefetch

# 4. OpenPI JAX preprocessing parity (requires .venv-openpi)
JAX_PLATFORMS=cpu .venv-openpi/bin/python -m pytest -q tests/test_openpi_compat.py

# 5. Remote Modal GPU suites (RTX PRO 6000, L4, L40S; see scripts/modal_jobs.sh)
scripts/modal_jobs.sh sh rtx 'python -m pytest -q tests/test_edge_gpu.py tests/test_ops_gpu.py'
```

---

## Repository Structure & Documentation

```text
pi05_vllm/              Core runtime package (edge/, ops/, serving, IPC, profiles, manifest, vLLM plugin)
pi05_train/             PyTorch differentiable π0.5 reference, distillation, QAT, LoRA, & add-on trainers
scripts/                Setup, checkpoint conversion, calibration, quality gates, & Modal orchestration
bench/                  Production benchmarks, multi-arch AOT/tuning, LIBERO eval, & historical job scripts
tests/                  CPU, edge/security/IPC, GPU kernel/graph, & OpenPI compatibility test suites
docs/                   Architecture deep-dive and preserved experiment history
results/                Benchmark report, distillation plan, preset manifest, roofline, & per-arch profiles
envs/                   Pinned vLLM, Modal, and LIBERO dependency lockfiles
golden/                 OpenPI JAX reference outputs and quality-gate fixtures
vla_inference_papers.md Curated reading list of 306 arXiv papers on VLA inference optimization
```

### Further Reading
- **[`docs/MODAL_2X_PLAYBOOK.md`](docs/MODAL_2X_PLAYBOOK.md)** — Certified Phase-1 (`fast2x`, `2.13–7.97×`, `$108.34`) and Phase-2 (`fast3x`, `3.60–9.16×`, `$123.07`) reproducible Modal programs across RTX PRO 6000, L40S, L4, Jetson AGX Thor, and Jetson AGX Orin (`libero-2x*`, `libero-3x*`, `droid-2x*`, `droid-3x*`) with closed-loop LIBERO-10 paired non-inferiority.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Pipeline diagram, subsystem map of all 35 modules in `pi05_vllm/`, quantization formats, and `LossyConfig` reference.
- **[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)** — Research log, distillation stages (`A12`–`A18`), 4-bit hybrid & LIBERO results, and deprecated temporal tracks.
- **[`pi05_train/README.md`](pi05_train/README.md)** — Training, teacher caching, LoRA/QAT distillation, and R1 screening guide.
- **[`scripts/README.md`](scripts/README.md)** — Categorized index of setup, serving, calibration, dataset, and Modal scripts.
- **[`bench/README.md`](bench/README.md)** — Guide to active production benchmarks vs microbenchmarks and historical `*_job.sh` scripts.
- **[`results/REPORT.md`](results/REPORT.md)** & **[`results/DISTILL_PLAN.md`](results/DISTILL_PLAN.md)** — Complete hand-maintained benchmark logs and distillation plan.
