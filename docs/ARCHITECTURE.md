# Architecture Guide

This document explains how `pi05_vllm` executes Physical Intelligence's **π0.5** Vision-Language-Action (VLA) model (`pi05_droid` and `pi05_libero`), how its standalone CUDA-graph edge engine works without vLLM, and how the modules in [`../pi05_vllm/`](../pi05_vllm) fit together.

## Contents

1. [End-to-End Inference Pipeline](#end-to-end-inference-pipeline)
2. [Standalone `EdgeEngine` Design](#standalone-edgeengine-design)
3. [Subsystem Map of `pi05_vllm/`](#subsystem-map-of-pi05_vllm)
4. [Quantization Formats & Multi-GPU Dispatch](#quantization-formats--multi-gpu-dispatch)
5. [`LossyConfig` Lever Reference](#lossyconfig-lever-reference)

---

## End-to-End Inference Pipeline

π0.5 couples three transformer components at batch size 1 (single-robot control):

1. **SigLIP-So400M Vision Encoder** (27 layers in `a17` / `11–15` layers in pruned `fast2x`/`fast3x`/`fast5x`/`droid-r1-2x` students, width `1152`, 16 heads, 256 patches per 224×224 camera, optionally merged `512 -> 192` at `merge=vit:3` via `asym192`) + multimodal linear projector (`1152 -> 2048`).
2. **Bidirectional PaliGemma-2B Prefix** (18 layers in `a17` / `7–14` layers with `FFN=6144` or `8192` in pruned students, width `2048`, 8 Q heads, 1 shared K/V head, `head_dim=256`). Encodes all image tokens (`192`–`512`) plus prompt/state text tokens (`<= 200`) and writes per-layer post-RoPE K/V tensors into a flat **K/V stash**. In production presets (`depth=skip:2`), the final 3 layers project K/V only (SwiftKV-style), skipping Q/O/MLP.
3. **Flow-Matching Action Expert** (18 layers in `a17` / `7–14` layers in pruned students, width `1024`, 8 Q heads, 1 shared K/V head, adaptive RMSNorm conditioned on flow timestep `t`). Integrates `dx/dt = v(x, t)` from Gaussian noise (`t=1`) to normalized actions (`t=0`) over `H = 10` (LIBERO) or `15` (DROID) horizon steps (`action_dim = 32`), in `K=1` (`fast3x`/`fast5x`) or `K=2` (`a17`/`fast2x`/`droid-r1-2x`) passes refined by a learned residual `SamplerHead`.

```text
  Robot Observation (DROID or LIBERO)
    ├── 2x RGB Images [H, W, 3] uint8  ──► Pinned in-graph GPU bilinear resize-with-pad ──► [2, 224, 224, 3]
    ├── Robot State (joints + gripper)  ──► Quantile normalize + 256-bin digitize ──────────┐
    └── Task Prompt ("put marker...")   ──► Cached SentencePiece composer ──────────────────┴─► token_ids [T]
                                                                                                 │
  ┌───────────────────────────────── Single CUDA Graph Replay ───────────────────────────────────▼──────┐
  │                                                                                                     │
  │  [Stage 1: Vision & Embed]                                                                          │
  │    pixels [2, 224, 224, 3] ─► SigLIP 11–27L (FP8 / lin4 / W4A8-INT8, opt. asym192) ─► img [I, 2048] │
  │    text_ids [tb]           ─► Gemma Embed * sqrt(2048)        ──────────────────────► txt [tb, 2048]│
  │                                                                                                     │
  │  [Stage 2: Bidirectional Prefix (7–18L, FFN 6144–16384)]                                            │
  │    h [I + tb, 2048] ─► Full Layers (Full Attn + Quant MLP)        ─► kv_stash[0..L-4, :P, 512]      │
  │                     ─► Final 3 Layers (KV-only, depth=skip:2)     ─► kv_stash[L-3..L-1, :P, 512]    │
  │                                                                                                     │
  │  [Stage 3: Action Expert Denoising (K=1 or K=2 passes + SamplerHead)]                               │
  │    noise [H, 32] ─► action_in ─► 7–18L Skinny Split-K GEMM + Fused AdaRMS + Expert Attn(kv_stash)   │
  │                  ─► action_out ─► Euler/MeanFlow Update ─► SamplerHead ─► actions [H, 32]           │
  └─────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                                 │
                                 Quantile unnormalize (+ delta actions for LIBERO) ◄─────────────┘
                                                    │
                                                    ▼
                                      Robot Actions [H, 8] float64 (finite-checked)
```

---

## Standalone `EdgeEngine` Design

[`../pi05_vllm/edge/runtime.py`](../pi05_vllm/edge/runtime.py) (`EdgeEngine` and `EdgePolicy`) bypasses vLLM completely (`vllm_imported: false`):

- **Direct Packed Loading ([`../pi05_vllm/edge/loader.py`](../pi05_vllm/edge/loader.py)):** Reads `safetensors` shards (or single-file `model.safetensors`) and quantization artifacts directly into packed GPU operands without allocating temporary `bf16` duplicates (`0.29–3.2 GB` weights, `<1.3–4.3 GB` peak VRAM).
- **Single Pinned Staging Buffer & In-Graph 2-Camera Resizer ([`../pi05_vllm/edge/preprocess.py`](../pi05_vllm/edge/preprocess.py)):** Packs `[pixels | text_ids | slot_len | noise]` into one contiguous pinned host tensor (`h_in`) copied to GPU (`d_in`) in a single non-blocking H2D DMA per call, with a dedicated CUDA-graph `GpuImageResizer` cutting host+resize+D2H overhead to `~0.25 ms` bit-exact with `resize_with_pad_gpu`.
- **16-Token CUDA-Graph Buckets:** Captures one CUDA graph per padded text-length bucket (`16, 32, ..., 208`), while the true sequence length `slot_len` lives in device memory so attention kernels mask padding without re-capturing.
- **Zero-Spin Event Synchronization:** Waits on `torch.cuda.Event(blocking=True)` (`wait_mode="event"` default; plus opt-in bounded `250 µs` spin-poll `"hybrid"` mode with blocking fallback), releasing Python's GIL and sleeping in an OS futex (`2–9%` host CPU instead of `100%` busy-spin).
- **Single-Worker Server Serialization ([`../pi05_vllm/serve.py`](../pi05_vllm/serve.py)):** `StrictService` serializes both WebSocket and POSIX shared-memory (`ShmServer`) requests onto one dedicated GPU thread so static CUDA-graph buffers are never mutated concurrently, with optional latest-frame-wins queue dropping (`drop_stale=True`).

---

## Subsystem Map of `pi05_vllm/`

The 55 Python modules in [`../pi05_vllm/`](../pi05_vllm) belong to five cohesive subsystems:

### 1. Standalone Edge Runtime & GPU Profiles
| Module | Responsibility |
|---|---|
| [`pi05_vllm/edge/runtime.py`](../pi05_vllm/edge/runtime.py) | `EdgeEngine` (CUDA-graph vision/prefix/expert runtime) and `EdgePolicy` (OpenPI-compatible wrapper). |
| [`pi05_vllm/edge/loader.py`](../pi05_vllm/edge/loader.py) | Direct `safetensors` + quantization-artifact loader building `EdgeWeights` without `vllm`. |
| [`pi05_vllm/edge/preprocess.py`](../pi05_vllm/edge/preprocess.py) | `GpuImageResizer` (pinned in-graph 2-camera GPU aspect-preserving bilinear resize-with-pad) matching `openpi_client` PIL resizing. |
| [`pi05_vllm/arch_profiles.py`](../pi05_vllm/arch_profiles.py) | `ArchProfile` auto-detection (`sm_87`, `sm_89`, `sm_110`, `sm_120`) and tuned kernel tile loading. |
| [`pi05_vllm/manifest.py`](../pi05_vllm/manifest.py) | Preset registry (`results/manifest.json` + bundled `_data/manifest.json`), SHA-256 verification, and `pi05-manifest` CLI. |

### 2. Serving, Wire Protocol, & Clients
| Module | Responsibility |
|---|---|
| [`pi05_vllm/serve.py`](../pi05_vllm/serve.py) | Production policy server (`pi05-serve`): WebSocket + `/healthz`, `/readyz`, `/status`, `/metrics`, Bearer auth, and `StrictService`. |
| [`pi05_vllm/ipc_shm.py`](../pi05_vllm/ipc_shm.py) | Zero-copy POSIX shared-memory + UNIX domain socket IPC (`ShmServer`, `ShmClient`) for on-robot local control loops (`<0.1 ms` overhead). |
| [`pi05_vllm/stream_client.py`](../pi05_vllm/stream_client.py) | Production WebSocket client (`EdgeClient`, `StaleFrameError`) and opt-in `StreamClient`. |
| [`pi05_vllm/msgpack_numpy.py`](../pi05_vllm/msgpack_numpy.py) | Hardened `openpi_client.msgpack_numpy` wire serialization (strict dtype/shape/size checks, no `pickle`). |
| [`pi05_vllm/codec.py`](../pi05_vllm/codec.py) | vLLM-free `Pi05DroidCodec` (DROID & LIBERO observation validation, tokenization, action unnormalization, finite-output guard). |
| [`pi05_vllm/openpi_compat.py`](../pi05_vllm/openpi_compat.py) | Dependency-free OpenPI preprocessing ports (quantile stats, state discretization, fast cached `Pi05PromptTokens`, PIL resize-with-pad). |

### 3. Custom Triton & Low-Bit Kernels (`pi05_vllm/ops/`)
| Module | Stage & Precision |
|---|---|
| [`pi05_vllm/ops/w4a8.py`](../pi05_vllm/ops/w4a8.py) | Split-K Triton GEMMs: `fp8_gemm` (W8A8), `lin4_gemm` (4.5-bit W4A8), and `int4_w4a16_gemm` (4.25-bit W4A16), including `TUNED_W4_SMALL` small-`M` split-K dispatch. |
| [`pi05_vllm/ops/int8_gemm.py`](../pi05_vllm/ops/int8_gemm.py) | Native W8A8 INT8 (`int8_gemm`) and universal W4A8-INT8 (`int4_w4a8_int8_gemm`, register-unpacked `int4_g128 × int8_token` MMA) Tensor-Core GEMMs + fused INT8 norms/GeGLU for `sm_87`–`sm_120`. |
| [`pi05_vllm/ops/quant_linear.py`](../pi05_vllm/ops/quant_linear.py) | Quantized linear wrappers (`TritonFp8Op`, `CublasFp8Op`, `VllmFp8Op`, `Lin4W4A8Op`, `Int8W8A8Op`, `Int4W4A8Int8Op`, `Int4W4A16Op`, `QuackNvfp4Op`, `VllmNvfp4Op`, `SkinnyWeight`). |
| [`pi05_vllm/ops/skinny_gemm.py`](../pi05_vllm/ops/skinny_gemm.py) | Weight-streaming split-K GEMM for the 10–15 row Action Expert (`bf16`, FP8, `int4_g128`) with fused GeGLU and optional fused RoPE stash. |
| [`pi05_vllm/ops/vit_kernels.py`](../pi05_vllm/ops/vit_kernels.py) | Single-kernel `patch_embed`, SigLIP LayerNorm (+ optional FP8 token quant), single-launch 2-camera `vit_attention_varlen`, and fused bias/GELU/residual GEMM (`FC2_PAD=4352`). |
| [`pi05_vllm/ops/dense_attn.py`](../pi05_vllm/ops/dense_attn.py) | Bidirectional Gemma prefix multi-query attention (Triton default with two-tier merged-token proportional key bias, optional FA2/SDPA). |
| [`pi05_vllm/ops/expert_attn.py`](../pi05_vllm/ops/expert_attn.py) | Action-expert attention over `kv_stash[0 : P + H]` with SM-safe cooperative reduction and proportional key bias. |
| [`pi05_vllm/ops/rope_stash.py`](../pi05_vllm/ops/rope_stash.py) | Fused fp32 RoPE + in-place K/V stash write (`rope_stash_direct`, `rope_stash_kv_only`, and norm-folded multi-layer `rope_stash_kv_batch`). |
| [`pi05_vllm/ops/prefix_kernels.py`](../pi05_vllm/ops/prefix_kernels.py) | Fused `add_rmsnorm` and `gelu_mul` for the Gemma prefix. |
| [`pi05_vllm/ops/act_quant.py`](../pi05_vllm/ops/act_quant.py) | Fused `add_rmsnorm_fp8` and `gelu_mul_fp8` emitting per-token E4M3 activations directly. |
| [`pi05_vllm/ops/fused_adarms.py`](../pi05_vllm/ops/fused_adarms.py) | Fused gated residual + adaptive RMSNorm for the Action Expert (replaces ~14 elementwise launches). |
| [`pi05_vllm/ops/l2_prefetch.py`](../pi05_vllm/ops/l2_prefetch.py) | Side-stream L2 cache prefetcher (`evict_last`) for expert weights on discrete GPUs. |
| [`pi05_vllm/ops/bridge_kernels.py`](../pi05_vllm/ops/bridge_kernels.py) | Experimental K/V bridge update kernel (`prepared.py`). |
| [`pi05_vllm/ops/back_kernels.py`](../pi05_vllm/ops/back_kernels.py) | Experimental backward-pass kernels for `derivative_lane.py`. |

### 4. Quantization, Flow Schedules, & Add-Ons
| Module | Responsibility |
|---|---|
| [`pi05_vllm/lossy.py`](../pi05_vllm/lossy.py) | Immutable `LossyConfig` specification and SHA-256 `digest()` uniquely naming every output-changing configuration. |
| [`pi05_vllm/flow.py`](../pi05_vllm/flow.py) | OpenPI fp32 flow-matching timestep accumulation (`flow_timesteps`) and sinusoidal time embeddings (`posemb_sincos`). |
| [`pi05_vllm/sampler.py`](../pi05_vllm/sampler.py) | `FlowSchedule` (`euler<N>`, fitted extrapolated grids) and experimental `ParallelSchedule`. |
| [`pi05_vllm/quant_formats.py`](../pi05_vllm/quant_formats.py) | Quantization formats (`fp8_channel`, `int8_channel`, `mxfp8`, `nvfp4`, `mxfp4`, `int4_g128`, `lin4`), RTN, and blockwise GPTQ (including non-uniform 4.5-bit `lin4`). |
| [`pi05_vllm/quant_fold.py`](../pi05_vllm/quant_fold.py) | Exact pre-quantization reparameterizations (norm folding, smooth scaling, Walsh–Hadamard & `TreeWY64` rotation hooks). |
| [`pi05_vllm/treewy.py`](../pi05_vllm/treewy.py) | `TreeWY64` learnable binary-tree Householder WY orthogonal rotations ($Q = I - WY^T$, commuting with LayerNorm) + GeGLU scaling folded 100% offline into checkpoint weights (`0.00 ms` runtime cost). |
| [`pi05_vllm/quant_apply.py`](../pi05_vllm/quant_apply.py) | `CheckpointReader` (sharded & single-file `safetensors`), Phase-0/1/2/3 recipes (`q1v*`, `q4a8*`, `q8i4e`, `q4i8*`), `action_out_proj` checkpoint identity verification, and weight swapping. |
| [`pi05_vllm/addons.py`](../pi05_vllm/addons.py) | Learned `SamplerHead` (`blocks=0` linear or `blocks=1`/`2` residual refinement + per-dim `noise_scale_vec`) and `TokenCompressor` add-ons. |
| [`pi05_vllm/token_select.py`](../pi05_vllm/token_select.py) | Post-SigLIP / in-SigLIP image-token pooling and selectors (`stride`, `pool2`, `asym192`, `hier128`, `coverage`). |

### 5. vLLM Out-of-Tree Plugin & Experimental Lanes
| Module | Responsibility |
|---|---|
| [`pi05_vllm/__init__.py`](../pi05_vllm/__init__.py) | Lazy vLLM plugin entry point (`register()`); imports zero `torch`/`vllm` at package import time. |
| [`pi05_vllm/config.py`](../pi05_vllm/config.py), [`model.py`](../pi05_vllm/model.py), [`prefix.py`](../pi05_vllm/prefix.py), [`expert.py`](../pi05_vllm/expert.py), [`pooler.py`](../pi05_vllm/pooler.py), [`processor.py`](../pi05_vllm/processor.py), [`io_processor.py`](../pi05_vllm/io_processor.py), [`engine.py`](../pi05_vllm/engine.py) | Full vLLM 0.31 pooling model & `pi05_droid` IOProcessor reference plugin (`vllm serve`, `LLM.encode`). |
| [`pi05_vllm/fastpath.py`](../pi05_vllm/fastpath.py) | Legacy vLLM-backed in-process CUDA-graph fast lane (`--engine fast`, supporting all experimental `LossyConfig` levers). |
| [`pi05_vllm/prepared.py`](../pi05_vllm/prepared.py), [`difference.py`](../pi05_vllm/difference.py), [`derivative_lane.py`](../pi05_vllm/derivative_lane.py), [`derivative_rules.py`](../pi05_vllm/derivative_rules.py), [`derivative_serve.py`](../pi05_vllm/derivative_serve.py), [`derivative_libero.py`](../pi05_vllm/derivative_libero.py), [`change.py`](../pi05_vllm/change.py) | Experimental/deprecated frame-to-frame policies and fallback rules (see [`EXPERIMENTS.md`](EXPERIMENTS.md)). |
| [`pi05_vllm/perturb.py`](../pi05_vllm/perturb.py), [`samples.py`](../pi05_vllm/samples.py) | Deterministic image perturbations (R1 robustness arms) and synthetic DROID/LIBERO test observations. |

---

## Quantization Formats & Multi-GPU Dispatch

### Weight Formats
| Format | Bits / Weight | Block Size (along K) | Storage & Compute |
|---|---|---|---|
| `fp8_channel` | 8.0 | Per output channel | E4M3 weights + fp32 row scale; per-token dynamic E4M3 activations (W8A8, `q1v` / `q1v_p2` / `q1v_p3`). |
| `int8_channel` | 8.0 | Per output channel | Symmetric signed int8 weights + fp32 row scale; per-token int8 activations (`q8i4e`, attention/proj in `q4i8` / `q4i8_p3`). |
| `lin4` | 4.5 | 16 | 1 base byte + 16 4-bit nibbles mapping to an E4M3 sub-grid; unpacked in registers to E4M3×E4M3 tensor-core ops (W4A8, `q4a8_*`, `q4a8_p3`). |
| `int4_g128` | 4.25 | 128 | Symmetric signed int4 `[-8, 7]` + fp32 group scale; executes either as W4A8-INT8 Tensor-Core `s8×s8→s32` (`q4i8` / `q4i8_p3`, SM87–SM120) or W4A16 (`q4w16`) / skinny expert GEMM. |
| `nvfp4` | 4.5 | 16 | FP4 E2M1 codes + E4M3 block scale × tensor global scale; native SM100/SM110/SM120 FP4 tensor cores (W4A4). |

### Architecture Profiles (`ArchProfile`)
`detect_profile()` inspects GPU compute capability and SM count, loads tuned tiles from `results/profiles/` (or bundled `pi05_vllm/_data/profiles/` in wheel installs), and resets global tile registries before applying:

| Profile | Target Hardware | Native FP8 / NVFP4 | Prefix FP8 Provider | L2 Prefetch CTAs | Tuned Tile Table |
|---|---|---|---|---|---|
| `sm120_rtx` | RTX PRO 6000 Blackwell (SM120) | Yes / Yes | `cublas` | `64` | `sm120_rtx.json` |
| `sm110_thor` | Jetson AGX Thor (SM110, 273 GB/s) | Yes / Yes | `triton` (split-K) | `0` (shared LPDDR5X) | `sm110_thor.json` (fallback `sm89_l4.json`) |
| `sm89_l40s` | NVIDIA L40S (SM89, 142 SMs) | Yes / No | `triton` (split-K) | `32` | `sm89_l40s.json` |
| `sm89_l4` | NVIDIA L4 (SM89, 58 SMs, Thor BW proxy) | Yes / No | `triton` (split-K) | `0` | `sm89_l4.json` |
| `sm87_orin` | Jetson AGX Orin (SM87, no FP8) | No / No | `none` (`q4i8` W4A8-INT8 / `q8i4e` W8A8 / `q4w16`) | `0` | `sm87_orin.json` |

---

## `LossyConfig` Lever Reference

`LossyConfig.parse("weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h,head_dtype=bf16")` produces an immutable configuration with a deterministic 12-char SHA-256 `digest()`.

| Lever | Default | Supported in `EdgeEngine`? | Meaning |
|---|---|---|---|
| `weights` | `bf16` | **Yes** | Quantization artifact name under `results/quant/` (e.g., `q1v_a14_s2`, `q4a8_s3_j3_w4a8h`). |
| `kernels` | `fake` | **Yes** | Kernel execution backend (`best`, `triton`, `cublas`, `vllm`, `quack`, `w4a16`, `group`, or `fake` dequantized bf16). |
| `depth` | `full` | **Yes** | Prefix depth reduction: `skip:N` (last `N` layers before final layer become K/V-only) or `kv:A.B.C`. |
| `schedule` | `euler10` | **Yes** | Flow-matching step grid (`euler<N>` or fitted schedule name from `results/sampler_fits.json`). |
| `head` | `none` | **Yes** | Learned residual `SamplerHead` under `results/train/<name>/head.pt` (supplies its own K-step schedule and noise scale). |
| `head_dtype` | `fp32` | **Yes** | Runtime dtype of `SamplerHead` parameters (`fp32` or `bf16`). |
| `noise` | `1` | **Yes** | Initial Gaussian noise multiplier `G` (widens spread for few-step grids). |
| `noisekeep` | `none` | **Yes** | Action dimension index kept at unscaled noise (`1.0`) when `noise != 1` (e.g. `7` for DROID gripper). |
| `patches` | `all` | **Yes** (`letterbox`; `stride:K`, `contrast:K` in FastPath) | Pre-SigLIP patch selection (`letterbox` row slicing in `EdgeEngine`; `stride:K`, `contrast:K` in FastPath). |
| `tokens` | `all` | **Yes** (`pool2`, `asym192`, `hier128`) | Image-token pooling/pruning (`pool2`, `asym192`, `hier128` in `EdgeEngine`; plus `camera0`, `random:N`, `stride:N[:S]`, `coverage:N[:S]`, `learned` in FastPath). |
| `compress` | `none` | FastPath only | Learned `TokenCompressor` (`results/train/<name>/compressor.pt`). |
| `freeze` | `none` | FastPath only | `img:L` — freeze image tokens as K/V-only from Gemma layer `L` onward. |
| `merge` | `none` | **Yes** (`vit:K`) | `vit:K` — pool SigLIP tokens (`pool2` or `asym192`) before vision layer `K`. |
| `prop` | `none` | **Yes** (`prefix`, `expert`, `both`) | Proportional attention key bias (`+log 4` / `+log 2`) for merged `pool2` or `asym192` tokens. |
| `vitdrop` | `none` | FastPath only | `A:B` — drop SigLIP layers `A..B-1`. |
| `vitpar` | `none` | FastPath only | `A:K` — execute SigLIP layers `A..26` in parallel groups of `K`. |
