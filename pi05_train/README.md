# `pi05_train` — Distillation, QAT, LoRA, & Add-On Training

`pi05_train` implements a batched, differentiable PyTorch reference of **π0.5** (`Pi05Torch`) and the training pipelines used to distill checkpoints, train few-step `SamplerHead` residual heads, and compensate 4-bit/FP8 quantization with exact-numerics LoRA adapters.

## Typical Training Workflow

```text
1. Build / fetch frames       scripts/fetch_droid_train.py  (or scripts/libero_train_shards.py)
2. Verify PyTorch parity      python -m pi05_train.check
3. Cache teacher targets      python -m pi05_train.teacher_cache   (frozen 10-step Euler teacher)
4. Train distilled student    python -m pi05_train.train_distill   (--mode student --arch-preset fast2x|fast3x|fast3x_asym,
                              --ffn-keep 8192 --ffn-ls, --meanflow-weight, --augment-mode multi_cam, --qat-recipe, --freeze-vision)
   or LoRA / SamplerHead      python -m pi05_train.train_sampler   (--weights <artifact>, --passes 1|2, --per-dim-noise, --skip 2)
5. Screen quality on R1       python -m pi05_train.screen_r1       (or scripts/r1_sample.py + scripts/dist_gate.py)
```

---

## Module Index

### Core Reference Model & Data
| Module | Purpose |
|---|---|
| [`model.py`](model.py) | `Pi05Torch`: batched, differentiable bf16 PyTorch π0.5 model (SigLIP + Gemma prefix + Action Expert) with LoRA hook points and arbitrary layer counts. |
| [`data.py`](data.py) | `DroidTrainFrames` dataset (bit-identical to `pi05_vllm.codec.Pi05DroidCodec`) plus content-box-preserving `augment_images_multicam` (`crop`, focus `blur`, photometric jitter). |
| [`teacher_cache.py`](teacher_cache.py) | Computes and caches frozen 10-step Euler teacher targets (trajectories/endpoints) per training frame. |
| [`check.py`](check.py) | GPU numerical parity checks verifying `Pi05Torch` against the serving engine before training. |

### Distillation, Quantization-Aware Training, & Add-Ons
| Module | Purpose |
|---|---|
| [`distill.py`](distill.py) | Shared distillation utilities: `lora_targets()`, `LoRA`, layer-pruned `student_weights()`, structured FFN importance & fp64 least-squares refit (`ffn_stats`, `ffn_importance`, `prune_ffn`, `ffn_ls_down`), multi-shard `TrainSet`/`CacheSet`, and `export_checkpoint()`. |
| [`fakequant.py`](fakequant.py) | Injects a quantization artifact's deployed numerics (dequantized weights + straight-through activation quantization) into `Pi05Torch` for QAT (`--weights`). |
| [`heads.py`](heads.py) | Re-exports trainable add-on modules (`SamplerHead`, `TokenCompressor`) from [`../pi05_vllm/addons.py`](../pi05_vllm/addons.py). |
| [`train_distill.py`](train_distill.py) | Main distillation & QAT trainer: `--mode lora|student`, `--arch-preset fast2x|fast3x|fast3x_asym`, progressive `--init-weights` superset slicing, `--ffn-keep --ffn-ls`, `--tokens pool2|asym192`, `--merge-vit`, `--prop`, `--skip`/`--kv-only`, `--meanflow-weight`, `--energy-weight`, `--augment-mode multi_cam`, `--qat-recipe`, `--freeze-vision`, and `--ema`. |
| [`train_sampler.py`](train_sampler.py) | Trains few-step and 1-pass `SamplerHead` residual refinement modules (e.g., `a17_h`, `libero_fast2x_h*`, compact `libero_fast3x_h*` with `--hidden 384 --heads 6 --blocks 1 --per-dim-noise --energy-weight`) under deployed quantization numerics. |
| [`train_tokens.py`](train_tokens.py) | Trains learned `TokenCompressor` modules distilled from the full prefix. |
| [`screen_r1.py`](screen_r1.py) | Evaluates trained add-ons/adapters on the DROID R1 frame set using `Pi05Torch`. |

### Experimental Frame-to-Frame Modules (Research Archive)
See [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) for context on these non-default research tracks:

| Module | Purpose |
|---|---|
| [`bridge.py`](bridge.py), [`train_bridge.py`](train_bridge.py) | Prepared K/V bridge network and trainer (`b1`–`b3`). |
| [`train_diff.py`](train_diff.py), [`reuse.py`](reuse.py) | Difference-policy and derivative-student trainer (`f1`–`f3`, `i7`) with cross-frame layer reuse. |
| [`derivative.py`](derivative.py), [`fast_vjp.py`](fast_vjp.py) | Exact PyTorch derivative policy and hand-derived VJP implementation. |
