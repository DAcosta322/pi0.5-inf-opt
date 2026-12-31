# `pi05_train` — Distillation, QAT, LoRA, & Add-On Training

`pi05_train` implements a batched, differentiable PyTorch reference of **π0.5** (`Pi05Torch`) and the training pipelines used to distill checkpoints, train few-step `SamplerHead` residual heads, and compensate 4-bit/FP8 quantization with exact-numerics LoRA adapters.

## Typical Training Workflow

```text
1. Build / fetch frames       scripts/fetch_droid_train.py  (or scripts/libero_train_shards.py)
2. Verify PyTorch parity      python -m pi05_train.check
3. Cache teacher targets      python -m pi05_train.teacher_cache   (frozen 10-step Euler teacher; 535 DROID shards or LIBERO-10)
4. Train distilled students   python -m pi05_train.train_distill   (--mode student --arch-preset fast2x|fast3x_asym|fast5x_asym|droid_r1_2x_14l,
                              --ffn-keep 6144|8192 --ffn-ls, --meanflow-weight, --whiten-cache, --augment-mode multi_cam|r1_perturb)
5. Greedy tower-aware soup    python -m pi05_train.soup            (--schedule euler1|euler2 --perturb-dev over co-initialized specialists)
6. Two-phase TreeWY64 QAT     python -m pi05_train.train_distill   (--treewy --qat-recipe q4a8_p3|q4a8_v, then --freeze-vision)
7. Calibrate & train head     scripts/calibrate_quant.py           (blockwise GPTQ: q1v_p3 / q4a8_p3 / q4i8_p3)
                              python -m pi05_train.train_sampler   (--weights <artifact>, --passes 1|2, --blocks 0|1|2, --whiten --calibrate-dev)
8. Screen quality on R1/NI    python -m pi05_train.screen_r1       (or scripts/r1_sample.py + scripts/dist_gate.py / bench/libero/ni_libero.py)
```

---

## Module Index

### Core Reference Model & Data
| Module | Purpose |
|---|---|
| [`model.py`](model.py) | `Pi05Torch`: batched, differentiable bf16 PyTorch π0.5 model (SigLIP + Gemma prefix + Action Expert) with LoRA hook points and arbitrary layer counts. |
| [`data.py`](data.py) | `DroidTrainFrames` dataset (bit-identical to `pi05_vllm.codec.Pi05DroidCodec`) plus content-box-preserving `augment_images_multicam` (`crop`, focus `blur`, photometric jitter) and 6-kind R1-aligned `augment_images_r1_perturb`. |
| [`teacher_cache.py`](teacher_cache.py) | Computes and caches frozen 10-step Euler teacher targets (trajectories/endpoints) per training frame. |
| [`check.py`](check.py) | GPU numerical parity checks verifying `Pi05Torch` against the serving engine before training. |

### Distillation, Quantization-Aware Training, & Add-Ons
| Module | Purpose |
|---|---|
| [`distill.py`](distill.py) | Shared distillation utilities: `lora_targets()`, `LoRA`, layer-pruned `student_weights()`, structured FFN importance & fp64 least-squares refit (`ffn_stats`, `ffn_importance`, `prune_ffn`, `ffn_ls_down`), multi-shard `TrainSet`/`CacheSet` (including `CacheSet.final()` R1 seed-std whitening), and `export_checkpoint()`. |
| [`fakequant.py`](fakequant.py) | Injects a quantization artifact's deployed numerics (dequantized weights + straight-through activation quantization) into `Pi05Torch` for QAT (`--weights`). |
| [`heads.py`](heads.py) | Re-exports trainable add-on modules (`SamplerHead`, `TokenCompressor`) from [`../pi05_vllm/addons.py`](../pi05_vllm/addons.py). |
| [`soup.py`](soup.py) | Schedule-matched greedy tower-aware Model Soup searching independent convex `(w_vis, w_body)` weights over co-initialized specialist checkpoints scored directly on deployed `--schedule euler1` / `euler2` rollouts (`0.00 ms` runtime cost). |
| [`train_distill.py`](train_distill.py) | Main distillation & QAT trainer: `--mode lora|student`, `--arch-preset fast2x|fast3x|fast3x_asym|fast5x|fast5x_8l|fast5x_asym|fast5x_8l_asym|droid_r1_2x|droid_r1_2x_14l`, progressive `--init-weights` superset slicing, `--ffn-keep 6144|8192 --ffn-ls`, `--tokens pool2|asym192|hier128`, `--merge-vit`, `--prop`, `--skip`/`--kv-only`, `--meanflow-weight`, `--energy-weight`, `--whiten-cache`, `--augment-mode multi_cam|r1_perturb`, `--treewy --treewy-lr`, `--qat-recipe`, `--freeze-vision`, and `--ema`. |
| [`train_sampler.py`](train_sampler.py) | Trains few-step and 1-pass `SamplerHead` residual refinement modules (e.g., `a17_h`, `libero_fast2x_h*`, `libero_fast3x_h*`, `libero_fast5x_h*`, `droid_r1_2x_h*` with `--blocks 0|1|2 --per-dim-noise --energy-weight --whiten --calibrate-dev`) under deployed quantization numerics. |
| [`train_tokens.py`](train_tokens.py) | Trains learned `TokenCompressor` modules distilled from the full prefix. |
| [`screen_r1.py`](screen_r1.py) | Evaluates trained add-ons/adapters on the DROID R1 frame set using `Pi05Torch`. |

### Experimental Frame-to-Frame Modules (Research Archive)
See [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) for context on these non-default research tracks:

| Module | Purpose |
|---|---|
| [`bridge.py`](bridge.py), [`train_bridge.py`](train_bridge.py) | Prepared K/V bridge network and trainer (`b1`–`b3`). |
| [`train_diff.py`](train_diff.py), [`reuse.py`](reuse.py) | Difference-policy and derivative-student trainer (`f1`–`f3`, `i7`) with cross-frame layer reuse. |
| [`derivative.py`](derivative.py), [`fast_vjp.py`](fast_vjp.py) | Exact PyTorch derivative policy and hand-derived VJP implementation. |
