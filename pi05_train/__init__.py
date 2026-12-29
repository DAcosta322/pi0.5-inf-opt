"""Training, distillation, QAT, and add-on screening against the frozen π0.5 policy.

Key modules (see `pi05_train/README.md` for workflow examples):
  - `model.py`          Batched differentiable PyTorch π0.5 (`Pi05Torch`).
  - `data.py`           DROID/LIBERO training datasets matching `pi05_vllm.codec`.
  - `teacher_cache.py`  Frozen 10-step Euler teacher target caching.
  - `distill.py`        LoRA adapters, layer-pruned students, and checkpoint export.
  - `fakequant.py`      Deployed quantization numerics with straight-through gradients for QAT.
  - `train_distill.py`  Main LoRA/SwiftKV/QAT distillation trainer.
  - `train_sampler.py`  Few-step `SamplerHead` residual refinement trainer.
  - `train_tokens.py`   Learned `TokenCompressor` trainer.
  - `screen_r1.py`      DROID R1 quality-gate screening using `Pi05Torch`.
"""
