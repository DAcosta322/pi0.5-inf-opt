#!/usr/bin/env bash
# Phase 2b (Exact-Numerics BF16-Attn QAD Compensation):
# Train rank-128 BF16 LoRA adapters on unquantized attention projections (prefix_attn,expert_attn: Gemma q/k/v/o
# layers 0..14, k/v layers 15..17, Expert q/k/v/o layers 0..17) under the EXACT frozen deployed 4-bit numerics
# (q4a8_f_a14_s2 and q4nv_a14_s2) against the lossless original teacher's 8-sample velocity caches.
#
# Because every quantized tensor (prefix_mlp, expert_mlp, siglip) is untouched, merging LoRA into the BF16
# attention projections preserves bit-exact parity with the deployed 4-bit codes (zero STE noise, zero
# re-quantization drift, zero latency/memory overhead). Followed by warm-started 2-pass SamplerHead refit
# and standalone EdgeEngine dev R1 evaluation (H=8 formal + H=15 diagnostic).
#
#   scripts/modal_jobs.sh submit j2b_qad bash bench/j2b_qad_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/j2b
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

ORIG=checkpoints/pi05_droid_vllm
BASE=checkpoints/a14_s2
DEV=data/droid101_dev.npz

LORA_COMMON=(--mode lora --model "$BASE" --cache-model "$ORIG"
  --towers prefix_attn,expert_attn --rank 128 --skip 2 --lr 1.5e-4 --ema 0.999
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

# Step 1: parallel 60-minute B200 BF16-Attn LoRA runs under exact frozen 4-bit numerics (~$7.50 each).
[[ -f checkpoints/j2b_w4a8f/config.json ]] || RUN_GPU=b200 run_bg 90m lora_j2b_w4a8f \
  python -m pi05_train.train_distill "${LORA_COMMON[@]}" --weights q4a8_f_a14_s2 \
  --batch 32 --samples 4 --points 3 --max-minutes 60 --eval-every 1500 \
  --out results/train/j2b_w4a8f --export checkpoints/j2b_w4a8f

[[ -f checkpoints/j2b_nvfp4/config.json ]] || RUN_GPU=b200 run_bg 90m lora_j2b_nvfp4 \
  python -m pi05_train.train_distill "${LORA_COMMON[@]}" --weights q4nv_a14_s2 \
  --batch 32 --samples 4 --points 3 --max-minutes 60 --eval-every 1500 \
  --out results/train/j2b_nvfp4 --export checkpoints/j2b_nvfp4

wait_bg

# Step 2: clone exact 4-bit quant artifacts (zero quantized tensors changed) and verify bit-exactness on CPU.
RUN_GPU=cpu run 15m bind_j2b_quant python3 -I - <<'EOF'
import json, pathlib, shutil
from safetensors.torch import load_file
import torch

def verify_and_clone(src_art: str, dst_art: str, ckpt_dir: str) -> None:
    ckpt = pathlib.Path(ckpt_dir)
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"missing exported checkpoint {ckpt_dir}")
    # Verify every non-self_attn weight matches checkpoints/a14_s2 bit-for-bit.
    base_w, new_w = {}, {}
    for f in sorted(pathlib.Path("checkpoints/a14_s2").glob("*.safetensors")):
        base_w.update(load_file(str(f)))
    for f in sorted(ckpt.glob("*.safetensors")):
        new_w.update(load_file(str(f)))
    changed_bad = [k for k in base_w if ".self_attn." not in k and not torch.equal(base_w[k], new_w[k])]
    if changed_bad:
        raise SystemExit(f"{ckpt_dir}: unexpected non-attention weights changed: {changed_bad[:5]}")
    changed_attn = sum(1 for k in base_w if ".self_attn." in k and not torch.equal(base_w[k], new_w[k]))
    qdir = pathlib.Path("results/quant")
    meta = json.loads((qdir / f"{src_art}.json").read_text())
    meta["checkpoint"] = ckpt_dir
    meta["cloned_from"] = src_art
    shutil.copy2(qdir / f"{src_art}.safetensors", qdir / f"{dst_art}.safetensors")
    (qdir / f"{dst_art}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"bound {dst_art} -> {ckpt_dir} ({changed_attn} BF16 self_attn tensors updated, 0 quantized tensors modified)")

verify_and_clone("q4a8_f_a14_s2", "q4a8_f_j2b_w4a8f", "checkpoints/j2b_w4a8f")
verify_and_clone("q4nv_a14_s2", "q4nv_j2b_nvfp4", "checkpoints/j2b_nvfp4")
EOF

if [[ " ${FAILED_STEPS[*]} " == *" bind_j2b_quant "* ]]; then
  echo "bind_j2b_quant failed: aborting head refit"; finish j2b_qad; exit 1
fi

# Step 3: parallel 45-minute B200 warm-started 2-pass SamplerHead refit (~$5.60 each).
HEAD_COMMON=(--cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 1.5e-4 --skip 2 --tail-weight 0.5
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

if [[ -f results/quant/q4a8_f_j2b_w4a8f.json && ! -f results/train/j2b_h_w4a8f/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j2b_h_w4a8f python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j2b_w4a8f --weights q4a8_f_j2b_w4a8f \
    --init-head results/train/j1_h_w4a8f/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j2b_h_w4a8f
fi
if [[ -f results/quant/q4nv_j2b_nvfp4.json && ! -f results/train/j2b_h_nvfp4/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j2b_h_nvfp4 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j2b_nvfp4 --weights q4nv_j2b_nvfp4 \
    --init-head results/train/j1_h_nvfp4/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j2b_h_nvfp4
fi
wait_bg

# Step 4: standalone EdgeEngine dev R1 evaluation (H=8 formal + H=15 diagnostic).
if [[ -f results/train/j2b_h_w4a8f/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j2b_w4a8f python scripts/r1_sample.py --engine edge \
    --model checkpoints/j2b_w4a8f --data "$DEV" \
    --configs "weights=q4a8_f_j2b_w4a8f,kernels=triton,depth=skip:2,head=j2b_h_w4a8f,head_dtype=bf16" \
    --out-dir results/r1_dev_j2b
fi
if [[ -f results/train/j2b_h_nvfp4/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j2b_nvfp4 python scripts/r1_sample.py --engine edge \
    --model checkpoints/j2b_nvfp4 --data "$DEV" \
    --configs "weights=q4nv_j2b_nvfp4,kernels=vllm,depth=skip:2,head=j2b_h_nvfp4,head_dtype=bf16" \
    --out-dir results/r1_dev_j2b
fi
wait_bg

RUN_GPU=cpu run 30m score_dev_j2b env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j2b
finish j2b_qad
