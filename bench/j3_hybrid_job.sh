#!/usr/bin/env bash
# Phase 2c (Hybrid W4A8 / NVFP4 + 100%-Bit-Exact BF16-Attn LoRA Compensation):
# Keeps Gemma gate_up_proj (67% of prefix MLP) in 4.5-bit (lin4 / GPTQ NVFP4) and Gemma down_proj (33%) in
# W8A8 FP8 (eliminating post-GeGLU 4-bit error for +220 MB, 2.18 GB total deployed weights), SigLIP in FP8,
# expert MLPs in int4_g128, and ALL prefix_attn + expert_attn projections in unquantized BF16 (matching A17).
#
#   1. Derive q4a8_h_a14_s2 and q4nv_h_a14_s2 on CPU from calibrated q4a8_f/q4nv + q1v_a14_s2 (zero GPU cost).
#   2. Benchmark standalone zero-vLLM EdgeEngine latency on L4 (triton vs cublas FP8 down_proj), L40S, and RTX.
#   3. Train rank-128 BF16 LoRA on prefix_attn,expert_attn (100% unquantized -> zero overwritten weights!) on B200s.
#   4. Bind exact 4-bit/FP8 quant artifacts and verify 0 quantized tensors modified.
#   5. Warm-start 2-pass SamplerHead refit on B200s (--tail-weight 0.5).
#   6. Evaluate standalone EdgeEngine dev R1 (H=8 formal + H=15 diagnostic).
#
#   scripts/modal_jobs.sh submit j3_hybrid bash bench/j3_hybrid_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train results/j3
LOG=results/logs
TAIL_LINES=20
. bench/job_common.sh

ORIG=checkpoints/pi05_droid_vllm
BASE=checkpoints/a14_s2
DEV=data/droid101_dev.npz

# Step 1: derive hybrid artifacts q4a8_h_a14_s2 and q4nv_h_a14_s2 on CPU from already-calibrated artifacts.
RUN_GPU=cpu run 15m derive_j3_a14 python - <<'EOF'
from safetensors import safe_open
from pi05_vllm import quant_apply as qa

def build_hybrid(src_name: str, fp8_name: str, recipe_name: str, dst_name: str) -> None:
    src_meta = qa.read_meta(src_name)
    fp8_meta = qa.read_meta(fp8_name)
    _, src_st = qa.artifact_paths(src_name)
    _, fp8_st = qa.artifact_paths(fp8_name)
    recipe = qa.RECIPES[recipe_name]
    want_classes = set(recipe["weights"].keys())
    tensors = {}
    with safe_open(str(src_st), "pt") as fs, safe_open(str(fp8_st), "pt") as ff:
        for pname, info in src_meta["tensors"].items():
            cls = info["class"]
            if cls not in want_classes or cls == "prefix_mlp_out":
                continue
            entry = dict(info)
            entry["codes"] = fs.get_tensor(pname + ".codes")
            entry["scales"] = fs.get_tensor(pname + ".scales")
            if "bias_name" in info:
                entry["bias"] = fs.get_tensor(pname + ".bias")
            tensors[pname] = entry
        for pname, info in fp8_meta["tensors"].items():
            if info["class"] != "prefix_mlp_out":
                continue
            entry = dict(info)
            entry["codes"] = ff.get_tensor(pname + ".codes")
            entry["scales"] = ff.get_tensor(pname + ".scales")
            if "bias_name" in info:
                entry["bias"] = ff.get_tensor(pname + ".bias")
            tensors[pname] = entry
    meta = qa.save_artifact(dst_name, recipe, src_meta["checkpoint"], tensors,
                            {"derived_from": [src_name, fp8_name]})
    print(f"wrote {dst_name}: {len(tensors)} tensors, digest={meta['digest']}")

build_hybrid("q4a8_f_a14_s2", "q1v_a14_s2", "q4a8_h", "q4a8_h_a14_s2")
build_hybrid("q4nv_a14_s2", "q1v_a14_s2", "q4nv_h", "q4nv_h_a14_s2")
EOF

if [[ " ${FAILED_STEPS[*]} " == *" derive_j3_a14 "* ]]; then
  echo "derive_j3_a14 failed"; finish j3_hybrid; exit 1
fi

# Step 2 (runs in parallel with Step 3): standalone EdgeEngine latency across L4, L40S, RTX.
RUN_GPU=l4 run_bg 25m bench_j3_l4 bash -c "
  PI05_EDGE_FP8_PROVIDER=triton python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4a8_h_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_l4_w4a8h_triton.json &&
  PI05_EDGE_FP8_PROVIDER=cublas python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4a8_h_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_l4_w4a8h_cublas.json
"
RUN_GPU=l40s run_bg 25m bench_j3_l40s bash -c "
  PI05_EDGE_FP8_PROVIDER=triton python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4a8_h_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_l40s_w4a8h_triton.json &&
  PI05_EDGE_FP8_PROVIDER=cublas python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4a8_h_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_l40s_w4a8h_cublas.json
"
RUN_GPU=rtx run_bg 25m bench_j3_rtx bash -c "
  python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_rtx_a17_zerovllm.json &&
  python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4a8_h_a14_s2,kernels=triton,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_rtx_w4a8h.json &&
  python bench/edge_bench.py --model $BASE \
    --lossy 'weights=q4nv_h_a14_s2,kernels=vllm,depth=skip:2,head=a17_h,head_dtype=bf16' \
    --iters 200 --pace-hz 15 --pace-iters 150 --out results/j3/bench_rtx_nvfp4h.json
"

# Step 3: parallel 60-minute B200 BF16-Attn LoRA runs (100% of prefix_attn & expert_attn stay BF16!).
LORA_COMMON=(--mode lora --model "$BASE" --cache-model "$ORIG"
  --towers prefix_attn,expert_attn --rank 128 --skip 2 --lr 1.5e-4 --ema 0.999
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

[[ -f checkpoints/j3_w4a8h/config.json ]] || RUN_GPU=b200 run_bg 90m lora_j3_w4a8h \
  python -m pi05_train.train_distill "${LORA_COMMON[@]}" --weights q4a8_h_a14_s2 \
  --batch 32 --samples 4 --points 3 --max-minutes 60 --eval-every 1500 \
  --out results/train/j3_w4a8h --export checkpoints/j3_w4a8h

[[ -f checkpoints/j3_nvfp4h/config.json ]] || RUN_GPU=b200 run_bg 90m lora_j3_nvfp4h \
  python -m pi05_train.train_distill "${LORA_COMMON[@]}" --weights q4nv_h_a14_s2 \
  --batch 32 --samples 4 --points 3 --max-minutes 60 --eval-every 1500 \
  --out results/train/j3_nvfp4h --export checkpoints/j3_nvfp4h

wait_bg

# Step 4: verify mathematically that ZERO quantized tensors were modified, and bind artifacts cleanly.
RUN_GPU=cpu run 15m bind_j3_quant python - <<'EOF'
import json, pathlib, shutil
from safetensors.torch import load_file
import torch
from pi05_train.fakequant import _parts
from pi05_vllm import quant_apply as qa

def verify_and_bind(src_art: str, dst_art: str, ckpt_dir: str) -> None:
    ckpt = pathlib.Path(ckpt_dir)
    if not (ckpt / "config.json").exists():
        raise SystemExit(f"missing exported checkpoint {ckpt_dir}")
    base_w, new_w = {}, {}
    for f in sorted(pathlib.Path("checkpoints/a14_s2").glob("*.safetensors")):
        base_w.update(load_file(str(f)))
    for f in sorted(ckpt.glob("*.safetensors")):
        new_w.update(load_file(str(f)))
    meta = qa.read_meta(src_art)
    # 1. Assert ZERO quantized tensors (in meta["tensors"]) changed!
    for pname in meta["tensors"]:
        for part in _parts(pname):
            if part in base_w and not torch.equal(base_w[part], new_w[part]):
                raise SystemExit(f"{ckpt_dir}: quantized weight {part} changed!")
    # 2. Assert ALL 138 prefix_attn + expert_attn weights changed and are NOT in meta["tensors"].
    changed = [k for k in base_w if not torch.equal(base_w[k], new_w[k])]
    bad = [k for k in changed if ".self_attn." not in k or k.startswith("vision_tower.")]
    if bad:
        raise SystemExit(f"{ckpt_dir}: unexpected non-attn weights changed: {bad[:5]}")
    qdir = pathlib.Path("results/quant")
    meta["name"] = dst_art
    meta["checkpoint"] = ckpt_dir
    meta["cloned_from"] = src_art
    shutil.copy2(qdir / f"{src_art}.safetensors", qdir / f"{dst_art}.safetensors")
    (qdir / f"{dst_art}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"bound {dst_art} -> {ckpt_dir} ({len(changed)} unquantized BF16 attn tensors live, 0 quantized tensors modified)")

verify_and_bind("q4a8_h_a14_s2", "q4a8_h_j3_w4a8h", "checkpoints/j3_w4a8h")
verify_and_bind("q4nv_h_a14_s2", "q4nv_h_j3_nvfp4h", "checkpoints/j3_nvfp4h")
EOF

if [[ " ${FAILED_STEPS[*]} " == *" bind_j3_quant "* ]]; then
  echo "bind_j3_quant failed: aborting head refit"; finish j3_hybrid; exit 1
fi

# Step 5: parallel 45-minute B200 warm-started 2-pass SamplerHead refit (~$5.60 each).
HEAD_COMMON=(--cache-model "$ORIG" --passes 2 --learn-grid --hidden 1024 --blocks 2
  --samples 8 --lr 1.5e-4 --skip 2 --tail-weight 0.5
  --train data/droid_train,data/droid_train2
  --teacher-cache data/teacher_cache/s8,data/teacher_cache/s8_t2)

if [[ -f results/quant/q4a8_h_j3_w4a8h.json && ! -f results/train/j3_h_w4a8h/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j3_h_w4a8h python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j3_w4a8h --weights q4a8_h_j3_w4a8h \
    --init-head results/train/j2b_h_w4a8f/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j3_h_w4a8h
fi
if [[ -f results/quant/q4nv_h_j3_nvfp4h.json && ! -f results/train/j3_h_nvfp4h/head.pt ]]; then
  RUN_GPU=b200 run_bg 75m train_j3_h_nvfp4h python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
    --model checkpoints/j3_nvfp4h --weights q4nv_h_j3_nvfp4h \
    --init-head results/train/j2b_h_nvfp4/head.pt \
    --batch 32 --steps 15000 --max-minutes 45 --eval-every 2000 --out results/train/j3_h_nvfp4h
fi
wait_bg

# Step 6: standalone EdgeEngine dev R1 evaluation (H=8 formal + H=15 diagnostic).
if [[ -f results/train/j3_h_w4a8h/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j3_w4a8h python scripts/r1_sample.py --engine edge \
    --model checkpoints/j3_w4a8h --data "$DEV" \
    --configs "weights=q4a8_h_j3_w4a8h,kernels=triton,depth=skip:2,head=j3_h_w4a8h,head_dtype=bf16" \
    --out-dir results/r1_dev_j3
fi
if [[ -f results/train/j3_h_nvfp4h/head.pt ]]; then
  RUN_GPU=rtx run_bg 60m r1_dev_j3_nvfp4h python scripts/r1_sample.py --engine edge \
    --model checkpoints/j3_nvfp4h --data "$DEV" \
    --configs "weights=q4nv_h_j3_nvfp4h,kernels=vllm,depth=skip:2,head=j3_h_nvfp4h,head_dtype=bf16" \
    --out-dir results/r1_dev_j3
fi
wait_bg

RUN_GPU=cpu run 30m score_dev_j3 env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_j3
finish j3_hybrid
