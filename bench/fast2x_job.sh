#!/usr/bin/env bash
# Reproducible $500 Modal detached job driver for >=2.0x pi0.5 acceleration across all 5 GPU classes.
#
# Runs inside Modal's non-preemptible CPU orchestrator (scripts/modal_app.py) via:
#   scripts/modal_jobs.sh submit fast2x_preflight env FAST2X_AUTO_FALLBACK=1 bash bench/fast2x_job.sh preflight
#   scripts/modal_jobs.sh submit fast2x_all       env FAST2X_AUTO_FALLBACK=1 bash bench/fast2x_job.sh all
#
# Architecture (`fast2x`):
#   - 10L Gemma/Expert + 14L SigLIP (`--arch-preset fast2x`)
#   - Early ViT merging (`tokens=asym192|pool2, merge=vit:3, prop=both`)
#   - `depth=skip:2` (7 full + 3 KV-only prefix layers) + 2-pass `SamplerHead` (`hidden=1024, blocks=2, bf16`)
#   - `q1v` (native FP8 for high-BW RTX PRO 6000 SM120), `q4a8_v` (SM89/SM110), and `q8i4e` (W8A8 INT8 for Orin SM87)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export LIBERO_EGL_VENDOR=Mesa

STAGE="${1:-all}"
AUTO_FALLBACK="${FAST2X_AUTO_FALLBACK:-1}"
SHARDS_CLEAN="${FAST2X_CLEAN_SHARDS:-8}"

if [[ -n "${FAST2X_TOKENS:-}" ]]; then
  TOK="$FAST2X_TOKENS"
elif [[ -f results/fast2x/preflight_ok.json ]]; then
  TOK="$(python3 -I -c "import json; print(json.load(open('results/fast2x/preflight_ok.json'))['topology'])")"
else
  TOK="asym192"
fi

set_topology() {
  TOK="$1"
  IMG_TOKENS=$([[ "$TOK" == "pool2" ]] && echo 128 || echo 192)
  BASE_LEVERS="tokens=${TOK},merge=vit:3,prop=both"
  echo "=== fast2x topology: tokens=$TOK (img_tokens=$IMG_TOKENS, levers=$BASE_LEVERS)"
}
set_topology "$TOK"

mkdir -p results/logs results/train results/quant results/fast2x checkpoints
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh

bootstrap_libero() {
  if [[ ! -f checkpoints/pi05_libero_vllm/config.json ]]; then
    RUN_GPU=cpu run 30m dl_libero_ckpt bash -c '
      if [[ ! -d checkpoints/pi05_libero ]]; then
        scripts/download_assets.sh
      fi
      bash scripts/convert_checkpoint.sh --checkpoint pi05_libero --out checkpoints/pi05_libero_vllm
    '
  fi
  if [[ ! -d results/r2_libero_mesa/ref ]]; then
    echo "Bootstrapping lossless LIBERO-10 Mesa reference (trials 0..99, 8-way sharded)..."
    RUN_GPU=rtxw run_shards 8 150m lib_ref_clean env ENGINE=fast MODEL="$ROOT/checkpoints/pi05_libero_vllm" \
      OUT_ROOT="$ROOT/results/r2_libero_mesa" bash bench/libero_job.sh ref --workers 10 \
      --suites libero_10 --trials 100 --block 5 --record-frames
  fi
  if [[ ! -f data/libero_frames.npz ]]; then
    RUN_GPU=cpu run 20m pack_libero_frames python3 -I scripts/libero_frames.py \
      results/r2_libero_mesa/ref --out data/libero_frames.npz
  fi
  if [[ ! -d data/libero_train ]] || [[ -z "$(ls -A data/libero_train 2>/dev/null || true)" ]]; then
    RUN_GPU=cpu run 30m build_libero_train python3 -I scripts/libero_train_shards.py \
      data/libero_frames.npz --out data/libero_train
  fi
  if [[ ! -d data/teacher_cache/libero_s8 ]] || [[ -z "$(ls -A data/teacher_cache/libero_s8 2>/dev/null || true)" ]]; then
    RUN_GPU=b200 run 90m build_libero_cache python -m pi05_train.teacher_cache \
      --model checkpoints/pi05_libero_vllm --train data/libero_train --samples 8 \
      --out data/teacher_cache/libero_s8
  fi
}

bootstrap_droid() {
  if [[ ! -f checkpoints/pi05_droid_vllm/config.json ]]; then
    RUN_GPU=cpu run 45m dl_droid_ckpt bash -c 'scripts/download_assets.sh && bash scripts/convert_checkpoint.sh'
  fi
  if [[ ! -f data/droid101_dev.npz ]]; then
    RUN_GPU=cpu run 30m dl_droid_dev python scripts/fetch_droid101.py --out data/droid101_dev.npz
  fi
  if [[ ! -d data/droid_train ]] || [[ -z "$(ls -A data/droid_train 2>/dev/null || true)" ]]; then
    RUN_GPU=cpu run 60m dl_droid_train python scripts/fetch_droid_train.py --out data/droid_train
  fi
  if [[ ! -d data/teacher_cache/s8 ]] || [[ -z "$(ls -A data/teacher_cache/s8 2>/dev/null || true)" ]]; then
    RUN_GPU=b200 run 120m build_droid_cache python -m pi05_train.teacher_cache \
      --model checkpoints/pi05_droid_vllm --train data/droid_train --samples 8 \
      --out data/teacher_cache/s8
  fi
}

proto_export() {
  if [[ -f checkpoints/fast2x_proto/config.json ]]; then
    local proto_ok
    proto_ok="$(python3 -I -c "
import json
c = json.load(open('checkpoints/fast2x_proto/config.json'))
ok = (c.get('text_config', {}).get('num_hidden_layers') == 10
      and c.get('vision_config', {}).get('num_hidden_layers') == 14
      and c.get('distilled', {}).get('tokens') == '${TOK}')
print('1' if ok else '0')
" 2>/dev/null || echo 0)"
    if [[ "$proto_ok" != "1" ]]; then
      echo "=== Stale checkpoints/fast2x_proto detected; rebuilding 10L/14L prototype for tokens=${TOK}"
      rm -rf checkpoints/fast2x_proto results/quant/*_fast2x_proto.* \
        results/fast2x/proto_bench_*.json results/fast2x/proto_roofline.json
    fi
  fi
  if [[ ! -f checkpoints/fast2x_proto/config.json || ! -f results/quant/q1v_fast2x_proto.json || ! -f results/quant/q4a8_v_fast2x_proto.json || ! -f results/quant/q8i4e_fast2x_proto.json ]]; then
    RUN_GPU=rtx run 35m proto_export bash -c "
      set -euo pipefail
      if [[ ! -f checkpoints/fast2x_proto/config.json ]]; then
        python - <<'PY'
from pi05_train.distill import export_checkpoint, parse_keep, student_config, student_weights
from pi05_train.model import Pi05Torch
from pi05_train.train_distill import FAST2X_KEEP_TEXT, FAST2X_KEEP_VIT
src = 'checkpoints/pi05_libero_vllm'
m = Pi05Torch(src, device='cpu')
kt = parse_keep(FAST2X_KEEP_TEXT, m.L)
kv = parse_keep(FAST2X_KEEP_VIT, m.VL)
sw = student_weights(m.w, kt, kv)
note = {'mode': 'student', 'teacher': src, 'tokens': '${TOK}', 'merge_vit': 3, 'prop': 'both',
        'skip': 2, 'levers': '${BASE_LEVERS},depth=skip:2'}
cfg = student_config(m.cfg, kt, kv, note)
export_checkpoint(src, sw, cfg, 'checkpoints/fast2x_proto', note)
print('Exported checkpoints/fast2x_proto:', len(kt), 'text,', len(kv), 'vit, tokens=${TOK}')
PY
      fi
      python scripts/calibrate_quant.py --engine torch \
        --model checkpoints/fast2x_proto --source libero --data data/libero_frames.npz \
        --frames 16 --perturbed 0 --noises 1 --calib-lossy distilled \
        --recipes q1v,q4a8_v,q8i4e --suffix _fast2x_proto --out results/fast2x/calib_proto.json
    "
  fi
}

_run_preflight_pass() {
  proto_export
  local FP8_SPEC="${BASE_LEVERS},weights=q1v_fast2x_proto,kernels=best,depth=skip:2,schedule=euler2"
  local SPEC="${BASE_LEVERS},weights=q4a8_v_fast2x_proto,kernels=triton,depth=skip:2,schedule=euler2"
  local ORIN_SPEC="${BASE_LEVERS},weights=q8i4e_fast2x_proto,kernels=triton,depth=skip:2,schedule=euler2"
  RUN_GPU=rtx  run_bg 30m proto_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy '$FP8_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy '$SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast2x/proto_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 25m proto_l40s python bench/edge_bench.py --model checkpoints/fast2x_proto \
    --lossy "$SPEC" --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/proto_bench_l40s.json
  RUN_GPU=l4   run_bg 35m proto_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy '$SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast2x/proto_bench_l4.json
    python bench/edge_bench.py --model checkpoints/fast2x_proto --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast2x/proto_bench_l4_orin.json
  "
  wait_bg
  RUN_GPU=cpu run 10m proto_roofline env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
    --model checkpoints/fast2x_proto --no-check --passes 2 --merge-vit 3 --img-tokens "$IMG_TOKENS" --skip 2 \
    --measured-edge fast2x-q1v:rtx=results/fast2x/proto_bench_rtx_fp8.json \
    --measured-edge fast2x-q4a8_v:rtx=results/fast2x/proto_bench_rtx.json \
    --measured-edge fast2x-q4a8_v:l40s=results/fast2x/proto_bench_l40s.json \
    --measured-edge fast2x-q4a8_v:l4=results/fast2x/proto_bench_l4.json \
    --measured-edge fast2x-q8i4e:rtx=results/fast2x/proto_bench_rtx_orin.json \
    --measured-edge fast2x-q8i4e:l4=results/fast2x/proto_bench_l4_orin.json \
    --out results/fast2x/proto_roofline.json
  RUN_GPU=cpu run 5m gate_preflight python3 -I - <<PY
import json, pathlib, sys
rtx_fp8  = json.loads(open('results/fast2x/proto_bench_rtx_fp8.json').read())['gpu_ms']['p50']
rtx_q4a8 = json.loads(open('results/fast2x/proto_bench_rtx.json').read())['gpu_ms']['p50']
rtx = min(rtx_fp8, rtx_q4a8)
rtx_recipe = 'q1v' if rtx_fp8 <= rtx_q4a8 else 'q4a8_v'
l40s = json.loads(open('results/fast2x/proto_bench_l40s.json').read())['paced_ms']['p50']
l4   = json.loads(open('results/fast2x/proto_bench_l4.json').read())['paced_ms']['p50']
roof = json.loads(open('results/fast2x/proto_roofline.json').read())['work']
thor_rng = roof['fast2x-q4a8_v']['estimate_ms']['thor']
orin_rng = roof['fast2x-q8i4e']['estimate_ms']['orin']
thor_mid = round(0.5 * (thor_rng[0] + thor_rng[1]), 2)
orin_mid = round(0.5 * (orin_rng[0] + orin_rng[1]), 2)
summary = {
    'topology': '${TOK}',
    'rtx_recipe': rtx_recipe,
    'rtx_fp8_ms': rtx_fp8,
    'rtx_q4a8_ms': rtx_q4a8,
    'rtx_ms': rtx, 'rtx_speedup': round(8.19 / rtx, 2),
    'l40s_ms': l40s, 'l40s_speedup': round(14.02 / l40s, 2),
    'l4_ms': l4, 'l4_speedup': round(36.04 / l4, 2),
    'thor_range_ms': thor_rng, 'thor_mid_ms': thor_mid, 'thor_speedup': round(32.60 / thor_mid, 2),
    'orin_range_ms': orin_rng, 'orin_mid_ms': orin_mid, 'orin_speedup': round(185.0 / orin_mid, 2),
}
print('Preflight 5-GPU gate:', json.dumps(summary, indent=2))
ok = (rtx <= 4.10) and (l40s <= 7.01) and (l4 <= 18.02) and (thor_mid <= 16.30) and (orin_mid <= 92.50)
if not ok:
    print('[status] FAILED: structural >=2.0x latency gate missed on at least one GPU class', file=sys.stderr)
    sys.exit(1)
pathlib.Path('results/fast2x/preflight_ok.json').write_text(json.dumps(summary, indent=2) + '\n')
PY
}

run_preflight() {
  if [[ -f results/fast2x/preflight_ok.json ]]; then
    echo "=== preflight already certified ($(cat results/fast2x/preflight_ok.json | tr '\n' ' '))"
    return 0
  fi
  RUN_GPU=cpu run 20m aot_check env CUDA_VISIBLE_DEVICES= python bench/aot_check.py \
    --arches sm_87,sm_89,sm_110,sm_120 int8 w4a8 lane prefetch
  bootstrap_libero
  _run_preflight_pass
  if [[ ! -f results/fast2x/preflight_ok.json && "$TOK" == "asym192" && "$AUTO_FALLBACK" == "1" ]]; then
    echo "=== asym192 missed >=2.0x gate on a GPU class; automatically retrying preflight with pool2 (128 tokens)"
    FAILED_STEPS=()
    rm -rf checkpoints/fast2x_proto results/quant/*_fast2x_proto.* \
      results/fast2x/proto_bench_*.json results/fast2x/proto_roofline.json
    set_topology "pool2"
    _run_preflight_pass
  fi
  [[ -f results/fast2x/preflight_ok.json ]]
}

run_libero_train() {
  if [[ ! -f checkpoints/libero_fast2x_s1/config.json ]]; then
    RUN_GPU=b200 run 160m distill_libero_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_libero_vllm \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.15 --tok-weight 0.15 --ema 0.999 --lr 8e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 120 --eval-every 2000 \
      --out results/train/libero_fast2x_s1 --export checkpoints/libero_fast2x_s1
  fi
  [[ -f checkpoints/libero_fast2x_s1/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast2x_s1_aug/config.json ]]; then
    echo "=== Building multi-camera augmented LIBERO fast2x stage; cleaning pre-aug downstream artifacts"
    rm -rf results/train/libero_fast2x_s1_aug checkpoints/libero_fast2x_s1_wise \
      checkpoints/libero_fast2x_s2a results/train/libero_fast2x_s2a \
      checkpoints/libero_fast2x results/train/libero_fast2x \
      results/quant/*_libero_fast2x.* results/train/libero_fast2x_h* \
      results/fast2x/ni_*.json results/fast2x/r2_libero_* results/fast2x/libero_smoke* \
      results/fast2x/edge_bench_*.json results/fast2x/roofline_fast2x.json
    RUN_GPU=b200 run 75m distill_libero_s1_aug python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast2x_s1 \
      --targets online --augment 0.65 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 50 --eval-every 1500 \
      --out results/train/libero_fast2x_s1_aug --export checkpoints/libero_fast2x_s1_aug
  fi
  [[ -f checkpoints/libero_fast2x_s1_aug/config.json ]] || return 1

  run_libero_wise
}

run_libero_wise() {
  if [[ ! -f checkpoints/libero_fast2x_s1_wise/config.json ]]; then
    echo "=== Building tower-aware WiSE-FT merge (s1 + s1_aug); cleaning downstream LIBERO S2/quant/head/NI outputs"
    rm -rf checkpoints/libero_fast2x_s2a results/train/libero_fast2x_s2a \
      checkpoints/libero_fast2x results/train/libero_fast2x \
      results/quant/*_libero_fast2x.* results/train/libero_fast2x_h* \
      results/fast2x/ni_*.json results/fast2x/r2_libero_* results/fast2x/libero_smoke* \
      results/fast2x/edge_bench_*.json results/fast2x/roofline_fast2x.json
    RUN_GPU=cpu run 15m wise_merge_libero env CUDA_VISIBLE_DEVICES= python - <<'PY'
from pi05_train.distill import export_checkpoint
from pi05_train.model import Pi05Torch

s1 = Pi05Torch("checkpoints/libero_fast2x_s1", device="cpu")
aug = Pi05Torch("checkpoints/libero_fast2x_s1_aug", device="cpu")
assert set(s1.w.keys()) == set(aug.w.keys()), "key mismatch between s1 and s1_aug"
merged = {}
n_vis = n_txt = 0
for k, vc in s1.w.items():
    va = aug.w[k]
    if k.startswith(("vision_tower.", "multi_modal_projector.")):
        alpha = 0.85  # retain multi-camera crop (90%) & blur (89%) invariance in 14L SigLIP
        n_vis += 1
    elif k == "prefix_lm.embed_tokens.weight":
        alpha = 0.0
    else:
        alpha = 0.35  # anchor Gemma/Expert back to sharp 92.7% clean / 60% Task-8 policy
        n_txt += 1
    merged[k] = ((1.0 - alpha) * vc.float() + alpha * va.float()).to(vc.dtype)
note = dict(aug.cfg.get("distilled") or {})
note["wise_merge"] = {"clean_src": "checkpoints/libero_fast2x_s1", "aug_src": "checkpoints/libero_fast2x_s1_aug",
                      "alpha_vision": 0.85, "alpha_text_expert": 0.35}
export_checkpoint("checkpoints/libero_fast2x_s1_aug", merged, aug.cfg, "checkpoints/libero_fast2x_s1_wise", note)
print(f"Exported checkpoints/libero_fast2x_s1_wise ({n_vis} vision tensors @0.85, {n_txt} text/expert tensors @0.35)")
PY
  fi
  [[ -f checkpoints/libero_fast2x_s1_wise/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast2x_s2a/config.json ]]; then
    RUN_GPU=b200 run 35m qat_libero_s2a python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast2x_s1_wise --qat-recipe q4a8_v \
      --targets online --augment 0.25 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 15 --eval-every 400 \
      --out results/train/libero_fast2x_s2a --export checkpoints/libero_fast2x_s2a
  fi
  [[ -f checkpoints/libero_fast2x_s2a/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast2x/config.json ]]; then
    RUN_GPU=b200 run 45m qat_libero_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast2x_s2a --qat-recipe q4a8_v --freeze-vision \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.0 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 25 --eval-every 500 \
      --out results/train/libero_fast2x --export checkpoints/libero_fast2x
  fi
  [[ -f checkpoints/libero_fast2x/config.json ]] || return 1

  if [[ ! -f results/quant/q1v_libero_fast2x.json || ! -f results/quant/q4a8_v_libero_fast2x.json || ! -f results/quant/q8i4e_libero_fast2x.json ]]; then
    RUN_GPU=rtx run 45m calib_libero python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/libero_fast2x --source libero --data data/libero_frames.npz --calib-trials 0,2 \
      --calib-lossy distilled --recipes q1v,q4a8_v,q8i4e --suffix _libero_fast2x \
      --out results/fast2x/calib_libero.json
  fi
  [[ -f results/quant/q1v_libero_fast2x.json && -f results/quant/q4a8_v_libero_fast2x.json && -f results/quant/q8i4e_libero_fast2x.json ]] || return 1

  local HEAD_COMMON=(--model checkpoints/libero_fast2x --cache-model checkpoints/pi05_libero_vllm
    --passes 2 --learn-grid --hidden 1024 --blocks 2 --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/libero_fast2x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_q4a8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4a8_v_libero_fast2x --out results/train/libero_fast2x_h
  fi
  if [[ ! -f results/train/libero_fast2x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_fp8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q1v_libero_fast2x --out results/train/libero_fast2x_h_fp8
  fi
  if [[ ! -f results/train/libero_fast2x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_orin python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q8i4e_libero_fast2x --out results/train/libero_fast2x_h_orin
  fi
  wait_bg
  [[ -f results/train/libero_fast2x_h/head.pt && -f results/train/libero_fast2x_h_fp8/head.pt && -f results/train/libero_fast2x_h_orin/head.pt ]] || return 1
}

libero_ni_clean() {
  if [[ -f results/fast2x/ni_clean_1000.json ]]; then
    echo "=== ni_clean_1000.json already exists; skipping libero_ni_clean"
    return 0
  fi
  local SPEC="${BASE_LEVERS},weights=q4a8_v_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h,head_dtype=bf16"
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  RUN_GPU=rtxw run_shards "$SHARDS_CLEAN" 150m lib_2x_clean env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast2x" \
    OUT_ROOT="$ROOT/results/fast2x/r2_libero_clean" bash bench/libero_job.sh "$SPEC" \
    --workers 10 --suites libero_10 --trials 100 --block 5
  RUN_GPU=cpu run 15m ni_2x_clean python3 -I bench/libero/ni_libero.py \
    results/r2_libero_mesa/ref "results/fast2x/r2_libero_clean/$LABEL" \
    --margin 0.02 --out results/fast2x/ni_clean_1000.json
}

libero_ni_perturbed() {
  if [[ -f results/fast2x/ni_perturbed_480.json ]]; then
    echo "=== ni_perturbed_480.json already exists; skipping libero_ni_perturbed"
    return 0
  fi
  local SPEC="${BASE_LEVERS},weights=q4a8_v_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h,head_dtype=bf16"
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  local KINDS="brightness,contrast,blur,noise,crop,jpeg"
  local PERT_REF="results/r2_libero_j1_pert/ref"
  if [[ ! -d "$PERT_REF" ]]; then
    PERT_REF="results/fast2x/r2_libero_pert/ref"
    if [[ ! -d "$PERT_REF" ]]; then
      RUN_GPU=rtxw run_shards 4 180m lib_2x_pert_ref env ENGINE=fast MODEL="$ROOT/checkpoints/pi05_libero_vllm" \
        OUT_ROOT="$ROOT/results/fast2x/r2_libero_pert" bash bench/libero_job.sh ref \
        --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
    fi
  fi
  RUN_GPU=rtxw run_shards 4 180m lib_2x_pert_cand env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast2x" \
    OUT_ROOT="$ROOT/results/fast2x/r2_libero_pert" bash bench/libero_job.sh "$SPEC" \
    --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
  RUN_GPU=cpu run 15m ni_2x_pert python3 -I bench/libero/ni_libero.py \
    "$PERT_REF" "results/fast2x/r2_libero_pert/$LABEL" \
    --margin 0.02 --out results/fast2x/ni_perturbed_480.json
}

run_libero_certify() {
  local FP8_SPEC="${BASE_LEVERS},weights=q1v_libero_fast2x,kernels=best,depth=skip:2,head=libero_fast2x_h_fp8,head_dtype=bf16"
  local SPEC="${BASE_LEVERS},weights=q4a8_v_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h,head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q8i4e_libero_fast2x,kernels=triton,depth=skip:2,head=libero_fast2x_h_orin,head_dtype=bf16"
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"

  # Closed-loop smoke gate: 10 clean + 20 Task-8 clean + 20 crop + 20 blur LIBERO-10 episodes before 1,480 NI episodes.
  rm -rf results/fast2x/libero_smoke results/fast2x/libero_smoke_t8 results/fast2x/libero_smoke_pert
  RUN_GPU=rtxw run 30m lib_2x_smoke bash -c "
    set -euo pipefail
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast2x' OUT_ROOT='$ROOT/results/fast2x/libero_smoke' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 1 --block 1
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast2x' OUT_ROOT='$ROOT/results/fast2x/libero_smoke_t8' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --tasks 8 --trials 20 --block 2
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast2x' OUT_ROOT='$ROOT/results/fast2x/libero_smoke_pert' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 2 --block 1 --perturb crop,blur
  "
  RUN_GPU=cpu run 5m gate_smoke python3 -I - <<PY
import collections, json, pathlib, sys
def load_rows(root):
    arm_dir = pathlib.Path(root) / '${LABEL}'
    return [json.loads(line) for p in sorted(arm_dir.glob('episodes*.jsonl'))
            for line in p.read_text().splitlines() if line.strip()]
clean_rows = load_rows('results/fast2x/libero_smoke')
t8_rows = load_rows('results/fast2x/libero_smoke_t8')
pert_rows = load_rows('results/fast2x/libero_smoke_pert')
by_k = collections.defaultdict(list)
for r in pert_rows:
    by_k[str(r.get('perturb'))].append(r)
def stats(rows):
    n = len(rows)
    rate = sum(bool(r['success']) for r in rows) / max(n, 1)
    errs = sum(r.get('error') is not None for r in rows)
    return n, rate, errs
cn, cr, ce = stats(clean_rows)
t8n, t8r, t8e = stats(t8_rows)
krn, krr, kre = stats(by_k['crop'])
bn, br, be = stats(by_k['blur'])
errs = ce + t8e + kre + be
print(f'Smoke gate: clean={cr*100:.1f}% ({cn} ep), task8={t8r*100:.1f}% ({t8n} ep), crop={krr*100:.1f}% ({krn} ep), blur={br*100:.1f}% ({bn} ep), errors={errs}')
if cn < 8 or t8n < 16 or krn < 16 or bn < 16 or errs > 0 or cr < 0.80 or t8r < 0.50 or krr < 0.75 or br < 0.75:
    print('[status] FAILED: smoke gate missed clean>=80% / task8>=50% / crop>=75% / blur>=75% or had errors; halting before 1,480-ep NI spend', file=sys.stderr)
    sys.exit(1)
PY
  if [[ " ${FAILED_STEPS[*]} " == *" gate_smoke "* ]]; then
    echo "Smoke gate failed; aborting full LIBERO NI."
    return 1
  fi

  libero_ni_clean
  libero_ni_perturbed

  RUN_GPU=rtx  run_bg 30m bench_2x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy '$FP8_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy '$SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/edge_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 25m bench_2x_l40s python bench/edge_bench.py --model checkpoints/libero_fast2x \
    --lossy "$SPEC" --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/edge_bench_l40s.json
  RUN_GPU=l4   run_bg 35m bench_2x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy '$SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/edge_bench_l4.json
    python bench/edge_bench.py --model checkpoints/libero_fast2x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast2x/edge_bench_l4_orin.json
  "
  wait_bg
  RUN_GPU=cpu run 10m roofline_2x env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
    --model checkpoints/libero_fast2x --head results/train/libero_fast2x_h/head.pt \
    --merge-vit 3 --img-tokens "$IMG_TOKENS" --skip 2 \
    --measured-edge fast2x-q1v:rtx=results/fast2x/edge_bench_rtx_fp8.json \
    --measured-edge fast2x-q4a8_v:rtx=results/fast2x/edge_bench_rtx.json \
    --measured-edge fast2x-q4a8_v:l40s=results/fast2x/edge_bench_l40s.json \
    --measured-edge fast2x-q4a8_v:l4=results/fast2x/edge_bench_l4.json \
    --measured-edge fast2x-q8i4e:rtx=results/fast2x/edge_bench_rtx_orin.json \
    --measured-edge fast2x-q8i4e:l4=results/fast2x/edge_bench_l4_orin.json \
    --out results/fast2x/roofline_fast2x.json
}

droid_train() {
  local DTR="data/droid_train"
  local DTC="data/teacher_cache/s8"
  if [[ -f data/teacher_cache/s8_t2/meta.json && -d data/droid_train2 ]]; then
    DTR+=",data/droid_train2"
    DTC+=",data/teacher_cache/s8_t2"
  fi
  if [[ ! -f checkpoints/droid_fast2x_s1/config.json ]]; then
    rm -rf results/train/droid_fast2x_s1
    RUN_GPU=b200 run 160m distill_droid_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_droid_vllm \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.15 --tok-weight 0.15 --ema 0.999 --lr 8e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 120 --eval-every 2000 \
      --out results/train/droid_fast2x_s1 --export checkpoints/droid_fast2x_s1
  fi
  [[ -f checkpoints/droid_fast2x_s1/config.json ]] || return 1
  if [[ ! -f checkpoints/droid_fast2x_s1_aug/config.json ]]; then
    RUN_GPU=b200 run 65m distill_droid_s1_aug python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_fast2x_s1 \
      --targets online --augment 0.55 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 40 --eval-every 1500 \
      --out results/train/droid_fast2x_s1_aug --export checkpoints/droid_fast2x_s1_aug
  fi
  [[ -f checkpoints/droid_fast2x_s1_aug/config.json ]] || return 1
  if [[ ! -f checkpoints/droid_fast2x/config.json ]]; then
    RUN_GPU=b200 run 60m qat_droid_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset fast2x --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_fast2x_s1_aug --qat-recipe q4a8_v \
      --targets online --augment 0.45 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit 3 --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 2e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 35 --eval-every 800 \
      --out results/train/droid_fast2x --export checkpoints/droid_fast2x
  fi
  [[ -f checkpoints/droid_fast2x/config.json ]] || return 1
}

droid_calib_heads() {
  local DTR="data/droid_train"
  local DTC="data/teacher_cache/s8"
  if [[ -f data/teacher_cache/s8_t2/meta.json && -d data/droid_train2 ]]; then
    DTR+=",data/droid_train2"
    DTC+=",data/teacher_cache/s8_t2"
  fi
  if [[ ! -f results/quant/q1v_droid_fast2x.json || ! -f results/quant/q4a8_v_droid_fast2x.json || ! -f results/quant/q8i4e_droid_fast2x.json ]]; then
    RUN_GPU=rtx run 45m calib_droid python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/droid_fast2x --source droid --data data/droid101_dev.npz \
      --calib-lossy distilled --recipes q1v,q4a8_v,q8i4e --suffix _droid_fast2x \
      --out results/fast2x/calib_droid.json
  fi
  [[ -f results/quant/q1v_droid_fast2x.json && -f results/quant/q4a8_v_droid_fast2x.json && -f results/quant/q8i4e_droid_fast2x.json ]] || return 1
  local HEAD_COMMON=(--model checkpoints/droid_fast2x --cache-model checkpoints/pi05_droid_vllm
    --passes 2 --learn-grid --hidden 1024 --blocks 2 --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/droid_fast2x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_q4a8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4a8_v_droid_fast2x --out results/train/droid_fast2x_h
  fi
  if [[ ! -f results/train/droid_fast2x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_fp8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q1v_droid_fast2x --out results/train/droid_fast2x_h_fp8
  fi
  if [[ ! -f results/train/droid_fast2x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_orin python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q8i4e_droid_fast2x --out results/train/droid_fast2x_h_orin
  fi
  wait_bg
  [[ -f results/train/droid_fast2x_h/head.pt && -f results/train/droid_fast2x_h_fp8/head.pt && -f results/train/droid_fast2x_h_orin/head.pt ]] || return 1
}

run_droid() {
  bootstrap_droid
  droid_train || return 1
  droid_calib_heads || return 1
  local FP8_SPEC="${BASE_LEVERS},weights=q1v_droid_fast2x,kernels=best,depth=skip:2,head=droid_fast2x_h_fp8,head_dtype=bf16"
  local SPEC="${BASE_LEVERS},weights=q4a8_v_droid_fast2x,kernels=triton,depth=skip:2,head=droid_fast2x_h,head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q8i4e_droid_fast2x,kernels=triton,depth=skip:2,head=droid_fast2x_h_orin,head_dtype=bf16"
  RUN_GPU=rtx  run_bg 30m bench_droid_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy '$FP8_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/droid_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy '$SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast2x/droid_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/droid_fast2x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/droid_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 25m bench_droid_l40s python bench/edge_bench.py --model checkpoints/droid_fast2x \
    --lossy "$SPEC" --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast2x/droid_bench_l40s.json
  RUN_GPU=l4   run_bg 30m bench_droid_l4 python bench/edge_bench.py --model checkpoints/droid_fast2x \
    --lossy "$SPEC" --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast2x/droid_bench_l4.json
  if [[ -f data/droid101_test9.npz && -d results/r1_test9 ]]; then
    RUN_GPU=rtx run_bg 60m r1_test9_droid python scripts/r1_sample.py --engine edge \
      --model checkpoints/droid_fast2x --data data/droid101_test9.npz \
      --configs "$FP8_SPEC;$SPEC;$ORIN_SPEC" --out-dir results/fast2x/r1_test9_droid
  fi
  wait_bg
  if [[ -d results/fast2x/r1_test9_droid && -d results/r1_test9 ]]; then
    RUN_GPU=cpu run 30m score_r1_test9_droid env R1_REF_DIR=results/r1_test9 \
      bash bench/score_r1_dir.sh results/fast2x/r1_test9_droid
  fi
}

case "$STAGE" in
  bootstrap_libero)    bootstrap_libero ;;
  bootstrap_droid)     bootstrap_droid ;;
  proto_export)        proto_export ;;
  libero_ni_clean)     libero_ni_clean ;;
  libero_ni_perturbed) libero_ni_perturbed ;;
  droid_train)         droid_train ;;
  droid_calib_heads)   droid_calib_heads ;;
  preflight)           run_preflight ;;
  libero_train)        run_libero_train ;;
  libero_wise)         run_libero_train && run_libero_certify ;;
  libero_certify)      run_libero_certify ;;
  droid)               run_droid ;;
  all)
    run_preflight && run_libero_train && run_libero_certify && run_droid
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2 ;;
esac

RUN_GPU=cpu run 5m scorecard python3 -I scripts/run_2x_program.py --stage scorecard
finish "fast2x_${STAGE}"
