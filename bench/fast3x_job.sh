#!/usr/bin/env bash
# Reproducible Phase-2 (`fast3x`) Modal detached job driver for >=3.0x pi0.5 acceleration across all 5 GPU classes.
#
# Runs inside Modal's non-preemptible CPU orchestrator (scripts/modal_app.py) via:
#   scripts/modal_jobs.sh submit fast3x_preflight bash bench/fast3x_job.sh preflight
#   scripts/modal_jobs.sh submit fast3x_all       bash bench/fast3x_job.sh all
#
# Architecture (`fast3x`):
#   - 8L Gemma/Expert + 10L SigLIP (`--arch-preset fast3x`), exact subset of `fast2x` for progressive warm-start
#   - 50% Gemma MLP width pruning (`--ffn-keep 8192 --ffn-ls`, fp64 least-squares down_proj refit on init_m)
#   - Early ViT symmetric pooling (`tokens=pool2, merge=vit:2, prop=both`: 2 full-res + 8 merged SigLIP layers)
#   - Fused single-kernel `patch_embed`, 2-camera `vit_attention_varlen`, and 3-layer norm-folded KV-only tail (`skip:2`)
#   - Full-coverage quantization: `q1v_p2` (all FP8 + int4 expert), `q4a8_p2` (lin4 MLPs + FP8 attn/proj + int4 expert),
#     and `q4i8` (universal W4A8-INT8 Tensor-Core `int4_g128 x int8_token` + int8 attn/proj + int4 expert)
#   - Compact 1-pass MeanFlow + per-dim noise-scaled `SamplerHead(hidden=384, heads=6, blocks=1)` with automatic 2-pass fallback
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export LIBERO_EGL_VENDOR=Mesa

STAGE="${1:-all}"
SHARDS_CLEAN="${FAST3X_CLEAN_SHARDS:-8}"
ARCH_PRESET="fast3x"
ARCH_TAG="8L/10L"
TOK="pool2"
IMG_TOKENS=128
MERGE_VIT=2
FFN_KEEP=8192
BASE_LEVERS="tokens=${TOK},merge=vit:${MERGE_VIT},prop=both"

mkdir -p results/logs results/train results/quant results/fast3x results/profiles checkpoints
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh

_ni_file_passed() {
  local P="$1"
  [[ -f "$P" ]] && python3 -I -c "import json, sys; sys.exit(0 if json.load(open('$P')).get('pass') is True else 1)" 2>/dev/null
}

_detect_libero_arch() {
  if [[ -f checkpoints/libero_fast3x/config.json ]]; then
    local META
    META="$(python3 -I - <<'PY'
import json
c = json.load(open('checkpoints/libero_fast3x/config.json'))
nl = int(c.get('text_config', {}).get('num_hidden_layers', 8))
nv = int(c.get('vision_config', {}).get('num_hidden_layers', 10))
dist = c.get('distilled') or {}
tok = dist.get('tokens') or ('asym192' if nl == 9 else 'pool2')
if tok == 'asym192' or nl == 9:
    print(f"fast3x_asym {nl}L/{nv}L asym192 192 3")
else:
    print(f"fast3x {nl}L/{nv}L pool2 128 2")
PY
)"
    read -r ARCH_PRESET ARCH_TAG TOK IMG_TOKENS MERGE_VIT <<< "$META"
    BASE_LEVERS="tokens=${TOK},merge=vit:${MERGE_VIT},prop=both"
  fi
}

bootstrap_libero() {
  if [[ ! -f checkpoints/pi05_libero_vllm/config.json ]]; then
    RUN_GPU=cpu run 30m dl_libero_ckpt bash -c '
      if [[ ! -d checkpoints/pi05_libero ]]; then scripts/download_assets.sh; fi
      bash scripts/convert_checkpoint.sh --checkpoint pi05_libero --out checkpoints/pi05_libero_vllm
    '
  fi
  if [[ ! -d results/r2_libero_mesa/ref ]]; then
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
  if [[ -f checkpoints/fast3x_proto/config.json ]]; then
    local proto_ok
    proto_ok="$(python3 -I -c "
import json
c = json.load(open('checkpoints/fast3x_proto/config.json'))
ok = (c.get('text_config', {}).get('num_hidden_layers') == 8
      and c.get('text_config', {}).get('intermediate_size') == 8192
      and c.get('vision_config', {}).get('num_hidden_layers') == 10
      and c.get('distilled', {}).get('tokens') == '${TOK}')
print('1' if ok else '0')
" 2>/dev/null || echo 0)"
    if [[ "$proto_ok" != "1" ]]; then
      echo "=== Stale checkpoints/fast3x_proto detected; rebuilding 8L/10L FFN=8192 prototype"
      rm -rf checkpoints/fast3x_proto results/quant/*_fast3x_proto.* \
        results/fast3x/proto_bench_*.json results/fast3x/proto_roofline_*.json
    fi
  fi
  if [[ ! -f checkpoints/fast3x_proto/config.json || ! -f results/quant/q1v_p2_fast3x_proto.json || ! -f results/quant/q4a8_p2_fast3x_proto.json || ! -f results/quant/q4i8_rtn_fast3x_proto.json || ! -f results/quant/q4nv_v_fast3x_proto.json ]]; then
    RUN_GPU=rtx run 40m proto_3x_export bash -c "
      set -euo pipefail
      if [[ ! -f checkpoints/fast3x_proto/config.json ]]; then
        python - <<'PY'
import torch
from pi05_train.distill import export_checkpoint, parse_keep, prune_ffn, student_config, student_weights
from pi05_train.model import Pi05Torch
from pi05_train.train_distill import FAST3X_KEEP_TEXT, FAST3X_KEEP_VIT
src = 'checkpoints/pi05_libero_vllm'
m = Pi05Torch(src, device='cpu')
kt = parse_keep(FAST3X_KEEP_TEXT, m.L)
kv = parse_keep(FAST3X_KEEP_VIT, m.VL)
sw = student_weights(m.w, kt, kv)
sw = prune_ffn(sw, {j: torch.arange(8192) for j in range(len(kt))})
note = {'mode': 'student', 'teacher': src, 'tokens': '${TOK}', 'merge_vit': ${MERGE_VIT}, 'prop': 'both',
        'skip': 2, 'ffn_keep': 8192, 'levers': '${BASE_LEVERS},depth=skip:2'}
cfg = student_config(m.cfg, kt, kv, note)
cfg['text_config']['intermediate_size'] = 8192
export_checkpoint(src, sw, cfg, 'checkpoints/fast3x_proto', note)
print('Exported checkpoints/fast3x_proto: 8L/10L FFN=8192 tokens=${TOK}')
PY
      fi
      python scripts/calibrate_quant.py --engine torch \
        --model checkpoints/fast3x_proto --source libero --data data/libero_frames.npz \
        --frames 16 --perturbed 0 --noises 1 --calib-lossy distilled \
        --recipes q1v_p2,q4a8_p2,q4i8_rtn,q4nv_v --suffix _fast3x_proto --out results/fast3x/calib_proto.json
    "
  fi
  local heads_ok
  heads_ok="$(python3 -I -c "
import json, pathlib, torch
h_exp = int(json.load(open('checkpoints/fast3x_proto/config.json'))['action_horizon'])
ok = True
for n in ('fast3x_proto_h1', 'fast3x_proto_h2'):
    p = pathlib.Path('results/train') / n / 'head.pt'
    if not p.exists() or int(torch.load(p, map_location='cpu', weights_only=True)['head_config']['horizon']) != h_exp:
        ok = False
print('1' if ok else '0')
" 2>/dev/null || echo 0)"
  if [[ "$heads_ok" != "1" ]]; then
    RUN_GPU=cpu run 5m proto_3x_heads env CUDA_VISIBLE_DEVICES= python - <<'PY'
import json, pathlib, torch
from pi05_train.heads import SamplerHead
from pi05_train.train_sampler import Grid
cfg = json.load(open('checkpoints/fast3x_proto/config.json'))
w = int(cfg['action_expert_config']['hidden_size'])
ad = int(cfg['action_dim'])
hor = int(cfg['action_horizon'])
for passes, name in ((1, 'fast3x_proto_h1'), (2, 'fast3x_proto_h2')):
    p = pathlib.Path('results/train') / name
    p.mkdir(parents=True, exist_ok=True)
    head = SamplerHead(w, ad, hor, hidden=384, heads=6, blocks=1)
    grid = Grid(passes, 0.5, 1.0, learn=False, per_dim_noise=True, action_dim=ad)
    torch.save({'head': head.state_dict(), 'head_config': head.config, 'grid': grid.describe(),
                'args': {'passes': passes}, 'step': 0, 'model': 'checkpoints/fast3x_proto'}, p / 'head.pt')
    print(f'Saved dummy {p / "head.pt"} (horizon={hor}, {head.num_params():,} params)')
PY
  fi
}

tune_small_m() {
  local need_rtx need_l40s need_l4
  need_rtx="$(python3 -I -c "import json,pathlib; p=pathlib.Path('results/profiles/sm120_rtx.json'); print('0' if p.exists() and 'w4a8_int8_small' in json.loads(p.read_text()) else '1')")"
  need_l40s="$(python3 -I -c "import json,pathlib; p=pathlib.Path('results/profiles/sm89_l40s.json'); print('0' if p.exists() and 'w4a8_int8_small' in json.loads(p.read_text()) else '1')")"
  need_l4="$(python3 -I -c "import json,pathlib; p=pathlib.Path('results/profiles/sm89_l4.json'); print('0' if p.exists() and 'w4a8_int8_small' in json.loads(p.read_text()) else '1')")"
  if [[ "$need_rtx" == "1" ]]; then
    RUN_GPU=rtx run_bg 40m tune_small_rtx python bench/tune_edge.py --small-m \
      --m-vit 128 --m-prefix 192 --seq-prefix 188 --ffn 8192 --merge-into results/profiles/sm120_rtx.json
  fi
  if [[ "$need_l40s" == "1" ]]; then
    RUN_GPU=l40s run_bg 40m tune_small_l40s python bench/tune_edge.py --small-m \
      --m-vit 128 --m-prefix 192 --seq-prefix 188 --ffn 8192 --merge-into results/profiles/sm89_l40s.json
  fi
  if [[ "$need_l4" == "1" ]]; then
    RUN_GPU=l4 run_bg 45m tune_small_l4 python bench/tune_edge.py --small-m \
      --m-vit 128 --m-prefix 192 --seq-prefix 188 --ffn 8192 --merge-into results/profiles/sm89_l4.json
  fi
  wait_bg
}

run_preflight() {
  if [[ -f results/fast3x/preflight_ok.json ]]; then
    echo "=== fast3x preflight already certified ($(cat results/fast3x/preflight_ok.json | tr '\n' ' '))"
    return 0
  fi
  RUN_GPU=cpu run 20m aot_check_3x env CUDA_VISIBLE_DEVICES= python bench/aot_check.py \
    --arches sm_87,sm_89,sm_110,sm_120 int8 w4a8 lane prefetch
  bootstrap_libero
  proto_export
  tune_small_m

  local Q1V_P1="${BASE_LEVERS},weights=q1v_p2_fast3x_proto,kernels=best,depth=skip:2,head=fast3x_proto_h1,head_dtype=bf16"
  local Q4A8_P1="${BASE_LEVERS},weights=q4a8_p2_fast3x_proto,kernels=triton,depth=skip:2,head=fast3x_proto_h1,head_dtype=bf16"
  local Q4I8_P1="${BASE_LEVERS},weights=q4i8_rtn_fast3x_proto,kernels=triton,depth=skip:2,head=fast3x_proto_h1,head_dtype=bf16"
  local Q4NV_P1="${BASE_LEVERS},weights=q4nv_v_fast3x_proto,kernels=quack,depth=skip:2,head=fast3x_proto_h1,head_dtype=bf16"

  local Q1V_P2="${BASE_LEVERS},weights=q1v_p2_fast3x_proto,kernels=best,depth=skip:2,head=fast3x_proto_h2,head_dtype=bf16"
  local Q4A8_P2="${BASE_LEVERS},weights=q4a8_p2_fast3x_proto,kernels=triton,depth=skip:2,head=fast3x_proto_h2,head_dtype=bf16"
  local Q4I8_P2="${BASE_LEVERS},weights=q4i8_rtn_fast3x_proto,kernels=triton,depth=skip:2,head=fast3x_proto_h2,head_dtype=bf16"

  RUN_GPU=rtx run_bg 40m proto_3x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q1V_P1' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_rtx_q1v_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P1' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_rtx_q4a8_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4I8_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_rtx_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4NV_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_rtx_q4nv_v_p1.json || true
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q1V_P2' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_rtx_q1v_p2_p2.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P2' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_rtx_q4a8_p2_p2.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4I8_P2' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_rtx_q4i8_p2.json
  "
  RUN_GPU=l40s run_bg 35m proto_3x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P1' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_l40s_q4a8_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q1V_P1' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_l40s_q1v_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4I8_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_l40s_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P2' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_l40s_q4a8_p2_p2.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q1V_P2' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/proto_bench_l40s_q1v_p2_p2.json
  "
  RUN_GPU=l4 run_bg 45m proto_3x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_l4_q4a8_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4I8_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_l4_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q1V_P1' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_l4_q1v_p2_p1.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4A8_P2' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/proto_bench_l4_q4a8_p2_p2.json
    python bench/edge_bench.py --model checkpoints/fast3x_proto --lossy '$Q4I8_P2' \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast3x/proto_bench_l4_q4i8_p2.json
  "
  wait_bg

  RUN_GPU=cpu run 10m proto_3x_roofline bash -c "
    set -euo pipefail
    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/fast3x_proto --head results/train/fast3x_proto_h1/head.pt \
      --no-check --lane-prefix fast3x --recipe q1v_p2,q4a8_p2,q4i8 \
      --passes 1 --merge-vit ${MERGE_VIT} --img-tokens ${IMG_TOKENS} --skip 2 \
      --measured-edge fast3x-q1v_p2:rtx=results/fast3x/proto_bench_rtx_q1v_p2_p1.json \
      --measured-edge fast3x-q1v_p2:l40s=results/fast3x/proto_bench_l40s_q1v_p2_p1.json \
      --measured-edge fast3x-q1v_p2:l4=results/fast3x/proto_bench_l4_q1v_p2_p1.json \
      --measured-edge fast3x-q4a8_p2:rtx=results/fast3x/proto_bench_rtx_q4a8_p2_p1.json \
      --measured-edge fast3x-q4a8_p2:l40s=results/fast3x/proto_bench_l40s_q4a8_p2_p1.json \
      --measured-edge fast3x-q4a8_p2:l4=results/fast3x/proto_bench_l4_q4a8_p2_p1.json \
      --measured-edge fast3x-q4i8:rtx=results/fast3x/proto_bench_rtx_q4i8_p1.json \
      --measured-edge fast3x-q4i8:l40s=results/fast3x/proto_bench_l40s_q4i8_p1.json \
      --measured-edge fast3x-q4i8:l4=results/fast3x/proto_bench_l4_q4i8_p1.json \
      --out results/fast3x/proto_roofline_p1.json
    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/fast3x_proto --head results/train/fast3x_proto_h2/head.pt \
      --no-check --lane-prefix fast3x --recipe q1v_p2,q4a8_p2,q4i8 \
      --passes 2 --merge-vit ${MERGE_VIT} --img-tokens ${IMG_TOKENS} --skip 2 \
      --measured-edge fast3x-q1v_p2:rtx=results/fast3x/proto_bench_rtx_q1v_p2_p2.json \
      --measured-edge fast3x-q1v_p2:l40s=results/fast3x/proto_bench_l40s_q1v_p2_p2.json \
      --measured-edge fast3x-q4a8_p2:rtx=results/fast3x/proto_bench_rtx_q4a8_p2_p2.json \
      --measured-edge fast3x-q4a8_p2:l40s=results/fast3x/proto_bench_l40s_q4a8_p2_p2.json \
      --measured-edge fast3x-q4a8_p2:l4=results/fast3x/proto_bench_l4_q4a8_p2_p2.json \
      --measured-edge fast3x-q4i8:rtx=results/fast3x/proto_bench_rtx_q4i8_p2.json \
      --measured-edge fast3x-q4i8:l4=results/fast3x/proto_bench_l4_q4i8_p2.json \
      --out results/fast3x/proto_roofline_p2.json
  "

  RUN_GPU=cpu run 5m gate_3x_preflight python3 -I - <<'PY'
import json, pathlib, sys

def read_ms(path, key='gpu_ms'):
    p = pathlib.Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return float(d.get(key, d.get('gpu_ms', d.get('wall_ms', {})))['p50'])

def eval_pass(tag, roof_path):
    rtx_cands = {r: read_ms(f'results/fast3x/proto_bench_rtx_{r}_{tag}.json', 'gpu_ms')
                 for r in ('q1v_p2', 'q4a8_p2', 'q4i8', 'q4nv_v')}
    rtx_cands = {k: v for k, v in rtx_cands.items() if v is not None}
    l40s_cands = {r: read_ms(f'results/fast3x/proto_bench_l40s_{r}_{tag}.json', 'paced_ms')
                  for r in ('q4a8_p2', 'q1v_p2', 'q4i8')}
    l40s_cands = {k: v for k, v in l40s_cands.items() if v is not None}
    l4_cands = {r: read_ms(f'results/fast3x/proto_bench_l4_{r}_{tag}.json', 'paced_ms')
                for r in ('q4a8_p2', 'q4i8', 'q1v_p2')}
    l4_cands = {k: v for k, v in l4_cands.items() if v is not None}
    roof = json.loads(pathlib.Path(roof_path).read_text())['work']
    thor_cands = {}
    for r in ('q4a8_p2', 'q4i8', 'q1v_p2'):
        rng = roof.get(f'fast3x-{r}', {}).get('estimate_ms', {}).get('thor')
        if rng:
            thor_cands[r] = (round(0.5 * (rng[0] + rng[1]), 2), rng)
    orin_rng = roof['fast3x-q4i8']['estimate_ms']['orin']
    orin_mid = round(0.5 * (orin_rng[0] + orin_rng[1]), 2)

    rtx_rec, rtx_ms = min(rtx_cands.items(), key=lambda kv: kv[1])
    l40s_rec, l40s_ms = min(l40s_cands.items(), key=lambda kv: kv[1])
    l4_rec, l4_ms = min(l4_cands.items(), key=lambda kv: kv[1])
    thor_rec, (thor_mid, thor_rng) = min(thor_cands.items(), key=lambda kv: kv[1][0])

    ok = (rtx_ms <= 2.73) and (l40s_ms <= 4.67) and (l4_ms <= 12.01) and (thor_mid <= 10.87) and (orin_mid <= 18.50)
    return {
        'ok_3x': ok,
        'rtx_recipe': rtx_rec, 'rtx_ms': rtx_ms, 'rtx_speedup': round(8.19 / rtx_ms, 2), 'rtx_all': rtx_cands,
        'l40s_recipe': l40s_rec, 'l40s_ms': l40s_ms, 'l40s_speedup': round(14.02 / l40s_ms, 2), 'l40s_all': l40s_cands,
        'l4_recipe': l4_rec, 'l4_ms': l4_ms, 'l4_speedup': round(36.04 / l4_ms, 2), 'l4_all': l4_cands,
        'thor_recipe': thor_rec, 'thor_range_ms': thor_rng, 'thor_mid_ms': thor_mid, 'thor_speedup': round(32.60 / thor_mid, 2),
        'orin_recipe': 'q4i8', 'orin_range_ms': orin_rng, 'orin_mid_ms': orin_mid, 'orin_speedup': round(185.0 / orin_mid, 2),
    }

p1 = eval_pass('p1', 'results/fast3x/proto_roofline_p1.json')
p2 = eval_pass('p2', 'results/fast3x/proto_roofline_p2.json')
summary = {'topology': 'pool2', 'merge_vit': 2, 'ffn_keep': 8192, 'p1': p1, 'p2': p2}
print('Preflight 5-GPU gate (1-pass & 2-pass):', json.dumps(summary, indent=2))
if not p1['ok_3x']:
    print('[status] FAILED: 1-pass fast3x missed >=3.0x gate on at least one GPU class', file=sys.stderr)
    sys.exit(1)
pathlib.Path('results/fast3x/preflight_ok.json').write_text(json.dumps(summary, indent=2) + '\n')
PY
  [[ -f results/fast3x/preflight_ok.json ]]
}

run_libero_train() {
  if [[ -f checkpoints/libero_fast3x/config.json && -f results/quant/q1v_p2_libero_fast3x.json && -f results/quant/q4a8_p2_libero_fast3x.json && -f results/quant/q4i8_libero_fast3x.json && -f results/train/libero_fast3x_h_fp8/head.pt && -f results/train/libero_fast3x_h/head.pt && -f results/train/libero_fast3x_h_orin/head.pt ]]; then
    _detect_libero_arch
    echo "=== LIBERO fast3x checkpoint (${ARCH_TAG} ${TOK}), quant artifacts, and heads already exist; skipping run_libero_train"
    return 0
  fi
  if [[ ! -f checkpoints/libero_fast3x_s1/config.json ]]; then
    local INIT_FLAG=()
    if [[ -f checkpoints/libero_fast2x_s1/config.json ]]; then
      INIT_FLAG=(--init-weights checkpoints/libero_fast2x_s1)
    fi
    RUN_GPU=b200 run 140m distill_libero_3x_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset fast3x --model checkpoints/pi05_libero_vllm "${INIT_FLAG[@]}" \
      --ffn-keep "$FFN_KEEP" --ffn-ls --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.15 --tok-weight 0.15 --meanflow-weight 0.35 --energy-weight 0.05 \
      --ema 0.999 --lr 6e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 95 --eval-every 2000 \
      --out results/train/libero_fast3x_s1 --export checkpoints/libero_fast3x_s1
  fi
  [[ -f checkpoints/libero_fast3x_s1/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast3x_s1_aug/config.json ]]; then
    RUN_GPU=b200 run 75m distill_libero_3x_s1_aug python -m pi05_train.train_distill \
      --mode student --arch-preset fast3x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast3x_s1 \
      --targets online --augment 0.65 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 4e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 45 --eval-every 1500 \
      --out results/train/libero_fast3x_s1_aug --export checkpoints/libero_fast3x_s1_aug
  fi
  [[ -f checkpoints/libero_fast3x_s1_aug/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast3x_s1_wise/config.json ]]; then
    RUN_GPU=cpu run 15m wise_merge_libero_3x env CUDA_VISIBLE_DEVICES= python - <<'PY'
from pi05_train.distill import export_checkpoint
from pi05_train.model import Pi05Torch

s1 = Pi05Torch("checkpoints/libero_fast3x_s1", device="cpu")
aug = Pi05Torch("checkpoints/libero_fast3x_s1_aug", device="cpu")
assert set(s1.w.keys()) == set(aug.w.keys()), "key mismatch between s1 and s1_aug"
merged = {}
for k, vc in s1.w.items():
    va = aug.w[k]
    if k.startswith(("vision_tower.", "multi_modal_projector.")):
        alpha = 0.85
    elif k == "prefix_lm.embed_tokens.weight":
        alpha = 0.0
    else:
        alpha = 0.35
    merged[k] = ((1.0 - alpha) * vc.float() + alpha * va.float()).to(vc.dtype)
note = dict(aug.cfg.get("distilled") or {})
note["wise_merge"] = {"clean_src": "checkpoints/libero_fast3x_s1", "aug_src": "checkpoints/libero_fast3x_s1_aug",
                      "alpha_vision": 0.85, "alpha_text_expert": 0.35}
export_checkpoint("checkpoints/libero_fast3x_s1_aug", merged, aug.cfg, "checkpoints/libero_fast3x_s1_wise", note)
print("Exported checkpoints/libero_fast3x_s1_wise")
PY
  fi
  [[ -f checkpoints/libero_fast3x_s1_wise/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast3x_s2a/config.json ]]; then
    RUN_GPU=b200 run 35m qat_libero_3x_s2a python -m pi05_train.train_distill \
      --mode student --arch-preset fast3x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast3x_s1_wise --qat-recipe q4a8_p2 \
      --targets online --augment 0.25 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 15 --eval-every 400 \
      --out results/train/libero_fast3x_s2a --export checkpoints/libero_fast3x_s2a
  fi
  [[ -f checkpoints/libero_fast3x_s2a/config.json ]] || return 1

  if [[ ! -f checkpoints/libero_fast3x/config.json ]]; then
    RUN_GPU=b200 run 45m qat_libero_3x_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset fast3x --model checkpoints/pi05_libero_vllm \
      --init-weights checkpoints/libero_fast3x_s2a --qat-recipe q4a8_p2 --freeze-vision \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.0 --meanflow-weight 0.50 --energy-weight 0.05 \
      --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 25 --eval-every 500 \
      --out results/train/libero_fast3x --export checkpoints/libero_fast3x
  fi
  [[ -f checkpoints/libero_fast3x/config.json ]] || return 1

  if [[ ! -f results/quant/q1v_p2_libero_fast3x.json || ! -f results/quant/q4a8_p2_libero_fast3x.json || ! -f results/quant/q4i8_libero_fast3x.json ]]; then
    RUN_GPU=rtx run 45m calib_libero_3x python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/libero_fast3x --source libero --data data/libero_frames.npz --calib-trials 0,2 \
      --calib-lossy distilled --recipes q1v_p2,q4a8_p2,q4i8 --suffix _libero_fast3x \
      --out results/fast3x/calib_libero.json
  fi
  [[ -f results/quant/q1v_p2_libero_fast3x.json && -f results/quant/q4a8_p2_libero_fast3x.json && -f results/quant/q4i8_libero_fast3x.json ]] || return 1

  local HEAD_COMMON=(--model checkpoints/libero_fast3x --cache-model checkpoints/pi05_libero_vllm
    --learn-grid --per-dim-noise --hidden 384 --heads 6 --blocks 1 --energy-weight 0.05
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/libero_fast3x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_q4a8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q4a8_p2_libero_fast3x --out results/train/libero_fast3x_h
  fi
  if [[ ! -f results/train/libero_fast3x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_fp8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q1v_p2_libero_fast3x --out results/train/libero_fast3x_h_fp8
  fi
  if [[ ! -f results/train/libero_fast3x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_orin python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q4i8_libero_fast3x --out results/train/libero_fast3x_h_orin
  fi
  if [[ ! -f results/train/libero_fast3x_h_p2/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_q4a8_p2 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 2 --weights q4a8_p2_libero_fast3x --out results/train/libero_fast3x_h_p2
  fi
  wait_bg
  [[ -f results/train/libero_fast3x_h/head.pt && -f results/train/libero_fast3x_h_fp8/head.pt && -f results/train/libero_fast3x_h_orin/head.pt && -f results/train/libero_fast3x_h_p2/head.pt ]] || return 1
}

_run_smoke_for_spec() {
  local SPEC="$1"
  local TAG="$2"
  local HEAD_NAME="$3"
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  rm -rf "results/fast3x/libero_smoke_${TAG}" "results/fast3x/libero_smoke_t8_${TAG}" "results/fast3x/libero_smoke_pert_${TAG}"
  RUN_GPU=rtxw run 30m "lib_3x_smoke_${TAG}" bash -c "
    set -euo pipefail
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast3x' OUT_ROOT='$ROOT/results/fast3x/libero_smoke_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 1 --block 1
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast3x' OUT_ROOT='$ROOT/results/fast3x/libero_smoke_t8_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --tasks 8 --trials 20 --block 2
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast3x' OUT_ROOT='$ROOT/results/fast3x/libero_smoke_pert_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 2 --block 1 --perturb crop,blur
  "
  RUN_GPU=cpu run 5m "gate_3x_smoke_${TAG}" python3 -I - <<PY
import collections, json, pathlib, sys
def load_rows(root):
    arm_dir = pathlib.Path(root) / '${LABEL}'
    return [json.loads(line) for p in sorted(arm_dir.glob('episodes*.jsonl'))
            for line in p.read_text().splitlines() if line.strip()]
clean_rows = load_rows('results/fast3x/libero_smoke_${TAG}')
t8_rows = load_rows('results/fast3x/libero_smoke_t8_${TAG}')
pert_rows = load_rows('results/fast3x/libero_smoke_pert_${TAG}')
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
out = {'head': '${HEAD_NAME}', 'spec': '${SPEC}', 'tag': '${TAG}', 'clean': cr, 'clean_n': cn, 'task8': t8r, 'task8_n': t8n,
       'crop': krr, 'crop_n': krn, 'blur': br, 'blur_n': bn, 'errors': errs}
ok = not (cn < 8 or t8n < 16 or krn < 16 or bn < 16 or errs > 0 or cr < 0.80 or t8r < 0.50 or krr < 0.75 or br < 0.75)
out['pass'] = ok
pathlib.Path('results/fast3x/smoke_${TAG}.json').write_text(json.dumps(out, indent=2) + '\n')
print(f'Smoke gate (${TAG}): clean={cr*100:.1f}% ({cn}), task8={t8r*100:.1f}% ({t8n}), crop={krr*100:.1f}% ({krn}), blur={br*100:.1f}% ({bn}), errors={errs}, pass={ok}')
if not ok:
    sys.exit(1)
PY
}

_train_p2_sibling_heads() {
  local HEAD_COMMON=(--model checkpoints/libero_fast3x --cache-model checkpoints/pi05_libero_vllm
    --passes 2 --learn-grid --per-dim-noise --hidden 384 --heads 6 --blocks 1 --energy-weight 0.05
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/libero_fast3x_h_p2/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_q4a8_p2 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4a8_p2_libero_fast3x --out results/train/libero_fast3x_h_p2
  fi
  if [[ ! -f results/train/libero_fast3x_h_fp8_p2/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_fp8_p2 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q1v_p2_libero_fast3x --out results/train/libero_fast3x_h_fp8_p2
  fi
  if [[ ! -f results/train/libero_fast3x_h_orin_p2/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_orin_p2 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4i8_libero_fast3x --out results/train/libero_fast3x_h_orin_p2
  fi
  wait_bg
}

_libero_ni_clean_spec() {
  local SPEC="$1"
  local TAG="${2:-3x}"
  if _ni_file_passed results/fast3x/ni_clean_1000.json; then
    echo "=== ni_clean_1000.json already passed; skipping"
    return 0
  fi
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  RUN_GPU=rtxw run_shards "$SHARDS_CLEAN" 150m "lib_${TAG}_clean" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast3x" \
    OUT_ROOT="$ROOT/results/fast3x/r2_libero_clean" bash bench/libero_job.sh "$SPEC" \
    --workers 10 --suites libero_10 --trials 100 --block 5
  RUN_GPU=cpu run 15m "ni_${TAG}_clean" python3 -I bench/libero/ni_libero.py \
    results/r2_libero_mesa/ref "results/fast3x/r2_libero_clean/$LABEL" \
    --margin 0.02 --out results/fast3x/ni_clean_1000.json
}

_libero_ni_perturbed_spec() {
  local SPEC="$1"
  local TAG="${2:-3x}"
  if _ni_file_passed results/fast3x/ni_perturbed_480.json; then
    echo "=== ni_perturbed_480.json already passed; skipping"
    return 0
  fi
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  local KINDS="brightness,contrast,blur,noise,crop,jpeg"
  local PERT_REF="results/r2_libero_j1_pert/ref"
  if [[ ! -d "$PERT_REF" ]]; then
    PERT_REF="results/fast3x/r2_libero_pert/ref"
    if [[ ! -d "$PERT_REF" ]]; then
      RUN_GPU=rtxw run_shards 4 180m lib_3x_pert_ref env ENGINE=fast MODEL="$ROOT/checkpoints/pi05_libero_vllm" \
        OUT_ROOT="$ROOT/results/fast3x/r2_libero_pert" bash bench/libero_job.sh ref \
        --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
    fi
  fi
  RUN_GPU=rtxw run_shards 4 180m "lib_${TAG}_pert_cand" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast3x" \
    OUT_ROOT="$ROOT/results/fast3x/r2_libero_pert" bash bench/libero_job.sh "$SPEC" \
    --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
  RUN_GPU=cpu run 15m "ni_${TAG}_pert" python3 -I bench/libero/ni_libero.py \
    "$PERT_REF" "results/fast3x/r2_libero_pert/$LABEL" \
    --margin 0.02 --out results/fast3x/ni_perturbed_480.json
}

libero_ni_clean() {
  _detect_libero_arch
  local HEAD_NAME
  HEAD_NAME="$(python3 -I -c "import json; d=json.load(open('results/fast3x/selected_head.json')); print(d.get('head_fp8', d['head']))")"
  local SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=${HEAD_NAME},head_dtype=bf16"
  _libero_ni_clean_spec "$SPEC" "3x"
}

libero_ni_perturbed() {
  _detect_libero_arch
  local HEAD_NAME
  HEAD_NAME="$(python3 -I -c "import json; d=json.load(open('results/fast3x/selected_head.json')); print(d.get('head_fp8', d['head']))")"
  local SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=${HEAD_NAME},head_dtype=bf16"
  _libero_ni_perturbed_spec "$SPEC" "3x"
}

_check_ni_both() {
  python3 -I - <<'PY'
import json, pathlib, sys
c_p = pathlib.Path('results/fast3x/ni_clean_1000.json')
p_p = pathlib.Path('results/fast3x/ni_perturbed_480.json')
if not (c_p.exists() and p_p.exists()):
    print('NI output missing', file=sys.stderr)
    sys.exit(1)
c = json.loads(c_p.read_text())
p = json.loads(p_p.read_text())
ok = bool(c.get('pass')) and bool(p.get('pass'))
print(f"NI gate: clean pass={c.get('pass')} ({c.get('overall',{}).get('arm_success',0)*100:.2f}% vs {c.get('overall',{}).get('ref_success',0)*100:.2f}%), "
      f"perturbed pass={p.get('pass')} ({p.get('overall',{}).get('arm_success',0)*100:.2f}% vs {p.get('overall',{}).get('ref_success',0)*100:.2f}%)")
sys.exit(0 if ok else 1)
PY
}

_write_selected_head() {
  local PASSES="$1"
  local HEAD_FP8="$2"
  local HEAD_Q4="$3"
  local HEAD_ORIN="$4"
  local NOTE="${5:-}"
  _detect_libero_arch
  python3 -I - <<PY
import json, pathlib
out = {
    'passes': int(${PASSES}),
    'arch': '${ARCH_TAG}',
    'arch_preset': '${ARCH_PRESET}',
    'topology': '${TOK}',
    'merge_vit': int(${MERGE_VIT}),
    'img_tokens': int(${IMG_TOKENS}),
    'ffn_keep': int(${FFN_KEEP}),
    'primary_recipe': 'q1v_p2',
    'head': '${HEAD_FP8}',
    'head_fp8': '${HEAD_FP8}',
    'head_q4': '${HEAD_Q4}',
    'head_orin': '${HEAD_ORIN}',
}
if '${NOTE}':
    out['note'] = '${NOTE}'
pathlib.Path('results/fast3x/selected_head.json').write_text(json.dumps(out, indent=2) + '\n')
print('Wrote results/fast3x/selected_head.json:', json.dumps(out))
PY
}

_tune_small_m_asym192() {
  if [[ -f results/fast3x/tuned_asym192.ok ]]; then
    echo "=== asym192 small-M tuning already complete; skipping"
    return 0
  fi
  RUN_GPU=rtx run_bg 40m tune_asym_rtx python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 8192 --merge-into results/profiles/sm120_rtx.json
  RUN_GPU=l40s run_bg 40m tune_asym_l40s python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 8192 --merge-into results/profiles/sm89_l40s.json
  RUN_GPU=l4 run_bg 45m tune_asym_l4 python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 8192 --merge-into results/profiles/sm89_l4.json
  wait_bg
  date -Iseconds > results/fast3x/tuned_asym192.ok
}

_run_tier_b_asym_train_and_certify() {
  echo "=== Tier B: 9L/12L FFN=8192 asym192 merge=vit:3 + 1-pass MeanFlow + q1v_p2 QAT ==="
  _tune_small_m_asym192

  local NEED_PROMOTE="1"
  if [[ -f checkpoints/libero_fast3x/config.json ]]; then
    local CUR_NL
    CUR_NL="$(python3 -I -c "import json; print(json.load(open('checkpoints/libero_fast3x/config.json'))['text_config']['num_hidden_layers'])" 2>/dev/null || echo 0)"
    if [[ "$CUR_NL" == "9" ]]; then
      NEED_PROMOTE="0"
    fi
  fi

  if [[ "$NEED_PROMOTE" == "1" ]]; then
    if [[ ! -f checkpoints/libero_fast3x_asym_s1/config.json ]]; then
      local INIT_FLAG=()
      if [[ -f checkpoints/libero_fast2x_s1/config.json ]]; then
        INIT_FLAG=(--init-weights checkpoints/libero_fast2x_s1)
      fi
      RUN_GPU=b200 run 120m distill_libero_3x_asym_s1 python -m pi05_train.train_distill \
        --mode student --arch-preset fast3x_asym --model checkpoints/pi05_libero_vllm "${INIT_FLAG[@]}" \
        --ffn-keep "$FFN_KEEP" --ffn-ls --tokens asym192 --merge-vit 3 --prop both --skip 2 \
        --kv-weight 0.15 --tok-weight 0.15 --meanflow-weight 0.35 --energy-weight 0.05 \
        --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
        --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
        --max-minutes 80 --eval-every 2000 \
        --out results/train/libero_fast3x_asym_s1 --export checkpoints/libero_fast3x_asym_s1
    fi
    [[ -f checkpoints/libero_fast3x_asym_s1/config.json ]] || return 1

    if [[ ! -f checkpoints/libero_fast3x_asym_s1_aug/config.json ]]; then
      RUN_GPU=b200 run 70m distill_libero_3x_asym_s1_aug python -m pi05_train.train_distill \
        --mode student --arch-preset fast3x_asym --model checkpoints/pi05_libero_vllm \
        --init-weights checkpoints/libero_fast3x_asym_s1 \
        --targets online --augment 0.65 --augment-mode multi_cam \
        --tokens asym192 --merge-vit 3 --prop both --skip 2 \
        --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 3.5e-5 --batch 32 --samples 4 --points 3 \
        --train data/libero_train --dev data/libero_frames.npz \
        --max-minutes 40 --eval-every 1500 \
        --out results/train/libero_fast3x_asym_s1_aug --export checkpoints/libero_fast3x_asym_s1_aug
    fi
    [[ -f checkpoints/libero_fast3x_asym_s1_aug/config.json ]] || return 1

    if [[ ! -f checkpoints/libero_fast3x_asym_s1_wise/config.json ]]; then
      RUN_GPU=cpu run 15m wise_merge_libero_3x_asym env CUDA_VISIBLE_DEVICES= python - <<'PY'
from pi05_train.distill import export_checkpoint
from pi05_train.model import Pi05Torch

s1 = Pi05Torch("checkpoints/libero_fast3x_asym_s1", device="cpu")
aug = Pi05Torch("checkpoints/libero_fast3x_asym_s1_aug", device="cpu")
assert set(s1.w.keys()) == set(aug.w.keys()), "key mismatch between asym s1 and s1_aug"
merged = {}
for k, vc in s1.w.items():
    va = aug.w[k]
    if k.startswith(("vision_tower.", "multi_modal_projector.")):
        alpha = 0.85
    elif k == "prefix_lm.embed_tokens.weight":
        alpha = 0.0
    else:
        alpha = 0.35
    merged[k] = ((1.0 - alpha) * vc.float() + alpha * va.float()).to(vc.dtype)
note = dict(aug.cfg.get("distilled") or {})
note["wise_merge"] = {"clean_src": "checkpoints/libero_fast3x_asym_s1", "aug_src": "checkpoints/libero_fast3x_asym_s1_aug",
                      "alpha_vision": 0.85, "alpha_text_expert": 0.35}
export_checkpoint("checkpoints/libero_fast3x_asym_s1_aug", merged, aug.cfg, "checkpoints/libero_fast3x_asym_s1_wise", note)
print("Exported checkpoints/libero_fast3x_asym_s1_wise")
PY
    fi
    [[ -f checkpoints/libero_fast3x_asym_s1_wise/config.json ]] || return 1

    if [[ ! -f checkpoints/libero_fast3x_asym_s2a/config.json ]]; then
      RUN_GPU=b200 run 35m qat_libero_3x_asym_s2a python -m pi05_train.train_distill \
        --mode student --arch-preset fast3x_asym --model checkpoints/pi05_libero_vllm \
        --init-weights checkpoints/libero_fast3x_asym_s1_wise --qat-recipe q1v_p2 \
        --targets online --augment 0.25 --augment-mode multi_cam \
        --tokens asym192 --merge-vit 3 --prop both --skip 2 \
        --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
        --train data/libero_train --dev data/libero_frames.npz \
        --max-minutes 15 --eval-every 400 \
        --out results/train/libero_fast3x_asym_s2a --export checkpoints/libero_fast3x_asym_s2a
    fi
    [[ -f checkpoints/libero_fast3x_asym_s2a/config.json ]] || return 1

    if [[ ! -f checkpoints/libero_fast3x_asym/config.json ]]; then
      RUN_GPU=b200 run 45m qat_libero_3x_asym_s2 python -m pi05_train.train_distill \
        --mode student --arch-preset fast3x_asym --model checkpoints/pi05_libero_vllm \
        --init-weights checkpoints/libero_fast3x_asym_s2a --qat-recipe q1v_p2 --freeze-vision \
        --tokens asym192 --merge-vit 3 --prop both --skip 2 \
        --kv-weight 0.05 --tok-weight 0.0 --meanflow-weight 0.50 --energy-weight 0.05 \
        --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
        --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
        --max-minutes 25 --eval-every 500 \
        --out results/train/libero_fast3x_asym --export checkpoints/libero_fast3x_asym
    fi
    [[ -f checkpoints/libero_fast3x_asym/config.json ]] || return 1

    RUN_GPU=cpu run 5m promote_libero_3x_asym bash -c '
      set -euo pipefail
      if [[ -d checkpoints/libero_fast3x && ! -d checkpoints/libero_fast3x_pool2_bak ]]; then
        mv checkpoints/libero_fast3x checkpoints/libero_fast3x_pool2_bak
      else
        rm -rf checkpoints/libero_fast3x
      fi
      cp -a checkpoints/libero_fast3x_asym checkpoints/libero_fast3x
      rm -f results/quant/q1v_p2_libero_fast3x.* results/quant/q4a8_p2_libero_fast3x.* results/quant/q4i8_libero_fast3x.*
      rm -rf results/train/libero_fast3x_h results/train/libero_fast3x_h_fp8 results/train/libero_fast3x_h_orin \
             results/train/libero_fast3x_h_p2 results/train/libero_fast3x_h_fp8_p2 results/train/libero_fast3x_h_orin_p2
      rm -f results/fast3x/selected_head.json results/fast3x/smoke_asym_*.json results/fast3x/smoke_orin.json \
            results/fast3x/edge_bench_*.json results/fast3x/roofline_fast3x.json \
            results/fast3x/ni_clean_1000.json results/fast3x/ni_perturbed_480.json
      echo "Promoted checkpoints/libero_fast3x_asym (9L/12L asym192) -> checkpoints/libero_fast3x"
    '
  fi

  _detect_libero_arch

  if [[ ! -f results/quant/q1v_p2_libero_fast3x.json || ! -f results/quant/q4a8_p2_libero_fast3x.json || ! -f results/quant/q4i8_libero_fast3x.json ]]; then
    RUN_GPU=rtx run 45m calib_libero_3x_asym python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/libero_fast3x --source libero --data data/libero_frames.npz --calib-trials 0,2 \
      --calib-lossy distilled --recipes q1v_p2,q4a8_p2,q4i8 --suffix _libero_fast3x \
      --out results/fast3x/calib_libero.json
  fi
  [[ -f results/quant/q1v_p2_libero_fast3x.json && -f results/quant/q4a8_p2_libero_fast3x.json && -f results/quant/q4i8_libero_fast3x.json ]] || return 1

  local HEAD_COMMON=(--model checkpoints/libero_fast3x --cache-model checkpoints/pi05_libero_vllm
    --learn-grid --per-dim-noise --hidden 384 --heads 6 --blocks 1 --energy-weight 0.05
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/libero_fast3x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_asym_fp8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q1v_p2_libero_fast3x --out results/train/libero_fast3x_h_fp8
  fi
  if [[ ! -f results/train/libero_fast3x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_asym_q4a8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q4a8_p2_libero_fast3x --out results/train/libero_fast3x_h
  fi
  if [[ ! -f results/train/libero_fast3x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_asym_orin python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 1 --weights q4i8_libero_fast3x --out results/train/libero_fast3x_h_orin
  fi
  if [[ ! -f results/train/libero_fast3x_h_fp8_p2/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_libero_3x_asym_fp8_p2 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --passes 2 --weights q1v_p2_libero_fast3x --out results/train/libero_fast3x_h_fp8_p2
  fi
  wait_bg
  [[ -f results/train/libero_fast3x_h_fp8/head.pt && -f results/train/libero_fast3x_h/head.pt && -f results/train/libero_fast3x_h_orin/head.pt && -f results/train/libero_fast3x_h_fp8_p2/head.pt ]] || return 1

  local FP8_P1_SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=libero_fast3x_h_fp8,head_dtype=bf16"
  local FP8_P2_SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=libero_fast3x_h_fp8_p2,head_dtype=bf16"

  local ACTIVE_PASSES=1
  local ACTIVE_SPEC="$FP8_P1_SPEC"
  if [[ ! -f results/fast3x/smoke_asym_p1.json ]]; then
    _run_smoke_for_spec "$FP8_P1_SPEC" "asym_p1" "libero_fast3x_h_fp8"
  fi
  if [[ " ${FAILED_STEPS[*]} " == *" gate_3x_smoke_asym_p1 "* ]] || ! _ni_file_passed results/fast3x/smoke_asym_p1.json; then
    echo "=== 1-pass asym192 missed smoke gate; falling back to 2-pass q1v_p2 head (libero_fast3x_h_fp8_p2)"
    FAILED_STEPS=()
    _run_smoke_for_spec "$FP8_P2_SPEC" "asym_p2" "libero_fast3x_h_fp8_p2"
    if [[ " ${FAILED_STEPS[*]} " == *" gate_3x_smoke_asym_p2 "* ]]; then
      echo "Both 1-pass and 2-pass asym192 q1v_p2 heads failed smoke gate; halting."
      return 1
    fi
    _train_p2_sibling_heads
    ACTIVE_PASSES=2
    ACTIVE_SPEC="$FP8_P2_SPEC"
  fi

  _libero_ni_perturbed_spec "$ACTIVE_SPEC" "3x_asym_p${ACTIVE_PASSES}"
  _libero_ni_clean_spec "$ACTIVE_SPEC" "3x_asym_p${ACTIVE_PASSES}"

  if ! _check_ni_both; then
    if [[ "$ACTIVE_PASSES" == "1" ]]; then
      echo "=== 1-pass asym192 missed full paired NI; archiving p1 NI results and falling back to 2-pass q1v_p2"
      mv -f results/fast3x/ni_clean_1000.json results/fast3x/ni_clean_1000_asym_p1_fail.json 2>/dev/null || true
      mv -f results/fast3x/ni_perturbed_480.json results/fast3x/ni_perturbed_480_asym_p1_fail.json 2>/dev/null || true
      _train_p2_sibling_heads
      ACTIVE_PASSES=2
      ACTIVE_SPEC="$FP8_P2_SPEC"
      _libero_ni_perturbed_spec "$ACTIVE_SPEC" "3x_asym_p2"
      _libero_ni_clean_spec "$ACTIVE_SPEC" "3x_asym_p2"
      if ! _check_ni_both; then
        echo "Both 1-pass and 2-pass asym192 q1v_p2 failed paired NI; halting certification."
        return 1
      fi
    else
      echo "2-pass asym192 q1v_p2 failed paired NI; halting certification."
      return 1
    fi
  fi

  if [[ "$ACTIVE_PASSES" == "1" ]]; then
    _write_selected_head 1 "libero_fast3x_h_fp8" "libero_fast3x_h" "libero_fast3x_h_orin" "tier_b_asym192_q1v_p2_1pass"
  else
    _write_selected_head 2 "libero_fast3x_h_fp8_p2" "libero_fast3x_h_p2" "libero_fast3x_h_orin_p2" "tier_b_asym192_q1v_p2_2pass"
  fi
}

run_libero_certify() {
  _detect_libero_arch

  local ALREADY_CERTIFIED="0"
  if _check_ni_both && [[ -f results/fast3x/selected_head.json ]]; then
    if python3 -I -c "import json, sys; d=json.load(open('results/fast3x/selected_head.json')); sys.exit(0 if d.get('primary_recipe') == 'q1v_p2' else 1)" 2>/dev/null; then
      ALREADY_CERTIFIED="1"
    fi
  fi

  if [[ "$ALREADY_CERTIFIED" == "0" ]]; then
    if [[ "$TOK" == "pool2" && ! -f results/fast3x/ni_clean_1000_pool2_fp8_fail.json && ! -f results/fast3x/ni_perturbed_480_pool2_fp8_fail.json ]]; then
      echo "=== Tier A: Testing already-trained 8L/10L pool2 q1v_p2 + libero_fast3x_h_fp8 (1-pass) on LIBERO-10 paired NI ==="
      if [[ -f results/fast3x/ni_clean_1000.json ]] && ! _ni_file_passed results/fast3x/ni_clean_1000.json; then
        mv -f results/fast3x/ni_clean_1000.json results/fast3x/ni_clean_1000_p2_q4a8_fail.json
      fi
      if [[ -f results/fast3x/ni_perturbed_480.json ]] && ! _ni_file_passed results/fast3x/ni_perturbed_480.json; then
        mv -f results/fast3x/ni_perturbed_480.json results/fast3x/ni_perturbed_480_p2_q4a8_fail.json
      fi
      local TIER_A_SPEC="tokens=pool2,merge=vit:2,prop=both,weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=libero_fast3x_h_fp8,head_dtype=bf16"
      _libero_ni_perturbed_spec "$TIER_A_SPEC" "3x_tA_fp8"
      _libero_ni_clean_spec "$TIER_A_SPEC" "3x_tA_fp8"
      if _check_ni_both; then
        echo "=== Tier A PASSED BOTH 1,000 clean and 480 perturbed LIBERO-10 paired NI at 8L/10L pool2 q1v_p2 (1-pass)!"
        _write_selected_head 1 "libero_fast3x_h_fp8" "libero_fast3x_h" "libero_fast3x_h_orin" "tier_a_pool2_q1v_p2_1pass"
      else
        echo "=== Tier A (8L/10L pool2 q1v_p2) missed paired NI; archiving results and advancing automatically to Tier B (9L/12L asym192)"
        mv -f results/fast3x/ni_clean_1000.json results/fast3x/ni_clean_1000_pool2_fp8_fail.json 2>/dev/null || true
        mv -f results/fast3x/ni_perturbed_480.json results/fast3x/ni_perturbed_480_pool2_fp8_fail.json 2>/dev/null || true
        _run_tier_b_asym_train_and_certify || return 1
      fi
    else
      _run_tier_b_asym_train_and_certify || return 1
    fi
  fi

  _detect_libero_arch
  local PASSES HEAD_Q4 HEAD_FP8 HEAD_ORIN
  PASSES="$(python3 -I -c "import json; print(json.load(open('results/fast3x/selected_head.json'))['passes'])")"
  HEAD_Q4="$(python3 -I -c "import json; d=json.load(open('results/fast3x/selected_head.json')); print(d.get('head_q4', d['head']))")"
  HEAD_FP8="$(python3 -I -c "import json; print(json.load(open('results/fast3x/selected_head.json'))['head_fp8'])")"
  HEAD_ORIN="$(python3 -I -c "import json; print(json.load(open('results/fast3x/selected_head.json'))['head_orin'])")"

  local FP8_BEST_SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=best,depth=skip:2,head=${HEAD_FP8},head_dtype=bf16"
  local FP8_TRITON_SPEC="${BASE_LEVERS},weights=q1v_p2_libero_fast3x,kernels=triton,depth=skip:2,head=${HEAD_FP8},head_dtype=bf16"
  local Q4_SPEC="${BASE_LEVERS},weights=q4a8_p2_libero_fast3x,kernels=triton,depth=skip:2,head=${HEAD_Q4},head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q4i8_libero_fast3x,kernels=triton,depth=skip:2,head=${HEAD_ORIN},head_dtype=bf16"

  # Closed-loop sanity verification for SM87 Jetson AGX Orin W4A8-INT8 deployment preset.
  if [[ ! -f results/fast3x/smoke_orin.json ]]; then
    _run_smoke_for_spec "$ORIN_SPEC" "orin" "$HEAD_ORIN" || true
  fi

  RUN_GPU=rtx run_bg 35m bench_3x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$FP8_BEST_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/edge_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/edge_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/edge_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 30m bench_3x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$FP8_TRITON_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/edge_bench_l40s_fp8.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/edge_bench_l40s.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/edge_bench_l40s_orin.json
  "
  RUN_GPU=l4 run_bg 40m bench_3x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$FP8_TRITON_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/edge_bench_l4_fp8.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/edge_bench_l4.json
    python bench/edge_bench.py --model checkpoints/libero_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast3x/edge_bench_l4_orin.json
  "
  wait_bg

  RUN_GPU=cpu run 10m roofline_3x env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
    --model checkpoints/libero_fast3x --head "results/train/${HEAD_FP8}/head.pt" \
    --lane-prefix fast3x --recipe q1v_p2,q4a8_p2,q4i8 \
    --passes "$PASSES" --merge-vit "$MERGE_VIT" --img-tokens "$IMG_TOKENS" --skip 2 \
    --measured-edge fast3x-q1v_p2:rtx=results/fast3x/edge_bench_rtx_fp8.json \
    --measured-edge fast3x-q1v_p2:l40s=results/fast3x/edge_bench_l40s_fp8.json \
    --measured-edge fast3x-q1v_p2:l4=results/fast3x/edge_bench_l4_fp8.json \
    --measured-edge fast3x-q4a8_p2:rtx=results/fast3x/edge_bench_rtx.json \
    --measured-edge fast3x-q4a8_p2:l40s=results/fast3x/edge_bench_l40s.json \
    --measured-edge fast3x-q4a8_p2:l4=results/fast3x/edge_bench_l4.json \
    --measured-edge fast3x-q4i8:rtx=results/fast3x/edge_bench_rtx_orin.json \
    --measured-edge fast3x-q4i8:l40s=results/fast3x/edge_bench_l40s_orin.json \
    --measured-edge fast3x-q4i8:l4=results/fast3x/edge_bench_l4_orin.json \
    --out results/fast3x/roofline_fast3x.json

  RUN_GPU=cpu run 5m gate_3x_5gpu python3 -I - <<'PY'
import json, pathlib, sys
def read_ms(path, key):
    d = json.loads(pathlib.Path(path).read_text())
    return float(d.get(key, d.get('gpu_ms', d.get('wall_ms')))['p50'])
rtx_ms = read_ms('results/fast3x/edge_bench_rtx_fp8.json', 'gpu_ms')
l40s_ms = read_ms('results/fast3x/edge_bench_l40s_fp8.json', 'paced_ms')
l4_ms = read_ms('results/fast3x/edge_bench_l4_fp8.json', 'paced_ms')
work = json.loads(pathlib.Path('results/fast3x/roofline_fast3x.json').read_text())['work']
thor_rng = work['fast3x-q1v_p2']['estimate_ms']['thor']
thor_mid = round(0.5 * (thor_rng[0] + thor_rng[1]), 2)
orin_rng = work['fast3x-q4i8']['estimate_ms']['orin']
orin_mid = round(0.5 * (orin_rng[0] + orin_rng[1]), 2)
checks = [
    ('rtx', rtx_ms, 8.19, 2.73, 'q1v_p2'),
    ('l40s', l40s_ms, 14.02, 4.67, 'q1v_p2'),
    ('l4', l4_ms, 36.04, 12.01, 'q1v_p2'),
    ('thor', thor_mid, 32.60, 10.87, 'q1v_p2'),
    ('orin', orin_mid, 185.00, 61.67, 'q4i8'),
]
ok = True
for dk, ms, base, lim, rec in checks:
    sp = base / ms
    pass_i = (ms <= lim) and (sp >= 3.0)
    ok = ok and pass_i
    print(f"5-GPU gate [{dk:4s} {rec:6s}]: {ms:6.2f} ms ({sp:5.2f}x vs {base:.2f} ms, target <= {lim:.2f} ms) -> {'PASS' if pass_i else 'FAIL'}")
if not ok:
    sys.exit(1)
PY
}

droid_train() {
  _detect_libero_arch
  local DTR="data/droid_train"
  local DTC="data/teacher_cache/s8"
  if [[ -f data/teacher_cache/s8_t2/meta.json && -d data/droid_train2 ]]; then
    DTR+=",data/droid_train2"
    DTC+=",data/teacher_cache/s8_t2"
  fi
  if [[ ! -f checkpoints/droid_fast3x_s1/config.json ]]; then
    local INIT_FLAG=()
    if [[ -f checkpoints/droid_fast2x_s1/config.json ]]; then
      INIT_FLAG=(--init-weights checkpoints/droid_fast2x_s1)
    fi
    RUN_GPU=b200 run 140m distill_droid_3x_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm "${INIT_FLAG[@]}" \
      --ffn-keep "$FFN_KEEP" --ffn-ls --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.15 --tok-weight 0.15 --meanflow-weight 0.35 --energy-weight 0.05 \
      --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 85 --eval-every 2000 \
      --out results/train/droid_fast3x_s1 --export checkpoints/droid_fast3x_s1
  fi
  [[ -f checkpoints/droid_fast3x_s1/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_fast3x_s1_aug/config.json ]]; then
    RUN_GPU=b200 run 70m distill_droid_3x_s1_aug python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_fast3x_s1 \
      --targets online --augment 0.55 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 3.5e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 40 --eval-every 1500 \
      --out results/train/droid_fast3x_s1_aug --export checkpoints/droid_fast3x_s1_aug
  fi
  [[ -f checkpoints/droid_fast3x_s1_aug/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_fast3x_s1_wise/config.json ]]; then
    RUN_GPU=cpu run 15m wise_merge_droid_3x env CUDA_VISIBLE_DEVICES= python - <<'PY'
from pi05_train.distill import export_checkpoint
from pi05_train.model import Pi05Torch

s1 = Pi05Torch("checkpoints/droid_fast3x_s1", device="cpu")
aug = Pi05Torch("checkpoints/droid_fast3x_s1_aug", device="cpu")
assert set(s1.w.keys()) == set(aug.w.keys())
merged = {}
for k, vc in s1.w.items():
    va = aug.w[k]
    if k.startswith(("vision_tower.", "multi_modal_projector.")):
        alpha = 0.85
    elif k == "prefix_lm.embed_tokens.weight":
        alpha = 0.0
    else:
        alpha = 0.35
    merged[k] = ((1.0 - alpha) * vc.float() + alpha * va.float()).to(vc.dtype)
note = dict(aug.cfg.get("distilled") or {})
note["wise_merge"] = {"clean_src": "checkpoints/droid_fast3x_s1", "aug_src": "checkpoints/droid_fast3x_s1_aug",
                      "alpha_vision": 0.85, "alpha_text_expert": 0.35}
export_checkpoint("checkpoints/droid_fast3x_s1_aug", merged, aug.cfg, "checkpoints/droid_fast3x_s1_wise", note)
print("Exported checkpoints/droid_fast3x_s1_wise")
PY
  fi
  [[ -f checkpoints/droid_fast3x_s1_wise/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_fast3x_s2a/config.json ]]; then
    RUN_GPU=b200 run 35m qat_droid_3x_s2a python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_fast3x_s1_wise --qat-recipe q1v_p2 \
      --targets online --augment 0.25 --augment-mode multi_cam \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 15 --eval-every 400 \
      --out results/train/droid_fast3x_s2a --export checkpoints/droid_fast3x_s2a
  fi
  [[ -f checkpoints/droid_fast3x_s2a/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_fast3x/config.json ]]; then
    RUN_GPU=b200 run 45m qat_droid_3x_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_fast3x_s2a --qat-recipe q1v_p2 --freeze-vision \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.0 --meanflow-weight 0.50 --energy-weight 0.05 \
      --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 25 --eval-every 500 \
      --out results/train/droid_fast3x --export checkpoints/droid_fast3x
  fi
  [[ -f checkpoints/droid_fast3x/config.json ]] || return 1
}

droid_calib_heads() {
  _detect_libero_arch
  local DTR="data/droid_train"
  local DTC="data/teacher_cache/s8"
  if [[ -f data/teacher_cache/s8_t2/meta.json && -d data/droid_train2 ]]; then
    DTR+=",data/droid_train2"
    DTC+=",data/teacher_cache/s8_t2"
  fi
  local PASSES=1
  if [[ -f results/fast3x/selected_head.json ]]; then
    PASSES="$(python3 -I -c "import json; print(json.load(open('results/fast3x/selected_head.json'))['passes'])")"
  fi
  if [[ ! -f results/quant/q1v_p2_droid_fast3x.json || ! -f results/quant/q4a8_p2_droid_fast3x.json || ! -f results/quant/q4i8_droid_fast3x.json ]]; then
    RUN_GPU=rtx run 45m calib_droid_3x python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/droid_fast3x --source droid --data data/droid101_dev.npz \
      --calib-lossy distilled --recipes q1v_p2,q4a8_p2,q4i8 --suffix _droid_fast3x \
      --out results/fast3x/calib_droid.json
  fi
  [[ -f results/quant/q1v_p2_droid_fast3x.json && -f results/quant/q4a8_p2_droid_fast3x.json && -f results/quant/q4i8_droid_fast3x.json ]] || return 1

  local HEAD_COMMON=(--model checkpoints/droid_fast3x --cache-model checkpoints/pi05_droid_vllm
    --passes "$PASSES" --learn-grid --per-dim-noise --hidden 384 --heads 6 --blocks 1 --energy-weight 0.05
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/droid_fast3x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_3x_q4a8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4a8_p2_droid_fast3x --out results/train/droid_fast3x_h
  fi
  if [[ ! -f results/train/droid_fast3x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_3x_fp8 python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q1v_p2_droid_fast3x --out results/train/droid_fast3x_h_fp8
  fi
  if [[ ! -f results/train/droid_fast3x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 120m head_droid_3x_orin python -m pi05_train.train_sampler "${HEAD_COMMON[@]}" \
      --weights q4i8_droid_fast3x --out results/train/droid_fast3x_h_orin
  fi
  wait_bg
  [[ -f results/train/droid_fast3x_h/head.pt && -f results/train/droid_fast3x_h_fp8/head.pt && -f results/train/droid_fast3x_h_orin/head.pt ]] || return 1
}

run_droid() {
  _detect_libero_arch
  bootstrap_droid
  droid_train || return 1
  droid_calib_heads || return 1
  local FP8_BEST_SPEC="${BASE_LEVERS},weights=q1v_p2_droid_fast3x,kernels=best,depth=skip:2,head=droid_fast3x_h_fp8,head_dtype=bf16"
  local FP8_TRITON_SPEC="${BASE_LEVERS},weights=q1v_p2_droid_fast3x,kernels=triton,depth=skip:2,head=droid_fast3x_h_fp8,head_dtype=bf16"
  local Q4_SPEC="${BASE_LEVERS},weights=q4a8_p2_droid_fast3x,kernels=triton,depth=skip:2,head=droid_fast3x_h,head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q4i8_droid_fast3x,kernels=triton,depth=skip:2,head=droid_fast3x_h_orin,head_dtype=bf16"

  RUN_GPU=rtx run_bg 35m bench_droid_3x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$FP8_BEST_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/droid_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast3x/droid_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/droid_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 35m bench_droid_3x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$FP8_TRITON_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/droid_bench_l40s_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast3x/droid_bench_l40s.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/droid_bench_l40s_orin.json
  "
  RUN_GPU=l4 run_bg 35m bench_droid_3x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$FP8_TRITON_SPEC' \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast3x/droid_bench_l4_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$Q4_SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/droid_bench_l4.json
    python bench/edge_bench.py --model checkpoints/droid_fast3x --lossy '$ORIN_SPEC' \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast3x/droid_bench_l4_orin.json
  "
  if [[ -f data/droid101_test9.npz && -d results/r1_test9 ]]; then
    RUN_GPU=rtx run_bg 60m r1_test9_droid_3x python scripts/r1_sample.py --engine edge \
      --model checkpoints/droid_fast3x --data data/droid101_test9.npz \
      --configs "$FP8_BEST_SPEC;$Q4_SPEC;$ORIN_SPEC" --out-dir results/fast3x/r1_test9_droid
  fi
  wait_bg
  if [[ -d results/fast3x/r1_test9_droid && -d results/r1_test9 ]]; then
    RUN_GPU=cpu run 30m score_r1_test9_droid_3x env R1_REF_DIR=results/r1_test9 \
      bash bench/score_r1_dir.sh results/fast3x/r1_test9_droid
  fi
}

case "$STAGE" in
  proto_export)        proto_export ;;
  tune_small_m)        tune_small_m ;;
  preflight)           run_preflight ;;
  libero_train)        run_libero_train ;;
  libero_certify)      run_libero_certify ;;
  libero_ni_clean)     libero_ni_clean ;;
  libero_ni_perturbed) libero_ni_perturbed ;;
  droid_train)         droid_train ;;
  droid_calib_heads)   droid_calib_heads ;;
  droid)               run_droid ;;
  all)
    run_preflight && run_libero_train && run_libero_certify && run_droid
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2 ;;
esac

RUN_GPU=cpu run 5m scorecard_3x python3 -I scripts/run_phase2_program.py --stage scorecard
finish "fast3x_${STAGE}"
