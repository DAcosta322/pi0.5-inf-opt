#!/usr/bin/env bash
# Reproducible Phase-3 (`fast5x` + `droid-r1-2x`) Modal detached job driver.
#
# Runs inside Modal's non-preemptible CPU orchestrator (scripts/modal_app.py) via:
#   scripts/modal_jobs.sh submit fast5x_preflight bash bench/fast5x_job.sh preflight
#   scripts/modal_jobs.sh submit fast5x_all       bash bench/fast5x_job.sh all
#
# Deliverables:
#   A. `libero-5x*` & `droid-5x*`: 7L/11L FFN=6144 `tokens=asym192,merge=vit:3,prop=both`,
#      pinned in-graph 2-camera resize + event wait, euler1 Greedy Tower-Aware Model Soup, Hadamard + TreeWY64 QAT,
#      blockwise-GPTQ `q1v_p3` / `q4a8_p3` / `q4i8_p3`, and `blocks=0` / `blocks=1` 1-pass MeanFlow heads.
#      Targets >=4.5x across all 5 GPU classes while passing BOTH 1,000 clean and 480 perturbed
#      LIBERO-10 paired non-inferiority (<=2.0 pt margin; automatic `fast5x_8l_asym` 8L/11L backup if 7L misses NI).
#   B. `droid-r1-2x*`: hardware-selected `14l_p2` (14L/15L FFN=8192 `tokens=asym192,merge=vit:3,prop=both,depth=skip:2`,
#      2-pass, warm-started from `checkpoints/a14_s2`), trained on 535 DROID shards (215 existing + 320 newly fetched
#      non-gate shards) with R1 seed-std whitening, `r1_perturb` augmentation, euler2 Greedy Model Soup, Hadamard +
#      TreeWY64 QAT, blockwise-GPTQ, and dev-calibrated SamplerHeads. Targets >=2.0x across all 5 GPUs + strong/passing
#      held-out `test9` R1 quality.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export LIBERO_EGL_VENDOR=Mesa

STAGE="${1:-all}"
SHARDS_CLEAN="${FAST5X_CLEAN_SHARDS:-8}"
ARCH_PRESET="fast5x_asym"
ARCH_TAG="7L/11L"
TOK="asym192"
IMG_TOKENS=192
MERGE_VIT=3
FFN_KEEP=6144
BASE_LEVERS="tokens=${TOK},merge=vit:${MERGE_VIT},prop=both"

mkdir -p results/logs results/train results/quant results/fast5x results/profiles checkpoints
LOG=results/logs
TAIL_LINES=25
. bench/job_common.sh

_ni_file_passed() {
  local P="$1"
  [[ -f "$P" ]] && python3 -I -c "import json, sys; sys.exit(0 if json.load(open('$P')).get('pass') is True else 1)" 2>/dev/null
}

_detect_libero_5x_arch() {
  if [[ -f checkpoints/libero_fast5x/config.json ]]; then
    local META
    META="$(python3 -I - <<'PY'
import json
c = json.load(open('checkpoints/libero_fast5x/config.json'))
nl = int(c.get('text_config', {}).get('num_hidden_layers', 7))
nv = int(c.get('vision_config', {}).get('num_hidden_layers', 11))
ffn = int(c.get('text_config', {}).get('intermediate_size', 6144))
dist = c.get('distilled') or {}
tok = dist.get('tokens') or 'asym192'
mv = dist.get('merge_vit', 3 if tok == 'asym192' else 2)
img_tok = 192 if tok == 'asym192' else 128
preset = dist.get('arch_preset')
if not preset or preset == 'none':
    if tok == 'asym192':
        preset = 'fast5x_8l_asym' if nl == 8 else 'fast5x_asym'
    else:
        preset = 'fast5x_8l' if nl == 8 else 'fast5x'
print(f"{preset} {nl}L/{nv}L {tok} {img_tok} {mv} {ffn}")
PY
)"
    read -r ARCH_PRESET ARCH_TAG TOK IMG_TOKENS MERGE_VIT FFN_KEEP <<< "$META"
    BASE_LEVERS="tokens=${TOK},merge=vit:${MERGE_VIT},prop=both"
  fi
}

_droid_train_dirs() {
  local DTR="data/droid_train"
  local DTC="data/teacher_cache/s8"
  if [[ -f data/teacher_cache/s8_t2/meta.json && -d data/droid_train2 ]]; then
    DTR+=",data/droid_train2"
    DTC+=",data/teacher_cache/s8_t2"
  fi
  for suf in a b c d; do
    if [[ -f "data/teacher_cache/s8_t3${suf}/meta.json" && -d "data/droid_train3${suf}" ]]; then
      if python3 -I -c "import json,sys; sys.exit(0 if json.load(open('data/teacher_cache/s8_t3${suf}/meta.json')).get('complete') else 1)" 2>/dev/null; then
        DTR+=",data/droid_train3${suf}"
        DTC+=",data/teacher_cache/s8_t3${suf}"
      fi
    fi
  done
  printf '%s|%s\n' "$DTR" "$DTC"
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

# ============================================================================== Stage 1: Preflight & 5-GPU Gate

proto_export_5x() {
  if [[ ! -f checkpoints/fast5x_proto/config.json || ! -f results/quant/q1v_p2_fast5x_proto.json || ! -f results/quant/q4a8_p3_rtn_fast5x_proto.json || ! -f results/quant/q4i8_p3_rtn_fast5x_proto.json || ! -f checkpoints/droid_r1_protokv18/config.json || ! -f results/quant/q4i8_p3_rtn_droid_r1_protokv18.json || ! -f checkpoints/droid_r1_proto14l/config.json || ! -f results/quant/q4i8_p3_rtn_droid_r1_proto14l.json ]]; then
    RUN_GPU=rtx run 45m proto_5x_export bash -c "
      set -euo pipefail
      python - <<'PY'
import pathlib, torch
from pi05_train.distill import export_checkpoint, parse_keep, prune_ffn, student_config, student_weights
from pi05_train.model import Pi05Torch
from pi05_train.train_distill import (
    DROID_R1_2X_14L_KEEP_TEXT,
    DROID_R1_2X_14L_KEEP_VIT,
    DROID_R1_2X_KEEP_TEXT,
    DROID_R1_2X_KEEP_VIT,
    DROID_R1_2X_KV_ONLY,
    FAST5X_KEEP_TEXT,
    FAST5X_KEEP_VIT,
)

if not pathlib.Path('checkpoints/fast5x_proto/config.json').exists():
    src = 'checkpoints/pi05_libero_vllm'
    m = Pi05Torch(src, device='cpu')
    kt = parse_keep(FAST5X_KEEP_TEXT, m.L)
    kv = parse_keep(FAST5X_KEEP_VIT, m.VL)
    sw = student_weights(m.w, kt, kv)
    sw = prune_ffn(sw, {j: torch.arange(6144) for j in range(len(kt))})
    note = {'mode': 'student', 'teacher': src, 'tokens': 'hier128', 'merge_vit': 2, 'prop': 'both',
            'skip': 2, 'ffn_keep': 6144, 'levers': 'tokens=hier128,merge=vit:2,prop=both,depth=skip:2'}
    cfg = student_config(m.cfg, kt, kv, note)
    cfg['text_config']['intermediate_size'] = 6144
    export_checkpoint(src, sw, cfg, 'checkpoints/fast5x_proto', note)
    print('Exported checkpoints/fast5x_proto (7L/10L FFN=6144 hier128)')
    del m, sw

src_d = 'checkpoints/a14_s2' if pathlib.Path('checkpoints/a14_s2/config.json').exists() else 'checkpoints/pi05_droid_vllm'
md = None
if not pathlib.Path('checkpoints/droid_r1_protokv18/config.json').exists():
    md = Pi05Torch(src_d, device='cpu')
    kt = parse_keep(DROID_R1_2X_KEEP_TEXT, md.L)
    kv = parse_keep(DROID_R1_2X_KEEP_VIT, md.VL)
    sw = student_weights(md.w, kt, kv)
    note = {
        'mode': 'student', 'teacher': 'checkpoints/pi05_droid_vllm',
        'tokens': 'asym192', 'merge_vit': 4, 'prop': 'both',
        'skip': 0, 'kv_only': DROID_R1_2X_KV_ONLY,
        'levers': f'tokens=asym192,merge=vit:4,prop=both,depth=kv:{DROID_R1_2X_KV_ONLY}',
    }
    cfg = student_config(md.cfg, kt, kv, note)
    export_checkpoint(src_d, sw, cfg, 'checkpoints/droid_r1_protokv18', note)
    print(f'Exported checkpoints/droid_r1_protokv18 (18L/16L full-FFN=16384 asym192 kv:{DROID_R1_2X_KV_ONLY})')
    del sw

if not pathlib.Path('checkpoints/droid_r1_proto14l/config.json').exists():
    if md is None:
        md = Pi05Torch(src_d, device='cpu')
    kt = parse_keep(DROID_R1_2X_14L_KEEP_TEXT, md.L)
    kv = parse_keep(DROID_R1_2X_14L_KEEP_VIT, md.VL)
    sw = student_weights(md.w, kt, kv)
    sw = prune_ffn(sw, {j: torch.arange(8192) for j in range(len(kt))})
    note = {
        'mode': 'student', 'teacher': 'checkpoints/pi05_droid_vllm',
        'tokens': 'asym192', 'merge_vit': 3, 'prop': 'both',
        'skip': 2, 'ffn_keep': 8192,
        'levers': 'tokens=asym192,merge=vit:3,prop=both,depth=skip:2',
    }
    cfg = student_config(md.cfg, kt, kv, note)
    cfg['text_config']['intermediate_size'] = 8192
    export_checkpoint(src_d, sw, cfg, 'checkpoints/droid_r1_proto14l', note)
    print('Exported checkpoints/droid_r1_proto14l (14L/15L FFN=8192 asym192 skip:2)')
PY
      if [[ ! -f results/quant/q4i8_p3_rtn_fast5x_proto.json ]]; then
        python scripts/calibrate_quant.py --engine torch \
          --model checkpoints/fast5x_proto --source libero --data data/libero_frames.npz \
          --frames 12 --perturbed 0 --noises 1 --calib-lossy distilled \
          --recipes q1v_p2,q4a8_p3_rtn,q4i8_p3_rtn --suffix _fast5x_proto --out results/fast5x/calib_proto5x.json
      fi
      if [[ ! -f results/quant/q4i8_p3_rtn_droid_r1_protokv18.json ]]; then
        python scripts/calibrate_quant.py --engine torch \
          --model checkpoints/droid_r1_protokv18 --source droid --data data/droid101_dev.npz \
          --frames 12 --perturbed 0 --noises 1 --calib-lossy distilled \
          --recipes q1v_p2,q4a8_p3_rtn,q4i8_p3_rtn --suffix _droid_r1_protokv18 --out results/fast5x/calib_protokv18.json
      fi
      if [[ ! -f results/quant/q4i8_p3_rtn_droid_r1_proto14l.json ]]; then
        python scripts/calibrate_quant.py --engine torch \
          --model checkpoints/droid_r1_proto14l --source droid --data data/droid101_dev.npz \
          --frames 12 --perturbed 0 --noises 1 --calib-lossy distilled \
          --recipes q1v_p2,q4a8_p3_rtn,q4i8_p3_rtn --suffix _droid_r1_proto14l --out results/fast5x/calib_proto14l.json
      fi
    "
  fi
  RUN_GPU=cpu run 5m proto_5x_heads env CUDA_VISIBLE_DEVICES= python - <<'PY'
import json, pathlib, torch
from pi05_train.heads import SamplerHead
from pi05_train.train_sampler import Grid

for ckpt, specs in (
    ('checkpoints/fast5x_proto', (
        ('fast5x_proto_h1_b0', 1, 0, 0),
        ('fast5x_proto_h1_b1', 1, 384, 1),
    )),
    ('checkpoints/droid_r1_protokv18', (
        ('droid_r1_kv18_h2', 2, 384, 1),
        ('droid_r1_kv18_h1', 1, 384, 1),
    )),
    ('checkpoints/droid_r1_proto14l', (
        ('droid_r1_14l_h2', 2, 384, 1),
    )),
):
    cfg = json.load(open(pathlib.Path(ckpt) / 'config.json'))
    w = int(cfg['action_expert_config']['hidden_size'])
    ad = int(cfg['action_dim'])
    hor = int(cfg['action_horizon'])
    for name, passes, hidden, blocks in specs:
        p = pathlib.Path('results/train') / name
        if (p / 'head.pt').exists():
            continue
        p.mkdir(parents=True, exist_ok=True)
        head = SamplerHead(w, ad, hor, hidden=hidden, heads=6, blocks=blocks)
        grid = Grid(passes, 0.5, 1.0, learn=False, per_dim_noise=True, action_dim=ad)
        torch.save({'head': head.state_dict(), 'head_config': head.config, 'grid': grid.describe(),
                    'args': {'passes': passes}, 'step': 0, 'model': ckpt}, p / 'head.pt')
        print(f'Saved dummy {p / "head.pt"} (passes={passes}, blocks={blocks}, hidden={hidden}, {head.num_params():,} params)')
PY
}

tune_phase3_tiles() {
  if [[ -f results/fast5x/tuned_p3_v2.ok ]]; then
    echo "=== Phase-3 v2 Triton tile tuning already complete; skipping"
    return 0
  fi
  _tune_one() {
    local PROF="$1"
    python3 -I - "$PROF" <<'PY'
import json, pathlib, shutil, sys
name = sys.argv[1]
dst = pathlib.Path('results/profiles') / name
src = pathlib.Path('pi05_vllm/_data/profiles') / name
if not dst.exists():
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
elif src.exists():
    d = json.loads(dst.read_text())
    s = json.loads(src.read_text())
    for sec in ('w4a8', 'w4a16', 'int8', 'w4a8_int8'):
        for key in ('32768,2048', '2048,16384'):
            if key in s.get(sec, {}):
                d.setdefault(sec, {})[key] = s[sec][key]
    for sec in ('gemm',):
        for key in ('32768,2048,1', '2048,16384,1', '32768,2048,0', '2048,16384,0'):
            if key in s.get(sec, {}):
                d.setdefault(sec, {})[key] = s[sec][key]
    dst.write_text(json.dumps(d, indent=2) + '\n')
PY
    python bench/tune_edge.py --small-m --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 16384 \
      --merge-into "results/profiles/${PROF}"
    python bench/tune_edge.py --small-m --m-vit 128 --m-prefix 192 --seq-prefix 188 --ffn 6144 \
      --merge-into "results/profiles/${PROF}"
  }
  RUN_GPU=rtx run_bg 45m tune_p3_rtx bash -c "set -euo pipefail; $(declare -f _tune_one); _tune_one sm120_rtx.json"
  RUN_GPU=l40s run_bg 45m tune_p3_l40s bash -c "set -euo pipefail; $(declare -f _tune_one); _tune_one sm89_l40s.json"
  RUN_GPU=l4 run_bg 55m tune_p3_l4 bash -c "set -euo pipefail; $(declare -f _tune_one); _tune_one sm89_l4.json"
  wait_bg
  date -Iseconds > results/fast5x/tuned_p3_v2.ok
}

tune_asym6k_tiles() {
  if [[ -f results/fast5x/tuned_p3_asym6k.ok ]]; then
    echo "=== Phase-3 asym192 FFN=6144 Triton tile tuning already complete; skipping"
    return 0
  fi
  RUN_GPU=rtx run_bg 45m tune_p3_asym6k_rtx python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 6144 --merge-into results/profiles/sm120_rtx.json
  RUN_GPU=l40s run_bg 45m tune_p3_asym6k_l40s python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 6144 --merge-into results/profiles/sm89_l40s.json
  RUN_GPU=l4 run_bg 45m tune_p3_asym6k_l4 python bench/tune_edge.py --small-m \
    --m-vit 192 --m-prefix 256 --seq-prefix 252 --ffn 6144 --merge-into results/profiles/sm89_l4.json
  wait_bg
  date -Iseconds > results/fast5x/tuned_p3_asym6k.ok
}

run_preflight() {
  if [[ -f results/fast5x/preflight_ok.json ]]; then
    echo "=== fast5x preflight already certified ($(cat results/fast5x/preflight_ok.json | tr '\n' ' '))"
    return 0
  fi
  RUN_GPU=cpu run 20m aot_check_5x env CUDA_VISIBLE_DEVICES= python bench/aot_check.py \
    --arches sm_87,sm_89,sm_110,sm_120 int8 w4a8 lane prefetch
  bootstrap_libero
  bootstrap_droid
  proto_export_5x
  tune_phase3_tiles

  local F5_Q1V="tokens=hier128,merge=vit:2,prop=both,weights=q1v_p2_fast5x_proto,kernels=best,depth=skip:2,head=fast5x_proto_h1_b0,head_dtype=bf16"
  local F5_Q1V_TR="tokens=hier128,merge=vit:2,prop=both,weights=q1v_p2_fast5x_proto,kernels=triton,depth=skip:2,head=fast5x_proto_h1_b0,head_dtype=bf16"
  local F5_Q4A8="tokens=hier128,merge=vit:2,prop=both,weights=q4a8_p3_rtn_fast5x_proto,kernels=triton,depth=skip:2,head=fast5x_proto_h1_b0,head_dtype=bf16"
  local F5_Q4I8="tokens=hier128,merge=vit:2,prop=both,weights=q4i8_p3_rtn_fast5x_proto,kernels=triton,depth=skip:2,head=fast5x_proto_h1_b0,head_dtype=bf16"

  local KV="4.6.8.10.12.14.15.16"
  local R1_KV18_Q1_P2="tokens=asym192,merge=vit:4,prop=both,weights=q1v_p2_droid_r1_protokv18,kernels=best,depth=kv:${KV},head=droid_r1_kv18_h2,head_dtype=bf16"
  local R1_KV18_Q1_TR_P2="tokens=asym192,merge=vit:4,prop=both,weights=q1v_p2_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h2,head_dtype=bf16"
  local R1_KV18_Q4_P2="tokens=asym192,merge=vit:4,prop=both,weights=q4a8_p3_rtn_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h2,head_dtype=bf16"
  local R1_KV18_Q4I8_P2="tokens=asym192,merge=vit:4,prop=both,weights=q4i8_p3_rtn_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h2,head_dtype=bf16"
  local R1_KV18_Q1_P1="tokens=asym192,merge=vit:4,prop=both,weights=q1v_p2_droid_r1_protokv18,kernels=best,depth=kv:${KV},head=droid_r1_kv18_h1,head_dtype=bf16"
  local R1_KV18_Q1_TR_P1="tokens=asym192,merge=vit:4,prop=both,weights=q1v_p2_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h1,head_dtype=bf16"
  local R1_KV18_Q4_P1="tokens=asym192,merge=vit:4,prop=both,weights=q4a8_p3_rtn_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h1,head_dtype=bf16"
  local R1_KV18_Q4I8_P1="tokens=asym192,merge=vit:4,prop=both,weights=q4i8_p3_rtn_droid_r1_protokv18,kernels=triton,depth=kv:${KV},head=droid_r1_kv18_h1,head_dtype=bf16"

  local R1_14L_Q1_P2="tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_droid_r1_proto14l,kernels=best,depth=skip:2,head=droid_r1_14l_h2,head_dtype=bf16"
  local R1_14L_Q1_TR_P2="tokens=asym192,merge=vit:3,prop=both,weights=q1v_p2_droid_r1_proto14l,kernels=triton,depth=skip:2,head=droid_r1_14l_h2,head_dtype=bf16"
  local R1_14L_Q4_P2="tokens=asym192,merge=vit:3,prop=both,weights=q4a8_p3_rtn_droid_r1_proto14l,kernels=triton,depth=skip:2,head=droid_r1_14l_h2,head_dtype=bf16"
  local R1_14L_Q4I8_P2="tokens=asym192,merge=vit:3,prop=both,weights=q4i8_p3_rtn_droid_r1_proto14l,kernels=triton,depth=skip:2,head=droid_r1_14l_h2,head_dtype=bf16"

  RUN_GPU=rtx run_bg 45m proto_5x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q1V' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/proto_bench_rtx_q1v.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4A8' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/proto_bench_rtx_q4a8.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4I8' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_bench_rtx_q4i8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_P2' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/proto_r1_kv18_rtx_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/proto_r1_kv18_rtx_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_rtx_q4i8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_P1' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_rtx_q1v_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P1' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_rtx_q4a8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P1' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_rtx_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q1_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_14l_rtx_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_14l_rtx_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_14l_rtx_q4i8_p2.json
  "
  RUN_GPU=l40s run_bg 45m proto_5x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q1V_TR' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/proto_bench_l40s_q1v.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4A8' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/proto_bench_l40s_q4a8.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4I8' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_bench_l40s_q4i8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_TR_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_l40s_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_l40s_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l40s_q4i8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_TR_P1' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_l40s_q1v_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P1' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_kv18_l40s_q4a8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P1' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l40s_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q1_TR_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_14l_l40s_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_r1_14l_l40s_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_14l_l40s_q4i8_p2.json
  "
  RUN_GPU=l4 run_bg 55m proto_5x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q1V_TR' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_bench_l4_q1v.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4A8' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_bench_l4_q4a8.json
    python bench/edge_bench.py --model checkpoints/fast5x_proto --lossy '$F5_Q4I8' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/proto_bench_l4_q4i8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_TR_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q4i8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q1_TR_P1' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q1v_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4_P1' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q4a8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_protokv18 --lossy '$R1_KV18_Q4I8_P1' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_kv18_l4_q4i8_p1.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q1_TR_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_14l_l4_q1v_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_14l_l4_q4a8_p2.json
    python bench/edge_bench.py --model checkpoints/droid_r1_proto14l --lossy '$R1_14L_Q4I8_P2' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/proto_r1_14l_l4_q4i8_p2.json
  "
  wait_bg

  RUN_GPU=cpu run 10m proto_5x_roofline bash -c "
    set -euo pipefail
    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/fast5x_proto --head results/train/fast5x_proto_h1_b0/head.pt \
      --no-check --lane-prefix fast5x --recipe q1v_p2,q4a8_p3,q4i8_p3 \
      --passes 1 --merge-vit 2 --img-tokens 128 --tokens-mode hier128 --skip 2 \
      --measured-edge fast5x-q1v_p2:rtx=results/fast5x/proto_bench_rtx_q1v.json \
      --measured-edge fast5x-q1v_p2:l40s=results/fast5x/proto_bench_l40s_q1v.json \
      --measured-edge fast5x-q1v_p2:l4=results/fast5x/proto_bench_l4_q1v.json \
      --measured-edge fast5x-q4a8_p3:rtx=results/fast5x/proto_bench_rtx_q4a8.json \
      --measured-edge fast5x-q4a8_p3:l40s=results/fast5x/proto_bench_l40s_q4a8.json \
      --measured-edge fast5x-q4a8_p3:l4=results/fast5x/proto_bench_l4_q4a8.json \
      --measured-edge fast5x-q4i8_p3:rtx=results/fast5x/proto_bench_rtx_q4i8.json \
      --measured-edge fast5x-q4i8_p3:l40s=results/fast5x/proto_bench_l40s_q4i8.json \
      --measured-edge fast5x-q4i8_p3:l4=results/fast5x/proto_bench_l4_q4i8.json \
      --out results/fast5x/proto_roofline_5x.json

    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/droid_r1_protokv18 --head results/train/droid_r1_kv18_h2/head.pt \
      --no-check --lane-prefix r1_kv18_p2 --recipe q1v_p2,q4a8_p3,q4i8_p3 \
      --passes 2 --merge-vit 4 --img-tokens 192 --tokens-mode asym192 --kv-only '${KV}' \
      --measured-edge r1_kv18_p2-q1v_p2:rtx=results/fast5x/proto_r1_kv18_rtx_q1v_p2.json \
      --measured-edge r1_kv18_p2-q1v_p2:l40s=results/fast5x/proto_r1_kv18_l40s_q1v_p2.json \
      --measured-edge r1_kv18_p2-q1v_p2:l4=results/fast5x/proto_r1_kv18_l4_q1v_p2.json \
      --measured-edge r1_kv18_p2-q4a8_p3:rtx=results/fast5x/proto_r1_kv18_rtx_q4a8_p2.json \
      --measured-edge r1_kv18_p2-q4a8_p3:l40s=results/fast5x/proto_r1_kv18_l40s_q4a8_p2.json \
      --measured-edge r1_kv18_p2-q4a8_p3:l4=results/fast5x/proto_r1_kv18_l4_q4a8_p2.json \
      --measured-edge r1_kv18_p2-q4i8_p3:rtx=results/fast5x/proto_r1_kv18_rtx_q4i8_p2.json \
      --measured-edge r1_kv18_p2-q4i8_p3:l40s=results/fast5x/proto_r1_kv18_l40s_q4i8_p2.json \
      --measured-edge r1_kv18_p2-q4i8_p3:l4=results/fast5x/proto_r1_kv18_l4_q4i8_p2.json \
      --out results/fast5x/proto_roofline_r1_kv18_p2.json

    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/droid_r1_protokv18 --head results/train/droid_r1_kv18_h1/head.pt \
      --no-check --lane-prefix r1_kv18_p1 --recipe q1v_p2,q4a8_p3,q4i8_p3 \
      --passes 1 --merge-vit 4 --img-tokens 192 --tokens-mode asym192 --kv-only '${KV}' \
      --measured-edge r1_kv18_p1-q1v_p2:rtx=results/fast5x/proto_r1_kv18_rtx_q1v_p1.json \
      --measured-edge r1_kv18_p1-q1v_p2:l40s=results/fast5x/proto_r1_kv18_l40s_q1v_p1.json \
      --measured-edge r1_kv18_p1-q1v_p2:l4=results/fast5x/proto_r1_kv18_l4_q1v_p1.json \
      --measured-edge r1_kv18_p1-q4a8_p3:rtx=results/fast5x/proto_r1_kv18_rtx_q4a8_p1.json \
      --measured-edge r1_kv18_p1-q4a8_p3:l40s=results/fast5x/proto_r1_kv18_l40s_q4a8_p1.json \
      --measured-edge r1_kv18_p1-q4a8_p3:l4=results/fast5x/proto_r1_kv18_l4_q4a8_p1.json \
      --measured-edge r1_kv18_p1-q4i8_p3:rtx=results/fast5x/proto_r1_kv18_rtx_q4i8_p1.json \
      --measured-edge r1_kv18_p1-q4i8_p3:l40s=results/fast5x/proto_r1_kv18_l40s_q4i8_p1.json \
      --measured-edge r1_kv18_p1-q4i8_p3:l4=results/fast5x/proto_r1_kv18_l4_q4i8_p1.json \
      --out results/fast5x/proto_roofline_r1_kv18_p1.json

    env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/droid_r1_proto14l --head results/train/droid_r1_14l_h2/head.pt \
      --no-check --lane-prefix r1_14l_p2 --recipe q1v_p2,q4a8_p3,q4i8_p3 \
      --passes 2 --merge-vit 3 --img-tokens 192 --tokens-mode asym192 --skip 2 \
      --measured-edge r1_14l_p2-q1v_p2:rtx=results/fast5x/proto_r1_14l_rtx_q1v_p2.json \
      --measured-edge r1_14l_p2-q1v_p2:l40s=results/fast5x/proto_r1_14l_l40s_q1v_p2.json \
      --measured-edge r1_14l_p2-q1v_p2:l4=results/fast5x/proto_r1_14l_l4_q1v_p2.json \
      --measured-edge r1_14l_p2-q4a8_p3:rtx=results/fast5x/proto_r1_14l_rtx_q4a8_p2.json \
      --measured-edge r1_14l_p2-q4a8_p3:l40s=results/fast5x/proto_r1_14l_l40s_q4a8_p2.json \
      --measured-edge r1_14l_p2-q4a8_p3:l4=results/fast5x/proto_r1_14l_l4_q4a8_p2.json \
      --measured-edge r1_14l_p2-q4i8_p3:rtx=results/fast5x/proto_r1_14l_rtx_q4i8_p2.json \
      --measured-edge r1_14l_p2-q4i8_p3:l40s=results/fast5x/proto_r1_14l_l40s_q4i8_p2.json \
      --measured-edge r1_14l_p2-q4i8_p3:l4=results/fast5x/proto_r1_14l_l4_q4i8_p2.json \
      --out results/fast5x/proto_roofline_r1_14l_p2.json
  "

  RUN_GPU=cpu run 5m gate_5x_preflight python3 -I - <<'PY'
import json, pathlib, sys

def read_ms(path, key='gpu_ms'):
    p = pathlib.Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return float(d.get(key, d.get('gpu_ms', d.get('wall_ms', {})))['p50'])

# 1. Evaluate fast5x 5-GPU gate (>=4.5x minimum across all 5 GPU classes)
f5_rtx = {r: read_ms(f'results/fast5x/proto_bench_rtx_{r}.json', 'gpu_ms') for r in ('q1v', 'q4a8', 'q4i8')}
f5_l40s = {r: read_ms(f'results/fast5x/proto_bench_l40s_{r}.json', 'paced_ms') for r in ('q1v', 'q4a8', 'q4i8')}
f5_l4 = {r: read_ms(f'results/fast5x/proto_bench_l4_{r}.json', 'paced_ms') for r in ('q1v', 'q4a8', 'q4i8')}
roof5 = json.loads(pathlib.Path('results/fast5x/proto_roofline_5x.json').read_text())['work']
thor5 = {r: round(0.5 * sum(roof5[f'fast5x-{k}']['estimate_ms']['thor']), 2)
         for r, k in (('q1v', 'q1v_p2'), ('q4a8', 'q4a8_p3'), ('q4i8', 'q4i8_p3'))}
orin5_rng = roof5['fast5x-q4i8_p3']['estimate_ms']['orin']
orin5_mid = round(0.5 * sum(orin5_rng), 2)

best_rtx = min(f5_rtx.items(), key=lambda kv: kv[1])
best_l40s = min(f5_l40s.items(), key=lambda kv: kv[1])
best_l4 = min(f5_l4.items(), key=lambda kv: kv[1])
best_thor = min(thor5.items(), key=lambda kv: kv[1])

ok_5x = (
    (8.19 / best_rtx[1] >= 4.5)
    and (14.02 / best_l40s[1] >= 4.5)
    and (36.04 / best_l4[1] >= 4.5)
    and (32.60 / best_thor[1] >= 4.5)
    and (185.00 / orin5_mid >= 12.0)
)

# 2. Evaluate droid-r1-2x 5-GPU gate (>=2.0x across all 5 GPU classes; prefer kv18_p2 -> 14l_p2 -> kv18_p1)
def eval_r1(tag, psuf, roof_file, meta):
    rtx = {r: read_ms(f'results/fast5x/proto_r1_{tag}_rtx_{r}_{psuf}.json', 'gpu_ms') for r in ('q1v', 'q4a8', 'q4i8')}
    l40s = {r: read_ms(f'results/fast5x/proto_r1_{tag}_l40s_{r}_{psuf}.json', 'paced_ms') for r in ('q1v', 'q4a8', 'q4i8')}
    l4 = {r: read_ms(f'results/fast5x/proto_r1_{tag}_l4_{r}_{psuf}.json', 'paced_ms') for r in ('q1v', 'q4a8', 'q4i8')}
    rf = json.loads(pathlib.Path(roof_file).read_text())['work']
    pref = f'r1_{tag}_{psuf}'
    thor = {r: round(0.5 * sum(rf[f'{pref}-{k}']['estimate_ms']['thor']), 2)
            for r, k in (('q1v', 'q1v_p2'), ('q4a8', 'q4a8_p3'), ('q4i8', 'q4i8_p3'))}
    orin_rng = rf[f'{pref}-q4i8_p3']['estimate_ms']['orin']
    orin_mid = round(0.5 * sum(orin_rng), 2)
    br, bl40, bl4, bth = (
        min(rtx.items(), key=lambda kv: kv[1]),
        min(l40s.items(), key=lambda kv: kv[1]),
        min(l4.items(), key=lambda kv: kv[1]),
        min(thor.items(), key=lambda kv: kv[1]),
    )
    ok = (
        (br[1] <= 4.095)
        and (bl40[1] <= 7.01)
        and (bl4[1] <= 18.02)
        and (bth[1] <= 16.30)
        and (orin_mid <= 45.0)
    )
    return {
        **meta, 'ok_2x': ok,
        'rtx': {'best': br[0], 'ms': br[1], 'speedup': round(8.19 / br[1], 2), 'all': rtx},
        'l40s': {'best': bl40[0], 'ms': bl40[1], 'speedup': round(14.02 / bl40[1], 2), 'all': l40s},
        'l4': {'best': bl4[0], 'ms': bl4[1], 'speedup': round(36.04 / bl4[1], 2), 'all': l4},
        'thor': {'best': bth[0], 'ms': bth[1], 'speedup': round(32.60 / bth[1], 2), 'all': thor},
        'orin': {'recipe': 'q4i8_p3', 'range_ms': orin_rng, 'mid_ms': orin_mid, 'speedup': round(185.0 / orin_mid, 2)},
    }

KV = '4.6.8.10.12.14.15.16'
r1_kv18_p2 = eval_r1('kv18', 'p2', 'results/fast5x/proto_roofline_r1_kv18_p2.json', {
    'variant': 'kv18_p2', 'arch_preset': 'droid_r1_2x', 'passes': 2, 'merge_vit': 4,
    'ffn_keep': 0, 'kv_only': KV, 'skip': 0, 'depth_lever': f'depth=kv:{KV}',
})
r1_14l_p2 = eval_r1('14l', 'p2', 'results/fast5x/proto_roofline_r1_14l_p2.json', {
    'variant': '14l_p2', 'arch_preset': 'droid_r1_2x_14l', 'passes': 2, 'merge_vit': 3,
    'ffn_keep': 8192, 'kv_only': 'none', 'skip': 2, 'depth_lever': 'depth=skip:2',
})
r1_kv18_p1 = eval_r1('kv18', 'p1', 'results/fast5x/proto_roofline_r1_kv18_p1.json', {
    'variant': 'kv18_p1', 'arch_preset': 'droid_r1_2x', 'passes': 1, 'merge_vit': 4,
    'ffn_keep': 0, 'kv_only': KV, 'skip': 0, 'depth_lever': f'depth=kv:{KV}',
})

chosen_r1 = None
for cand in (r1_kv18_p2, r1_14l_p2, r1_kv18_p1):
    if cand['ok_2x']:
        chosen_r1 = {k: cand[k] for k in ('variant', 'arch_preset', 'passes', 'merge_vit', 'ffn_keep', 'kv_only', 'skip', 'depth_lever')}
        break

summary = {
    'fast5x': {
        'ok_4_5x': ok_5x,
        'rtx': {'best': best_rtx[0], 'ms': best_rtx[1], 'speedup': round(8.19 / best_rtx[1], 2), 'all': f5_rtx},
        'l40s': {'best': best_l40s[0], 'ms': best_l40s[1], 'speedup': round(14.02 / best_l40s[1], 2), 'all': f5_l40s},
        'l4': {'best': best_l4[0], 'ms': best_l4[1], 'speedup': round(36.04 / best_l4[1], 2), 'all': f5_l4},
        'thor': {'best': best_thor[0], 'ms': best_thor[1], 'speedup': round(32.60 / best_thor[1], 2), 'all': thor5},
        'orin': {'recipe': 'q4i8_p3', 'range_ms': orin5_rng, 'mid_ms': orin5_mid, 'speedup': round(185.0 / orin5_mid, 2)},
    },
    'droid_r1_2x': {
        'selected': chosen_r1,
        'r1_kv18_p2': r1_kv18_p2,
        'r1_14l_p2': r1_14l_p2,
        'r1_kv18_p1': r1_kv18_p1,
    },
}
print('Phase-3 Preflight 5-GPU Gate:', json.dumps(summary, indent=2))
pathlib.Path('results/fast5x/preflight_report.json').write_text(json.dumps(summary, indent=2) + '\n')
if not ok_5x or chosen_r1 is None:
    print(f'[status] FAILED preflight gate: ok_5x={ok_5x}, chosen_r1={chosen_r1}', file=sys.stderr)
    sys.exit(1)
pathlib.Path('results/fast5x/preflight_ok.json').write_text(json.dumps(summary, indent=2) + '\n')
PY
  [[ -f results/fast5x/preflight_ok.json ]]
}

# ============================================================================== Stage 2: LIBERO fast5x (+ 8L backup)

_run_smoke_5x() {
  local SPEC="$1"
  local TAG="$2"
  local HEAD_NAME="$3"
  local LABEL
  LABEL="$(printf '%s' "$SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
  rm -rf "results/fast5x/libero_smoke_${TAG}" "results/fast5x/libero_smoke_t8_${TAG}" "results/fast5x/libero_smoke_pert_${TAG}"
  RUN_GPU=rtxw run 30m "lib_5x_smoke_${TAG}" bash -c "
    set -euo pipefail
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast5x' OUT_ROOT='$ROOT/results/fast5x/libero_smoke_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 1 --block 1
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast5x' OUT_ROOT='$ROOT/results/fast5x/libero_smoke_t8_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --tasks 8 --trials 20 --block 2
    ENGINE=edge MODEL='$ROOT/checkpoints/libero_fast5x' OUT_ROOT='$ROOT/results/fast5x/libero_smoke_pert_${TAG}' \
      bash bench/libero_job.sh '$SPEC' --workers 10 --suites libero_10 --trials 2 --block 1 --perturb crop,blur
  "
  RUN_GPU=cpu run 5m "gate_5x_smoke_${TAG}" python3 -I - <<PY
import collections, json, pathlib, sys
def load_rows(root):
    arm_dir = pathlib.Path(root) / '${LABEL}'
    return [json.loads(line) for p in sorted(arm_dir.glob('episodes*.jsonl'))
            for line in p.read_text().splitlines() if line.strip()]
clean_rows = load_rows('results/fast5x/libero_smoke_${TAG}')
t8_rows = load_rows('results/fast5x/libero_smoke_t8_${TAG}')
pert_rows = load_rows('results/fast5x/libero_smoke_pert_${TAG}')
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
ok = not (cn < 8 or t8n < 16 or krn < 16 or bn < 16 or errs > 0 or cr < 0.80 or t8r < 0.45 or krr < 0.75 or br < 0.75)
out['pass'] = ok
pathlib.Path('results/fast5x/smoke_${TAG}.json').write_text(json.dumps(out, indent=2) + '\n')
print(f'Smoke gate (${TAG}): clean={cr*100:.1f}% ({cn}), task8={t8r*100:.1f}% ({t8n}), crop={krr*100:.1f}% ({krn}), blur={br*100:.1f}% ({bn}), errors={errs}, pass={ok}')
if not ok:
    sys.exit(1)
PY
}

_train_libero_5x_arch() {
  local PRESET="$1"          # fast5x_asym or fast5x_8l_asym
  local PFX="$2"             # libero_fast5x_asym or libero_fast5x_8l_asym
  local T_MODE="${3:-asym192}"
  local MV_K="${4:-3}"
  local INIT_SRC="checkpoints/libero_fast3x"
  [[ -f "$INIT_SRC/config.json" ]] || INIT_SRC="checkpoints/pi05_libero_vllm"

  # 1. Primary clean trajectory + MeanFlow distillation (progressive warm-start from certified 9L/12L libero_fast3x)
  if [[ ! -f "checkpoints/${PFX}_s1/config.json" ]]; then
    RUN_GPU=b200 run 130m "distill_${PFX}_s1" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm --init-weights "$INIT_SRC" \
      --ffn-keep 6144 --ffn-ls --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.15 --tok-weight 0.15 --meanflow-weight 0.40 --energy-weight 0.05 \
      --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 85 --eval-every 2000 \
      --out "results/train/${PFX}_s1" --export "checkpoints/${PFX}_s1"
  fi
  [[ -f "checkpoints/${PFX}_s1/config.json" ]] || return 1

  # 2. Three diverse specialists in parallel on B200 (all co-initialized from s1 -> shared coordinate basis for Soup!)
  if [[ ! -f "checkpoints/${PFX}_s1_aug/config.json" ]]; then
    RUN_GPU=b200 run_bg 75m "distill_${PFX}_s1_aug" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm \
      --init-weights "checkpoints/${PFX}_s1" \
      --targets online --augment 0.65 --augment-mode multi_cam \
      --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 3.5e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 45 --eval-every 1500 \
      --out "results/train/${PFX}_s1_aug" --export "checkpoints/${PFX}_s1_aug"
  fi
  if [[ ! -f "checkpoints/${PFX}_s1_pert/config.json" ]]; then
    RUN_GPU=b200 run_bg 65m "distill_${PFX}_s1_pert" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm \
      --init-weights "checkpoints/${PFX}_s1" \
      --targets online --augment 0.65 --augment-mode r1_perturb \
      --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 3.5e-5 --batch 32 --samples 4 --points 3 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 35 --eval-every 1500 \
      --out "results/train/${PFX}_s1_pert" --export "checkpoints/${PFX}_s1_pert"
  fi
  if [[ ! -f "checkpoints/${PFX}_s1_mf/config.json" ]]; then
    RUN_GPU=b200 run_bg 60m "distill_${PFX}_s1_mf" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm \
      --init-weights "checkpoints/${PFX}_s1" \
      --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.05 --meanflow-weight 0.85 --energy-weight 0.08 \
      --ema 0.999 --lr 2.5e-5 --batch 32 --samples 6 --points 3 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 35 --eval-every 1500 \
      --out "results/train/${PFX}_s1_mf" --export "checkpoints/${PFX}_s1_mf"
  fi
  wait_bg
  [[ -f "checkpoints/${PFX}_s1_aug/config.json" && -f "checkpoints/${PFX}_s1_pert/config.json" && -f "checkpoints/${PFX}_s1_mf/config.json" ]] || return 1

  # 3. Greedy Tower-Aware Model Soup scored on deployed 1-pass euler1 output
  if [[ ! -f "checkpoints/${PFX}_soup/config.json" ]]; then
    RUN_GPU=rtx run 25m "soup_${PFX}" python -m pi05_train.soup \
      --teacher checkpoints/pi05_libero_vllm --schedule euler1 \
      --candidates "checkpoints/${PFX}_s1,checkpoints/${PFX}_s1_aug,checkpoints/${PFX}_s1_pert,checkpoints/${PFX}_s1_mf" \
      --dev data/libero_frames.npz --eval-frames 64 --perturb-dev --pert-frames 48 --eval-samples 8 \
      --out "checkpoints/${PFX}_soup" --report "results/fast5x/soup_${PFX}.json"
  fi
  [[ -f "checkpoints/${PFX}_soup/config.json" ]] || return 1

  # 4. Hadamard + TreeWY64 STE QAT (20m joint online + 25m --freeze-vision cached MeanFlow QAT)
  if [[ ! -f "checkpoints/${PFX}_s2a/config.json" ]]; then
    RUN_GPU=b200 run 45m "qat_${PFX}_s2a" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm \
      --init-weights "checkpoints/${PFX}_soup" --treewy --treewy-lr 1e-3 --qat-recipe q1v_p2 \
      --targets online --augment 0.30 --augment-mode multi_cam \
      --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
      --train data/libero_train --dev data/libero_frames.npz \
      --max-minutes 20 --eval-every 400 \
      --out "results/train/${PFX}_s2a" --export "checkpoints/${PFX}_s2a"
  fi
  [[ -f "checkpoints/${PFX}_s2a/config.json" ]] || return 1

  if [[ ! -f "checkpoints/${PFX}_final/config.json" ]]; then
    RUN_GPU=b200 run 50m "qat_${PFX}_s2" python -m pi05_train.train_distill \
      --mode student --arch-preset "$PRESET" --model checkpoints/pi05_libero_vllm \
      --init-weights "checkpoints/${PFX}_s2a" --treewy --treewy-lr 1e-3 --qat-recipe q1v_p2 --freeze-vision \
      --tokens "$T_MODE" --merge-vit "$MV_K" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.0 --meanflow-weight 0.55 --energy-weight 0.05 \
      --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
      --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz \
      --max-minutes 25 --eval-every 500 \
      --out "results/train/${PFX}_final" --export "checkpoints/${PFX}_final"
  fi
  [[ -f "checkpoints/${PFX}_final/config.json" ]] || return 1

  if [[ "$(cat checkpoints/libero_fast5x/.promoted_from 2>/dev/null || true)" != "${PFX}" ]]; then
    RUN_GPU=cpu run 5m "promote_${PFX}" bash -c "
      set -euo pipefail
      rm -rf checkpoints/libero_fast5x
      cp -a 'checkpoints/${PFX}_final' checkpoints/libero_fast5x
      printf '%s\n' '${PFX}' > checkpoints/libero_fast5x/.promoted_from
      rm -f results/quant/q1v_p3_libero_fast5x.* results/quant/q4a8_p3_libero_fast5x.* results/quant/q4i8_p3_libero_fast5x.*
      rm -rf results/train/libero_fast5x_h* results/fast5x/selected_head.json \
        results/fast5x/ni_clean_1000.json results/fast5x/ni_perturbed_480.json \
        results/fast5x/smoke_orin.json results/fast5x/smoke_q4a8.json \
        results/fast5x/r2_libero_pert results/fast5x/r2_libero_clean
    "
  fi

  # 5. Blockwise-GPTQ calibration (q1v_p3, q4a8_p3, q4i8_p3) on TreeWY64-folded checkpoint
  if [[ ! -f results/quant/q1v_p3_libero_fast5x.json || ! -f results/quant/q4a8_p3_libero_fast5x.json || ! -f results/quant/q4i8_p3_libero_fast5x.json ]]; then
    RUN_GPU=rtx run 50m "calib_${PFX}" python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/libero_fast5x --source libero --data data/libero_frames.npz --calib-trials 0,2 \
      --calib-lossy distilled --recipes q1v_p3,q4a8_p3,q4i8_p3 --suffix _libero_fast5x \
      --out "results/fast5x/calib_${PFX}.json"
  fi

  # 6. Parallel SamplerHeads: blocks=0 (pure linear fast path) + blocks=1 (384-hidden fallback) across all 3 recipes
  local HBASE=(--model checkpoints/libero_fast5x --cache-model checkpoints/pi05_libero_vllm
    --passes 1 --learn-grid --per-dim-noise --energy-weight 0.05
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train data/libero_train --teacher-cache data/teacher_cache/libero_s8 --dev data/libero_frames.npz
    --steps 15000 --max-minutes 30 --eval-every 2000)
  if [[ ! -f results/train/libero_fast5x_h_fp8_b0/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_fp8_b0" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 0 --blocks 0 --weights q1v_p3_libero_fast5x --out results/train/libero_fast5x_h_fp8_b0
  fi
  if [[ ! -f results/train/libero_fast5x_h_fp8_b1/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_fp8_b1" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 384 --heads 6 --blocks 1 --weights q1v_p3_libero_fast5x --out results/train/libero_fast5x_h_fp8_b1
  fi
  if [[ ! -f results/train/libero_fast5x_h_b0/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_q4_b0" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 0 --blocks 0 --weights q4a8_p3_libero_fast5x --out results/train/libero_fast5x_h_b0
  fi
  if [[ ! -f results/train/libero_fast5x_h_b1/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_q4_b1" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 384 --heads 6 --blocks 1 --weights q4a8_p3_libero_fast5x --out results/train/libero_fast5x_h_b1
  fi
  if [[ ! -f results/train/libero_fast5x_h_orin_b0/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_orin_b0" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 0 --blocks 0 --weights q4i8_p3_libero_fast5x --out results/train/libero_fast5x_h_orin_b0
  fi
  if [[ ! -f results/train/libero_fast5x_h_orin_b1/head.pt ]]; then
    RUN_GPU=b200 run_bg 90m "head_${PFX}_orin_b1" python -m pi05_train.train_sampler "${HBASE[@]}" \
      --hidden 384 --heads 6 --blocks 1 --weights q4i8_p3_libero_fast5x --out results/train/libero_fast5x_h_orin_b1
  fi
  wait_bg
}

_certify_current_libero_5x() {
  local TAG_PFX="$1"
  _detect_libero_5x_arch

  local H_SUF="b0"
  local SPEC_B0="${BASE_LEVERS},weights=q1v_p3_libero_fast5x,kernels=best,depth=skip:2,head=libero_fast5x_h_fp8_b0,head_dtype=bf16"
  local SPEC_B1="${BASE_LEVERS},weights=q1v_p3_libero_fast5x,kernels=best,depth=skip:2,head=libero_fast5x_h_fp8_b1,head_dtype=bf16"

  _run_smoke_5x "$SPEC_B0" "${TAG_PFX}_b0" "libero_fast5x_h_fp8_b0" || true
  if ! _ni_file_passed "results/fast5x/smoke_${TAG_PFX}_b0.json"; then
    echo "=== blocks=0 missed smoke gate; testing blocks=1 head"
    FAILED_STEPS=()
    H_SUF="b1"
    _run_smoke_5x "$SPEC_B1" "${TAG_PFX}_b1" "libero_fast5x_h_fp8_b1" || true
    if ! _ni_file_passed "results/fast5x/smoke_${TAG_PFX}_b1.json"; then
      return 1
    fi
  fi

  local ACTIVE_SPEC="${BASE_LEVERS},weights=q1v_p3_libero_fast5x,kernels=best,depth=skip:2,head=libero_fast5x_h_fp8_${H_SUF},head_dtype=bf16"
  local LABEL
  LABEL="$(printf '%s' "$ACTIVE_SPEC" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"

  # Perturbed 480-ep NI first (fastest rejection signal, reuses Mesa ref)
  local KINDS="brightness,contrast,blur,noise,crop,jpeg"
  local PERT_REF="results/r2_libero_j1_pert/ref"
  RUN_GPU=rtxw run_shards 4 180m "lib_${TAG_PFX}_pert" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast5x" \
    OUT_ROOT="$ROOT/results/fast5x/r2_libero_pert" bash bench/libero_job.sh "$ACTIVE_SPEC" \
    --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
  RUN_GPU=cpu run 15m "ni_${TAG_PFX}_pert" python3 -I bench/libero/ni_libero.py \
    "$PERT_REF" "results/fast5x/r2_libero_pert/$LABEL" \
    --margin 0.02 --out results/fast5x/ni_perturbed_480.json

  # Clean 1,000-ep NI
  RUN_GPU=rtxw run_shards "$SHARDS_CLEAN" 150m "lib_${TAG_PFX}_clean" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast5x" \
    OUT_ROOT="$ROOT/results/fast5x/r2_libero_clean" bash bench/libero_job.sh "$ACTIVE_SPEC" \
    --workers 10 --suites libero_10 --trials 100 --block 5
  RUN_GPU=cpu run 15m "ni_${TAG_PFX}_clean" python3 -I bench/libero/ni_libero.py \
    results/r2_libero_mesa/ref "results/fast5x/r2_libero_clean/$LABEL" \
    --margin 0.02 --out results/fast5x/ni_clean_1000.json

  if _ni_file_passed results/fast5x/ni_clean_1000.json && _ni_file_passed results/fast5x/ni_perturbed_480.json; then
    # Copy winning heads to canonical manifest names
    for pair in "fp8_${H_SUF}:fp8" "${H_SUF}:" "orin_${H_SUF}:orin"; do
      local SRC_S="${pair%%:*}"
      local DST_S="${pair#*:}"
      local DST_DIR="results/train/libero_fast5x_h${DST_S:+_${DST_S}}"
      mkdir -p "$DST_DIR"
      cp -f "results/train/libero_fast5x_h_${SRC_S}/head.pt" "$DST_DIR/head.pt"
    done
    python3 -I - <<PY
import json, pathlib
out = {
    'passes': 1, 'blocks': 0 if '${H_SUF}' == 'b0' else 1,
    'arch': '${ARCH_TAG}', 'arch_preset': '${ARCH_PRESET}',
    'topology': '${TOK}', 'merge_vit': int(${MERGE_VIT}), 'img_tokens': int(${IMG_TOKENS}), 'ffn_keep': int(${FFN_KEEP}),
    'head_fp8': 'libero_fast5x_h_fp8', 'head_q4': 'libero_fast5x_h', 'head_orin': 'libero_fast5x_h_orin',
}
pathlib.Path('results/fast5x/selected_head.json').write_text(json.dumps(out, indent=2) + '\n')
PY
    return 0
  fi

  # If blocks=0 missed NI, try blocks=1 before promoting to 8L
  if [[ "$H_SUF" == "b0" ]]; then
    echo "=== ${TAG_PFX} blocks=0 missed NI; retrying blocks=1 before 8L fallback"
    mv -f results/fast5x/ni_clean_1000.json "results/fast5x/ni_clean_1000_${TAG_PFX}_b0_fail.json" 2>/dev/null || true
    mv -f results/fast5x/ni_perturbed_480.json "results/fast5x/ni_perturbed_480_${TAG_PFX}_b0_fail.json" 2>/dev/null || true
    local L1
    L1="$(printf '%s' "$SPEC_B1" | tr -c 'A-Za-z0-9=.,_-' '_' | tr '=,' '-+')"
    RUN_GPU=rtxw run_shards 4 180m "lib_${TAG_PFX}_b1_pert" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast5x" \
      OUT_ROOT="$ROOT/results/fast5x/r2_libero_pert" bash bench/libero_job.sh "$SPEC_B1" \
      --workers 10 --suites libero_10 --trials 8 --block 4 --perturb "$KINDS"
    RUN_GPU=cpu run 15m "ni_${TAG_PFX}_b1_pert" python3 -I bench/libero/ni_libero.py \
      "$PERT_REF" "results/fast5x/r2_libero_pert/$L1" \
      --margin 0.02 --out results/fast5x/ni_perturbed_480.json
    RUN_GPU=rtxw run_shards "$SHARDS_CLEAN" 150m "lib_${TAG_PFX}_b1_clean" env ENGINE=edge MODEL="$ROOT/checkpoints/libero_fast5x" \
      OUT_ROOT="$ROOT/results/fast5x/r2_libero_clean" bash bench/libero_job.sh "$SPEC_B1" \
      --workers 10 --suites libero_10 --trials 100 --block 5
    RUN_GPU=cpu run 15m "ni_${TAG_PFX}_b1_clean" python3 -I bench/libero/ni_libero.py \
      results/r2_libero_mesa/ref "results/fast5x/r2_libero_clean/$L1" \
      --margin 0.02 --out results/fast5x/ni_clean_1000.json
    if _ni_file_passed results/fast5x/ni_clean_1000.json && _ni_file_passed results/fast5x/ni_perturbed_480.json; then
      for pair in "fp8_b1:fp8" "b1:" "orin_b1:orin"; do
        local SRC_S="${pair%%:*}"
        local DST_S="${pair#*:}"
        local DST_DIR="results/train/libero_fast5x_h${DST_S:+_${DST_S}}"
        mkdir -p "$DST_DIR"
        cp -f "results/train/libero_fast5x_h_${SRC_S}/head.pt" "$DST_DIR/head.pt"
      done
      python3 -I - <<PY
import json, pathlib
out = {
    'passes': 1, 'blocks': 1,
    'arch': '${ARCH_TAG}', 'arch_preset': '${ARCH_PRESET}',
    'topology': '${TOK}', 'merge_vit': int(${MERGE_VIT}), 'img_tokens': int(${IMG_TOKENS}), 'ffn_keep': int(${FFN_KEEP}),
    'head_fp8': 'libero_fast5x_h_fp8', 'head_q4': 'libero_fast5x_h', 'head_orin': 'libero_fast5x_h_orin',
}
pathlib.Path('results/fast5x/selected_head.json').write_text(json.dumps(out, indent=2) + '\n')
PY
      return 0
    fi
  fi
  return 1
}

run_libero_fast5x() {
  bootstrap_libero
  tune_asym6k_tiles
  if ! (_ni_file_passed results/fast5x/ni_clean_1000.json && _ni_file_passed results/fast5x/ni_perturbed_480.json && [[ -f results/fast5x/selected_head.json ]]); then
    _train_libero_5x_arch fast5x_asym libero_fast5x_asym asym192 3 || return 1
    if ! _certify_current_libero_5x 7l_asym; then
      echo "=== 7L/11L asym192 missed LIBERO-10 paired NI; archiving and advancing to autonomous 8L/11L backup (fast5x_8l_asym)"
      mv -f results/fast5x/ni_clean_1000.json results/fast5x/ni_clean_1000_7l_asym_fail.json 2>/dev/null || true
      mv -f results/fast5x/ni_perturbed_480.json results/fast5x/ni_perturbed_480_7l_asym_fail.json 2>/dev/null || true
      FAILED_STEPS=()
      _train_libero_5x_arch fast5x_8l_asym libero_fast5x_8l_asym asym192 3 || return 1
      _certify_current_libero_5x 8l_asym || return 1
    fi
  fi

  _detect_libero_5x_arch
  local FP8_BEST="${BASE_LEVERS},weights=q1v_p3_libero_fast5x,kernels=best,depth=skip:2,head=libero_fast5x_h_fp8,head_dtype=bf16"
  local FP8_TR="${BASE_LEVERS},weights=q1v_p3_libero_fast5x,kernels=triton,depth=skip:2,head=libero_fast5x_h_fp8,head_dtype=bf16"
  local Q4_SPEC="${BASE_LEVERS},weights=q4a8_p3_libero_fast5x,kernels=triton,depth=skip:2,head=libero_fast5x_h,head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q4i8_p3_libero_fast5x,kernels=triton,depth=skip:2,head=libero_fast5x_h_orin,head_dtype=bf16"

  if [[ ! -f results/fast5x/smoke_orin.json ]]; then
    _run_smoke_5x "$ORIN_SPEC" "orin" "libero_fast5x_h_orin" || true
  fi
  if [[ ! -f results/fast5x/smoke_q4a8.json ]]; then
    _run_smoke_5x "$Q4_SPEC" "q4a8" "libero_fast5x_h" || true
  fi

  if [[ ! -f results/fast5x/roofline_fast5x.json ]]; then
    RUN_GPU=rtx run_bg 35m bench_5x_rtx bash -c "
      set -euo pipefail
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$FP8_BEST' --wait-mode event \
        --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast5x/edge_bench_rtx_fp8.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$Q4_SPEC' --wait-mode event \
        --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast5x/edge_bench_rtx.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$ORIN_SPEC' --wait-mode event \
        --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/edge_bench_rtx_orin.json
    "
    RUN_GPU=l40s run_bg 30m bench_5x_l40s bash -c "
      set -euo pipefail
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$FP8_TR' --wait-mode event \
        --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast5x/edge_bench_l40s_fp8.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$Q4_SPEC' --wait-mode event \
        --pace-hz 15 --iters 500 --pace-iters 200 --out results/fast5x/edge_bench_l40s.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$ORIN_SPEC' --wait-mode event \
        --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/edge_bench_l40s_orin.json
    "
    RUN_GPU=l4 run_bg 35m bench_5x_l4 bash -c "
      set -euo pipefail
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$FP8_TR' --wait-mode event \
        --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/edge_bench_l4_fp8.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$Q4_SPEC' --wait-mode event \
        --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/edge_bench_l4.json
      python bench/edge_bench.py --model checkpoints/libero_fast5x --lossy '$ORIN_SPEC' --wait-mode event \
        --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/edge_bench_l4_orin.json
    "
    wait_bg

    RUN_GPU=cpu run 10m roofline_5x env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
      --model checkpoints/libero_fast5x --head results/train/libero_fast5x_h_fp8/head.pt \
      --lane-prefix fast5x --recipe q1v_p3,q4a8_p3,q4i8_p3 \
      --passes 1 --merge-vit "$MERGE_VIT" --img-tokens "$IMG_TOKENS" --tokens-mode "$TOK" --skip 2 \
      --measured-edge fast5x-q1v_p3:rtx=results/fast5x/edge_bench_rtx_fp8.json \
      --measured-edge fast5x-q1v_p3:l40s=results/fast5x/edge_bench_l40s_fp8.json \
      --measured-edge fast5x-q1v_p3:l4=results/fast5x/edge_bench_l4_fp8.json \
      --measured-edge fast5x-q4a8_p3:rtx=results/fast5x/edge_bench_rtx.json \
      --measured-edge fast5x-q4a8_p3:l40s=results/fast5x/edge_bench_l40s.json \
      --measured-edge fast5x-q4a8_p3:l4=results/fast5x/edge_bench_l4.json \
      --measured-edge fast5x-q4i8_p3:rtx=results/fast5x/edge_bench_rtx_orin.json \
      --measured-edge fast5x-q4i8_p3:l40s=results/fast5x/edge_bench_l40s_orin.json \
      --measured-edge fast5x-q4i8_p3:l4=results/fast5x/edge_bench_l4_orin.json \
      --out results/fast5x/roofline_fast5x.json
  fi
}

# ============================================================================== Stage 3: DROID 535-Shard Expansion

run_droid_expand() {
  bootstrap_droid
  # Dynamically select 320 non-gate, non-test, non-duplicate shards across 0..2047 -> 4 parallel buckets of 80 shards.
  if [[ ! -f results/fast5x/droid_shards_3.json ]]; then
    RUN_GPU=cpu run 10m plan_droid_shards3 env CUDA_VISIBLE_DEVICES= python - <<'PY'
import glob, json, pathlib, re
import numpy as np

used = {0, 256, 512, 768, 1024, 1280, 1536, 1792}
for d in ('data/droid_train', 'data/droid_train2'):
    for p in glob.glob(f'{d}/[0-9][0-9][0-9][0-9][0-9].npz'):
        used.add(int(pathlib.Path(p).stem))
rx = re.compile(r'rlds_droid_101-train\.tfrecord-(\d+)-of-')
for p in sorted(glob.glob('data/droid101*.npz')):
    with np.load(p, allow_pickle=True) as z:
        for k in ('source', 'sources', 'episode_source'):
            if k in z.files:
                for s in z[k]:
                    m = rx.search(str(s))
                    if m:
                        used.add(int(m.group(1)))
avail = [i for i in range(1, 2048) if i not in used]
pick = [avail[int(idx)] for idx in np.linspace(0, len(avail) - 1, 320).round().astype(int)]
assert len(set(pick)) == 320 and not (set(pick) & used)
buckets = {suf: pick[k * 80 : (k + 1) * 80] for k, suf in enumerate(('a', 'b', 'c', 'd'))}
out = {'excluded_count': len(used), 'selected_count': len(pick), 'buckets': buckets}
pathlib.Path('results/fast5x/droid_shards_3.json').write_text(json.dumps(out, indent=2) + '\n')
print(f'Planned 320 disjoint DROID shards (excluded {len(used)} gate/train/eval shards)')
PY
  fi

  for suf in a b c d; do
    local SPEC
    SPEC="$(python3 -I -c "import json; print(','.join(str(x) for x in json.load(open('results/fast5x/droid_shards_3.json'))['buckets']['${suf}']))")"
    if [[ ! -f "data/droid_train3${suf}/.done" ]]; then
      RUN_GPU=cpu run_bg 90m "fetch_droid3${suf}" bash -c "
        set -euo pipefail
        python scripts/fetch_droid_train.py --shards '${SPEC}' --per-episode 16 --parallel 4 --out 'data/droid_train3${suf}'
        touch 'data/droid_train3${suf}/.done'
      "
    fi
  done
  wait_bg

  for suf in a b c d; do
    local DONE="0"
    if [[ -f "data/teacher_cache/s8_t3${suf}/meta.json" ]]; then
      DONE="$(python3 -I -c "import json; print('1' if json.load(open('data/teacher_cache/s8_t3${suf}/meta.json')).get('complete') else '0')")"
    fi
    if [[ "$DONE" != "1" ]]; then
      RUN_GPU=b200 run_bg 90m "tcache_droid3${suf}" python -m pi05_train.teacher_cache \
        --model checkpoints/pi05_droid_vllm --train "data/droid_train3${suf}" --samples 8 --batch 32 \
        --out "data/teacher_cache/s8_t3${suf}"
    fi
  done
  wait_bg
}

# ============================================================================== Stage 4: Matching DROID fast5x

run_droid_fast5x() {
  bootstrap_droid
  _detect_libero_5x_arch
  local DTR DTC
  IFS='|' read -r DTR DTC <<< "$(_droid_train_dirs)"
  echo "=== DROID fast5x (${ARCH_PRESET} ${ARCH_TAG}) training dirs: $DTR"
  local INIT_SRC="checkpoints/droid_fast3x"
  [[ -f "$INIT_SRC/config.json" ]] || INIT_SRC="checkpoints/pi05_droid_vllm"

  local DPFX="droid_fast5x_asym"
  [[ "$TOK" == "asym192" ]] || DPFX="droid_fast5x"

  if [[ ! -f "checkpoints/${DPFX}_s1/config.json" ]]; then
    RUN_GPU=b200 run 140m distill_droid_5x_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm --init-weights "$INIT_SRC" \
      --ffn-keep "$FFN_KEEP" --ffn-ls --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --whiten-cache --kv-weight 0.15 --tok-weight 0.15 --meanflow-weight 0.40 --energy-weight 0.06 \
      --ema 0.999 --lr 5e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 85 --eval-every 2000 \
      --out "results/train/${DPFX}_s1" --export "checkpoints/${DPFX}_s1"
  fi
  [[ -f "checkpoints/${DPFX}_s1/config.json" ]] || return 1
  if [[ ! -f "checkpoints/${DPFX}_s1_pert/config.json" ]]; then
    RUN_GPU=b200 run_bg 70m distill_droid_5x_s1_pert python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights "checkpoints/${DPFX}_s1" --whiten-cache \
      --targets online --augment 0.65 --augment-mode r1_perturb \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.20 --tok-weight 0.25 --ema 0.999 --lr 3.5e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 40 --eval-every 1500 \
      --out "results/train/${DPFX}_s1_pert" --export "checkpoints/${DPFX}_s1_pert"
  fi
  if [[ ! -f "checkpoints/${DPFX}_s1_mf/config.json" ]]; then
    RUN_GPU=b200 run_bg 60m distill_droid_5x_s1_mf python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights "checkpoints/${DPFX}_s1" --whiten-cache \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.05 --meanflow-weight 0.85 --energy-weight 0.08 \
      --ema 0.999 --lr 2.5e-5 --batch 32 --samples 6 --points 3 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 35 --eval-every 1500 \
      --out "results/train/${DPFX}_s1_mf" --export "checkpoints/${DPFX}_s1_mf"
  fi
  wait_bg
  [[ -f "checkpoints/${DPFX}_s1_pert/config.json" && -f "checkpoints/${DPFX}_s1_mf/config.json" ]] || return 1

  if [[ ! -f "checkpoints/${DPFX}_soup/config.json" ]]; then
    RUN_GPU=rtx run 25m soup_droid_5x python -m pi05_train.soup \
      --teacher checkpoints/pi05_droid_vllm --schedule euler1 \
      --candidates "checkpoints/${DPFX}_s1,checkpoints/${DPFX}_s1_pert,checkpoints/${DPFX}_s1_mf" \
      --dev data/droid101_dev.npz --eval-frames 64 --perturb-dev --pert-frames 48 --eval-samples 8 \
      --out "checkpoints/${DPFX}_soup" --report "results/fast5x/soup_${DPFX}.json"
  fi
  [[ -f "checkpoints/${DPFX}_soup/config.json" ]] || return 1
  if [[ ! -f "checkpoints/${DPFX}_s2a/config.json" ]]; then
    RUN_GPU=b200 run 45m qat_droid_5x_s2a python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights "checkpoints/${DPFX}_soup" --treewy --treewy-lr 1e-3 --qat-recipe q1v_p2 --whiten-cache \
      --targets online --augment 0.30 --augment-mode r1_perturb \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.10 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 6 --points 4 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 20 --eval-every 400 \
      --out "results/train/${DPFX}_s2a" --export "checkpoints/${DPFX}_s2a"
  fi
  [[ -f "checkpoints/${DPFX}_s2a/config.json" ]] || return 1
  if [[ ! -f checkpoints/droid_fast5x/config.json ]]; then
    RUN_GPU=b200 run 50m qat_droid_5x_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset "$ARCH_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights "checkpoints/${DPFX}_s2a" --treewy --treewy-lr 1e-3 --qat-recipe q1v_p2 --freeze-vision --whiten-cache \
      --tokens "$TOK" --merge-vit "$MERGE_VIT" --prop both --skip 2 \
      --kv-weight 0.05 --tok-weight 0.0 --meanflow-weight 0.55 --energy-weight 0.06 \
      --ema 0.999 --lr 1.5e-5 --batch 32 --samples 8 --points 4 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 25 --eval-every 500 \
      --out results/train/droid_fast5x --export checkpoints/droid_fast5x
  fi
  [[ -f checkpoints/droid_fast5x/config.json ]] || return 1

  if [[ ! -f results/quant/q1v_p3_droid_fast5x.json || ! -f results/quant/q4a8_p3_droid_fast5x.json || ! -f results/quant/q4i8_p3_droid_fast5x.json ]]; then
    RUN_GPU=rtx run 50m calib_droid_5x python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/droid_fast5x --source droid --data data/droid101_dev.npz \
      --calib-lossy distilled --recipes q1v_p3,q4a8_p3,q4i8_p3 --suffix _droid_fast5x \
      --out results/fast5x/calib_droid_5x.json
  fi
  [[ -f results/quant/q1v_p3_droid_fast5x.json && -f results/quant/q4a8_p3_droid_fast5x.json && -f results/quant/q4i8_p3_droid_fast5x.json ]] || return 1

  local H_BLOCKS=0 H_HID=0
  if [[ -f results/fast5x/selected_head.json ]]; then
    H_BLOCKS="$(python3 -I -c "import json; print(int(json.load(open('results/fast5x/selected_head.json')).get('blocks', 0)))")"
    [[ "$H_BLOCKS" == "1" ]] && H_HID=384
  fi
  local HBASE=(--model checkpoints/droid_fast5x --cache-model checkpoints/pi05_droid_vllm
    --passes 1 --learn-grid --per-dim-noise --hidden "$H_HID" --heads 6 --blocks "$H_BLOCKS"
    --energy-weight 0.08 --whiten --calibrate-dev
    --samples 8 --batch 32 --lr 3e-4 --skip 2 --tail-weight 0.5
    --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/droid_fast5x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_droid_5x_fp8 python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q1v_p3_droid_fast5x --out results/train/droid_fast5x_h_fp8
  fi
  if [[ ! -f results/train/droid_fast5x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_droid_5x_q4 python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q4a8_p3_droid_fast5x --out results/train/droid_fast5x_h
  fi
  if [[ ! -f results/train/droid_fast5x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_droid_5x_orin python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q4i8_p3_droid_fast5x --out results/train/droid_fast5x_h_orin
  fi
  wait_bg
  [[ -f results/train/droid_fast5x_h_fp8/head.pt && -f results/train/droid_fast5x_h/head.pt && -f results/train/droid_fast5x_h_orin/head.pt ]] || return 1

  local FP8_BEST="${BASE_LEVERS},weights=q1v_p3_droid_fast5x,kernels=best,depth=skip:2,head=droid_fast5x_h_fp8,head_dtype=bf16"
  local FP8_TR="${BASE_LEVERS},weights=q1v_p3_droid_fast5x,kernels=triton,depth=skip:2,head=droid_fast5x_h_fp8,head_dtype=bf16"
  local Q4_SPEC="${BASE_LEVERS},weights=q4a8_p3_droid_fast5x,kernels=triton,depth=skip:2,head=droid_fast5x_h,head_dtype=bf16"
  local ORIN_SPEC="${BASE_LEVERS},weights=q4i8_p3_droid_fast5x,kernels=triton,depth=skip:2,head=droid_fast5x_h_orin,head_dtype=bf16"

  RUN_GPU=rtx run_bg 35m bench_droid_5x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$FP8_BEST' --wait-mode event \
      --pace-hz 15 --iters 400 --pace-iters 150 --out results/fast5x/droid_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 400 --pace-iters 150 --out results/fast5x/droid_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$ORIN_SPEC' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/droid_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 35m bench_droid_5x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$FP8_TR' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/droid_bench_l40s_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/droid_bench_l40s.json
  "
  RUN_GPU=l4 run_bg 35m bench_droid_5x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$FP8_TR' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/droid_bench_l4_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/droid_bench_l4.json
    python bench/edge_bench.py --model checkpoints/droid_fast5x --lossy '$ORIN_SPEC' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/droid_bench_l4_orin.json
  "
  if [[ -f data/droid101_test9.npz && -d results/r1_test9 ]]; then
    RUN_GPU=rtx run_bg 60m r1_test9_droid_5x python scripts/r1_sample.py --engine edge \
      --model checkpoints/droid_fast5x --data data/droid101_test9.npz \
      --configs "$FP8_BEST;$Q4_SPEC;$ORIN_SPEC" --out-dir results/fast5x/r1_test9_droid5x
  fi
  wait_bg
  if [[ -d results/fast5x/r1_test9_droid5x && -d results/r1_test9 ]]; then
    RUN_GPU=cpu run 30m score_r1_test9_droid_5x env R1_REF_DIR=results/r1_test9 \
      bash bench/score_r1_dir.sh results/fast5x/r1_test9_droid5x
  fi
}

# ============================================================================== Stage 5: Strict R1 droid-r1-2x

run_droid_r1_2x() {
  bootstrap_droid
  local DTR DTC
  IFS='|' read -r DTR DTC <<< "$(_droid_train_dirs)"
  local R1_PRESET="droid_r1_2x" R1_PASSES=2 R1_MV=4 R1_FFN=0 R1_KV_ONLY="4.6.8.10.12.14.15.16" R1_SKIP=0 R1_DEPTH="depth=kv:4.6.8.10.12.14.15.16"
  if [[ -f results/fast5x/preflight_ok.json ]]; then
    read -r R1_PRESET R1_PASSES R1_MV R1_FFN R1_KV_ONLY R1_SKIP R1_DEPTH <<< "$(python3 -I -c "
import json
s = json.load(open('results/fast5x/preflight_ok.json'))['droid_r1_2x']['selected']
print(s['arch_preset'], s['passes'], s['merge_vit'], s['ffn_keep'], s['kv_only'], s['skip'], s['depth_lever'])
")"
  fi
  local DEPTH_ARGS=() HEAD_DEPTH_ARGS=() ROOF_DEPTH_ARGS=() FFN_ARGS=()
  if [[ "$R1_KV_ONLY" != "none" ]]; then
    DEPTH_ARGS=(--kv-only "$R1_KV_ONLY")
    HEAD_DEPTH_ARGS=(--kv-only "$R1_KV_ONLY")
    ROOF_DEPTH_ARGS=(--kv-only "$R1_KV_ONLY")
  else
    DEPTH_ARGS=(--skip "$R1_SKIP")
    HEAD_DEPTH_ARGS=(--skip "$R1_SKIP")
    ROOF_DEPTH_ARGS=(--skip "$R1_SKIP")
  fi
  if [[ "$R1_FFN" -gt 0 ]]; then
    FFN_ARGS=(--ffn-keep "$R1_FFN" --ffn-ls)
  fi
  local INIT_SRC="checkpoints/a14_s2"
  [[ -f "$INIT_SRC/config.json" ]] || INIT_SRC="checkpoints/pi05_droid_vllm"
  echo "=== DROID strict-R1 2x track: preset=${R1_PRESET} asym192 merge=vit:${R1_MV} prop=both ${R1_DEPTH} ffn=${R1_FFN} passes=${R1_PASSES} (init=$INIT_SRC)"

  if [[ ! -f checkpoints/droid_r1_2x_s1/config.json ]]; then
    RUN_GPU=b200 run 130m distill_r1_2x_s1 python -m pi05_train.train_distill \
      --mode student --arch-preset "$R1_PRESET" --model checkpoints/pi05_droid_vllm --init-weights "$INIT_SRC" \
      "${FFN_ARGS[@]}" --tokens asym192 --merge-vit "$R1_MV" --prop both "${DEPTH_ARGS[@]}" \
      --whiten-cache --kv-weight 0.25 --tok-weight 0.25 --meanflow-weight 0.25 --energy-weight 0.05 \
      --ema 0.999 --lr 3e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 75 --eval-every 1500 \
      --out results/train/droid_r1_2x_s1 --export checkpoints/droid_r1_2x_s1
  fi
  [[ -f checkpoints/droid_r1_2x_s1/config.json ]] || return 1
  if [[ ! -f checkpoints/droid_r1_2x_s1_pert/config.json ]]; then
    RUN_GPU=b200 run_bg 75m distill_r1_2x_s1_pert python -m pi05_train.train_distill \
      --mode student --arch-preset "$R1_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_r1_2x_s1 --whiten-cache \
      --targets online --augment 0.65 --augment-mode r1_perturb \
      --tokens asym192 --merge-vit "$R1_MV" --prop both "${DEPTH_ARGS[@]}" \
      --kv-weight 0.25 --tok-weight 0.30 --ema 0.999 --lr 2e-5 --batch 32 --samples 4 --points 3 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 40 --eval-every 1000 \
      --out results/train/droid_r1_2x_s1_pert --export checkpoints/droid_r1_2x_s1_pert
  fi
  if [[ ! -f checkpoints/droid_r1_2x_s1_end/config.json ]]; then
    RUN_GPU=b200 run_bg 65m distill_r1_2x_s1_end python -m pi05_train.train_distill \
      --mode student --arch-preset "$R1_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_r1_2x_s1 --whiten-cache \
      --tokens asym192 --merge-vit "$R1_MV" --prop both "${DEPTH_ARGS[@]}" \
      --objective endpoint --passes "$R1_PASSES" --energy-weight 0.10 \
      --kv-weight 0.15 --tok-weight 0.15 --ema 0.999 --lr 1.5e-5 --batch 32 --samples 4 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 35 --eval-every 1000 \
      --out results/train/droid_r1_2x_s1_end --export checkpoints/droid_r1_2x_s1_end
  fi
  wait_bg
  [[ -f checkpoints/droid_r1_2x_s1_pert/config.json && -f checkpoints/droid_r1_2x_s1_end/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_r1_2x_soup/config.json ]]; then
    RUN_GPU=rtx run 30m soup_r1_2x python -m pi05_train.soup \
      --teacher checkpoints/pi05_droid_vllm --schedule "euler${R1_PASSES}" \
      --candidates checkpoints/droid_r1_2x_s1,checkpoints/droid_r1_2x_s1_pert,checkpoints/droid_r1_2x_s1_end \
      --dev data/droid101_dev.npz --eval-frames 64 --perturb-dev --pert-frames 48 --eval-samples 8 \
      --out checkpoints/droid_r1_2x_soup --report results/fast5x/soup_droid_r1_2x.json
  fi
  [[ -f checkpoints/droid_r1_2x_soup/config.json ]] || return 1

  if [[ ! -f checkpoints/droid_r1_2x_s2a/config.json ]]; then
    RUN_GPU=b200 run 45m qat_r1_2x_s2a python -m pi05_train.train_distill \
      --mode student --arch-preset "$R1_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_r1_2x_soup --treewy --treewy-lr 1e-3 --qat-recipe q4a8_p3_rtn --whiten-cache \
      --targets online --augment 0.30 --augment-mode r1_perturb \
      --tokens asym192 --merge-vit "$R1_MV" --prop both "${DEPTH_ARGS[@]}" \
      --kv-weight 0.15 --tok-weight 0.20 --ema 0.999 --lr 1.2e-5 --batch 32 --samples 4 --points 4 \
      --train "$DTR" --dev data/droid101_dev.npz \
      --max-minutes 20 --eval-every 400 \
      --out results/train/droid_r1_2x_s2a --export checkpoints/droid_r1_2x_s2a
  fi
  [[ -f checkpoints/droid_r1_2x_s2a/config.json ]] || return 1
  if [[ ! -f checkpoints/droid_r1_2x/config.json ]]; then
    RUN_GPU=b200 run 55m qat_r1_2x_s2 python -m pi05_train.train_distill \
      --mode student --arch-preset "$R1_PRESET" --model checkpoints/pi05_droid_vllm \
      --init-weights checkpoints/droid_r1_2x_s2a --treewy --treewy-lr 1e-3 --qat-recipe q4a8_p3_rtn --freeze-vision --whiten-cache \
      --tokens asym192 --merge-vit "$R1_MV" --prop both "${DEPTH_ARGS[@]}" \
      --kv-weight 0.10 --tok-weight 0.0 --meanflow-weight 0.30 --energy-weight 0.06 \
      --ema 0.999 --lr 1.2e-5 --batch 32 --samples 6 --points 4 \
      --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz \
      --max-minutes 25 --eval-every 500 \
      --out results/train/droid_r1_2x --export checkpoints/droid_r1_2x
  fi
  [[ -f checkpoints/droid_r1_2x/config.json ]] || return 1

  if [[ ! -f results/quant/q1v_p3_droid_r1_2x.json || ! -f results/quant/q4a8_p3_droid_r1_2x.json || ! -f results/quant/q4i8_p3_droid_r1_2x.json ]]; then
    RUN_GPU=rtx run 60m calib_r1_2x python scripts/calibrate_quant.py --engine torch \
      --model checkpoints/droid_r1_2x --source droid --data data/droid101_dev.npz \
      --calib-lossy distilled --recipes q1v_p3,q4a8_p3,q4i8_p3 --suffix _droid_r1_2x \
      --out results/fast5x/calib_droid_r1_2x.json
  fi
  [[ -f results/quant/q1v_p3_droid_r1_2x.json && -f results/quant/q4a8_p3_droid_r1_2x.json && -f results/quant/q4i8_p3_droid_r1_2x.json ]] || return 1

  local HBASE=(--model checkpoints/droid_r1_2x --cache-model checkpoints/pi05_droid_vllm
    --passes "$R1_PASSES" --learn-grid --per-dim-noise --hidden 384 --heads 6 --blocks 1
    --energy-weight 0.08 --whiten --calibrate-dev
    --samples 8 --batch 32 --lr 3e-4 "${HEAD_DEPTH_ARGS[@]}" --tail-weight 0.5
    --train "$DTR" --teacher-cache "$DTC" --dev data/droid101_dev.npz
    --steps 15000 --max-minutes 35 --eval-every 2000)
  if [[ ! -f results/train/droid_r1_2x_h_fp8/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_r1_2x_fp8 python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q1v_p3_droid_r1_2x --out results/train/droid_r1_2x_h_fp8
  fi
  if [[ ! -f results/train/droid_r1_2x_h/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_r1_2x_q4 python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q4a8_p3_droid_r1_2x --out results/train/droid_r1_2x_h
  fi
  if [[ ! -f results/train/droid_r1_2x_h_orin/head.pt ]]; then
    RUN_GPU=b200 run_bg 100m head_r1_2x_orin python -m pi05_train.train_sampler "${HBASE[@]}" \
      --weights q4i8_p3_droid_r1_2x --out results/train/droid_r1_2x_h_orin
  fi
  wait_bg
  [[ -f results/train/droid_r1_2x_h_fp8/head.pt && -f results/train/droid_r1_2x_h/head.pt && -f results/train/droid_r1_2x_h_orin/head.pt ]] || return 1

  local R1_BASE="tokens=asym192,merge=vit:${R1_MV},prop=both"
  local FP8_BEST="${R1_BASE},weights=q1v_p3_droid_r1_2x,kernels=best,${R1_DEPTH},head=droid_r1_2x_h_fp8,head_dtype=bf16"
  local FP8_TR="${R1_BASE},weights=q1v_p3_droid_r1_2x,kernels=triton,${R1_DEPTH},head=droid_r1_2x_h_fp8,head_dtype=bf16"
  local Q4_SPEC="${R1_BASE},weights=q4a8_p3_droid_r1_2x,kernels=triton,${R1_DEPTH},head=droid_r1_2x_h,head_dtype=bf16"
  local ORIN_SPEC="${R1_BASE},weights=q4i8_p3_droid_r1_2x,kernels=triton,${R1_DEPTH},head=droid_r1_2x_h_orin,head_dtype=bf16"

  RUN_GPU=rtx run_bg 40m bench_r1_2x_rtx bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$FP8_BEST' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/r1_2x_bench_rtx_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 300 --pace-iters 150 --out results/fast5x/r1_2x_bench_rtx.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$ORIN_SPEC' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/r1_2x_bench_rtx_orin.json
  "
  RUN_GPU=l40s run_bg 40m bench_r1_2x_l40s bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$FP8_TR' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/r1_2x_bench_l40s_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 250 --pace-iters 120 --out results/fast5x/r1_2x_bench_l40s.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$ORIN_SPEC' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/r1_2x_bench_l40s_orin.json
  "
  RUN_GPU=l4 run_bg 45m bench_r1_2x_l4 bash -c "
    set -euo pipefail
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$FP8_TR' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/r1_2x_bench_l4_fp8.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$Q4_SPEC' --wait-mode event \
      --pace-hz 15 --iters 200 --pace-iters 100 --out results/fast5x/r1_2x_bench_l4.json
    python bench/edge_bench.py --model checkpoints/droid_r1_2x --lossy '$ORIN_SPEC' --wait-mode event \
      --pace-hz 15 --iters 150 --pace-iters 80 --out results/fast5x/r1_2x_bench_l4_orin.json
  "
  if [[ -f data/droid101_test9.npz && -d results/r1_test9 ]]; then
    RUN_GPU=rtx run_bg 75m r1_test9_droid_r1_2x python scripts/r1_sample.py --engine edge \
      --model checkpoints/droid_r1_2x --data data/droid101_test9.npz \
      --configs "$FP8_BEST;$Q4_SPEC;$ORIN_SPEC" --out-dir results/fast5x/r1_test9_droid_r1_2x
  fi
  wait_bg

  RUN_GPU=cpu run 10m roofline_r1_2x env CUDA_VISIBLE_DEVICES= python bench/roofline.py \
    --model checkpoints/droid_r1_2x --head results/train/droid_r1_2x_h/head.pt \
    --lane-prefix r1_2x --recipe q1v_p3,q4a8_p3,q4i8_p3 \
    --passes "$R1_PASSES" --merge-vit "$R1_MV" --img-tokens 192 --tokens-mode asym192 "${ROOF_DEPTH_ARGS[@]}" \
    --measured-edge r1_2x-q1v_p3:rtx=results/fast5x/r1_2x_bench_rtx_fp8.json \
    --measured-edge r1_2x-q1v_p3:l40s=results/fast5x/r1_2x_bench_l40s_fp8.json \
    --measured-edge r1_2x-q1v_p3:l4=results/fast5x/r1_2x_bench_l4_fp8.json \
    --measured-edge r1_2x-q4a8_p3:rtx=results/fast5x/r1_2x_bench_rtx.json \
    --measured-edge r1_2x-q4a8_p3:l40s=results/fast5x/r1_2x_bench_l40s.json \
    --measured-edge r1_2x-q4a8_p3:l4=results/fast5x/r1_2x_bench_l4.json \
    --measured-edge r1_2x-q4i8_p3:rtx=results/fast5x/r1_2x_bench_rtx_orin.json \
    --measured-edge r1_2x-q4i8_p3:l40s=results/fast5x/r1_2x_bench_l40s_orin.json \
    --measured-edge r1_2x-q4i8_p3:l4=results/fast5x/r1_2x_bench_l4_orin.json \
    --out results/fast5x/roofline_droid_r1_2x.json

  if [[ -d results/fast5x/r1_test9_droid_r1_2x && -d results/r1_test9 ]]; then
    RUN_GPU=cpu run 30m score_r1_test9_droid_r1_2x env R1_REF_DIR=results/r1_test9 \
      bash bench/score_r1_dir.sh results/fast5x/r1_test9_droid_r1_2x
  fi
}

case "$STAGE" in
  preflight)      run_preflight ;;
  libero_fast5x)  run_libero_fast5x ;;
  droid_expand)   run_droid_expand ;;
  droid_fast5x)   run_droid_fast5x ;;
  droid_r1_2x)    run_droid_r1_2x ;;
  all)
    run_preflight && run_libero_fast5x && run_droid_expand && run_droid_fast5x && run_droid_r1_2x
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2 ;;
esac

RUN_GPU=cpu run 5m scorecard_5x python3 -I scripts/run_phase3_program.py --stage scorecard
finish "fast5x_${STAGE}"
