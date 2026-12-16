#!/usr/bin/env bash
# Trained track, second round (after bench/t1_job.sh, job 1467):
#  1. the training model's checks again (its attention now folds the query heads into rows: pi05_train/model.py mqa);
#  2. the teacher cache (pi05_train/teacher_cache.py: openpi's 10-step velocities for every training frame, 8 noises);
#  3. T1 sampler heads from the cache: 1 pass with a larger head (1024 wide, 2 blocks); 2 passes with a learned grid
#     (job 1467's 2-pass run ran out of memory in the math attention backend);
#  4. T2 layout compressors from the cache (lever tokens=learned): every content token kept plus 16 summary tokens per
#     camera for the letterbox padding (c1x1p3x2: 352 image tokens); content in 1x2 cells plus 8 padding summaries per
#     camera (c1x2p3x4: 176);
#  5. the engine on C4's levers: R1 arms of the new add-ons, their pairs, and t2_p22 with the compressor's new bf16
#     runtime (job 1467 screened it in fp32); scored; a latency ladder against C4.
#   scripts/gpu_submit.sh --time 10:30:00 --name t2 [--after ID] bash bench/t2_job.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
echo "t2 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=12
. bench/job_common.sh   # run, finish
T=results/train
TC=data/teacher_cache/s8
run 25m t2_check python -m pi05_train.check --out $T/check_t2.json
run 90m t2_tcache python -m pi05_train.teacher_cache --out $TC
TCA=()
if python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' \
    $TC/meta.json 2> /dev/null; then
  TCA=(--teacher-cache $TC)
else
  echo "teacher cache incomplete: the runs below use the live teacher"
fi
run 100m t1c_k1 python -m pi05_train.train_sampler --passes 1 --hidden 1024 --blocks 2 --steps 30000 \
  --max-minutes 90 --eval-every 2000 "${TCA[@]}" --out $T/t1c_k1
run 100m t1c_k2 python -m pi05_train.train_sampler --passes 2 --t-mid 0.5 --learn-grid --hidden 1024 --blocks 2 \
  --steps 30000 --max-minutes 90 --eval-every 2000 "${TCA[@]}" --out $T/t1c_k2
run 110m t2c_c1 python -m pi05_train.train_tokens --layout c1x1p3x2 --steps 30000 --max-minutes 100 \
  --eval-every 2000 "${TCA[@]}" --out $T/t2c_c1
run 110m t2c_c2 python -m pi05_train.train_tokens --layout c1x2p3x4 --steps 30000 --max-minutes 100 \
  --eval-every 2000 "${TCA[@]}" --out $T/t2c_c2

# 5. engine: C4's levers plus the add-ons that exist (a failed training run drops its arms)
. bench/kernel_flags.sh
B="weights=q1v,kernels=best,depth=skip:1"
C4="schedule=warp4s070,$B,noise=1.03"
SPECS=()
RUNGS="C4:$C4"
add() { SPECS+=("$2"); RUNGS+=";$1:$2"; }
HEADS=()
for h in t1c_k1 t1c_k2; do
  [[ -f $T/$h/head.pt ]] && { add "H_$h" "$B,head=$h"; HEADS+=("$h"); }
done
for c in t2c_c1 t2c_c2; do
  [[ -f $T/$c/compressor.pt ]] || continue
  add "L_$c" "tokens=learned,schedule=warp4s070,$B,noise=1.03,compress=$c"
  for h in "${HEADS[@]}"; do add "L_${c}_$h" "tokens=learned,$B,compress=$c,head=$h"; done
done
[[ -f $T/t2_p22/compressor.pt ]] && add P22bf16 "tokens=pool2,schedule=warp4s070,$B,noise=1.03,compress=t2_p22"
CONFIGS=$(IFS=';'; echo "${SPECS[*]}")
echo "engine arms: $CONFIGS"
if [[ ${#SPECS[@]} -gt 0 ]]; then
  run 120m r1_t2 python scripts/r1_sample.py --configs "$CONFIGS" --out-dir results/r1_t2
  run 45m score_t2 bash bench/score_r1_dir.sh results/r1_t2
  run 30m ladder_t2 python bench/ladder.py --baseline-iters 0 --rungs "$RUNGS" --out results/ladder_t2.json
fi
finish t2
