#!/usr/bin/env bash
# f3 (2026-12-17): the difference policy with LoRA adapters on a1_pool (pi05_train/train_diff.py --rank), with or without layer reuse
# (pi05_train/reuse.py). f2, the same with every weight trained, made the model worse and was stopped.
#   scripts/modal_jobs.sh submit <name>_start bash bench/f3_job.sh start <name> <reuse|-> [minutes] [lr]     a trial on the RTX
#   scripts/modal_jobs.sh submit <name> bash bench/f3_job.sh train <name> <reuse|-> [minutes] [lr]           on a B200, then R1 on dev
#   scripts/modal_jobs.sh submit <name>_r1 bash bench/f3_job.sh r1 <name> - <the trial's minutes> <lr>     a finished --derivative trial: export
#     (its time is up, so nothing is trained) and R1's samples on dev; then bench/derivative_score.py results/r1_dev_<name>_bridge ..._news
#     GPU=rtx WORKERS=8 in front (env ...): on the RTX, which trains adapters at 14 frames/s for less than half the price
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
TAIL_LINES=14
. bench/job_common.sh   # run, finish
N="${2:?name}" R="${3:?reuse or -}" MIN="${4:-}" LR="${5:-5e-5}"
OPT=(--student "${STUDENT:-checkpoints/a1_pool}" --tokens pool2 --time 0.7 --rank 32 --lr "$LR" --load-limit 12)
[[ $R == - ]] || OPT+=(--reuse "$R")
OPT+=(${EXTRA:-})  # e.g. EXTRA="--aug-both 0.5"
train() {  # train <timeout> <step name> <options...>; once more on another machine when the first one loads too slowly
  local t="$1" step="$2" k
  shift 2
  for k in 1 2 3; do
    FAILED_STEPS=()
    run "$t" "$step" python -m pi05_train.train_diff "${OPT[@]}" "$@"
    grep -q "^\[load\] over --load-limit" "$LOG/$step.log" || break
  done
}
case "${1:?start, train or r1}" in
  r1)
    [[ -f results/train/${N}_start/student.pt ]] || { echo "no results/train/${N}_start/student.pt"; exit 1; }
    RUN_GPU=rtx run 40m export_$N python -m pi05_train.train_diff "${OPT[@]}" --max-minutes "${MIN:?minutes of the trial}" --auto-resume --workers 4 \
      --eval-every 100000 --out results/train/${N}_start --export checkpoints/$N
    [[ -f checkpoints/$N/config.json ]] || { finish "${N}_r1"; exit 1; }
    RUN_GPU=rtx run_shards 3 90m r1_dev_$N python scripts/r1_sample_small_derivative.py --student checkpoints/$N --out results/r1_dev_$N
    finish "${N}_r1" ;;
  start)
    export RUN_GPU=rtx
    train 45m ${N}_start --max-minutes "${MIN:-20}" --eval-every 200 --workers 8 --out results/train/${N}_start
    finish "${N}_start" ;;
  train)
    RUN_GPU="${GPU:-b200}" train 240m train_$N --max-minutes "${MIN:-120}" --auto-resume --workers "${WORKERS:-14}" --out results/train/$N \
      --export checkpoints/$N
    [[ ${#FAILED_STEPS[@]} -eq 0 ]] || { finish "$N"; exit 1; }
    if [[ " ${EXTRA:-} " == *" --derivative "* ]]; then  # score afterwards with bench/derivative_score.py
      RUN_GPU=rtx run_shards 3 90m r1_dev_$N python scripts/r1_sample_small_derivative.py --student checkpoints/$N --out results/r1_dev_$N
      finish "$N"
      exit
    fi
    run 60m diff_r1_dev_$N python scripts/r1_sample_diff.py --student checkpoints/$N --tokens pool2 --time 0.7 \
      --data data/droid101_dev.npz --out-dir results/r1_dev_diff_$N
    run 30m score_diff_dev_$N env R1_REF_DIR=results/r1_dev bash bench/score_r1_dir.sh results/r1_dev_diff_$N
    finish "$N" ;;
esac
