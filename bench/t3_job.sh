#!/usr/bin/env bash
# Round 3 of the add-on track (pi05_droid stays frozen), on the 2-pass head that passed R1 in round 2:
#   H2 = weights=q1v,kernels=best,depth=skip:1,head=t1c_k2 (8.95 ms p50 in job 1474)
#  1. freeze_check: the fast lane's freeze=img:L against the reference model on the golden inputs (bench/freeze_check.py)
#  2. engine arms, R1 and latency; each is training-free:
#       weights=q1v4e      every expert linear as int4 with group-128 scales (round to nearest; rtn4e passed R1 alone),
#                          on the skinny split-K kernels (WFMT 2)
#       weights=q1vb       FP8 expert attention projections (weight-only)
#       head_dtype=bf16    the head's parameters in bf16
#       freeze=img:L       image rows K/V-only from prefix layer L on (CPU probe on 12 dev frames: img:15 moves actions
#                          a twentieth as much as depth=skip:2, img:14 more than it)
#       the passing ones together, and C4 with q1v4e or with freeze=img:15
#  3. t1d_k1: a 1-pass head with 4 blocks for 3 h (round 2's 2-block head failed R1), then its arm, R1 and latency.
# Parts (the first argument; default all, in this order): engine (1 and 2) and head (3). On Modal, two jobs at once:
#   scripts/modal_jobs.sh submit t3e bash bench/t3_job.sh engine
#   scripts/modal_jobs.sh submit t3h bash bench/t3_job.sh head
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/train
LOG=results/logs
PART="${1:-all}"
[[ $PART == all || $PART == engine || $PART == head ]] || { echo "unknown part $PART (all, engine, head)" >&2; exit 2; }
echo "t3 job ($PART) ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
TAIL_LINES=14
. bench/job_common.sh   # run, finish
T=results/train
TC=data/teacher_cache/s8
FREEZE=(15 14)  # the CPU probe's cliff: from layer 15 d2 0.009, from 14 0.27 (skip:2 0.18)
. bench/kernel_flags.sh
B="weights=q1v,kernels=best,depth=skip:1"
C4="schedule=warp4s070,$B,noise=1.03"
H2="$B,head=t1c_k2"
if [[ $PART != head ]]; then
run 30m freeze_check python bench/freeze_check.py $(printf -- '--freeze %s ' "${FREEZE[@]}") --base "$B" \
  --out results/freeze_check.json

SPECS=()
RUNGS="C4:$C4;H2:$H2"
add() { SPECS+=("$2"); RUNGS+=";$1:$2"; }
add H2_q4e "weights=q1v4e,kernels=best,depth=skip:1,head=t1c_k2"
add H2_qb "weights=q1vb,kernels=best,depth=skip:1,head=t1c_k2"
add H2_hb "$H2,head_dtype=bf16"
for L in "${FREEZE[@]}"; do add "H2_f$L" "$H2,freeze=img:$L"; done
add H2_all "weights=q1v4e,kernels=best,depth=skip:1,head=t1c_k2,head_dtype=bf16,freeze=img:15"
add C4_q4e "schedule=warp4s070,weights=q1v4e,kernels=best,depth=skip:1,noise=1.03"
add C4_f15 "$C4,freeze=img:15"  # the training-free track: C4 with the late exit
CONFIGS=$(IFS=';'; echo "${SPECS[*]}")
echo "engine arms: $CONFIGS"
run 120m r1_t3 python scripts/r1_sample.py --configs "$CONFIGS" --out-dir results/r1_t3
run 45m score_t3 bash bench/score_r1_dir.sh results/r1_t3
run 40m ladder_t3 python bench/ladder.py --baseline-iters 0 --rungs "$RUNGS" --out results/ladder_t3.json
fi
[[ $PART == engine ]] && { finish "t3 $PART"; exit; }

run 190m t1d_k1 python -m pi05_train.train_sampler --passes 1 --hidden 1024 --blocks 4 --steps 60000 \
  --max-minutes 180 --eval-every 4000 --teacher-cache $TC --out $T/t1d_k1
if [[ -f $T/t1d_k1/head.pt ]]; then
  K1="$B,head=t1d_k1"
  run 30m r1_t3b python scripts/r1_sample.py --configs "$K1" --out-dir results/r1_t3b
  run 30m score_t3b bash bench/score_r1_dir.sh results/r1_t3b
  run 20m ladder_t3b python bench/ladder.py --baseline-iters 0 --rungs "H2:$H2;K1:$K1" --out results/ladder_t3b.json
fi
finish "t3 $PART"
