#!/usr/bin/env bash
# Phase 3 of the plan of 2026-12-19: the scene arms on dev (fix 5), what the derivative policy's image-change check cannot see. The rules are
# in results/REPORT.md: "Rules written before the data" (08:57), and its amendment (13:05) written before any 512-frame sample.
#   scripts/modal_jobs.sh submit scene512 bash bench/scene_job.sh [run, default i7] [frames, default 512]
# frames 128: the first run (12:40), every 4th clean frame, where even the null failed R1's mean-shift row. 512: all the clean frames.
# Samples (RTX, at once): the paste frame set's lossless reference, null and A17 (scripts/r1_sample.py --kinds paste --no-clean); the lane's
# jump and paste arms (64 samples, 6 shards); and, if missing, one lane sample per frame of the bridge and news arms for the per-patch change
# of SigLIP's states, which depends on the images only. Then on the CPU: the run with its fixed rules on all arms
# (results/scene<512>_fixed_<run>.json), A17 alone on jump and paste (size limit 0), the null and A17 against the paste set's reference
# (results/check/paste<512>_gate_{null,a17}.json), and the scene rule's choice (results/scene<512>_rule_<run>.json).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs results/check
LOG=results/logs
TAIL_LINES=40
. bench/job_common.sh   # run, run_bg, wait_bg, run_shards, finish
. bench/kernel_flags.sh
N="${1:-i7}"
F="${2:-512}"
[[ $F == 128 || $F == 512 ]] || { echo "frames: 128 or 512"; exit 2; }
SFX=$([[ $F == 128 ]] || echo "$F")            # 128: the first run's names
STRIDE=$((512 / F))
D=data/droid101_dev.npz
A17="weights=q1v_a14_s2,kernels=best,depth=skip:2,head=a17_h"
FULL="weights=q1v,kernels=best,schedule=euler10"  # the original model's lane as job dr1_i7 ran it
PASTE=results/r1_dev_paste$SFX
SCENE=results/r1_lane_${N}${SFX:+_s$SFX}        # the jump and paste files; bridge and news stay results/r1_lane_<run> (job dr1_i7)
[[ -f data/droid101_dev_prev7.npz && -f data/droid101_dev_prev.npz && -f data/droid101_dev_hist.npz ]] || {
  echo "dev's _prev7, _prev or _hist file is missing"; exit 1; }
compgen -G "${SCENE}_jump_s*.npz" >/dev/null && { echo "${SCENE}_jump_* exists: not overwritten"; exit 1; }
echo "scene job ${PI05_JOB:-local} at $(date -Is): run $N, $F frames (stride $STRIDE), paste set $PASTE, lane $SCENE"
export RUN_GPU=rtx
for arm in ref null; do
  run_bg 90m r1p${SFX}_$arm python scripts/r1_sample.py --data $D --arms $arm --kinds paste --no-clean --per-kind $F --stride $STRIDE \
    --out-dir $PASTE
done
run_bg 90m r1p${SFX}_a17 python scripts/r1_sample.py --model checkpoints/a14_s2 --data $D --configs "$A17" --kinds paste --no-clean \
  --per-kind $F --stride $STRIDE --out-dir ${PASTE}_a17
compgen -G "results/r1_lane_${N}_dh_bridge_s*.npz" >/dev/null || run_bg 60m r1_lane_${N}_dh python scripts/r1_sample_derivative_lane.py \
  --student checkpoints/$N --data $D --arms bridge,news --samples 1 --full-levers "$FULL" --out results/r1_lane_${N}_dh
run_shards 6 120m r1_lane_${N}_scene$SFX python scripts/r1_sample_derivative_lane.py --student checkpoints/$N --data $D --arms jump,paste \
  --scene-frames $F --full-levers "$FULL" --out $SCENE
wait_bg
unset RUN_GPU
PASTE_FB=$(ls ${PASTE}_a17/cand__*.npz 2>/dev/null | head -n 1)
[[ -n $PASTE_FB ]] || { echo "no A17 samples of the paste set"; FAILED_STEPS+=("r1p_a17_missing"); finish scene; exit 1; }
SC=(--scene-prefix $SCENE --paste-ref $PASTE --paste-fallback "$PASTE_FB")
export RUN_GPU=cpu
run_bg 90m score_scene${SFX}_fixed env CUDA_VISIBLE_DEVICES= python bench/derivative_lane_score.py results/r1_lane_$N --limits 1.85 \
  "${SC[@]}" --json results/scene${SFX}_fixed_$N.json
run_bg 60m score_scene${SFX}_a17only env CUDA_VISIBLE_DEVICES= python bench/derivative_lane_score.py results/r1_lane_$N --limits 0 \
  --arms jump,paste "${SC[@]}" --json results/scene${SFX}_a17only_$N.json
for c in null a17; do  # A17 with its own spread rule, as R1's tables judge a sampler head (--step-reduction: 0.80-1.05; since 14:10)
  CAND=$([[ $c == null ]] && ls $PASTE/null__*.npz | head -n 1 || echo "$PASTE_FB")
  SR=$([[ $c == a17 ]] && echo --step-reduction)
  run_bg 30m paste${SFX}_gate_$c env CUDA_VISIBLE_DEVICES= python scripts/dist_gate.py compare "$(ls $PASTE/ref__*.npz | head -n 1)" "$CAND" \
    --null "$(ls $PASTE/null__*.npz | head -n 1)" --frames-file $D $SR --out results/check/paste${SFX}_gate_$c.json
done
run_bg 240m score_scene${SFX}_rule env CUDA_VISIBLE_DEVICES= python bench/derivative_lane_score.py results/r1_lane_$N --limits 1.85 \
  "${SC[@]}" --scene-from results/r1_lane_${N}_dh --scene-stats max,top8,mean --scene-limits p99,p98,p95,p90,p85,p80 \
  --json results/scene${SFX}_rule_$N.json
wait_bg
finish scene$SFX
