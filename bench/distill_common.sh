# Sourced by bench/d*_job.sh and bench/s*_job.sh after bench/job_common.sh and bench/kernel_flags.sh: evaluate one
# distilled checkpoint (pi05_train/train_distill.py --export checkpoints/<name>).
#   distill_eval <name> <levers>    levers: the LossyConfig the model was trained under ("" for none), e.g.
#                                   "tokens=pool2,depth=skip:1"
# 1. FP8 calibration on the model's own lane (q1a_<name>) and the q1v derivation (q1v_<name>, FP8 SigLIP qkv added);
#    q1a_<name> is deleted afterwards (2.4 GB; q1v_<name> holds every tensor).
# 2. R1 arms on the checkpoint, scored against the original model's reference and null (bench/score_r1_dir.sh):
#      the levers alone in bf16 with openpi's 10 steps     (what the distillation reached)
#      C4's schedule, q1v_<name>, kernels=best, the levers (deployable, no sampler head); a model trained for its own
#      sampler (levers with schedule=, e.g. the one-pass schedule=euler1) keeps it: q1v_<name>, kernels=best, levers
distill_eval() {
  local name=$1 lev=$2 ck="checkpoints/$1"
  [[ -f $ck/config.json ]] || { echo "no checkpoint $ck: skipping its evaluation"; return 0; }
  # calibrate with every layer running: under depth=skip:N the skipped MLPs never run, and calibrate_quant.py stops
  # on modules without statistics (job d1, 2026-12-15). C4's q1v was also calibrated without the skip and deployed
  # with it.
  local calib_lev
  # (likewise vitdrop=A:B: its SigLIP layers never run; 2026-12-16)
  calib_lev=$(printf '%s' "$lev" | tr ',' '\n' | grep -v -E '^(depth|vitdrop)=' | paste -sd, -)
  calib_lev=${calib_lev:-lossless}
  if [[ ! -f results/quant/q1v_$name.json ]]; then
    run 40m calib_$name python scripts/calibrate_quant.py --model "$ck" --recipes q1a --suffix "_$name" \
      --calib-lossy "$calib_lev" --out "results/calib_$name.json"
    run 20m derive_$name env CUDA_VISIBLE_DEVICES= python scripts/derive_artifact.py --base "q1a_$name" \
      --add siglip_qkv:fp8_channel --act siglip_qkv:fp8_token --keep-bias --name "q1v_$name"
    [[ -f results/quant/q1v_$name.json ]] && rm -f "results/quant/q1a_$name.json" "results/quant/q1a_$name.safetensors"
  fi
  local cfgs="${lev:-schedule=euler10}" dep="schedule=warp4s070,weights=q1v_$name,kernels=best${lev:+,$lev},noise=1.03"
  [[ $lev == *schedule=* ]] && dep="weights=q1v_$name,kernels=best,$lev"
  [[ -f results/quant/q1v_$name.json ]] && cfgs+=";$dep"
  echo "R1 arms on $ck: $cfgs"
  run 90m "r1_$name" python scripts/r1_sample.py --model "$ck" --configs "$cfgs" --out-dir "results/r1_$name"
  run 30m "score_$name" bash bench/score_r1_dir.sh "results/r1_$name"
}
