# Sourced by the bench/*_job.sh scripts (LOG must be set): run steps with their own timeout, keep going after a failure,
# and report failures at the end. The Python scripts catch exceptions per section to keep partial results, so an exit
# code of 0 does not mean success: a failed main section prints "[status] FAILED", which also counts as a failed step.
# Other failed sections (say, a kernel provider that does not support this GPU) are counted in the step's line only.
# Under Modal (scripts/modal_app.py sets PI05_DISPATCH) each step runs in its own container, chosen by step_gpu.
FAILED_STEPS=()
step_gpu() {  # step_gpu <command...>: where a step runs under Modal (scripts/modal_app.py)
  if [[ -n ${RUN_GPU:-} ]]; then echo "$RUN_GPU"; return; fi
  case " $* " in
    *" -m pi05_train.train_"* | *" -m pi05_train.teacher_cache "*) echo "${TRAIN_GPU:-b200}" ;;  # training
    " env CUDA_VISIBLE_DEVICES= "* | *" bench/score_r1_dir.sh "* | *"/ni_libero.py "* | *"/libero_train_shards.py "*)
      echo cpu ;;
    *" bench/libero_job.sh "*) echo rtxw ;;  # 10 LIBERO workers rendering on the CPU: 32 CPUs
    *) echo rtx ;;  # evaluation, latency and everything else: the deployment GPU
  esac
}
run() {  # run <timeout> <name> <command...>; output in $LOG/<name>.log, its last ${TAIL_LINES:-30} lines here
  local t="$1" name="$2" rc sections note="" where=""
  shift 2
  [[ -n ${PI05_DISPATCH:-} ]] && where=$(step_gpu "$@")
  echo "=== $name ($(date +%T), timeout $t${where:+, on $where})"
  if [[ -n $where ]]; then
    python3 -I "${PI05_ROOT:-.}/scripts/modal_dispatch.py" --gpu "$where" --timeout "$t" --log "$LOG/$name.log" -- "$@"
  else
    timeout --signal=INT --kill-after=30 "$t" "$@" > "$LOG/$name.log" 2>&1
  fi
  verdict "$name" $?
}
verdict() {  # verdict <name> <exit status>: the step's result line and the tail of its log (run, run_shards)
  local name="$1" rc="$2" sections note=""
  sections=$(grep -c -E '^\[.*\] FAILED|^FAILED |"error":' "$LOG/$name.log")
  [[ $sections -gt 0 ]] && note=", $sections failed sections"
  if [[ $rc -ne 0 ]] || grep -q '^\[status\] FAILED' "$LOG/$name.log"; then
    FAILED_STEPS+=("$name")
    note+=" -> FAILED"
  fi
  echo "=== $name rc=$rc$note"
  tail -n "${TAIL_LINES:-30}" "$LOG/$name.log"
}
run_shards() {  # run_shards <S> <timeout> <name> <command...>: S copies of a step with SHARD=s/S in their environment,
  # logs $LOG/<name>_s<s>.log. Under Modal at once, one container each; elsewhere one after another.
  local n="$1" t="$2" name="$3" s
  shift 3
  if [[ -z ${PI05_DISPATCH:-} ]]; then
    for ((s = 0; s < n; s++)); do SHARD="$s/$n" run "$t" "${name}_s$s" "$@"; done
    return
  fi
  local where pids=() rcs=()
  where=$(step_gpu "$@")
  echo "=== $name: $n copies at once ($(date +%T), timeout $t, on $where)"
  for ((s = 0; s < n; s++)); do
    SHARD="$s/$n" python3 -I "${PI05_ROOT:-.}/scripts/modal_dispatch.py" --gpu "$where" --timeout "$t" \
      --log "$LOG/${name}_s$s.log" -- "$@" &
    pids+=($!)
  done
  for ((s = 0; s < n; s++)); do
    wait "${pids[$s]}"
    rcs+=($?)
  done
  for ((s = 0; s < n; s++)); do verdict "${name}_s$s" "${rcs[$s]}"; done
}
BG_PIDS=() BG_NAMES=()
run_bg() {  # run_bg <timeout> <name> <command...>: as run, but under Modal in its own container in the background
  # until wait_bg (elsewhere it runs at once, in the foreground)
  if [[ -z ${PI05_DISPATCH:-} ]]; then run "$@"; return; fi
  local t="$1" name="$2" where
  shift 2
  where=$(step_gpu "$@")
  echo "=== $name ($(date +%T), timeout $t, on $where, in the background)"
  python3 -I "${PI05_ROOT:-.}/scripts/modal_dispatch.py" --gpu "$where" --timeout "$t" --log "$LOG/$name.log" -- "$@" &
  BG_PIDS+=($!)
  BG_NAMES+=("$name")
}
wait_bg() {  # wait_bg: wait for every run_bg step, then report each as run does, in order
  local i rc
  for i in "${!BG_PIDS[@]}"; do
    wait "${BG_PIDS[$i]}"
    rc=$?
    verdict "${BG_NAMES[$i]}" "$rc"
  done
  BG_PIDS=() BG_NAMES=()
}
finish() {  # finish <job name>: summary line; the exit status is non-zero if any step failed
  echo "$1 job done at $(date -Is); failed steps: ${FAILED_STEPS[*]:-none}"
  [[ ${#FAILED_STEPS[@]} -eq 0 ]]
}
