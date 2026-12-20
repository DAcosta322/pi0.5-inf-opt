#!/usr/bin/env bash
# Modal from this machine (scripts/modal_app.py; `modal setup` or `modal token set` once). Since 2026-12-15 every job
# and test runs on Modal: RTX PRO 6000 Blackwell for evaluation, latency and tests, B200 for training. Data lives on
# the volume pi05-vol, in the project's layout (data/, checkpoints/, results/ at its root).
#   scripts/modal_jobs.sh submit <job> <command...>         start a job detached (it survives a closed shell), e.g.
#                                                           submit d2 bash bench/d2_job.sh
#   scripts/modal_jobs.sh sh <rtx|b200|cpu|l4|l40s> '<command>' [timeout] [log]
#                                                           one command in the project root, its output here (or in
#                                                           log, a path under the project root, e.g. results/logs/x.log)
#   scripts/modal_jobs.sh list                              apps: running, and stopped recently
#   scripts/modal_jobs.sh out <job>                         the job's output so far (results/logs/<job>_modal.out)
#   scripts/modal_jobs.sh log <step>                        a step's log (results/logs/<step>.log)
#   scripts/modal_jobs.sh pull <path>...                    files or directories from the volume into the project
#   scripts/modal_jobs.sh push <path>...                    files or directories from the project onto the volume
#   scripts/modal_jobs.sh stop <app id>                     stop a job and its running steps (ids from list)
# The code is uploaded by every submit and sh: a job runs the code as it was when it started.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
M="$ROOT/.venv/bin/modal"
VOL=pi05-vol
what="${1:?usage: see the header of $0}"
shift
case "$what" in
  submit)
    job="${1:?job name}"
    shift
    "$M" run --detach --name "pi05-$job" scripts/modal_app.py::submit --job "$job" \
      --cmd "$(python3 -I -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "$@")" ;;
  sh)
    gpu="${1:?rtx, b200, cpu, l4 or l40s}" cmd="${2:?command}"
    "$M" run --name "pi05-sh-$gpu" scripts/modal_app.py::sh --gpu "$gpu" --cmd "$cmd" --timeout "${3:-60m}" \
      --log "${4:-}" ;;
  list) "$M" app list ;;
  out) "$M" volume get "$VOL" "/results/logs/${1:?job}_modal.out" - ;;
  log) "$M" volume get "$VOL" "/results/logs/${1:?step}.log" - ;;
  pull)
    for p in "$@"; do
      p="${p%/}"
      mkdir -p "$(dirname "$p")"
      "$M" volume get --force "$VOL" "/$p" "$(dirname "$p")/"
    done ;;
  push) for p in "$@"; do "$M" volume put -f "$VOL" "${p%/}" "/${p%/}"; done ;;
  stop) "$M" app stop -y "${1:?app id}" ;;  # -y: no confirmation prompt (needed without a terminal)
  *) echo "unknown command $what: see the header of $0" >&2; exit 2 ;;
esac
