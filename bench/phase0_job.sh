#!/usr/bin/env bash
# Phase 0 measurements (+ the Phase 1 fast-lane check and a Phase 3 lever smoke run) in one GPU allocation (read by bash when the job starts, so it can be edited while queued).
#   scripts/gpu_run.sh --time 01:30:00 bash bench/phase0_job.sh
# Each step has its own timeout so one hang cannot eat the allocation; results land in results/phase0_*.json
# (written incrementally) and logs in results/logs/.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export QUACK_CACHE_DIR="${QUACK_CACHE_DIR:-$ROOT/.cache/quack}"   # compiled CuTe kernels persist across jobs
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results/logs
LOG=results/logs
echo "phase0 job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
python - <<'EOF'
import torch
p = torch.cuda.get_device_properties(0)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), p.multi_processor_count, "SMs")
EOF

TAIL_LINES=25
. bench/job_common.sh   # run, finish

SNAP=results/snapshots/phase1   # the Phase 1 code as reviewed when this job was queued (later edits cannot break it)
run 20m capture_smoke    python bench/capture_smoke.py --out results/phase0_capture.json
run 15m fast_lane        python $SNAP/bench/latency_fast.py --out results/phase1_fast.json   # Phase 1 parity + latency
run 6m  kernel_cost      python bench/kernel_fixed_cost.py --out results/phase0_kernel_cost.json
run 6m  stream_l2        python bench/stream_l2.py --out results/phase0_stream.json
run 6m  corun            python bench/corun.py --out results/phase0_corun.json
# The current code (Phase 3 levers added): lossless parity again, then a smoke run of every lever.
run 12m fast_lane_new    python bench/latency_fast.py --quick --skip-kernels --out results/phase1_fast_new.json
[ -f bench/lossy_smoke.py ] && run 12m lossy_smoke python bench/lossy_smoke.py --out results/phase3_smoke.json
run 30m calib_gemm       python bench/calib_gemm.py --quick --out results/phase0_gemm.json
finish phase0
