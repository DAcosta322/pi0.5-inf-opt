# Sourced by job scripts (cwd = project root): the kernel flags every gated configuration since job 1384 ran with.
# lane_flags.py turns the tuned tables into PI05_SPLITK / PI05_VIT_TRITON / PI05_VIT_ATTN / PI05_FAST_ATTN /
# PI05_TUNED_STEP; then the split-K RoPE epilogue and the FP8 SigLIP qkv tile table (when it has the 3456x1152 entry).
KF_STEP=results/tuned_step_attn.json
KF_VIT=results/tuned_vit2.json
grep -q '"lane2"' "$KF_VIT" 2>/dev/null || KF_VIT=results/tuned_vit.json
eval "$(python -I bench/lane_flags.py --step "$KF_STEP" --vit "$KF_VIT")"
export PI05_SPLITK_ROPE=1
grep -q '"3456,1152,1"' results/tuned_vit3.json 2>/dev/null && export PI05_TUNED_VIT="$PWD/results/tuned_vit3.json"
# Since 2026-12-17 12:15 (job a16b): SigLIP's fp8 fc1 / fc2 on zero-padded operands; bit-identical actions, -0.14 ms p50.
# Latencies measured before then ran without it (PI05_VIT_FC2_PAD=0 restores that).
export PI05_VIT_FC2_PAD=${PI05_VIT_FC2_PAD:-1}
echo "kernel flags: PI05_SPLITK=${PI05_SPLITK:-} PI05_VIT_TRITON=${PI05_VIT_TRITON:-} PI05_VIT_ATTN=${PI05_VIT_ATTN:-0}" \
  "PI05_FAST_ATTN=${PI05_FAST_ATTN:-fa2} PI05_TUNED_VIT=${PI05_TUNED_VIT:-} PI05_TUNED_STEP=${PI05_TUNED_STEP:-}" \
  "PI05_SPLITK_ROPE=$PI05_SPLITK_ROPE PI05_VIT_FC2_PAD=$PI05_VIT_FC2_PAD"
