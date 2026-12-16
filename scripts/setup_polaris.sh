#!/usr/bin/env bash
# PolaRiS (DROID real-to-sim on Isaac Lab 2.3 / Isaac Sim 5.1) for the R2 closed-loop gate. CPU and network only;
# run it on the login shell. Everything third-party lives under third_party_untrusted/polaris_src/:
#
#   polaris/          github.com/arhanjain/polaris at a pinned commit (+ submodules), its uv env in polaris/.venv
#   uv-cache/         uv's download cache for that env (delete to reclaim space once the env works)
#   PolaRiS-Hub/      huggingface.co/datasets/owhan/PolaRiS-Hub at a pinned revision (< 2 GB)
#
# and the policy checkpoint goes next to ours:
#
#   checkpoints/openpi/polaris/pi05_droid_jointpos_polaris/   openpi JAX checkpoint (12.4 GB, deletable after the
#                                                             conversion and the parity check)
#   checkpoints/pi05_droid_jointpos_polaris_vllm/             converted (6.3 GB), delta_action_dims=7
#
# Disk: the Isaac Sim + torch (cu130) env is roughly 20 GB; peak total about 40 GB.
#
# PolaRiS's uv.lock does not install as-is, so `uv sync --frozen` skips three groups of locked packages (LOCK_REPLACED)
# and `uv pip` then installs replacements, each pinned by hash (scripts/polaris_extra_requirements.txt):
#   torch            PolaRiS's pyproject overrides torch to >=2.9 from PyTorch's CUDA 13.0 index ("change here for
#                    different CUDA version"), but its lock predates that and still pins torch 2.7.0's CUDA 12.6 build,
#                    which has no kernels for this GPU (sm_120) and cannot JIT-build the splatting extensions with the
#                    node's only toolkit (CUDA 13.4). Replaced by torch 2.9.1, torchvision 0.24.1 and torchaudio 2.9.1
#                    for CUDA 13.0 (driver 615.x supports it) with their CUDA libraries and triton; everything else they
#                    need is locked at compatible versions. Isaac Sim 5.1 asks for torch 2.7.0; PolaRiS overrides that.
#   warp-lang        locked to the nightly 1.11.0.dev20251124, a stub whose wheel NVIDIA has since removed from
#                    pypi.nvidia.com; replaced by the 1.11.0 release from PyPI (isaaclab requires warp-lang unpinned).
#   flatdict 4.0.1   source-only (via isaaclab); its setup.py imports pkg_resources, which setuptools 81 removed, and
#                    uv builds against the newest setuptools. uv sync reads build constraints only from the project's
#                    own pyproject, so it is built here with setuptools<81 (scripts/polaris_build_constraints.txt).
# The Isaac Sim packages are stubs too (NVIDIA's wheel-stub backend): building them downloads the real 5.1.0.0 wheels
# from pypi.nvidia.com, which still hosts all of them. Do not `uv run`/`uv sync` in the PolaRiS checkout by hand: that
# would undo these replacements (the job scripts call its .venv/bin/python directly). Isaac Sim asks for its EULA at
# first launch, not at install: the run command printed at the end sets OMNI_KIT_ACCEPT_EULA=YES, which accepts the
# NVIDIA Omniverse License Agreement for whoever runs it.
#
# syslibs: Isaac Sim's material library (omni.iray.libs/libneuray.so) links libGLU.so.1, which this node does not have;
# without it the RTX renderer segfaults at startup (job 1233). It is the only missing one. No root is needed: apt-get
# download checks Debian's libglu1-mesa against the system's signed package index, dpkg-deb -x only unpacks it into
# third_party_untrusted/polaris_src/syslibs/, and bench/polaris_job.sh puts it on the driver's LD_LIBRARY_PATH.
#
#   scripts/setup_polaris.sh [env|syslibs|hub|checkpoint|all]   (default all; each step is idempotent)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PSRC="$ROOT/third_party_untrusted/polaris_src"
REPO="$PSRC/polaris"
HUB="$PSRC/PolaRiS-Hub"
POLARIS_COMMIT=129abc45f680559a7da62b9280fdb127b02b7275
HUB_REVISION=8c7e4103e266ef83d8b1ad2e9a63116edd5f155b
CKPT_NAME=polaris/pi05_droid_jointpos_polaris
CKPT_OUT="$ROOT/checkpoints/pi05_droid_jointpos_polaris_vllm"
STEP="${1:-all}"
export UV_CACHE_DIR="$PSRC/uv-cache" GIT_LFS_SKIP_SMUDGE=1 UV_HTTP_TIMEOUT=600
# Locked packages that `uv sync` leaves out: torch 2.7.0 (CUDA 12.6) with its CUDA libraries, warp-lang, flatdict.
LOCK_REPLACED=(torch torchvision torchaudio triton nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvrtc-cu12
  nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-cufile-cu12 nvidia-curand-cu12
  nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 nvidia-nvjitlink-cu12
  nvidia-nvtx-cu12 warp-lang flatdict)

step_env() {
  mkdir -p "$PSRC"
  if [[ ! -d "$REPO/.git" ]]; then
    git clone https://github.com/arhanjain/polaris.git "$REPO"
  fi
  git -C "$REPO" fetch --depth 1 origin "$POLARIS_COMMIT" 2>/dev/null || true
  git -C "$REPO" checkout -q "$POLARIS_COMMIT"
  # A nested submodule (glm) is listed with an SSH URL; fetch everything over HTTPS instead.
  git -C "$REPO" -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive --depth 1
  local skip=() p
  for p in "${LOCK_REPLACED[@]}"; do skip+=(--no-install-package "$p"); done
  # --inexact keeps the replacements below when this step is re-run.
  (cd "$REPO" && uv sync --frozen --inexact "${skip[@]}")
  uv pip install --python "$REPO/.venv/bin/python" --no-deps --require-hashes \
    --build-constraints "$ROOT/scripts/polaris_build_constraints.txt" -r "$ROOT/scripts/polaris_extra_requirements.txt"
  "$REPO/.venv/bin/python" -c "import importlib.metadata as m, sys; print('polaris env: python', sys.version.split()[0], *(f'{p} {m.version(p)}' for p in ('torch', 'isaacsim', 'isaaclab', 'warp-lang', 'flatdict')))"
  # The torch build must carry kernels for this GPU; this reads its compiled arch list without initialising CUDA.
  "$REPO/.venv/bin/python" -c "import torch; f = torch._C._cuda_getArchFlags(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'arches:', f); assert 'sm_120' in f.split(), 'this torch build has no sm_120 kernels'"
  du -sh --apparent-size "$REPO/.venv" "$UV_CACHE_DIR" || true
}

step_syslibs() {
  if [[ -e /usr/lib/x86_64-linux-gnu/libGLU.so.1 ]]; then
    echo "libGLU.so.1 is installed system-wide"
    return
  fi
  local dir="$PSRC/syslibs" deb
  mkdir -p "$dir/debs" "$dir/root"
  (cd "$dir/debs" && apt-get download libglu1-mesa)
  for deb in "$dir/debs"/libglu1-mesa_*.deb; do dpkg-deb -x "$deb" "$dir/root"; done
  ls -l "$dir/root/usr/lib/x86_64-linux-gnu/libGLU.so.1"
}

step_hub() {
  mkdir -p "$HUB"
  uvx hf download owhan/PolaRiS-Hub --repo-type=dataset --revision "$HUB_REVISION" --local-dir "$HUB"
  ls "$HUB"
}

step_checkpoint() {
  "$ROOT/scripts/download_assets.sh" "$CKPT_NAME"
  local src="$ROOT/checkpoints/openpi/$CKPT_NAME"
  JAX_PLATFORMS=cpu "$ROOT/.venv-openpi/bin/python" "$ROOT/scripts/convert_checkpoint.py" weights \
    --src "$src" --out "$CKPT_OUT" --dtype bfloat16
  "$ROOT/.venv/bin/python" "$ROOT/scripts/convert_checkpoint.py" finalize \
    --src "$src" --out "$CKPT_OUT" --tokenizer "$ROOT/checkpoints/paligemma_tokenizer.model" --delta-action-dims 7
}

case "$STEP" in
  env) step_env ;;
  syslibs) step_syslibs ;;
  hub) step_hub ;;
  checkpoint) step_checkpoint ;;
  all) step_env; step_syslibs; step_hub; step_checkpoint ;;
  *) echo "usage: $0 [env|syslibs|hub|checkpoint|all]" >&2; exit 2 ;;
esac

cat <<EOF

Next (GPU, through Slurm): a smoke episode against the lossless fast-lane server, both in one job:
  scripts/gpu_submit.sh --time 01:00:00 --name polaris_smoke bash bench/polaris_job.sh smoke
which runs the server (scripts/serve_openpi_ws.py --engine fast --model $CKPT_OUT) and, with
OMNI_KIT_ACCEPT_EULA=YES POLARIS_DATA_PATH=$HUB, $REPO/.venv/bin/python bench/polaris/polaris_eval.py.
EOF
