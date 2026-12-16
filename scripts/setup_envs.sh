#!/usr/bin/env bash
# Creates the environments used by this project (run from anywhere):
#   .venv         vLLM 0.31.0 (cu129, same pins as WeMM-Video) + this package, editable  -> serving, tests, benchmarks
#   .venv-openpi  openpi reference (JAX + the PyTorch port)                              -> checkpoint conversion, golden outputs
#   envs/libero/.venv  LIBERO simulator (Python 3.8, openpi's pins, CPU torch)           -> closed-loop gate (bench/libero)
#
# Usage: scripts/setup_envs.sh [vllm|openpi|libero|all]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHAT="${1:-all}"
OPENPI_REV="${OPENPI_REV:-main}"

setup_vllm() {
  [[ -x "$ROOT/.venv/bin/python" ]] || uv venv --python 3.12 "$ROOT/.venv"
  uv pip install --python "$ROOT/.venv/bin/python" \
    --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match --prerelease allow \
    --overrides "$ROOT/envs/vllm031-overrides.txt" -r "$ROOT/envs/vllm031-requirements.txt"
  uv pip install --python "$ROOT/.venv/bin/python" --no-deps -e "$ROOT"
  "$ROOT/.venv/bin/python" -c "import vllm, pi05_vllm; print('vllm', vllm.__version__, 'ok')"
}

setup_openpi() {
  local src="$ROOT/third_party/openpi"
  if [[ ! -d "$src/.git" ]]; then
    git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$src"
  fi
  git -C "$src" fetch --quiet origin && git -C "$src" checkout --quiet "$OPENPI_REV"
  git -C "$src" submodule update --init --recursive
  # openpi pins Python 3.11 and its own lock file; keep the env outside the checkout.
  (cd "$src" && GIT_LFS_SKIP_SMUDGE=1 UV_PROJECT_ENVIRONMENT="$ROOT/.venv-openpi" uv sync --frozen)
  # openpi's lock resolves torch 2.7.1+cu126, which has no sm_120 (Blackwell) kernels: use the cu128 build.
  uv pip install --python "$ROOT/.venv-openpi/bin/python" --reinstall-package torch --reinstall-package torchvision \
    "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" \
    --index-url https://download.pytorch.org/whl/cu128
  # PyTorch port: openpi ships patched HF modules (adaRMS, KV-cache concat) that replace transformers files.
  local site
  site="$("$ROOT/.venv-openpi/bin/python" -c 'import os, transformers; print(os.path.dirname(transformers.__file__))')"
  cp -r "$src/src/openpi/models_pytorch/transformers_replace/"* "$site/"
  "$ROOT/.venv-openpi/bin/python" -c "import openpi, transformers; print('openpi ok, transformers', transformers.__version__)"
}

setup_libero() {
  # LIBERO and openpi-client are used from the openpi checkout through PYTHONPATH (bench/libero/env.sh), so only
  # PyPI packages are installed: wheels only, plus two hash-pinned pure-Python sdists (envs/libero-sdists.txt).
  local venv="$ROOT/envs/libero/.venv"
  local libero="$ROOT/third_party/openpi/third_party/libero"
  [[ -f "$libero/libero/libero/__init__.py" ]] || { echo "missing $libero (git submodule update --init in third_party/openpi)" >&2; exit 1; }
  [[ -x "$venv/bin/python" ]] || uv venv --python 3.8.20 "$venv"
  uv pip install --python "$venv/bin/python" --only-binary :all: \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    -r "$ROOT/envs/libero-requirements.txt"
  uv pip install --python "$venv/bin/python" --no-deps -r "$ROOT/envs/libero-sdists.txt"
  # torch 1.11's libtorch_cpu.so requests an executable stack, which glibc >= 2.41 refuses to load.
  python3 -I "$ROOT/scripts/clear_execstack.py" "$venv"/lib/python3.8/site-packages/torch/lib/libtorch_cpu.so
  # LIBERO asks on stdin where its files are unless config.yaml exists; point it at the submodule's files.
  local cfg="$ROOT/envs/libero/config" bench="$libero/libero/libero"
  mkdir -p "$cfg" "$ROOT/envs/libero/datasets"
  cat > "$cfg/config.yaml" <<EOC
benchmark_root: $bench
bddl_files: $bench/bddl_files
init_states: $bench/init_files
datasets: $ROOT/envs/libero/datasets
assets: $bench/assets
EOC
  # Import check only, with GL disabled (mujoco.egl would open an EGL display at import; rendering needs the GPU, so
  # the first episode runs inside a Slurm job). Same imports as bench/libero/libero_eval.py.
  (cd "$ROOT/envs/libero" && MUJOCO_GL=disable LIBERO_CONFIG_PATH="$cfg" \
    PYTHONPATH="$libero:$ROOT/third_party/openpi/packages/openpi-client/src" \
    "$venv/bin/python" -c "from libero.libero import benchmark; from libero.libero.envs import OffScreenRenderEnv; \
import robosuite, mujoco, imageio; from openpi_client import image_tools, websocket_client_policy; \
b = benchmark.get_benchmark_dict(); print('libero ok:', sorted(b), 'robosuite', robosuite.__version__, 'mujoco', mujoco.__version__)")
}

case "$WHAT" in
  vllm) setup_vllm ;;
  openpi) setup_openpi ;;
  libero) setup_libero ;;
  all) setup_vllm; setup_openpi; setup_libero ;;
  *) echo "usage: $0 [vllm|openpi|libero|all]" >&2; exit 2 ;;
esac
