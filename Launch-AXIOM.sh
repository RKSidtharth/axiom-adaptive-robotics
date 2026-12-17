#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PATH="$HOME/.local/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL="${MUJOCO_GL:-egl}"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 --seed .venv
  elif command -v python3.12 >/dev/null; then
    python3.12 -m venv .venv
  else
    echo "Python 3.12 or uv is required. See README.md."
    exit 1
  fi
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2]==(3,12), "Use a Python 3.12 environment"'
if ! python -c 'import torch,mujoco,gymnasium,fastapi,uvicorn,websockets,numpy,yaml,matplotlib' 2>/dev/null; then
  python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.lock
fi
if ! command -v axiom >/dev/null || ! python -c 'import importlib.metadata as md;md.version("axiom-arm-lab")' 2>/dev/null; then
  python -m pip install -e . --no-deps
fi
python -m axiom doctor
exec python -m axiom.launch
