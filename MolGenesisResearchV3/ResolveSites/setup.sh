#!/usr/bin/env bash
set -euo pipefail
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
df -h "$HOME"
VENV="${MOLGENESIS_ENV:-$HOME/.venvs/molgenesis-geometry}"
if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install --no-cache-dir 'numpy>=1.26' 'scipy>=1.12'
"$PY" -m pip install --no-cache-dir 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
"$PY" - <<'PY'
import torch
if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable in this session')
x=torch.ones(8,8,device='cuda')
assert (x@x).mean().item()==8
print(torch.__version__,torch.cuda.get_device_name(),torch.version.cuda)
PY
