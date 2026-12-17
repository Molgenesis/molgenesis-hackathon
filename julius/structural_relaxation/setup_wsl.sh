#!/usr/bin/env bash
# One-time setup of the relaxation environment inside WSL2 Ubuntu (Windows laptops where Smart App
# Control blocks RDKit's DLLs). CUDA comes from the Windows NVIDIA driver; nothing GPU-related is
# installed in Linux. No sudo needed: uv provides Python 3.12 and all packages in ~/envs/hrafm.
#
#   wsl -d Ubuntu -- bash /mnt/c/.../structural_relaxation/setup_wsl.sh
#   source ~/envs/hrafm/bin/activate     # afterwards, in every new WSL shell
set -euo pipefail

ENV="$HOME/envs/hrafm"

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "== GPU visible from WSL?"
# NVML often fails in WSL on hybrid-graphics laptops while CUDA still works; torch is the real test below
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "(nvidia-smi failed; continuing)"

uv venv --python 3.12 "$ENV"
export VIRTUAL_ENV="$ENV"
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install mace-torch torch-dftd "ase>=3.23" rdkit numpy scipy pandas matplotlib

"$ENV/bin/python" - <<'EOF'
import torch, rdkit, ase, mace, torch_dftd
from rdkit.Chem import AllChem
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name())
print("rdkit", rdkit.__version__, "ase", ase.__version__)
EOF
echo "== done. Activate with: source $ENV/bin/activate"
