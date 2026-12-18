"""Import this module FIRST in every script (before numpy, scipy, torch, rdkit, ppafm, matplotlib).

On this Windows machine the conda environment's native libraries (BLAS etc.) are only found when the
environment's Library/bin folder is first on PATH. Without this, any linear-algebra call (np.dot,
np.linalg, matplotlib savefig) kills the interpreter with exit code 127 and no message.
Same fix as molgenesis._env.configure_runtime_env in the main repository.
"""
import os
import sys
from pathlib import Path


def apply() -> None:
    root = Path(sys.executable).parent
    bins = [root, root / "Scripts", root / "Library" / "bin", root / "Library" / "usr" / "bin"]
    entries = [str(p) for p in bins if p.exists()]
    seen = {os.path.normcase(os.path.normpath(e)) for e in entries}
    rest = [e for e in os.environ.get("PATH", "").split(os.pathsep)
            if e and os.path.normcase(os.path.normpath(e)) not in seen]
    os.environ["PATH"] = os.pathsep.join(entries + rest)
    os.environ.setdefault("MPLBACKEND", "Agg")
    # Shared machine: keep native thread pools small unless the caller asked for something else.
    os.environ.setdefault("OMP_NUM_THREADS", "4")


apply()
