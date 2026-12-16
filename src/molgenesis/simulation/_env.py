import os
import sys
from pathlib import Path


def configure_runtime_env() -> None:
    """Ensure Conda DLL paths (Windows) and headless Matplotlib backend are set before scientific imports."""
    env_root = Path(sys.executable).parent
    conda_bins = [
        env_root,
        env_root / "Scripts",
        env_root / "Library" / "bin",
        env_root / "Library" / "usr" / "bin",
    ]
    existing_path = os.environ.get("PATH", "")
    prefix = os.pathsep.join(str(p) for p in conda_bins if p.exists())
    if prefix and prefix not in existing_path:
        os.environ["PATH"] = f"{prefix}{os.pathsep}{existing_path}"

    os.environ.setdefault("MPLBACKEND", "Agg")
