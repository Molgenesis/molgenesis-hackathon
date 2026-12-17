"""Location of the experimental dataset (HRAFM-exp-images).

Set the environment variable HRAFM_DATA to the HRAFM-exp-images folder. Default: the layout used on
the development laptop (the dataset next to the molgenesis-hackathon checkout).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]          # molgenesis-hackathon/
DEFAULT = REPO.parent / "2026-SPM-Hackaton" / "2026-SPM-Hackaton" / "HRAFM-exp-images"


def data_dir() -> Path:
    p = Path(os.environ.get("HRAFM_DATA", DEFAULT))
    if not p.exists():
        raise FileNotFoundError(f"HRAFM-exp-images not found at {p}; set HRAFM_DATA")
    return p
