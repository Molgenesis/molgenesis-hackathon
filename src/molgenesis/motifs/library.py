"""Paths and identifiers for the three matched-panel releases."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data"
OUTPUT = DATA / "MolGenesis_motifs"
SERIES = ("MolGenesis_site_run", "MolGenesis_SF", "MolGenesis_mixed")
TILTS = (0, -3, 3, -5, 5, -6, 6)


def sources(data):
    found = False
    for name in SERIES:
        root = data / name
        if (root / "catalog.csv").is_file():
            found = True
            with (root / "catalog.csv").open(newline="", encoding="utf-8") as file:
                yield root, list(csv.DictReader(file))
    if not found:
        raise FileNotFoundError(f"No matched-panel catalogs in {data}")


def reference_name(core, tilt=0., k=.34, pm=60):
    return f"{core}_{float(tilt):+.1f}_{float(k):.2f}_{int(pm)}.npz"
