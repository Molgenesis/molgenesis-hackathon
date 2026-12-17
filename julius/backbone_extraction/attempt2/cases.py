"""Test cases: molecules with known structures and the frames that image them.

Frames of the same molecule share the scan offset (offset_x/offset_y), pixel
size and image size. A folder can hold several such groups (e.g. H2Pc was
imaged at three positions/zooms); every group becomes its own test case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from groundtruth import DATA
from spm_loader import Scan, load_scan


@dataclass
class Case:
    name: str
    truth: str            # key for groundtruth.ground_truth
    scans: list[Scan]


def _key(s: Scan):
    m = s.meta
    return (round(float(m.get("offset_x", 0)), 1), round(float(m.get("offset_y", 0)), 1), round(m["dx"], 4), s.df.shape)


def _load(folder: str) -> list[Scan]:
    return [load_scan(f) for f in sorted((DATA / folder).glob("*Freq.nc"))]


def _groups(scans: list[Scan]) -> list[list[Scan]]:
    g: dict = {}
    for s in scans:
        g.setdefault(_key(s), []).append(s)
    return sorted(g.values(), key=lambda v: Path(v[0].name).name)


def _num(s: Scan) -> str:
    import re
    return re.search(r"(\d+)$", Path(s.name).name).group(1)


NAMED = [("TOAT-Cl-2Br", "TOAT-Cl-2Br", "TOAT-Cl-2Br"), ("TOAT_exp", "TOAT_exp", "TOAT"),
         ("PTCDA", "PTCDA", "PTCDA"), ("H2Pc", "H2Pc", "H2Pc")]
CPT = ["CPT-TS162", "CPT-TS202", "CPT-TS206", "CPT-TS282", "CPT-TS306", "CPT-TS333", "CPT-TS382", "CPT-TS509",
       "PP-TI033", "PP-TI108", "PP-TI112", "PP-TI132", "PP-TI160"]


def all_cases(which=("named", "cpt")) -> list[Case]:
    cases = []
    if "named" in which:
        for label, folder, truth in NAMED:
            groups = _groups(_load(folder))
            for g in groups:
                nums = sorted(_num(s) for s in g)
                name = label if len(groups) == 1 else f"{label}_{nums[0]}-{nums[-1]}"
                cases.append(Case(name, truth, g))
    if "cpt" in which:
        cpt = _load("CPTsample")
        groups = _groups(cpt)
        for label in CPT:
            target = f"Cu111-{label}"
            g = next((g for g in groups if any(Path(s.name).name == target for s in g)), None)
            if g is None:
                print(f"no scan for {label}")
                continue
            cases.append(Case(label, label, g))
    return cases
