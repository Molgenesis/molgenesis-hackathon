"""One file format for simulated and real images, and one table format for sites.

FRAME (npz):
  df           float array (n_z, H, W), frequency shift in Hz. Index [k, row, col].
               Planes are ordered from the closest tip height (k = 0) to the farthest.
  pitch_A      pixel size in angstrom (square pixels)
  origin_xy_A  physical (x, y) of pixel (row 0, col 0).  x = origin_x + col*pitch,  y = origin_y + row*pitch
  z_A          (n_z,) increasing tip heights in angstrom.
               sim : height of the tip anchor above the mean plane of the scaffold ring atoms
               real: piezo height relative to the closest frame of the same series (0 for a single frame)
  valid        bool (H, W), False where the pixel must not be used
  meta         JSON string (source, molecule, substrate, simulation settings, scan file, ...)
Display images with origin="lower" so that x points right and y points up.

SITES (csv): one row per (frame, site). Columns are SITE_COLUMNS below.
"""
import csv
import json
from pathlib import Path

import numpy as np

SITE_COLUMNS = [
    "frame_id",   # file stem of the frame npz
    "source",     # sim | real
    "mol_id",     # real: molecule name (e.g. TOAT-Cl-2Br); sim: id of the simulated molecule
    "scaffold",   # backbone name (the key used for splitting)
    "split",      # sim: train | val | test ; real: dev | test
    "site_atom",  # index of the ring atom in the structure stored in the frame's meta
    "label",      # H, CH3, CH2CH3, OH, NH2, COOH, CHO, OCH3, F, Cl, Br, C=O, ...
    "x_A", "y_A",        # position of the ring atom in the frame's physical coordinates
    "out_x", "out_y",    # unit vector pointing outward from the ring, same coordinates
    "env",        # optional description of the local environment
    "quality",    # real: ok | doubtful | bad (registration) ; sim: empty
    "extra",      # JSON string with anything else
]


def save_frame(path, df, pitch_A, origin_xy_A, z_A, valid=None, meta=None, dtype=np.float16):
    df = np.asarray(df)
    if df.ndim == 2:
        df = df[None]
    z_A = np.atleast_1d(np.asarray(z_A, dtype=np.float32))
    if df.ndim != 3 or len(z_A) != len(df):
        raise ValueError("df must be (n_z, H, W) with one height per plane")
    if len(z_A) > 1 and not np.all(np.diff(z_A) > 0):
        raise ValueError("planes must be ordered from closest to farthest (increasing z_A)")
    if valid is None:
        valid = np.ones(df.shape[1:], bool)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, df=df.astype(dtype), pitch_A=np.float32(pitch_A),
                        origin_xy_A=np.asarray(origin_xy_A, np.float32), z_A=z_A,
                        valid=np.asarray(valid, bool), meta=json.dumps(meta or {}))


def load_frame(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(df=z["df"].astype(np.float32), pitch_A=float(z["pitch_A"]),
                    origin_xy_A=z["origin_xy_A"].astype(float), z_A=z["z_A"].astype(float),
                    valid=z["valid"], meta=json.loads(str(z["meta"])), frame_id=Path(path).stem)


def write_sites(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SITE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SITE_COLUMNS})


def read_sites(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("x_A", "y_A", "out_x", "out_y"):
            r[k] = float(r[k])
        r["site_atom"] = int(r["site_atom"])
    return rows
