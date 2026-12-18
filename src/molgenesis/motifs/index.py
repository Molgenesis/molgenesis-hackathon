"""Build a portable SQLite site catalog and a contiguous signal-only feature table."""
import json
from pathlib import Path
import sqlite3

import numpy as np

from .signals import FEATURES, PROFILE, Z

INTEGERS = set("batch site_index ring_count amplitude_pm pixels registration_stress "
               "heteroatoms_2hop fused_neighbors patch_index".split())
REALS = set("relief_A df_min_hz df_max_hz klat_N_m row_px column_px outward_x outward_y "
            "anchor_shift_A tilt_deg azimuth_deg torsion_deg rotamer_gap_deg coverage "
            "site_z_A min_z_A max_z_A bond_A elevation_deg group_z_max_A group_rise_A "
            "fit_dz_A core_rmse_hz delta_rms_hz".split())


def create_tables(db, columns):
    types = {c: ("INTEGER" if c in INTEGERS else "REAL" if c in REALS else "TEXT") for c in columns}
    fields = ", ".join(f'"{c}" {t}' for c, t in types.items())
    db.execute(f"CREATE TABLE motifs ({fields}, PRIMARY KEY(sample_id))")
    fields = ", ".join(f"{key} REAL NOT NULL" for key in PROFILE)
    db.execute(f"""CREATE TABLE profiles (
        sample_id TEXT REFERENCES motifs(sample_id), signal TEXT, plane INTEGER,
        z_A REAL NOT NULL, {fields}, PRIMARY KEY(sample_id,signal,plane)) WITHOUT ROWID""")


def build_index(jobs, output):
    temp = output / "motifs.tmp"
    temp.unlink(missing_ok=True)
    db = sqlite3.connect(temp)
    arrays = {key: [] for key in ("sample_id", "raw_pool", "delta_pool", "raw_fp", "delta_fp")}
    columns = []
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            for root, rows, info in jobs:
                stem = Path(rows[0]["archive"]).stem
                with np.load(output / "patches" / (stem + ".npz")) as batch:
                    if batch["sample_id"].tolist() != [r["sample_id"] for r in rows]:
                        raise ValueError(f"Wrong order in {stem}")
                    for key in arrays:
                        arrays[key].append(batch[key])
                    for j, (row, annotation) in enumerate(zip(rows, batch["annotations"], strict=True)):
                        data = dict(row, **json.loads(annotation), source=root.name, patch_index=j)
                        if not columns:
                            columns = list(data)
                            create_tables(db, columns)
                            insert = "INSERT INTO motifs VALUES (" + ",".join("?"*len(columns)) + ")"
                        db.execute(insert, [data[k] if data[k] != "" else None for k in columns])
                    for signal in ("raw", "delta"):
                        curves = arrays[signal+"_fp"][-1][:, :len(PROFILE)*len(Z)].reshape(len(rows), len(Z), -1)
                        db.executemany("INSERT INTO profiles VALUES (" + ",".join("?"*(4+len(PROFILE))) + ")",
                                       ((r["sample_id"], signal, i, float(Z[i]), *v.tolist())
                                        for r, curve in zip(rows, curves, strict=True)
                                        for i, v in enumerate(curve)))
            for key in ("core, site_index, site_group", "context, site_group", "split, variant",
                        "site_group, group_rise_A", "mol_id", "panel_id"):
                db.execute(f"CREATE INDEX by_{key.replace(', ', '_')} ON motifs({key})")
            for key in ("core", "mol_id", "smiles", "panel_id"):
                if db.execute(f"SELECT {key} FROM motifs GROUP BY {key} HAVING COUNT(DISTINCT split)>1").fetchone():
                    raise ValueError(f"Leakage across splits by {key}")
            print("Samples, graphs, panels, cores, groups, contexts:", db.execute(
                """SELECT count(*), count(DISTINCT mol_id), count(DISTINCT panel_id),
                count(DISTINCT core), count(DISTINCT site_group), count(DISTINCT context) FROM motifs"""
            ).fetchone(), flush=True)
    finally:
        db.close()
    with (output / "features.tmp").open("wb") as file:
        np.savez(file, **{k: np.concatenate(v) for k, v in arrays.items()},
                 feature_names=FEATURES, z_A=Z)
    (output / "features.tmp").replace(output / "features.npz")
    temp.replace(output / "motifs.sqlite")
    print(f"Indexed {sum(len(job[1]) for job in jobs)} samples in {output}", flush=True)
