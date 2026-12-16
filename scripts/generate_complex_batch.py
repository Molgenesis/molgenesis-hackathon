"""Generate and resume a matched batch of 100 distinct molecular stacks."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from generate_afm_pilot import ROOT, save_sample, scan_metadata
from molgenesis.simulation.afm_engine import run_ppafm_scan
from molgenesis.simulation.complex_batch import batch_config, designs, prepare
from molgenesis.simulation.targets import apply_experimental_noise, generate_atomic_disks
import numpy as np

KNOWN = ROOT / "data" / "known_molecules.csv"
FIELDS = ["sample_id", "mol_id", "family", "core", "group", "reference",
          "formula", "smiles", "ring_count", "relief_A", "df_min_hz", "df_max_hz"]


def simulate(root, case):
    cfg = batch_config()
    folder = root / case.sample_id
    if folder.exists():
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    else:
        graph, mol, meta = prepare(case)
        scan = scan_metadata(cfg)
        if meta["core_plane_k_kcal_mol_A2"]:
            scan["method"] += " with a harmonic plane restraint during geometry optimization"
        stack = run_ppafm_scan(mol, cfg, case.sample_id)
        if list(stack.shape) != scan["shape"] or not np.isfinite(stack).all():
            raise ValueError(f"Bad stack for {case.sample_id}")
        with TemporaryDirectory(dir=root) as tmp:
            out = Path(tmp) / "sample"
            out.mkdir()
            save_sample(out, graph, mol, meta, stack, scan)
            np.save(out / "df_exp.npy", apply_experimental_noise(stack, cfg, case.seed))
            np.save(out / "atomic_disks.npy", generate_atomic_disks(mol, stack.shape[1:], cfg))
            out.rename(folder)
    return {key: meta[key] for key in FIELDS}


def batch_path(batch):
    return ROOT / "data" / f"MolGenesis_complex_{batch:03d}"


def generate(root, workers, batch=1):
    cases = designs(KNOWN, batch)
    root.mkdir(exist_ok=True, parents=True)
    spec = root / "designs.json"
    cfg_file = root / "config.json"
    plan = json.dumps([asdict(c) for c in cases], indent=2)
    if spec.exists():
        if spec.read_text() != plan or cfg_file.read_text() != json.dumps(asdict(batch_config()), indent=2):
            raise ValueError("Incompatible batch configuration. Use a new directory.")
    elif any(root.iterdir()):
        raise FileExistsError(root)
    else:
        batch_config().save_json(cfg_file)
        spec.write_text(plan)
    rows = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(simulate, root, case): case.sample_id for case in cases}
        for job in as_completed(pending):
            name = pending[job]
            rows[name] = job.result()
            print(f"Completed {len(rows)}/{len(cases)} {name}", flush=True)
    if len({r["smiles"] for r in rows.values()}) != 100:
        raise ValueError("The batch requires 100 unique SMILES")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows[c.sample_id] for c in cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    generate(args.output or batch_path(args.batch), args.workers, args.batch)
