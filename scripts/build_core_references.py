"""Independently simulate the bare scaffolds used for differential AFM."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from generate_complex_batch import _worker_init
from molgenesis.motifs.library import DATA, OUTPUT, TILTS, sources, reference_name
from molgenesis.simulation.complex_batch import Comparison, prepare, scan_config
from molgenesis.simulation.afm_engine import run_ppafm_scans
from molgenesis.simulation.site_series import SCAFFOLD
import numpy as np


def simulate(output, core, tilt, settings):
    # The LJ envelope defines z=0. Extend the lookup beyond the 16 observed
    # planes so a recessed scaffold can be aligned without extrapolation.
    for seed in range(83001, 83011):
        case = Comparison("site", core, SCAFFOLD[core], (), seed, 0., tilt)
        try:
            _, mol, meta = prepare(case)
            break
        except ValueError:
            if seed == 83010:
                raise
    configs = []
    for k, pm in settings:
        cfg = scan_config(replace(case, klat=k, amplitude_pm=pm))
        configs.append(replace(cfg, grid_c=(0., 0., 10.), scan_min=(-11.43, -11.43, 6.6),
                               scan_max=(11.43, 11.43, 11.1)))
    stacks = run_ppafm_scans(mol, configs, "reference")
    for (k, pm), stack in zip(settings, stacks, strict=True):
        if stack.shape != (46, 128, 128) or not np.isfinite(stack).all():
            raise ValueError(f"Bad reference for {core}: {stack.shape}")
        path = output / reference_name(core, tilt, k, pm)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez(file, df=stack, z_A=np.round(6.6 + np.arange(46)*.1, 5),
                     pitch=.18, core=core, smiles=meta["core_smiles"], seed=seed,
                     tilt=tilt, klat=k, amplitude_pm=pm, symbols=np.array(meta["symbols"]),
                     coords_A=mol.coords, charges_e=mol.charges)
        tmp.replace(path)
    return len(settings)


def main(args):
    groups = {}
    out = args.output / "references"
    out.mkdir(exist_ok=True, parents=True)
    for _, rows in sources(args.data):
        for r in rows:
            name = r["core"]
            tilt, k, pm = float(r["tilt_deg"]), float(r["klat_N_m"]), int(r["amplitude_pm"])
            for angle in TILTS if args.fit_tilt and (k, pm) == (.34, 60) else [tilt]:
                if not (out / reference_name(name, angle, k, pm)).exists():
                    groups.setdefault((name, angle), set()).add((k, pm))
    total = sum(map(len, groups.values()))
    print(f"{total} missing references in {len(groups)} poses", flush=True)
    count = 0
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        futures = [pool.submit(simulate, out, core, tilt, sorted(settings))
                   for (core, tilt), settings in groups.items()]
        for future in as_completed(futures):
            count += future.result()
            if count % 20 == 0 or count == total:
                print(f"Simulated {count}/{total}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fit-tilt", action="store_true", help="Complete the seven-tilt library at 0.34 N/m, 60 pm")
    main(parser.parse_args())
