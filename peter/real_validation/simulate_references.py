"""Simulate the flat reference stacks used in the real-data validation (needs ppafm; Linux).

Uses the team's batch settings (molgenesis.simulation.complex_batch.batch_config) unchanged.
Only the pose differs from batch 001: tilt 0 and the carbon backbone placed at z = 0, so every
candidate is imaged at the same backbone height. The team height rule instead puts the top of the
tallest atom at a fixed height, which pushes a Br-substituted backbone ~0.3-0.5 A further from the tip.

    python simulate_references.py --out sims
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from molgenesis.simulation.afm_engine import run_ppafm_scan
from molgenesis.simulation.complex_batch import Design, batch_config, prepare

REFERENCES = {
    # ether bridges: data/known_molecules.csv (listed by Julius as the old reference)
    "TOAT_Cl_2Br_ether": "Clc1cc2c3c(c1)Oc1cc(Br)cc4c1N3c1c(cc(Br)cc1O4)O2",
    # carbonyl bridges: organisers' reference, as in julius/structural_relaxation/lib/groundtruth.py
    "TOAT_co": "c1cc2C(=O)c3cccc4C(=O)c5cccc6C(=O)c(c1)c2n(c34)c56",
    "TOAT_Cl_2Br_co": "Clc1cc2C(=O)c3cc(Br)cc4C(=O)c5cc(Br)cc6C(=O)c(c1)c2n(c34)c56",
}


def simulate_flat(name, smiles, seed=31000):
    _, mol, _ = prepare(Design(family="reference_series", core="TOAT", smiles=smiles, groups=(),
                               seed=seed, angle=0.0, tilt=0.0, reference=name))
    carbon = np.array([s == "C" for s in mol.symbols])
    mol = replace(mol, coords=mol.coords - [0, 0, mol.coords[carbon, 2].mean()])
    return run_ppafm_scan(mol, batch_config(), name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("sims"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    for name, smiles in REFERENCES.items():
        np.savez_compressed(args.out / f"{name}.npz", df=simulate_flat(name, smiles))
        print("saved", name)
