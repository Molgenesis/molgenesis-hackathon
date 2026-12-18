"""Simulate a known molecule with the TEAM'S DEFAULT settings (for registration templates only).

This is the unmodified baseline simulator: gas-phase geometry laid flat, CO tip, klat 0.34 N/m,
tip charge -0.025 (dz2), peak-to-peak amplitude 1.2 A, 16 heights 6.8..8.3 A above the Lennard-Jones
envelope, 128 x 128 pixels at 0.18 A. The realistic generator lives elsewhere (realsim/sim).
"""
import contextlib
import os
import sys

from . import envfix  # noqa: F401  (must come before numpy)
from .paths import USER_SRC

if str(USER_SRC) not in sys.path:
    sys.path.insert(0, str(USER_SRC))

import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402


@contextlib.contextmanager
def quiet():
    """Silence the C-level progress output of ppafm."""
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


def embed_flat(smiles, seed=7):
    """RDKit molecule with hydrogens, MMFF94 geometry, principal plane in xy, centred on its ring atoms."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError("embedding failed: " + smiles)
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    else:
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    xyz = mol.GetConformer().GetPositions()
    ring = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()] or list(range(mol.GetNumAtoms()))
    centre = xyz[ring].mean(0)
    _, _, axes = np.linalg.svd(xyz[ring] - centre, full_matrices=False)
    axes[2] = np.cross(axes[0], axes[1])
    xyz = (xyz - centre) @ axes.T
    conf = mol.GetConformer()
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    return mol


def simulate_default(mol, flatten=True, tag="quick"):
    """Return dict(df (16,128,128) float32 Hz, pitch_A, origin_xy_A, z_A, symbols, coords_A, charges)."""
    from molgenesis.simulation.afm_engine import run_ppafm_scan
    from molgenesis.simulation.complex_batch import batch_config
    from molgenesis.simulation.molecule import AdsorbedMolecule, lj_reference_height

    xyz = mol.GetConformer().GetPositions().copy()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    if flatten:
        ring = [a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()]
        xyz[ring, 2] = xyz[ring, 2].mean()
    xyz[:, 2] -= lj_reference_height(xyz, symbols)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    charges = np.array([props.GetMMFFPartialCharge(i) for i in range(len(symbols))]) if props else np.zeros(len(symbols))
    cfg = batch_config(compact=True)
    with quiet():
        df = run_ppafm_scan(AdsorbedMolecule(Chem.MolToSmiles(Chem.RemoveHs(mol)), symbols, xyz, charges), cfg, tag)
    z = np.arange(df.shape[0]) * cfg.scan_step[2] + cfg.scan_min[2]
    return dict(df=df, pitch_A=cfg.scan_step[0], origin_xy_A=np.array(cfg.scan_min[:2]), z_A=z,
                symbols=symbols, coords_A=xyz, charges=charges)
