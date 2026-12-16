# MolGenesis HR-AFM Simulator

In-memory HR-AFM synthetic dataset generator using RDKit (MMFF94) + PPAFM (`tip='dz2'` CO quadrupole + qPlus `Fz2df`).

## Setup
    conda activate molgenesis
    pip install -e . --no-build-isolation --no-deps

## CLI Usage
Run the 4-molecule benchmark (`TOAT-Cl-2Br`, `TOAT`, `H2Pc`, `PTCDA`) with preview PNGs:
    molgenesis-sim --input data/known_molecules.csv --output data/benchmark --workers 4 --preview 4

Scale up with randomized orientations/tilts per SMILES:
    molgenesis-sim --input data/molecules.csv --output data/train_set --preset default --variants 5 --workers 4

Presets: `default` (16x16 A), `large` (20x20 A, recommended for macrocycles like H2Pc), `fast` (coarser grid).

## Python API
    from molgenesis.simulation import SimulationConfig, simulate_molecule
    res = simulate_molecule("TOAT", "N(c1c(O2)cccc1O3)(c1c2cccc1O4)c1c3cccc14", SimulationConfig.from_preset("default"))

## Output Schema
- `df_exp.npy`: `(N_z, H, W)` float32, calibrated frequency shift (Hz) with tilt, PSF, and sensor noise (`z=0` closest).
- `df_clean.npy`: `(N_z, H, W)` float32, noise-free physical stack.
- `atomic_disks.npy`: `(H, W)` float32 `[0, 1]`, aligned ASD-AFM Gaussian atomic disks.
- `metadata.json`: SMILES, 3D adsorbed coordinates, elements, and MMFF94 charges.
- `manifest.csv`: Dataset index table for PyTorch loading.
