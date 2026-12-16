# MolGenesis / ResolveCore
Open core.html directly. Original dashboard and training instructions are in index.html and AI_README.md.
Run in this directory with the existing molgenesis environment.

    python -m pip install -r requirements.txt
    python hierarchy.py
    open core.html

The included processed maps, cached scores and simulation arrays suffice. Raw NetCDF archives are separate.
No native simulator build is required for analysis. Optional extras.py regenerates three additional models using RDKit and PPAFM in a simulator environment. Use a clean copy if regenerating, as expand.generate reuses existing .npy files.
The original catalog order must match physics.npz and ai.npz. The family analysis merges hydroxy_pyrene with pyrene and phenanthrene_alt with phenanthrene. The CNN column is descriptive only.
The local test is exploratory. For confirmation, freeze the protocol and compare measured scans of known substituted aromatics at multiple heights, holding out entire molecules. Check simulated tip models and conformers before assigning a group.
