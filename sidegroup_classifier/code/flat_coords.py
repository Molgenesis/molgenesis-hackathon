"""Flat backbone coordinates for control molecules (RDKit ETKDG + MMFF94, projected on the best plane).
Run in the molgenesis conda env:  python flat_coords.py OUT_DIR"""
import sys, json
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
MOLS = {"H2Pc": "c1ccc2c(c1)-c1nc-2nc2[nH]c(nc3nc(nc4[nH]c(n1)c1ccccc41)-c1ccccc1-3)c1ccccc21",
        "PTCDA": "O=C1OC(=O)c2ccc3c4ccc5c6c(ccc(c7ccc1c2c73)c64)C(=O)OC5=O"}
for name, smi in MOLS.items():
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, randomSeed=31000); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    xyz = m.GetConformer().GetPositions(); xyz -= xyz.mean(0)
    _, s, vt = np.linalg.svd(xyz); p = xyz @ vt.T                       # principal axes; third = out of plane
    sym = [a.GetSymbol() for a in m.GetAtoms()]
    bonds = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()]
    sites = [[a.GetIdx(), [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1][0]] for a in m.GetAtoms()
             if a.GetSymbol() == "C" and a.GetIsAromatic() and any(n.GetAtomicNum() == 1 for n in a.GetNeighbors())]
    json.dump(dict(name=name, smiles=smi, symbols=sym, xy_A=p[:, :2].round(4).tolist(), relief_A=float(np.ptp(p[:, 2])), bonds=bonds, ch_sites=sites),
              open(f"{sys.argv[1]}/coords_{name}.json", "w"))
    print(name, len(sym), "atoms,", len(sites), "aromatic C-H sites, out-of-plane relief before projection %.2f A" % np.ptp(p[:, 2]))
