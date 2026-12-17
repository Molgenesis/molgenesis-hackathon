"""Cut labelled side-group patches from the AI3D simulated dataset (data/train_ai3d from the LFS zip on main).

    python extract_patches.py          # -> data/patches_sim.npz

Every ring atom with one exocyclic neighbour becomes a sample: patch (10 heights, 28, 28) in the site
frame from df_exp.npy (noisy input, frame 0 = closest), label = substituent class, group = mol_id (the
dataset's molecule-grouped train/val split is kept).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from sites import CLASSES, find_sites, sample_patch

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "train_ai3d"
ORIGIN, PIX = (-9.525, -9.525), 0.15          # config.json scan_min / scan_step


def main():
    val_ids = {r["sample_id"] for r in csv.DictReader(open(DATA / "val_manifest.csv"))} \
        if (DATA / "val_manifest.csv").exists() else set()
    X, y, grp, split, sid = [], [], [], [], []
    skipped = Counter()
    for d in sorted(p for p in DATA.iterdir() if (p / "metadata.json").exists()):
        m = json.load(open(d / "metadata.json"))
        mol = Chem.AddHs(Chem.MolFromSmiles(m["smiles"]))
        if [a.GetSymbol() for a in mol.GetAtoms()] != m["symbols"]:
            skipped["atom order mismatch"] += 1
            continue
        xyz = np.array(m["coords"])
        stack = np.load(d / "df_exp.npy")
        for idx, lab, out in find_sites(mol, xyz):
            chans = [sample_patch(stack[k], ORIGIN, PIX, xyz[idx, :2], out)[0] for k in range(stack.shape[0])]
            _, valid = sample_patch(stack[0], ORIGIN, PIX, xyz[idx, :2], out)
            if valid.mean() < 0.9:
                skipped["patch off frame"] += 1
                continue
            X.append(np.stack(chans))
            y.append(CLASSES.index(lab))
            grp.append(m["mol_id"])
            split.append("val" if m["sample_id"] in val_ids else "train")
            sid.append(m["sample_id"])
    X, y = np.stack(X), np.array(y)
    np.savez_compressed(HERE / "data" / "patches_sim.npz", X=X.astype(np.float16), y=y, group=np.array(grp),
                        split=np.array(split), sample_id=np.array(sid), classes=np.array(CLASSES))
    print(f"{len(y)} patches from {len(set(sid))} samples / {len(set(grp))} molecules; skipped {dict(skipped)}")
    for s in ("train", "val"):
        c = Counter(np.array(CLASSES)[y[np.array(split) == s]])
        print(f"  {s}: " + ", ".join(f"{k} {c.get(k, 0)}" for k in CLASSES))


if __name__ == "__main__":
    main()
