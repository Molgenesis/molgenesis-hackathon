"""Site patches from the team's AI3D simulated stacks (data/train_ai3d_handoff.zip on main), in the team site frame.

    python extract_ai3d.py AI3D_DIR OUT.npz JULIUS_DIR

Same logic as julius/side_group_classifier/extract_patches.py (his sites.py does the work), with paths as arguments.
These stacks hold the two classes our own site release lacks: halogen and C=O. Output: X [N,10,28,28] float16
(frame 0 = closest, 0.15 A apart), y (index into classes), group (molecule), split, classes.
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
DATA, OUT, JUL = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(JUL / "side_group_classifier"))
from sites import CLASSES, find_sites, sample_patch  # noqa: E402
RDLogger.DisableLog("rdApp.*")
ORIGIN, PIX = (-9.525, -9.525), 0.15
dirs = sorted(p.parent for p in DATA.rglob("metadata.json"))
vm = list(DATA.rglob("val_manifest.csv")); val_ids = {r["sample_id"] for r in csv.DictReader(open(vm[0]))} if vm else set()
X, y, grp, split, skipped = [], [], [], [], Counter()
for d in dirs:
    m = json.load(open(d / "metadata.json")); mol = Chem.AddHs(Chem.MolFromSmiles(m["smiles"]))
    if [a.GetSymbol() for a in mol.GetAtoms()] != m["symbols"]: skipped["atom order mismatch"] += 1; continue
    xyz = np.array(m["coords"]); stack = np.load(d / "df_exp.npy", allow_pickle=False)
    for idx, lab, out in find_sites(mol, xyz):
        if sample_patch(stack[0], ORIGIN, PIX, xyz[idx, :2], out)[1].mean() < 0.9: skipped["patch off frame"] += 1; continue
        X.append(np.stack([sample_patch(stack[k], ORIGIN, PIX, xyz[idx, :2], out)[0] for k in range(stack.shape[0])])); y.append(CLASSES.index(lab))
        grp.append(m["mol_id"]); split.append("val" if m["sample_id"] in val_ids else "train")
X, y = np.stack(X), np.array(y)
np.savez_compressed(OUT, X=X.astype(np.float16), y=y, group=np.array(grp), split=np.array(split), classes=np.array(CLASSES))
print(f"{len(y)} patches from {len(dirs)} stacks / {len(set(grp))} molecules; skipped {dict(skipped)}")
for s in ("train", "val"):
    c = Counter(np.array(CLASSES)[y[np.array(split) == s]]); print(f"  {s}: " + ", ".join(f"{k} {c.get(k, 0)}" for k in CLASSES))
