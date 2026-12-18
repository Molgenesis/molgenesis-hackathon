"""Cut the 275 labelled real sites once and store the patches, so that any site model can be scored on them in seconds.

    HRAFM_DATA=<HRAFM-exp-images> python real_patches.py JULIUS_DIR RESULTS_DIR [--core-outward]

Writes RESULTS_DIR/real_site_patches.npz:
  P [n, F, 28, 28]  patches, frame 0 = closest; frames beyond a site's stack are NaN
  dz [n, F]         height above the closest frame (A), NaN where no frame
  mol, folder, true, x, y, elements (sample element set, as a string like "CHO")
Rows are in the order of results/real_controls_sites.csv (checked).
"""
import argparse
import csv
import numpy as np
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("julius_dir")
parser.add_argument("results_dir")
parser.add_argument("--core-outward", action="store_true",
                    help="Orient the patch from projected ring bonds and write real_site_patches_core.npz")
args = parser.parse_args()
import real_controls as R
from rdkit import Chem
meta = {r["id"]: r for r in csv.DictReader(open(R.SR / "structures" / "controls.csv", encoding="utf-8"))}; best = {}
for r in csv.DictReader(open(R.SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
    if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
fel = {}
for k, r in best.items(): fel.setdefault(r["folder"], set()).update(a.GetSymbol() for a in Chem.MolFromSmiles(meta[k]["smiles"]).GetAtoms())
P, DZ, rows = [], [], []
for mol in sorted(best):
    row = best[mol]; cube, zs, sites, _ = R.experiment_sites(row, meta, core_outward=args.core_outward); dz = np.abs(zs - zs[0])
    for lab, xy, o in sites:
        P.append(np.stack([R.sample_patch(cube[k], (0, 0), R.PIX, xy, o)[0] for k in range(len(zs))])); DZ.append(dz)
        rows.append((mol, row["folder"], lab, round(xy[0], 2), round(xy[1], 2), "".join(sorted(fel[row["folder"]]))))
F = max(len(d) for d in DZ); Pa = np.full((len(P), F, 28, 28), np.nan, np.float32); Da = np.full((len(P), F), np.nan, np.float32)
for i, (p, d) in enumerate(zip(P, DZ)): Pa[i, :len(d)] = p; Da[i, :len(d)] = d
ref = list(csv.DictReader(open(R.RES / "real_controls_sites.csv")))
assert len(ref) == len(rows) and all(r["mol"] == q[0] and abs(float(r["x"]) - q[3]) < 0.011 and abs(float(r["y"]) - q[4]) < 0.011 for r, q in zip(ref, rows)), "site order differs from real_controls_sites.csv"
m, f, t, x, y, el = map(np.array, zip(*rows))
out = R.RES / ("real_site_patches_core.npz" if args.core_outward else "real_site_patches.npz")
np.savez_compressed(out, P=Pa, dz=Da, mol=m, folder=f, true=t, x=x, y=y, elements=el)
print(len(rows), "sites,", F, "frames max ->", out)
