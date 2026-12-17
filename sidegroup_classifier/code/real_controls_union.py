"""The ten-class union model (results/union.pt) on the same 275 labelled real sites as real_controls.py.

    HRAFM_DATA=<HRAFM-exp-images> python real_controls_union.py JULIUS_DIR RESULTS_DIR

Closest frame (uni0) and frames within 0.3 A of the closest fused by mean log-probability (uni03); both adsorption faces.
Element prior per sample: O classes need O, NH2 needs N, halogen needs F, Cl, Br or I. Truth labels are Julius's
(H, CH3, OH, NH2, halogen, C=O, COOH, CHO, OCH3), all of which the union model can name.
"""
import csv, json, sys
import numpy as np, torch, torch.nn.functional as F
import real_controls as R                                                     # reads JULIUS_DIR and RESULTS_DIR from argv
from rdkit import Chem
CL = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "halogen", "C=O"]
NEED = {"OH": {"O"}, "CHO": {"O"}, "COOH": {"O"}, "OCH3": {"O"}, "C=O": {"O"}, "NH2": {"N"}, "halogen": {"F", "Cl", "Br", "I"}}
ck = torch.load(R.RES / "union.pt", map_location="cpu"); NET = R.Net(1, len(CL)); NET.load_state_dict(ck["state"]); NET.eval(); assert ck["classes"] == CL
def logp(patches):
    x = torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None]; x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
    with torch.no_grad(): return torch.log(0.5 * (F.softmax(NET(x), 1) + F.softmax(NET(x.flip(2)), 1))).numpy()
def prior(p, el):
    w = np.array([c not in NEED or bool(NEED[c] & el) for c in CL], float); q = p * w; return q / q.sum()
meta = {r["id"]: r for r in csv.DictReader(open(R.SR / "structures" / "controls.csv", encoding="utf-8"))}; best = {}
for r in csv.DictReader(open(R.SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
    if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
fel = {}
for k, r in best.items(): fel.setdefault(r["folder"], set()).update(a.GetSymbol() for a in Chem.MolFromSmiles(meta[k]["smiles"]).GetAtoms())
rows = []
for mol in sorted(best):
    row = best[mol]; cube, zs, sites, _ = R.experiment_sites(row, meta); dz = np.abs(zs - zs[0]); near = dz <= 0.31; el = fel[row["folder"]]
    for lab, xy, o in sites:
        P = np.stack([R.sample_patch(cube[k], (0, 0), R.PIX, xy, o)[0] for k in range(len(zs))]); lp = logp(P)
        d = dict(mol=mol, true=lab, x=round(xy[0], 2), y=round(xy[1], 2))
        for name, p in [("uni0", np.exp(lp[0])), ("uni03", np.exp(lp[near].mean(0)) / np.exp(lp[near].mean(0)).sum())]:
            q = prior(p, el); d[f"{name}_top"], d[f"{name}_ptop"], d[f"{name}_s"] = CL[int(p.argmax())], round(float(p.max()), 3), round(float(1 - p[0]), 4)
            d[f"{name}_el_top"], d[f"{name}_el_ptop"], d[f"{name}_el_s"] = CL[int(q.argmax())], round(float(q.max()), 3), round(float(1 - q[0]), 4)
        rows.append(d)
with open(R.RES / "real_controls_union.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "sites ->", R.RES / "real_controls_union.csv")
