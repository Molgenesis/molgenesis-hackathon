"""Positive control on REAL data: the 8-class site models on every labelled site of the known control molecules.

    HRAFM_DATA=<HRAFM-exp-images> python real_controls.py JULIUS_DIR RESULTS_DIR

JULIUS_DIR is the `julius/` folder of branch julius/structural-relaxation. Site positions, labels and poses are his
(side_group_classifier/sites.py + exp_eval.py logic, poses from structural_relaxation/outputs/scores_hp.csv), so the
numbers here are on exactly the sites of his binary detector (outputs/binary_sites.csv) and can be compared row by row.
Only the classifier differs: ours was trained on 21.7k simulated site stacks with 8 classes including CH3, NH2 and CHO.

Scores per site
  agn0      single-frame model, closest frame
  agn03     single-frame model, frames within 0.3 A of the closest, mean log-probability
  rel03     relative-height stack model, frames within 0.3 A of the closest
  rel15     relative-height stack model, all frames within 1.5 A
Substituent score = 1 - P(H). `*_el` variants apply the element prior (classes needing an element that the sample does
not contain are removed and the posterior renormalised) - the information FT-ICR MS gives for each sample.
"""
import csv, json, os, shlex, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from rdkit import Chem, RDLogger
from scipy.stats import rankdata
RDLogger.DisableLog("rdApp.*")
JUL, RES = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
SR = JUL / "structural_relaxation"
sys.path.append(str(Path(__file__).resolve().parents[1] / "pydeps"))            # scikit-image (needed by stack_builder), kept out of the conda env
sys.path[:0] = [str(JUL / "side_group_classifier"), str(SR), str(SR / "lib")]
from sites import find_sites, sample_patch                                  # noqa: E402  (team site frame)
import score as S                                                           # noqa: E402
PIX = 0.1
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
NEEDS = {"H": "", "CH3": "", "CH2CH3": "", "OH": "O", "NH2": "N", "CHO": "O", "COOH": "O", "OCH3": "O"}

class Net(nn.Module):
    def __init__(s, c=1, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def load(name, c):
    ck = torch.load(RES / name, map_location="cpu"); m = Net(c); m.load_state_dict(ck["state"]); m.eval(); return m
AGN, REL = load("agnostic.pt", 1), load("rel2.pt", 32)

def p_agn(patches):                                                         # [n,28,28] -> [n,8] log-probabilities, both faces
    x = torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None]
    x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
    with torch.no_grad(): return torch.log(0.5 * (F.softmax(AGN(x), 1) + F.softmax(AGN(x.flip(2)), 1))).numpy()
def p_rel(patches, rel_A):                                                  # one ordered stack -> [8]
    ch = np.round(np.asarray(rel_A) / 0.1).astype(int); keep = [i for i, c in enumerate(ch) if 0 <= c <= 15]
    sel = np.asarray(patches, np.float32)[keep]; sel = (sel - sel.mean()) / (sel.std() + 1e-6)
    x = torch.zeros(2, 32, 28, 28)
    for i, k in enumerate(keep): x[0, ch[k]] = torch.tensor(sel[i]); x[0, 16 + ch[k]] = 1.0
    x[1] = x[0].flip(1)
    with torch.no_grad(): return F.softmax(REL(x), 1).mean(0).numpy()

# ----------------------------------------------------------------- geometry without ase
def read_extxyz(p):
    L = open(p, encoding="utf-8").read().splitlines(); n = int(L[0]); info = {}
    for tok in shlex.split(L[1]):
        if "=" in tok:
            k, v = tok.split("=", 1)
            info[k] = True if v == "T" else False if v == "F" else v
            try: info[k] = float(v)
            except ValueError: pass
    rows = [l.split() for l in L[2:2 + n]]
    pt = Chem.GetPeriodicTable()
    return info, np.array([pt.GetAtomicNumber(r[0]) for r in rows]), np.array([[float(v) for v in r[1:4]] for r in rows])
def entry(file):
    p = SR / "outputs" / "relaxed" / file; info, Z, xyz = read_extxyz(p); parts = p.stem.split("__"); arm = file.split("/")[0]
    face = parts[3][1:] if len(parts) > 3 else "A"; ads = None
    if arm != "surface":
        for f in (face, "A"):
            q = SR / "outputs" / "relaxed" / "surface" / f"{'__'.join(parts[:3])}__f{f}.extxyz"
            if q.exists(): ads = read_extxyz(q)[0].get("ads_height"); break
    return dict(arm=arm, file=file, face=face, info=info, Z=Z, xyz=xyz, ads_ref=ads)
def map_points(pts_px, shape, angle, shift):                                # as in exp_eval.py: push points through score.transform
    out = []; yy, xx = np.mgrid[:shape[0], :shape[1]]
    for r, c in pts_px:
        blob = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.5 ** 2)).astype(np.float32)
        t = np.clip(S.transform(blob, angle, shift, 0.0), 0, None); s = t.sum()
        out.append((np.nan, np.nan) if s < 1e-3 else ((t * yy).sum() / s, (t * xx).sum() / s))
    return np.array(out)
def experiment_sites(row, meta, *, core_outward=False):
    e = entry(row["file"]); xyz = dict(S.views(e))[row["view"]]; win = float(row["win"])
    exp = S.load_experiment(row["folder"], meta[row["id"]]["scans"].split(";"), win); cube = exp["cube"]
    n = int(round(win / PIX)); step = win / (n - 1); oy, ox = (n - cube.shape[1]) // 2, (n - cube.shape[2]) // 2
    m = Chem.MolFromSmiles(meta[row["id"]]["smiles"]); mol = Chem.AddHs(m)
    assert mol.GetNumAtoms() == len(xyz), "atom order mismatch"
    angle, shift = float(row["angle"]), (int(row["shift_y"]), int(row["shift_x"])); out = []
    for idx, lab, o in find_sites(mol, xyz):
        if core_outward:
            atom = mol.GetAtomWithIdx(idx)
            ring = [other.GetIdx() for other in atom.GetNeighbors()
                    if mol.GetBondBetweenAtoms(idx, other.GetIdx()).IsInRing()]
            toward = xyz[ring, :2] - xyz[idx, :2]
            norms = np.linalg.norm(toward, axis=1, keepdims=True)
            bisector = -(toward / np.maximum(norms, 1e-8)).sum(axis=0)
            length = np.linalg.norm(bisector)
            if length < 1e-8 or (norms < 1e-8).any():
                raise ValueError(f"{row['id']} atom {idx}: undefined projected ring direction")
            o = bisector / length
        p0 = xyz[idx, :2]; p1 = p0 + o
        px = [((p[1] + win / 2) / step - oy, (p[0] + win / 2) / step - ox) for p in (p0, p1)]
        (r0, c0), (r1, c1) = map_points(px, cube.shape[1:], angle, shift)
        if not np.isfinite([r0, c0, r1, c1]).all(): continue
        v = np.array([c1 - c0, r1 - r0]); out.append((lab, (c0 * PIX, r0 * PIX), v / (np.linalg.norm(v) + 1e-9)))
    return cube, np.asarray(exp["zs"], float), out, m

def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def boot(y, s, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); out = []
    for _ in range(n):
        idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(ug, len(ug))])
        if 0 < y[idx].sum() < len(idx): out.append(auc(y[idx], s[idx]))
    return np.percentile(out, [2.5, 97.5])
def prior(p, elements):
    w = np.array([all(ch in elements for ch in NEEDS[c]) for c in CLASSES], float); q = p * w; return q / q.sum()

def main():
    meta = {}
    for name in ("controls.csv", "decoys.csv", "meteorite.csv", "resolvefusion.csv"):
        f = SR / "structures" / name
        if f.exists(): meta.update({r["id"]: r for r in csv.DictReader(open(f, encoding="utf-8"))})
    best = {}
    for r in csv.DictReader(open(SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
        if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
    folder_el = {}
    for k, r in best.items():                                                # element set per SAMPLE (folder): what FT-ICR MS constrains
        folder_el.setdefault(r["folder"], set()).update(a.GetSymbol() for a in Chem.MolFromSmiles(meta[k]["smiles"]).GetAtoms())
    rows = []
    for mol_id in sorted(best):
        row = best[mol_id]
        try: cube, zs, sites, m = experiment_sites(row, meta)
        except Exception as ex: print(f"{mol_id}: FAILED {type(ex).__name__}: {ex}"); continue
        dz = np.abs(zs - zs[0]); el = folder_el[row["folder"]]
        print(f"{mol_id:12s} folder {row['folder']:12s} frames {len(zs):2d} dz {np.round(dz, 2).tolist()} fit r {row['score']} elements(sample) {''.join(sorted(el))} sites {len(sites)}", flush=True)
        for lab, xy, o in sites:
            P, V = zip(*[sample_patch(cube[k], (0, 0), PIX, xy, o) for k in range(len(zs))]); P = np.stack(P); valid = float(min(v.mean() for v in V))
            lp = p_agn(P); near = dz <= 0.31
            sc = dict(agn0=np.exp(lp[0]), agn03=np.exp(lp[near].mean(0)) / np.exp(lp[near].mean(0)).sum(),
                      rel03=p_rel(P[near], dz[near]), rel15=p_rel(P[dz <= 1.51], dz[dz <= 1.51]))
            d = dict(mol=mol_id, folder=row["folder"], true=lab, x=round(xy[0], 2), y=round(xy[1], 2), valid=round(valid, 3), n_frames=len(zs), n_near=int(near.sum()), fit_r=float(row["score"]))
            for k, p in sc.items():
                q = prior(p, el)
                d[f"{k}_top"] = CLASSES[int(p.argmax())]; d[f"{k}_ptop"] = round(float(p.max()), 3); d[f"{k}_s"] = round(float(1 - p[0]), 4)
                d[f"{k}_el_top"] = CLASSES[int(q.argmax())]; d[f"{k}_el_ptop"] = round(float(q.max()), 3); d[f"{k}_el_s"] = round(float(1 - q[0]), 4)
                d[f"{k}_p"] = json.dumps([round(float(v), 4) for v in p])
            rows.append(d)
    out = RES / "real_controls_sites.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} sites -> {out}")

if __name__ == "__main__":
    main()
