"""Any ten-class union checkpoint on the team's 275 labelled real sites, scored exactly as Ghazal's real_controls_union.py.

    python real_eval.py build                      # cut the real site patches once (her code path), cache outside the repo
    python real_eval.py score CKPT.pt OUT.csv      # per-site outputs, same columns as her results/real_controls_union.csv
    python real_eval.py check                      # her frozen union.pt must reproduce her committed CSV

Site positions, labels and poses are Julius's; patch extraction, flip averaging, the fusion of frames within 0.3 A of the
closest one and the element prior are Ghazal's (code/real_controls.py, real_controls_union.py), imported or copied
unchanged. Only the checkpoint changes between rows of our tables.
"""
import sys, pathlib, os; sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common import envfix, paths  # noqa
import csv, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

CL = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "halogen", "C=O"]
NEED = {"OH": {"O"}, "CHO": {"O"}, "COOH": {"O"}, "OCH3": {"O"}, "C=O": {"O"}, "NH2": {"N"}, "halogen": {"F", "Cl", "Br", "I"}}
CACHE = paths.DATA / "team" / "real_sites_unblurred.npz"       # crops of experimental images: never pushed
GH = paths.GHAZAL

class Net(nn.Module):                                           # identical to her Net
    def __init__(s, c=1, n=10, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))

def build():
    os.environ["HRAFM_DATA"] = str(paths.BNL)
    sys.argv = [sys.argv[0], str(paths.JULIUS), str(GH / "results")]            # her module reads both from argv at import
    sys.path.insert(0, str(GH / "code"))
    import real_controls as R
    from rdkit import Chem
    meta = {r["id"]: r for r in csv.DictReader(open(R.SR / "structures" / "controls.csv", encoding="utf-8"))}; best = {}
    for r in csv.DictReader(open(R.SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
        if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
    fel = {}
    for k, r in best.items(): fel.setdefault(r["folder"], set()).update(a.GetSymbol() for a in Chem.MolFromSmiles(meta[k]["smiles"]).GetAtoms())
    P, site, kk, dzz, S = [], [], [], [], []
    for mol in sorted(best):
        row = best[mol]; cube, zs, sites, _ = R.experiment_sites(row, meta); dz = np.abs(zs - zs[0]); el = fel[row["folder"]]
        print(f"{mol:12s} frames {len(zs):2d} sites {len(sites):3d} elements(sample) {''.join(sorted(el))}", flush=True)
        for lab, xy, o in sites:
            sid = len(S); S.append((mol, lab, round(xy[0], 2), round(xy[1], 2), "".join(sorted(el)), len(zs)))
            for k in range(len(zs)):
                P.append(R.sample_patch(cube[k], (0, 0), R.PIX, xy, o)[0]); site.append(sid); kk.append(k); dzz.append(dz[k])
    S = np.array(S, dtype=object)
    np.savez_compressed(CACHE, patch=np.stack(P).astype(np.float32), site=np.array(site), k=np.array(kk), dz=np.array(dzz, np.float32),
                        mol=S[:, 0].astype(str), true=S[:, 1].astype(str), x=S[:, 2].astype(np.float32), y=S[:, 3].astype(np.float32),
                        elements=S[:, 4].astype(str), n_frames=S[:, 5].astype(int))
    print(len(S), "sites,", len(P), "site-frames ->", CACHE.name)

def split_elements(s):
    out, i = set(), 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j].islower(): j += 1
        out.add(s[i:j]); i = j
    return out

def score(ckpt, out_csv):
    d = np.load(CACHE, allow_pickle=False); ck = torch.load(ckpt, map_location="cpu"); assert ck["classes"] == CL
    net = Net(1, len(CL)); net.load_state_dict(ck["state"]); net.eval()
    def logp(patches):
        x = torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None]; x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
        with torch.no_grad(): return torch.log(0.5 * (F.softmax(net(x), 1) + F.softmax(net(x.flip(2)), 1))).numpy()
    def prior(p, el):
        w = np.array([c not in NEED or bool(NEED[c] & el) for c in CL], float); q = p * w; return q / q.sum()
    LP = logp(d["patch"]); rows = []
    for s in range(len(d["mol"])):
        m = d["site"] == s; lp = LP[m][np.argsort(d["k"][m])]; dz = d["dz"][m][np.argsort(d["k"][m])]; near = dz <= 0.31; el = split_elements(str(d["elements"][s]))
        r = dict(mol=str(d["mol"][s]), true=str(d["true"][s]), x=round(float(d["x"][s]), 2), y=round(float(d["y"][s]), 2))
        for name, p in [("uni0", np.exp(lp[0])), ("uni03", np.exp(lp[near].mean(0)) / np.exp(lp[near].mean(0)).sum())]:
            q = prior(p, el); r[f"{name}_top"], r[f"{name}_ptop"], r[f"{name}_s"] = CL[int(p.argmax())], round(float(p.max()), 3), round(float(1 - p[0]), 4)
            r[f"{name}_el_top"], r[f"{name}_el_ptop"], r[f"{name}_el_s"] = CL[int(q.argmax())], round(float(q.max()), 3), round(float(1 - q[0]), 4)
            r[f"{name}_p"] = json.dumps([round(float(v), 4) for v in p])
        rows.append(r)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows

def check():
    import pandas as pd
    out = pathlib.Path(__file__).resolve().parent / "runs" / "frozen_union.csv"; out.parent.mkdir(exist_ok=True)
    score(GH / "results" / "union.pt", out)
    a = pd.read_csv(out); b = pd.read_csv(GH / "results" / "real_controls_union.csv")
    m = a.merge(b, on=["mol", "true", "x", "y"], suffixes=("", "_pub")); print("sites ours", len(a), "published", len(b), "matched", len(m))
    for c in ["uni0_s", "uni0_el_s", "uni03_s", "uni03_el_s", "uni0_ptop"]: print(f"  max |difference| {c}: {np.abs(m[c] - m[c + '_pub']).max():.4f}")
    for c in ["uni0_top", "uni0_el_top", "uni03_el_top"]: print(f"  same top class {c}: {int((m[c] == m[c + '_pub']).sum())}/{len(m)}")

if __name__ == "__main__":
    if sys.argv[1] == "build": build()
    elif sys.argv[1] == "check": check()
    else: score(sys.argv[2], sys.argv[3]); print("scored", sys.argv[2])
