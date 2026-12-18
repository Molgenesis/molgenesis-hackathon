"""TYPE by local candidate comparison, tested on the labelled real sites ("swap test").

    HRAFM_DATA=<HRAFM-exp-images> python swap_test.py JULIUS_DIR RESULTS_DIR [--quad 1.0] [--tag default]

The site models are generic: one network for every core. The challenge is not generic: the backbone is given and the
question at each R site is "H, CH3, OH or NH2?". So here the candidates are simulated IN PLACE: for every labelled site
of a control molecule the group is replaced by each candidate (ideal bond length along the same direction, hydrogens
added by RDKit, MMFF charges of the edited molecule, everything else untouched), the edited molecule is simulated in the
published pose, and the 28 x 28 patch at the site is correlated with the REAL patch (frames within 0.3 A of the closest).
The candidate with the highest correlation is the answer; the gap to the runner-up is the confidence.
Truth is known, so this measures how often the true group wins, with what margin, and what it is confused with.
--quad scales the tip quadrupole (1 = ppafm default), --kxy is the lateral tip stiffness in N/m (default 0.25).
"""
import argparse, csv, os, sys, time
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib as L
ap = argparse.ArgumentParser(); ap.add_argument("julius"); ap.add_argument("res"); ap.add_argument("--quad", type=float, default=1.0); ap.add_argument("--kxy", type=float, default=0.25); ap.add_argument("--tag", default="default"); ap.add_argument("--mols", nargs="*"); a = ap.parse_args()
S = L.setup(a.julius); RDLogger.DisableLog("rdApp.*")
from sites import find_sites, sample_patch  # noqa: E402
BOND = {1: 1.09, 6: 1.51, 7: 1.38, 8: 1.36}; CANDS = {"H": 1, "CH3": 6, "OH": 8, "NH2": 7}
d = np.load(os.path.join(a.res, "real_site_patches.npz")); P, DZ, RMOL, RTRUE = d["P"], d["dz"], d["mol"], d["true"]
tab = list(csv.DictReader(open(os.path.join(a.res, "real_controls_sites.csv")))); FIT = np.array([float(t["fit_r"]) for t in tab]); ZOK = np.array([float(t["zok0"]) for t in tab])
meta = {r["id"]: r for r in csv.DictReader(open(L.SR / "structures" / "controls.csv", encoding="utf-8"))}; best = {}
for r in csv.DictReader(open(L.SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
    if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
MOLS = a.mols or [m for m in sorted(best) if float(best[m]["score"]) >= 0.5 or m in ("TOAT", "PP-TI108", "PP-TI160")]
def zs(x): x = x - x.mean((-2, -1), keepdims=True); return x / (x.std((-2, -1), keepdims=True) + 1e-9)
def simulate(xyz, Z, q, win):
    afm = S.afmulator(win, 10); afm.setQs([-10 * a.quad, 20 * a.quad, -10 * a.quad, 0], [0.1, 0, -0.1, 0]); afm.setStiffness([a.kxy, a.kxy, 0.0, 30.0])
    return np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in S.simulate(xyz, Z, q, win, 10)])
rows = []; t0 = time.time()
for m in MOLS:
    row = best[m]; e = L.entry(row["file"]); xyz = dict(S.views(e))[row["view"]]; win = float(row["win"]); mol = Chem.AddHs(Chem.MolFromSmiles(meta[m]["smiles"])); sites = find_sites(mol, xyz); idx = np.where(RMOL == m)[0]
    if len(sites) != len(idx) or any(s[1] != RTRUE[i] for s, i in zip(sites, idx)): print(m, "site list differs, skipped"); continue
    org = (-win / 2, -win / 2); patch = lambda sim, i, o: zs(np.stack([sample_patch(sim[k], org, win / (sim.shape[1] - 1), xyz[i, :2], np.asarray(o, float))[0] for k in range(len(sim))]))
    sim0 = simulate(xyz, e["Z"], e["q"], win); SP0 = np.stack([patch(sim0, i, o) for i, lab, o in sites])
    dz = DZ[idx[0]]; fr = np.where(np.isfinite(dz) & (dz <= 0.31))[0]; off = np.round(dz[fr] / S.DZ).astype(int); RP = zs(P[idx][:, fr])
    R0 = np.stack([[(RP[:, f] * SP0[:, k0 + o]).mean((-2, -1)) for f, o in enumerate(off)] for k0 in range(35)]).mean(1); use = ZOK[idx] >= 0.98
    if not use.any(): use[:] = True
    k0 = int(R0[:, use].mean(1).argmax()); score = lambda SPc, s: float(np.mean([(RP[s, f] * SPc[k0 + o]).mean() for f, o in enumerate(off)]))
    for s, (i, lab, o) in enumerate(sites):
        at = mol.GetAtomWithIdx(i); j = [nb.GetIdx() for nb in at.GetNeighbors() if not mol.GetBondBetweenAtoms(i, nb.GetIdx()).IsInRing()][0]
        res = {lab: score(SP0[s], s)}
        for name, z in CANDS.items():
            if name == lab: continue
            try: res[name] = max(score(patch(simulate(x2, Z2, q2, win), i, o), s) for x2, Z2, q2 in L.swap_group(mol, xyz, e["Z"], e["q"], i, j, name))
            except Exception as ex: res[name] = float("nan"); print("  edit failed", m, lab, name, type(ex).__name__, str(ex)[:60])
        order = sorted((k for k in res if np.isfinite(res[k])), key=lambda k: -res[k])
        rows.append(dict(mol=m, true=lab, gated=int(FIT[idx[s]] >= 0.5 and ZOK[idx[s]] >= 0.98), best=order[0], second=order[1], margin=round(res[order[0]] - res[order[1]], 4), r_true=round(res[lab], 4),
                         **{f"r_{k}": round(res.get(k, float("nan")), 4) for k in ("H", "CH3", "OH", "NH2")}))
    q = [r for r in rows if r["mol"] == m]; print(f"{m:12s} h0 {S.sim_heights()[k0]:.1f} sites {len(q)} true group wins {sum(r['best'] == r['true'] for r in q)} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.res, f"swap_{a.tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\n== swap test, tip quadrupole x{a.quad:g}, lateral stiffness {a.kxy:g} ==")
for nm, sel in (("gated", [r for r in rows if r["gated"]]), ("not gated", [r for r in rows if not r["gated"]])):
    for cls in sorted({r["true"] for r in sel}):
        q = [r for r in sel if r["true"] == cls]; tops = {}
        for r in q: tops[r["best"]] = tops.get(r["best"], 0) + 1
        line = f" {nm:9s} true {cls:8s} n {len(q):3d}  true wins {sum(r['best'] == cls for r in q):3d}  answers {dict(sorted(tops.items(), key=lambda t: -t[1]))}"
        for mg in (0.02, 0.05, 0.1):
            c = [r for r in q if r["margin"] >= mg]; line += f" | margin>={mg}: {sum(r['best'] == cls for r in c)}/{len(c)}"
        print(line)
