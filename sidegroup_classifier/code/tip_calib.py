"""Does a different TIP (charge model, lateral stiffness) make the simulation look like the experiment AT THE SITES?

    HRAFM_DATA=<HRAFM-exp-images> python tip_calib.py JULIUS_DIR RESULTS_DIR

For every control molecule whose pose passes the gate (plus TOAT) and every tip setting: simulate the true structure,
cut the 28 x 28 patch at every labelled site in the simulation frame, and correlate it with the REAL patch of that site
(results/real_site_patches.npz; frames within 0.3 A of the closest). The pose (angle, shift) is the published one; the
height is re-chosen per molecule and tip setting (best mean patch correlation over the molecule's at-height sites).
Output: RESULTS_DIR/tip_calib.csv (one row per tip setting x site) and a table per setting:
mean local r over bare C-H sites, over C=O sites (PTCDA | TOAT-Cl-2Br | TOAT separately: calibrate on one, check on
the others) and over halogen sites.
"""
import csv, os, sys, time
import numpy as np
from rdkit import Chem, RDLogger
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib as L
JUL, RES = sys.argv[1], sys.argv[2]; S = L.setup(JUL); RDLogger.DisableLog("rdApp.*")
from sites import find_sites, sample_patch  # noqa: E402
from scipy import ndimage as ndi            # noqa: E402
from ppafm import common                    # noqa: E402
d = np.load(os.path.join(RES, "real_site_patches.npz")); P, DZ, RMOL, RTRUE = d["P"], d["dz"], d["mol"], d["true"]
tab = list(csv.DictReader(open(os.path.join(RES, "real_controls_sites.csv")))); FIT = np.array([float(t["fit_r"]) for t in tab]); ZOK = np.array([float(t["zok0"]) for t in tab])
meta = {r["id"]: r for r in csv.DictReader(open(L.SR / "structures" / "controls.csv", encoding="utf-8"))}; best = {}
for r in csv.DictReader(open(L.SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
    if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
MOLS = [m for m in sorted(best) if float(best[m]["score"]) >= 0.5 or m == "TOAT"]
QUAD = lambda s: ([-10 * s, 20 * s, -10 * s, 0], [0.1, 0, -0.1, 0]); MONO = lambda q: ([q, 0, 0, 0], [0, 0, 0, 0]); DIP = lambda q: ([q, -q, 0, 0], [0.1, -0.1, 0, 0])
TIPS = [("quad x1 (default)", *QUAD(1), 0.25)] + [(f"quad x{s:g}", *QUAD(s), 0.25) for s in (-2, -1, -0.5, 0, 0.5, 2, 4)] + [(f"mono {q:+g}", *MONO(q), 0.25) for q in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)] \
     + [(f"dipole {q:+g}", *DIP(q), 0.25) for q in (-1.5, -0.5, 0.5, 1.5)] + [("quad x1, k 0.15", *QUAD(1), 0.15), ("quad x1, k 0.4", *QUAD(1), 0.4), ("quad x0, k 0.15", *QUAD(0), 0.15), ("quad x0, k 0.4", *QUAD(0), 0.4)]
if len(sys.argv) > 3: TIPS = [t for t in TIPS if any(k in t[0] for k in sys.argv[3:])]
def zs(a): a = a - a.mean((-2, -1), keepdims=True); return a / (a.std((-2, -1), keepdims=True) + 1e-9)
geo = {}
for m in MOLS:
    row = best[m]; e = L.entry(row["file"]); xyz = dict(S.views(e))[row["view"]]; win = float(row["win"]); mol = Chem.AddHs(Chem.MolFromSmiles(meta[m]["smiles"]))
    sites = find_sites(mol, xyz); idx = np.where(RMOL == m)[0]
    if len(sites) != len(idx) or any(s[1] != RTRUE[i] for s, i in zip(sites, idx)): print(m, "site list differs from the cached table, skipped", len(sites), len(idx)); continue
    geo[m] = (e, xyz, win, sites, idx)
print("molecules:", list(geo), flush=True); rows = []; t0 = time.time(); summary = []
for name, Qs, QZs, kxy in TIPS:
    per = []
    for m, (e, xyz, win, sites, idx) in geo.items():
        afm = S.afmulator(win, 10); afm.setQs(Qs, QZs); afm.setStiffness([kxy, kxy, 0.0, 30.0])
        raw = S.simulate(xyz, e["Z"], e["q"], win, 10); sim = np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in raw]); n = sim.shape[1]; step = win / (n - 1); org = (-win / 2, -win / 2)
        SP = zs(np.stack([[sample_patch(sim[k], org, step, xyz[i, :2], np.asarray(o, float))[0] for k in range(len(sim))] for i, lab, o in sites]))      # [site, 54, 28, 28]
        dz = DZ[idx[0]]; fr = np.where(np.isfinite(dz) & (dz <= 0.31))[0]; off = np.round(dz[fr] / S.DZ).astype(int); RP = zs(P[idx][:, fr])                # [site, f, 28, 28]
        K = len(sim) - off.max(); R = np.stack([[(RP[:, j] * SP[:, k0 + o]).mean((-2, -1)) for j, o in enumerate(off)] for k0 in range(K)]).mean(1)       # [k0, site]
        use = ZOK[idx] >= 0.98
        if not use.any(): use[:] = True
        k0 = int(R[:35, use].mean(1).argmax()); h0 = float(S.sim_heights()[k0])                                                                            # heights up to 10.5 A, as in the fits
        for j, i in enumerate(idx): rows.append(dict(tip=name, mol=m, true=str(RTRUE[i]), gated=int(FIT[i] >= 0.5 and ZOK[i] >= 0.98), h0=round(h0, 1), r_local=round(float(R[k0, j]), 4))); per.append(rows[-1])
    g = lambda f: float(np.mean([r["r_local"] for r in per if f(r)])) if any(f(r) for r in per) else float("nan")
    summary.append((name, g(lambda r: r["true"] == "H" and r["gated"]), g(lambda r: r["true"] == "C=O" and r["mol"] == "PTCDA"), g(lambda r: r["true"] == "C=O" and r["mol"] == "TOAT-Cl-2Br"),
                    g(lambda r: r["true"] == "C=O" and r["mol"] == "TOAT"), g(lambda r: r["true"] == "halogen"), g(lambda r: r["mol"] == "PTCDA"), g(lambda r: r["mol"] == "TOAT-Cl-2Br"),
                    " ".join(f"{m[-6:]}:{[r['h0'] for r in per if r['mol'] == m][0]}" for m in ("PTCDA", "TOAT-Cl-2Br"))))
    print(f"{name:20s} H(gated) {summary[-1][1]:.3f} | C=O PTCDA {summary[-1][2]:.3f}  TOAT-Cl-2Br {summary[-1][3]:.3f}  TOAT {summary[-1][4]:.3f} | halogen {summary[-1][5]:.3f} | all sites PTCDA {summary[-1][6]:.3f} TOAT-Cl-2Br {summary[-1][7]:.3f} | h0 {summary[-1][8]} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(RES, "tip_calib.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
