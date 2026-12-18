"""The gated site detector on the UNKNOWN meteorite molecules: for every published backbone, which peripheral sites
carry a side group, which are bare C-H, and where does the method abstain.

    HRAFM_DATA=<HRAFM-exp-images> python meteorite_sites.py JULIUS_DIR RESULTS_DIR FIG_DIR [--parents F10-4 C2-1 ...] [--variant dh-all --tag _dh-all]

Per parent molecule (structures/meteorite.csv; the backbone is the organisers' proposal, R sites are atom-mapped):
  1. geometry of the all-H candidate: Julius's relaxed files (gas, surface faces) when they exist, else RDKit ETKDG+MMFF
  2. simulate (same call as score.py), fit rotation/shift/height on AT-HEIGHT pixels of all frames (refit_controls.py)
  3. best (geometry, view) -> every site of sites.find_sites mapped into the experiment, 28 x 28 patch per frame
  4. three site models (union, matched, matched_real), frames within 0.3 A of the closest, both faces, element prior
     C,H,N,O,S (no halogen class) -> P(substituted) = 1 - P(H)
  5. gates: pose fit r >= 0.5 and >= 98 % of the 4 A disc around the site recorded at the setpoint height.
     call = "substituted" / "bare" when the mean P(substituted) of the union model and the real-fine-tuned model is
     >= 0.8 / <= 0.2, else "abstain" (on the gated control sites this rule answered 116 of 149, all 116 right, with
     the fine-tuned half scored leave-one-molecule-out: results/real_eval_ensemble.json);
     `agree` counts how many of the three single models make the same call.
Only detection is reported. The TYPE of a detected group is not: on the labelled controls no model names it reliably.
"""
import argparse, csv, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage as ndi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib as L
from binary_pose import decide_binary, score_interval
from binary_readout import SiteEncoder
from pose_heights import refine_heights
ap = argparse.ArgumentParser(); ap.add_argument("julius"); ap.add_argument("res"); ap.add_argument("figs"); ap.add_argument("--parents", nargs="*"); ap.add_argument("--elements", default="C,H,N,O,S")
ap.add_argument("--max-fits", type=int, default=8); ap.add_argument("--variant", default="drawn", help="backbone variant in the candidate id, e.g. drawn, dh-all"); ap.add_argument("--tag", default=""); ap.add_argument("--table", default=None, help="structure table in the format of meteorite.csv (e.g. results/more_controls.csv); every row is used as given"); ap.add_argument("--top", type=int, default=2, help="also report the calls under the runner-up pose(s) when they fit within 0.05 of the best")
ap.add_argument("--height-slack", type=float, default=0,
                help="Report a fixed-pose, monotone height refinement bounded in angstroms (diagnostic)")
ap.add_argument("--pose-robust-binary", action="store_true", help="Report binary calls stable to small patch shifts")
a = ap.parse_args()
if not np.isfinite(a.height_slack) or a.height_slack < 0:
    ap.error("--height-slack must be finite and nonnegative")
S = L.setup(a.julius); RDLogger.DisableLog("rdApp.*"); sys.argv = [sys.argv[0], a.julius, a.res]
import real_zmask as ZM                                                     # noqa: E402
from sites import find_sites, sample_patch                                  # noqa: E402
HP, S.H0_MAX, S.HP_SIGMA, PIX = 2.0, 10.5, 0.0, S.PIX; POSE_R_MIN, ZOK_MIN, CONF = 0.5, 0.98, 0.8; EL = set(a.elements.split(","))
COARSE = {"CH3": "alkyl", "CH2CH3": "alkyl", "OH": "polar O/N", "NH2": "polar O/N", "C=O": "polar O/N", "CHO": "polar O/N", "COOH": "polar O/N", "OCH3": "polar O/N", "halogen": "halogen"}
NEED = {"OH": {"O"}, "CHO": {"O"}, "COOH": {"O"}, "OCH3": {"O"}, "C=O": {"O"}, "NH2": {"N"}, "halogen": {"F", "Cl", "Br", "I"}}

MODELS = {}
for name in ("union", "matched", "matched_real"):
    f = os.path.join(a.res, name + ".pt")
    if os.path.exists(f):
        ck = torch.load(f, map_location="cpu"); m = SiteEncoder(len(ck["classes"])); m.load_state_dict(ck["state"]); m.eval(); MODELS[name] = (m, list(ck["classes"]))
def p_sub(model, classes, patches, near):
    x = torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None]; x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
    with torch.no_grad(): lp = torch.log(0.5 * (F.softmax(model(x), 1) + F.softmax(model(x.flip(2)), 1))).numpy()
    p = np.exp(lp[near].mean(0)); p *= np.array([c not in NEED or bool(NEED[c] & EL) for c in classes], float); p /= p.sum()
    k = 1 + int(p[1:].argmax()); return float(1 - p[0]), COARSE[classes[k]]

def hp_masked(cube, M):
    out = np.zeros_like(cube, dtype=np.float32); s = HP / PIX; yy, xx = np.mgrid[: cube.shape[1], : cube.shape[2]]
    for k, (im, m) in enumerate(zip(cube, M)):
        m = (m > 0.5).astype(np.float64)
        if m.sum() < 100: continue
        A = np.c_[xx[m > 0], yy[m > 0], np.ones(int(m.sum()))]; coef, *_ = np.linalg.lstsq(A, im[m > 0], rcond=None)
        flat = (im - (coef[0] * xx + coef[1] * yy + coef[2])) * m; low = ndi.gaussian_filter(flat, s) / np.maximum(ndi.gaussian_filter(m, s), 1e-3)
        out[k] = ((flat - low) * m).astype(np.float32)
    return out
def masked_rs(exp_hp, M, sim_hp, pose):
    return [float(S.pearson(e, S.transform(sim_hp[k], pose["angle"], pose["shift"], float(np.median(sim_hp[k]))), m > 0.5)) for k, e, m in zip(pose["ks"], exp_hp, M)]
def map_points(pts_px, shape, angle, shift):
    out = []; yy, xx = np.mgrid[:shape[0], :shape[1]]
    for r, c in pts_px:
        blob = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.5 ** 2)).astype(np.float32); t = np.clip(S.transform(blob, angle, shift, 0.0), 0, None); s = t.sum()
        out.append((np.nan, np.nan) if s < 1e-3 else ((t * yy).sum() / s, (t * xx).sum() / s))
    return np.array(out)
def rdkit_entry(smiles, seed=7):
    mh = Chem.AddHs(Chem.MolFromSmiles(smiles)); ps = AllChem.ETKDGv3(); ps.randomSeed = seed; ps.maxIterations = 2000
    if AllChem.EmbedMolecule(mh, ps) != 0 or not AllChem.MMFFHasAllMoleculeParams(mh): return None
    AllChem.MMFFOptimizeMolecule(mh, maxIters=2000); props = AllChem.MMFFGetMoleculeProperties(mh); xyz = mh.GetConformer().GetPositions()
    Z = np.array([x.GetAtomicNum() for x in mh.GetAtoms()]); q = np.array([props.GetMMFFPartialCharge(i) for i in range(len(Z))]); h = Z > 1
    c = xyz - xyz[h].mean(0); V = np.linalg.svd(c[h], full_matrices=False)[2]
    if np.linalg.det(V) < 0: V[2] *= -1
    return dict(arm="rdkit", file="rdkit-etkdg-mmff", face="A", conf=0, info={"planar": False}, Z=Z, xyz=c @ V.T, q=q, site=None, ads_ref=None)

rows = list(csv.DictReader(open(a.table or L.SR / "structures" / "meteorite.csv", encoding="utf-8"))); rel = L.SR / "outputs" / "relaxed"; hs = S.sim_heights()
parents = a.parents or sorted({r["parent"] for r in rows}); fits, sites_out = [], []; os.makedirs(a.figs, exist_ok=True)
for parent in parents:
    cand = [r for r in rows if r["parent"] == parent and (a.table or (f".{a.variant}." in r["id"] and set(r["label"]) <= {"H", "-"}))]
    if not cand: print(parent, "no all-H candidate"); continue
    row = cand[0]; stems = row["scans"].split(";"); t0 = time.time(); entries = []
    for arm in ("gas", "surface"):
        for f in sorted((rel / arm).glob(f"{row['id']}__*.extxyz")): entries.append(L.entry(f"{arm}/{f.name}"))
    if not entries:
        e = rdkit_entry(row["smiles"])
        if e is None: print(parent, "no geometry (embedding failed)"); continue
        entries = [e]
    cands = []
    for e in entries:
        for view, xyz in S.views(e):
            if len(fits) and sum(f["parent"] == parent for f in fits) >= a.max_fits: break
            win = S.window_for(xyz)
            try: cube, M, zs = ZM.cube_and_mask(row["folder"], stems, win)
            except Exception as ex: print(parent, "experiment failed:", type(ex).__name__, ex); break
            dz = zs - zs[0]; sim = S.center_crop(L.simulate(xyz, e["Z"], e["q"], win), cube.shape[1:]); sim_hp = S.highpass(sim, HP); exp_hp = hp_masked(cube, M)
            use = np.array([(m > 0.5).mean() > 0.3 for m in M])                              # frames that hardly contain at-height pixels are not fitted
            if use.sum() == 0 or not use[0]: use[:] = True
            pose = S.fit_pose(exp_hp[use], dz[use] - dz[use][0], sim_hp, hs, None); pose["ks"] = [int(np.argmin(np.abs(hs - (pose["h0"] + d)))) for d in dz]
            rs = np.array(masked_rs(exp_hp, M, sim_hp, pose)); r_all = float(np.nanmean(rs[use])); near = np.abs(dz) <= 0.31
            fits.append(dict(parent=parent, id=row["id"], folder=row["folder"], file=e["file"], view=view, win=win, n_frames=len(zs), n_fitted=int(use.sum()), r=round(r_all, 4), r_near=round(float(np.nanmean(rs[near])), 4),
                             h0=pose["h0"], angle=round(pose["angle"], 1), shift_y=pose["shift"][0], shift_x=pose["shift"][1], edge=pose["edge"], at_height_closest=round(float((M[0] > 0.5).mean()), 3)))
            if a.height_slack:
                refined = refine_heights(S, exp_hp, M * use[:, None, None], sim_hp, hs, pose, a.height_slack)
                refined_rs = np.asarray(masked_rs(exp_hp, M, sim_hp, refined))
                fits[-1].update(
                    r_height_refined=round(float(np.nanmean(refined_rs[use])), 4),
                    height_shifts_A=";".join(f"{h:.2f}" for h in hs[refined["ks"]] - hs[pose["ks"]]),
                )
            print(f"  {parent} {e['file'][:44]:44s} {view:3s} frames {len(zs)} r {r_all:.3f} (near {fits[-1]['r_near']:.3f}) h0 {pose['h0']:.1f} angle {pose['angle']:.0f} ({time.time() - t0:.0f}s)", flush=True)
            cands.append((r_all, e, view, xyz, win, cube, M, zs, pose))
    if not cands: continue
    cands.sort(key=lambda c: -c[0]); cands = [c for c in cands[: a.top] if c[0] >= cands[0][0] - 0.05]
    for rank, (r_all, e, view, xyz, win, cube, M, zs, pose) in enumerate(cands, 1):
        dz = np.abs(zs - zs[0]); near = dz <= 0.31
        mol = Chem.AddHs(Chem.MolFromSmiles(row["smiles"])); assert mol.GetNumAtoms() == len(xyz)
        n = int(round(win / PIX)); step = win / (n - 1); oy, ox = (n - cube.shape[1]) // 2, (n - cube.shape[2]) // 2; yy, xx = np.mgrid[: M.shape[1], : M.shape[2]]; drawn = []
        for idx, lab, o in find_sites(mol, xyz):
            at = mol.GetAtomWithIdx(idx); exo = [nb for nb in at.GetNeighbors() if not mol.GetBondBetweenAtoms(idx, nb.GetIdx()).IsInRing()][0]
            rsite = at.GetAtomMapNum() or exo.GetAtomMapNum(); p0 = xyz[idx, :2]; p1 = p0 + o
            px = [((p[1] + win / 2) / step - oy, (p[0] + win / 2) / step - ox) for p in (p0, p1)]; (r0, c0), (r1, c1) = map_points(px, cube.shape[1:], pose["angle"], pose["shift"])
            if not np.isfinite([r0, c0, r1, c1]).all(): continue
            v = np.array([c1 - c0, r1 - r0]); v /= np.linalg.norm(v) + 1e-9; xy = (c0 * PIX, r0 * PIX)
            P, V = zip(*[sample_patch(cube[k], (0, 0), PIX, xy, v) for k in range(len(zs))]); disc = (yy - r0) ** 2 + (xx - c0) ** 2 <= (4.0 / PIX) ** 2
            zok = float(np.nanmean(M[0][disc] > 0.5)) if disc.sum() else 0.0; inside = float(min(x.mean() for x in V))
            d = dict(parent=parent, folder=row["folder"], pose_rank=rank, geometry=e["file"], view=view, site="R%d" % rsite if rsite else "", atom=idx, drawn=lab, x=round(xy[0], 2), y=round(xy[1], 2), pose_r=round(r_all, 3), zok=round(zok, 3), in_image=round(inside, 2),
                     sp3=int(at.GetHybridization() == Chem.HybridizationType.SP3), exo_dz=round(float(xyz[exo.GetIdx(), 2] - xyz[idx, 2]), 2))
            calls = {}
            for name, (m, cl) in MODELS.items():
                s, co = p_sub(m, cl, np.stack(P), near); d[f"p_sub_{name}"] = round(s, 3); d[f"coarse_{name}"] = co; calls[name] = "substituted" if s >= CONF else "bare" if s <= 1 - CONF else "abstain"
            gate = r_all >= POSE_R_MIN and zok >= ZOK_MIN and inside >= 0.98
            pm = 0.5 * (d["p_sub_union"] + d["p_sub_matched_real"]); d["p_sub"] = round(pm, 3); mean_call = "substituted" if pm >= CONF else "bare" if pm <= 1 - CONF else "abstain"
            d["call"] = mean_call if gate else "abstain"; d["agree"] = sum(c == mean_call for c in calls.values())
            d["why"] = "" if gate and d["call"] != "abstain" else (f"pose fit r {r_all:.2f} < {POSE_R_MIN}" if r_all < POSE_R_MIN else f"only {zok:.0%} of the site area at setpoint height" if zok < ZOK_MIN else "site outside the image" if inside < 0.98 else "confidence below 0.8")
            if a.pose_robust_binary:
                # Close planes with stale or lifted pixels cannot corroborate a site call.
                valid_near = near & ((M[:, disc] > 0.5).mean(axis=1) >= ZOK_MIN) if disc.any() else np.zeros_like(near)
                d.update(binary_score_min="", binary_score_max="", binary_pose_call="abstain")
                if gate and valid_near.any():
                    union_model, union_classes = MODELS["union"]
                    band = score_interval(union_model, union_classes, np.stack(P)[None],
                                          valid_near[None], [EL])[0]
                    d.update(binary_score_min=round(float(band[0]), 3), binary_score_max=round(float(band[1]), 3),
                             binary_pose_call=decide_binary(*band, r_all, zok))
            sites_out.append(d); drawn.append((r0, c0, d))
        k = sum(1 for _, _, d in drawn if d["call"] == "substituted"); b = sum(1 for _, _, d in drawn if d["call"] == "bare")
        print(f"{parent}: pose {rank} {e['file']} {view} r {r_all:.3f}; {len(drawn)} sites -> {k} substituted, {b} bare, {len(drawn) - k - b} abstain ({time.time() - t0:.0f}s)", flush=True)
        if rank > 1: continue
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=150); im = cube[0]; lo, hi = np.percentile(im[M[0] > 0.5] if (M[0] > 0.5).any() else im, [1, 99]); ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        ax.contourf((M[0] > 0.5).astype(float), levels=[-0.5, 0.5], colors=["#191919"], alpha=0.45)
        col = {"substituted": "#f47230", "bare": "#257de0", "abstain": "#bdbdbd"}
        for r0, c0, d in drawn:
            ax.plot(c0, r0, "o", ms=9, mfc=col[d["call"]] if d["call"] != "abstain" else "none", mec="white" if d["call"] != "abstain" else col["abstain"], mew=1.6)
            if d["site"]: ax.annotate(d["site"], (c0, r0), xytext=(7, 7), textcoords="offset points", color="white", fontsize=10, fontweight="bold")
        for nm in ("substituted", "bare", "abstain"): ax.plot([], [], "o", ms=9, mfc=col[nm] if nm != "abstain" else "none", mec="white" if nm != "abstain" else col[nm], mew=1.6, label=nm)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{parent} ({row['folder']}): pose fit r = {r_all:.2f}" + ("" if r_all >= POSE_R_MIN else "  -> below 0.5, all sites abstain"), fontsize=10, color="#191919", loc="left")
        fig.tight_layout(); fig.savefig(os.path.join(a.figs, f"meteorite_{parent}{a.tag}.png")); plt.close(fig)
for name, data in ((f"meteorite_fits{a.tag}.csv", fits), (f"meteorite_sites{a.tag}.csv", sites_out)):
    if data:
        with open(os.path.join(a.res, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
