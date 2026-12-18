"""Re-fit the pose of every control on AT-HEIGHT pixels only, and compare with the poses in scores_hp.csv.

    HRAFM_DATA=<HRAFM-exp-images> python refit_controls.py JULIUS_DIR OUT.csv [--top 3] [--ids ...] [--height-slack 0.5]

Baseline (scores_hp.csv): high-pass 2 A, fit on the whole window, shift search +-5 A.
Masked fit: pixels whose recorded Z is not the frame's setpoint (stale data from other heights, real_zmask.py) are
removed from the background plane, from the high-pass (normalised convolution) and from the score; shift search +-8 A.
For every control the --top best (geometry file, view) pairs of the baseline are re-fitted.
Columns: r_old = baseline score as published; r_old_m = baseline pose scored on at-height pixels;
r_new_m = masked fit scored on at-height pixels. Both *_m numbers are computed the same way, so they compare directly.
"""
import argparse, csv, json, sys, time
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import simlib as L
from pose_heights import refine_heights
ap = argparse.ArgumentParser(); ap.add_argument("julius"); ap.add_argument("out"); ap.add_argument("--top", type=int, default=3); ap.add_argument("--ids", nargs="*"); ap.add_argument("--scores", default="scores_hp.csv")
ap.add_argument("--height-slack", type=float, default=0,
                help="Report a fixed-pose, monotone height refinement bounded in angstroms (diagnostic)")
a = ap.parse_args()
if not np.isfinite(a.height_slack) or a.height_slack < 0:
    ap.error("--height-slack must be finite and nonnegative")
S = L.setup(a.julius); sys.argv = [sys.argv[0], a.julius, "."]
import real_zmask as ZM                                                     # cube_and_mask (same geometry as score.load_experiment)
HP, S.H0_MAX, S.HP_SIGMA = 2.0, 10.5, 0.0                                   # high-pass is applied here, not inside score_view
def hp_masked(cube, M):
    out = np.zeros_like(cube, dtype=np.float32); s = HP / S.PIX; yy, xx = np.mgrid[: cube.shape[1], : cube.shape[2]]
    for k, (im, m) in enumerate(zip(cube, M)):
        m = (m > 0.5).astype(np.float64); A = np.c_[xx[m > 0], yy[m > 0], np.ones(int(m.sum()))]; coef, *_ = np.linalg.lstsq(A, im[m > 0], rcond=None)
        flat = (im - (coef[0] * xx + coef[1] * yy + coef[2])) * m                         # plane from at-height pixels only
        low = ndi.gaussian_filter(flat, s) / np.maximum(ndi.gaussian_filter(m, s), 1e-3)  # normalised convolution: stale pixels do not leak in
        out[k] = ((flat - low) * m).astype(np.float32)
    return out
def masked_r(exp_hp, M, sim_hp, pose):
    rs = []
    for k, e, m in zip(pose["ks"], exp_hp, M):
        s = S.transform(sim_hp[k], pose["angle"], pose["shift"], float(np.median(sim_hp[k]))); rs.append(S.pearson(e, s, m > 0.5))
    return float(np.nanmean(rs))
meta = L.structure_rows(); rows = [r for r in csv.DictReader(open(L.SR / "outputs" / a.scores, encoding="utf-8")) if r["set"] == "control" and r["truth"] == "1"]
by = {}
for r in rows: by.setdefault(r["id"], []).append(r)
out = []; hs = S.sim_heights()
for mol in sorted(by):
    if a.ids and mol not in a.ids: continue
    cand = sorted(by[mol], key=lambda r: -float(r["score"]))[: a.top]; t0 = time.time(); res = []
    for r in cand:
        e = L.entry(r["file"]); xyz = dict(S.views(e))[r["view"]]; win = float(r["win"]); stems = meta[mol]["scans"].split(";")
        cube, M, zs = ZM.cube_and_mask(r["folder"], stems, win); dz = zs - zs[0]
        sim = S.center_crop(L.simulate(xyz, e["Z"], e["q"], win), cube.shape[1:]); sim_hp = S.highpass(sim, HP); exp_hp = hp_masked(cube, M)
        old = dict(h0=float(r["h0"]), angle=float(r["angle"]), shift=(int(r["shift_y"]), int(r["shift_x"]))); old["ks"] = [int(np.argmin(np.abs(hs - (old["h0"] + d)))) for d in dz]
        S.MAX_SHIFT = 8.0; new = S.fit_pose(exp_hp, dz, sim_hp, hs, None); S.MAX_SHIFT = 5.0
        res.append(dict(id=mol, folder=r["folder"], file=r["file"], view=r["view"], win=win, n_heights=len(zs), at_height=round(float((M[0] > 0.5).mean()), 3),
                        r_old=float(r["score"]), r_old_m=round(masked_r(exp_hp, M, sim_hp, old), 4), old_h0=old["h0"], old_angle=old["angle"], old_shift_y=old["shift"][0], old_shift_x=old["shift"][1],
                        r_new_m=round(masked_r(exp_hp, M, sim_hp, new), 4), h0=new["h0"], angle=round(new["angle"], 1), shift_y=new["shift"][0], shift_x=new["shift"][1], edge=new["edge"]))
        if a.height_slack:
            refined = refine_heights(S, exp_hp, M, sim_hp, hs, new, a.height_slack)
            res[-1].update(
                r_height_refined=round(masked_r(exp_hp, M, sim_hp, refined), 4),
                height_shifts_A=";".join(f"{h:.2f}" for h in hs[refined["ks"]] - hs[new["ks"]]),
            )
    out += res; b = max(res, key=lambda d: d["r_new_m"]); o = max(res, key=lambda d: d["r_old"])
    print(f"{mol:12s} at-height {b['at_height']:.2f}  baseline r {o['r_old']:.3f} (masked {o['r_old_m']:.3f})  masked fit r {b['r_new_m']:.3f}  pose change: angle {o['old_angle']:.0f}->{b['angle']:.0f}, shift ({o['old_shift_y']},{o['old_shift_x']})->({b['shift_y']},{b['shift_x']}), h0 {o['old_h0']}->{b['h0']}, {o['file'].split('/')[0]}/{o['view']}->{b['file'].split('/')[0]}/{b['view']}  ({time.time() - t0:.0f}s)", flush=True)
if not out:
    ap.error("no controls matched --ids")
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
