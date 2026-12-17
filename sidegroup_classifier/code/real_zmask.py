"""Per-pixel height validity from the raw Topo-Z channel, in the geometry of the registered experiment cube.

    HRAFM_DATA=<HRAFM-exp-images> python real_zmask.py JULIUS_DIR RESULTS_DIR

A pixel is "at height" when |Topo - z_setpoint| <= TOL (2 pm). Everything else was not measured at the nominal height:
zero-filled / stale area outside the re-scanned sub-window, a safety lift, or a manual Z change.
The mask is pushed through exactly the steps of structural_relaxation/score.py:load_experiment (drift shifts, crop,
resampling to 0.1 A, crop around the molecule); the rebuilt Δf cube is compared with the cached one as a check.
Adds to results/real_controls_sites.csv, per site: zok0 = at-height fraction of the patch in the closest frame,
zok_near = lowest such fraction over the frames within 0.3 A of the closest.
"""
import csv, sys, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
JUL, RES = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); SR = JUL / "structural_relaxation"
sys.path.append(str(Path(__file__).resolve().parents[1] / "pydeps"))
sys.path[:0] = [str(JUL / "side_group_classifier"), str(SR), str(SR / "lib")]
import score as S                                                            # noqa: E402
from sites import sample_patch                                               # noqa: E402
from paths import data_dir                                                   # noqa: E402
from spm_loader import load_scan                                             # noqa: E402
from stack_builder import _frame_key, prepare_series, valid_rect            # noqa: E402
PIX, TOL = S.PIX, 0.02

def cube_and_mask(folder, stems, win):
    D = data_dir() / folder; scans = []
    for st in stems:
        f = D / f"{st}-Xp-McBSP-Freq.nc"
        if not f.exists():
            hits = list(D.rglob(f"{st}-Xp-McBSP-Freq.nc"))
            if not hits: continue
            f = hits[0]
        scans.append(load_scan(f))
    groups = defaultdict(list)
    for s in scans: groups[_frame_key(s)].append(s)
    series = max(groups.values(), key=len); by_z = {}
    for s in sorted(series, key=lambda s: s.meta.get("t_start", 0)): by_z[round(s.meta["z_setpoint"], 3)] = s
    series = [by_z[z] for z in sorted(by_z, reverse=True)]
    ok = lambda s: (np.abs(np.asarray(s.topo, float) - s.meta["z_setpoint"]) <= TOL).astype(np.float64) if s.topo is not None else np.full(s.df.shape, np.nan)
    if len(series) >= 2:
        prep = prepare_series(series=series); R0, C0 = prep.origin_px; n, ny, nx = prep.cube.shape
        M = np.stack([ndi.shift(ok(s), sh, order=1, mode="nearest")[R0:R0 + ny, C0:C0 + nx] for s, sh in zip(series, prep.shifts)])[::-1]
        cube, zs, dx = prep.cube[::-1], prep.zs[::-1], prep.dx
    else:
        s = series[0]; r0, r1, c0, c1 = valid_rect(s.df.astype(np.float64))
        cube, zs, dx = s.df[None, r0:r1, c0:c1].astype(np.float64), np.array([s.meta["z_setpoint"]]), s.meta["dx"]; M = ok(s)[None, r0:r1, c0:c1]
    cube = np.stack([ndi.zoom(im, dx / PIX, order=1) for im in cube]); M = np.stack([ndi.zoom(m, dx / PIX, order=1) for m in M])
    yy, xx = np.mgrid[: cube.shape[1], : cube.shape[2]]; b = 15; border = np.zeros(cube.shape[1:], bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    A = np.c_[xx[border], yy[border], np.ones(border.sum())]
    for k in range(len(cube)):
        coef, *_ = np.linalg.lstsq(A, cube[k][border], rcond=None); cube[k] -= coef[0] * xx + coef[1] * yy + coef[2]
    hp = np.abs(cube[0] - ndi.gaussian_filter(cube[0], 1.0 / PIX)); e = ndi.gaussian_filter(hp, 1.5 / PIX)
    lab, _ = ndi.label(e > 0.4 * e.max()); big = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    cy, cx = (int(round(v)) for v in ndi.center_of_mass(big)); n = int(round(win / PIX))
    ny, nx = min(n, cube.shape[1]), min(n, cube.shape[2])
    y0 = int(np.clip(cy - ny // 2, 0, cube.shape[1] - ny)); x0 = int(np.clip(cx - nx // 2, 0, cube.shape[2] - nx))
    return cube[:, y0:y0 + ny, x0:x0 + nx].astype(np.float32), M[:, y0:y0 + ny, x0:x0 + nx], np.asarray(zs, float)

def main():
    meta = {r["id"]: r for r in csv.DictReader(open(SR / "structures" / "controls.csv", encoding="utf-8"))}
    best = {}
    for r in csv.DictReader(open(SR / "outputs" / "scores_hp.csv", encoding="utf-8")):
        if r["set"] == "control" and r["truth"] == "1" and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])): best[r["id"]] = r
    d = list(csv.DictReader(open(RES / "real_controls_sites.csv"))); z0, zn = np.full(len(d), np.nan), np.full(len(d), np.nan); os.makedirs(RES / "zmask", exist_ok=True)
    for mol in sorted(best):
        row = best[mol]; win = float(row["win"]); stems = meta[mol]["scans"].split(";")
        cube, M, zs = cube_and_mask(row["folder"], stems, win); ref = S.load_experiment(row["folder"], stems, win)["cube"]
        same = cube.shape == ref.shape and np.allclose(cube, ref, atol=1e-4)
        dz = np.abs(zs - zs[0]); near = np.where(dz <= 0.31)[0]
        np.savez_compressed(RES / "zmask" / f"{mol}.npz", mask=(M > 0.5), zs=zs)
        print(f"{mol:12s} frames {len(zs):2d} cube rebuilt identically: {same}  at-height fraction of the window, closest frame {np.nanmean(M[0] > 0.5):.2f}, lowest of all frames {min(np.nanmean(m > 0.5) for m in M):.2f}", flush=True)
        for i in [j for j, q in enumerate(d) if q["mol"] == mol]:
            xy = (float(d[i]["x"]), float(d[i]["y"]))
            # outward direction is not stored in the table: use a disc of 4 A radius around the attachment atom (covers the 5 A patch)
            r, c = xy[1] / PIX, xy[0] / PIX; yy, xx = np.mgrid[: M.shape[1], : M.shape[2]]; disc = (yy - r) ** 2 + (xx - c) ** 2 <= (4.0 / PIX) ** 2
            if disc.sum() == 0: continue
            z0[i] = float(np.nanmean(M[0][disc] > 0.5)); zn[i] = float(min(np.nanmean(M[k][disc] > 0.5) for k in near))
    for q, a, b in zip(d, z0, zn): q["zok0"], q["zok_near"] = round(float(a), 3), round(float(b), 3)
    with open(RES / "real_controls_sites.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d[0])); w.writeheader(); w.writerows(d)
    print("sites with at-height fraction >= 0.98 around the site (closest frame):", int((z0 >= 0.98).sum()), "of", len(d))

if __name__ == "__main__":
    main()
