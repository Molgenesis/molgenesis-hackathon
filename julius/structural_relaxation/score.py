"""Simulate every relaxed geometry with ppafm and score it against its experimental HR-AFM stack.

    python score.py                                   # all relaxed files x all rows that use them (resumable)
    python score.py --arms surface gas --ids PTCDA TOAT
    python score.py report                            # rankings, gas vs surface, calibrated confidences
    python score.py --hp 2 --h0-max 10.5 --tag hp     # bond-contrast score -> outputs/scores_hp.csv
    python score.py report --tag hp

Per (row, relaxed geometry, view):
  1. ppafm (OpenCL AFMulator, CO tip, LJ + MMFF point charges, 0.1 A px). The metal is not simulated
     (standard practice); molecule z is measured from the top metal layer. Gas-phase arms are placed
     at the adsorption height of their surface counterpart (else Z_GAS). Views: as relaxed and, for
     planar molecules, its mirror image (= the other adsorption face); non-planar gas/mmff geometries
     are also flipped (face B).
  2. Experiment: the row's scans (largest same-frame group), drift-registered, 0.1 A px, plane-levelled,
     cropped around the molecule. Single-scan experiments (CPT) give one height.
  3. Fit rotation + translation + absolute height offset h0 jointly over all heights (global search
     once per (experiment, parent molecule, arm, view), local search around it for everything else),
     score = mean Pearson r over heights. cv = held-out r (fit on even heights, evaluate odd, and vice
     versa). local = r inside 3 A disks around the atom-mapped sites (R-group / decoy positions).

Outputs: outputs/scores.csv (one line per scored view; committed), outputs/exp_cache/ (git-ignored),
outputs/sims/ with --save-sims (matched slices, float16, git-ignored), outputs/report.md + ranking.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
OUT = HERE / "outputs"

PIX = 0.1            # A / px, simulation and resampled experiment
DZ = 0.1             # A, simulated tip-height step
DF_STEPS = 12        # peak-to-peak = DF_STEPS * DZ = 1.2 A (amplitude 60 pm)
Z_TIP = (7.0, 13.5)  # simulated tip-anchor heights above the top metal layer (A)
Z_GAS = 3.0          # mean heavy-atom height for gas geometries without a surface counterpart
WIN_MIN = 24.0       # A, minimum window; larger molecules get extent + 8 A (rounded up to 4 A)
BLUR_PX = 2.0        # Gaussian blur of the simulation before comparison
MAX_SHIFT = 5.0      # A, translation search range
SITE_R = 3.0         # A, radius of the local-r disks
FIELDS = ["id", "set", "struct", "parent", "label", "truth", "folder", "arm", "conf", "face", "view", "planar",
          "score", "cv", "h0", "angle", "shift_y", "shift_x", "edge", "search", "n_heights", "cors", "local",
          "ads_height", "e_ads", "bonds_broken", "bonds_formed", "converged", "desorbed", "win", "file", "seconds"]


# ------------------------------------------------------------------ relaxed geometries

def index_relaxed(arms):
    from ase.io import read
    idx = defaultdict(list)                     # struct -> [entry]
    for arm in arms:
        for p in sorted((OUT / "relaxed" / arm).glob("*.extxyz")):
            at = read(p)
            info = dict(at.info)
            parts = p.stem.split("__")          # <name>__<hash>__c<k>[__f<face>]
            idx[info["struct"]].append(dict(
                arm=arm, file=f"{arm}/{p.name}", conf=int(parts[2][1:]),
                face=parts[3][1:] if len(parts) > 3 else "A", info=info, Z=at.numbers.copy(),
                xyz=at.positions.copy(), q=at.arrays["q_mmff"].copy(), site=at.arrays["site"].copy()))
    # adsorption height of the surface counterpart, for placing gas-phase geometries
    for ents in idx.values():
        ads = {(e["conf"], e["face"]): e["info"].get("ads_height") for e in ents if e["arm"] == "surface"}
        for e in ents:
            e["ads_ref"] = ads.get((e["conf"], e["face"])) or ads.get((e["conf"], "A"))
    return idx


def views(e):
    """[(view label, xyz)] in the simulation frame: xy centred, z above the top metal layer."""
    xyz, Z = e["xyz"].copy(), e["Z"]
    heavy = Z > 1
    planar = bool(e["info"].get("planar", False))

    def place(c):
        c = c.copy()
        c[:, :2] -= (c[:, :2].min(0) + c[:, :2].max(0)) / 2
        if e["arm"] != "surface":               # gas arms: heavy-atom mean at the adsorption height
            c[:, 2] += (e["ads_ref"] or Z_GAS) - c[heavy, 2].mean()
        return c

    out = [(e["face"], place(xyz))]
    # mirror view: free for planar molecules (= the other face); for non-planar achiral molecules it
    # stands in for the mirror-image conformer that relax.py no longer relaxes separately
    if planar or bool(e["info"].get("mirror_view", False)):
        m = xyz.copy()
        m[:, 0] *= -1
        out.append((e["face"] + "m", place(m)))
    elif e["arm"] != "surface":
        f = xyz.copy()
        f[:, 1:] *= -1
        out.append(("B", place(f)))
    return out


def window_for(xyz):
    ext = float(np.ptp(xyz[:, :2], axis=0).max())
    return max(WIN_MIN, 4.0 * math.ceil((ext + 8.0) / 4.0))


# ------------------------------------------------------------------ ppafm

_afms = {}


def afmulator(win, ppa):
    if win not in _afms:
        from ppafm.ocl.AFMulator import AFMulator
        n_xy = int(round(win / PIX))
        n_z = int(round((Z_TIP[1] - Z_TIP[0]) / DZ))
        L = win + 10.0
        _afms[win] = AFMulator(
            pixPerAngstrome=ppa,
            lvec=np.array([[-L / 2, -L / 2, -3.0], [L, 0, 0], [0, L, 0], [0, 0, Z_TIP[1] + 10.0]]),
            scan_dim=(n_xy, n_xy, n_z),
            scan_window=((-win / 2, -win / 2, Z_TIP[0]), (win / 2, win / 2, Z_TIP[1])),
            df_steps=DF_STEPS, npbc=(0, 0, 0))
    return _afms[win]


def sim_heights():
    """Anchor height above the top metal layer (lower turning point) per output slice, closest first."""
    n_z = int(round((Z_TIP[1] - Z_TIP[0]) / DZ))
    return Z_TIP[1] - DZ * (n_z - 1) + DZ * np.arange(n_z - DF_STEPS + 1)


def simulate(xyz, Z, q, win, ppa):
    X = afmulator(win, ppa)(xyz.astype(np.float32), Z.astype(np.int32), q.astype(np.float32))
    return np.transpose(X, (2, 1, 0))[::-1].astype(np.float32).copy()     # (z closest first, y, x)


def site_masks(xyz, site, win):
    """{site number: boolean disk mask in the simulation frame}."""
    n = int(round(win / PIX))
    yy, xx = (np.mgrid[:n, :n] + 0.5) * PIX - win / 2
    out = {}
    for s in sorted(set(site[site > 0].tolist())):
        m = np.zeros((n, n), bool)
        for x, y, _ in xyz[site == s]:
            m |= (xx - x) ** 2 + (yy - y) ** 2 < SITE_R ** 2
        out[int(s)] = m
    return out


# ------------------------------------------------------------------ experiment

def load_experiment(folder, stems, win):
    """dict(zs closest first, cube (n, ny, nx) Hz at PIX, scans). Cached in outputs/exp_cache."""
    key = hashlib.sha1(f"{folder}|{';'.join(stems)}|{win}|{PIX}".encode()).hexdigest()[:16]
    cache = OUT / "exp_cache" / f"{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return dict(zs=d["zs"], cube=d["cube"], scans=list(d["scans"]))
    from paths import data_dir
    from spm_loader import load_scan
    from stack_builder import _frame_key, prepare_series, valid_rect
    D = data_dir() / folder
    scans = []
    for st in stems:
        f = D / f"{st}-Xp-McBSP-Freq.nc"
        if not f.exists():
            hits = list(D.rglob(f"{st}-Xp-McBSP-Freq.nc"))
            if not hits:
                print(f"    missing scan {folder}/{st}", flush=True)
                continue
            f = hits[0]
        scans.append(load_scan(f))
    if not scans:
        raise FileNotFoundError(f"no scans for {folder}")
    groups = defaultdict(list)
    for s in scans:
        groups[_frame_key(s)].append(s)
    series = max(groups.values(), key=len)
    by_z = {}
    for s in sorted(series, key=lambda s: s.meta.get("t_start", 0)):
        by_z[round(s.meta["z_setpoint"], 3)] = s           # duplicate heights: keep the latest
    series = [by_z[z] for z in sorted(by_z, reverse=True)]  # far -> close
    if len(series) >= 2:
        prep = prepare_series(series=series)
        cube, zs, dx, names = prep.cube[::-1], prep.zs[::-1], prep.dx, prep.scans[::-1]
    else:
        s = series[0]
        r0, r1, c0, c1 = valid_rect(s.df.astype(np.float64))
        cube, zs, dx, names = s.df[None, r0:r1, c0:c1].astype(np.float64), np.array([s.meta["z_setpoint"]]), \
            s.meta["dx"], [s.name]
    cube = np.stack([ndi.zoom(im, dx / PIX, order=1) for im in cube])
    yy, xx = np.mgrid[: cube.shape[1], : cube.shape[2]]
    b = 15
    border = np.zeros(cube.shape[1:], bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    A = np.c_[xx[border], yy[border], np.ones(border.sum())]
    for k in range(len(cube)):
        coef, *_ = np.linalg.lstsq(A, cube[k][border], rcond=None)
        cube[k] -= coef[0] * xx + coef[1] * yy + coef[2]
    hp = np.abs(cube[0] - ndi.gaussian_filter(cube[0], 1.0 / PIX))
    e = ndi.gaussian_filter(hp, 1.5 / PIX)
    lab, _ = ndi.label(e > 0.4 * e.max())
    big = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    cy, cx = (int(round(v)) for v in ndi.center_of_mass(big))
    n = int(round(win / PIX))
    ny, nx = min(n, cube.shape[1]), min(n, cube.shape[2])
    y0 = int(np.clip(cy - ny // 2, 0, cube.shape[1] - ny))
    x0 = int(np.clip(cx - nx // 2, 0, cube.shape[2] - nx))
    cube = cube[:, y0:y0 + ny, x0:x0 + nx].astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, zs=zs, cube=cube, scans=np.array(names))
    return dict(zs=np.asarray(zs, float), cube=cube, scans=names)


def center_crop(a, shape):
    ny, nx = a.shape[-2:]
    y0, x0 = (ny - shape[0]) // 2, (nx - shape[1]) // 2
    return a[..., y0:y0 + shape[0], x0:x0 + shape[1]]


# ------------------------------------------------------------------ fit

HP_SIGMA = 0.0      # A; > 0: high-pass both images (subtract a Gaussian blur) before fit and score (--hp)
H0_MAX = None       # A; upper limit on the fitted tip height h0 (--h0-max)


def highpass(cube, sigma=None):
    """Remove the smooth outline/background so r reflects ring and bond contrast (no-op if sigma 0)."""
    s = HP_SIGMA if sigma is None else sigma
    if not s:
        return cube
    return np.stack([im - ndi.gaussian_filter(im, s / PIX) for im in cube]).astype(np.float32)


def _z(a):
    a = a - a.mean()
    return a / (a.std() + 1e-12)


def pearson(a, b, mask=None):
    if mask is not None:
        if mask.sum() < 20:
            return float("nan")
        a, b = a[mask], b[mask]
    return float(np.mean(_z(a) * _z(b)))


def transform(img, angle, shift, fill):
    r = ndi.rotate(img, angle, reshape=False, order=1, mode="constant", cval=fill)
    return ndi.shift(r, shift, order=1, mode="constant", cval=fill)


def fit_pose(exp_cube, dz, sim, hs, prior=None, ang_window=12.0, h_window=1.0):
    """Joint rotation/translation/h0 fit (mean r over the given experimental heights).

    Rotated simulation slices are Fourier-transformed once per angle and shared by all h0 values.
    """
    expF = [sfft.fft2(_z(e)) for e in exp_cube]
    msp = int(MAX_SHIFT / PIX)
    h_lo, h_hi = hs[0], hs[-1] - dz[-1]
    if H0_MAX is not None:              # keep the fit out of far, blurry heights
        h_hi = max(h_lo, min(h_hi, H0_MAX))

    def ks_for(h0):
        return [int(np.argmin(np.abs(hs - (h0 + d)))) for d in dz]

    def grid(h0s, angs, best):
        h0s = [h for h in h0s if h_lo - 1e-6 <= h <= h_hi + 1e-6] or [float(np.clip(h0s[0], h_lo, h_hi))]
        ks_all = {h: ks_for(h) for h in h0s}
        need = sorted({k for ks in ks_all.values() for k in ks})
        for ang in angs:
            R = {}
            for k in need:
                s = sim[k]
                r = ndi.rotate(s, ang, reshape=False, order=1, mode="constant", cval=float(np.median(s)))
                R[k] = np.conj(sfft.fft2(_z(r)))
            for h0, ks in ks_all.items():
                acc = sum(EF * R[k] for EF, k in zip(expF, ks))
                cc = sfft.fftshift(np.real(sfft.ifft2(acc))) / (sim[0].size * len(ks))
                c = np.array(cc.shape) // 2
                sub = cc[c[0] - msp:c[0] + msp + 1, c[1] - msp:c[1] + msp + 1]
                iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
                if sub[iy, ix] > best[0]:
                    best = (float(sub[iy, ix]), float(h0), float(ang), (int(iy - msp), int(ix - msp)))
        return best

    def hr(c, w, step):
        return list(np.round(np.arange(c - w, c + w + 1e-6, step), 2))

    if prior is None:
        best = grid(list(np.round(np.arange(h_lo, h_hi + 1e-6, 0.2), 2)), np.arange(0, 360, 5), (-2.0,))
        win_h, win_a = (h_lo, h_hi), None
    else:
        a0, hp = prior["angle"], prior["h0"]
        best = grid(hr(hp, h_window, 0.2), np.arange(a0 - ang_window, a0 + ang_window + 1e-6, 2.5), (-2.0,))
        win_h, win_a = (max(h_lo, hp - h_window), min(h_hi, hp + h_window)), (a0 - ang_window, a0 + ang_window)
    best = grid(hr(best[1], 0.2, 0.1), np.arange(best[2] - 2, best[2] + 2.1, 1.0), best)
    _, h0, ang, sh = best
    edge = bool(abs(h0 - win_h[0]) < 0.05 or abs(h0 - win_h[1]) < 0.05
                or (win_a is not None and (ang <= win_a[0] + 0.5 or ang >= win_a[1] - 0.5)))
    return dict(h0=h0, angle=ang % 360, shift=sh, ks=ks_for(h0), edge=edge)


def evaluate(exp_cube, sim, pose, masks=None):
    cors, local = [], defaultdict(list)
    for k, e in zip(pose["ks"], exp_cube):
        s = transform(sim[k], pose["angle"], pose["shift"], float(np.median(sim[k])))
        cors.append(pearson(e, s))
        for site, m in (masks or {}).items():
            local[site].append(pearson(e, s, m))
    return cors, {s: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for s, v in local.items()}


def score_view(exp, sim, masks, prior):
    if HP_SIGMA:
        exp = {**exp, "cube": highpass(exp["cube"])}
        sim = highpass(sim)
    hs = sim_heights()
    dz = exp["zs"] - exp["zs"][0]
    pose = fit_pose(exp["cube"], dz, sim, hs, prior)
    tm = {s: transform(m.astype(np.float32), pose["angle"], pose["shift"], 0.0) > 0.5 for s, m in masks.items()}
    cors, local = evaluate(exp["cube"], sim, pose, tm)
    cv = float("nan")
    n = len(dz)
    if n >= 4:                       # 2-fold height cross-validation (pose and h0 refit on one half)
        held = []
        for tr, te in ((np.arange(0, n, 2), np.arange(1, n, 2)), (np.arange(1, n, 2), np.arange(0, n, 2))):
            p = fit_pose(exp["cube"][tr], dz[tr] - dz[tr][0], sim, hs, prior=pose, ang_window=5.0, h_window=0.6)
            h0_te = p["h0"] - dz[tr][0]                        # sim height at experimental height 0
            ks = [int(np.argmin(np.abs(hs - (h0_te + d)))) for d in dz[te]]
            c, _ = evaluate(exp["cube"][te], sim, {**p, "ks": ks})
            held += c
        cv = float(np.mean(held))
    return pose, cors, local, cv


# ------------------------------------------------------------------ main

def read_rows(sets, ids):
    rows = []
    for name in ("controls.csv", "decoys.csv", "meteorite.csv"):
        p = HERE / "structures" / name
        if p.exists():
            rows += list(csv.DictReader(open(p, encoding="utf-8")))
    rows = [r for r in rows if r["set"] in sets and (not ids or any(i in r["id"] for i in ids))]
    return sorted(rows, key=lambda r: (int(r["priority"]), r["parent"], r["truth"] != "1", r["id"]))


def scores_path(args):
    return OUT / (f"scores_{args.tag}.csv" if args.tag else "scores.csv")


def run(args):
    global HP_SIGMA, H0_MAX
    HP_SIGMA, H0_MAX = args.hp, args.h0_max
    idx = index_relaxed(args.arms)
    rows = [r for r in read_rows(args.sets, args.ids) if r["struct"] in idx]
    out = scores_path(args)
    print(f"scoring into {out.name} (high-pass {HP_SIGMA} A, h0 max {H0_MAX})", flush=True)
    done = set()
    if out.exists():
        done = {(r["id"], r["file"], r["view"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    new = not out.exists()
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    priors, exps, sims = {}, {}, {}
    print(f"{len(rows)} rows with relaxed geometries", flush=True)
    for i, r in enumerate(rows):
        for e in idx[r["struct"]]:
            for view, xyz in views(e):
                if (r["id"], e["file"], view) in done:
                    continue
                t0 = time.perf_counter()
                win = window_for(xyz)
                ekey = (r["folder"], r["scans"], win)
                try:
                    if ekey not in exps:
                        exps[ekey] = load_experiment(r["folder"], r["scans"].split(";"), win)
                    exp = exps[ekey]
                    skey = (e["file"], view)
                    if skey not in sims:
                        if len(sims) > 64:
                            sims.clear()
                        raw = simulate(xyz, e["Z"], e["q"], win, args.ppa)
                        sims[skey] = np.stack([ndi.gaussian_filter(s, BLUR_PX) for s in raw])
                    sim = center_crop(sims[skey], exp["cube"].shape[1:])
                    masks = {s: center_crop(m, exp["cube"].shape[1:]) for s, m in site_masks(xyz, e["site"], win).items()}
                    pkey = (r["folder"], r["scans"], r["parent"], e["arm"], view)
                    pose, cors, local, cv = score_view(exp, sim, masks, priors.get(pkey))
                    search = "local" if pkey in priors else "global"
                    priors.setdefault(pkey, pose)
                except Exception as ex:
                    print(f"  FAILED {r['id']} {e['file']} {view}: {type(ex).__name__}: {ex}", flush=True)
                    continue
                if args.save_sims:
                    p = OUT / "sims" / f"{r['id']}__{Path(e['file']).stem}__{view}.npz"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(p, sim=sim[pose["ks"]].astype(np.float16), exp=exp["cube"].astype(np.float16),
                                        pose=json.dumps(pose))
                inf = e["info"]
                rec = dict(id=r["id"], set=r["set"], struct=r["struct"], parent=r["parent"], label=r["label"],
                           truth=r["truth"], folder=r["folder"], arm=e["arm"], conf=e["conf"], face=e["face"], view=view,
                           planar=inf.get("planar"), score=round(float(np.mean(cors)), 4),
                           cv=round(cv, 4) if np.isfinite(cv) else "", h0=pose["h0"], angle=round(pose["angle"], 1),
                           shift_y=pose["shift"][0], shift_x=pose["shift"][1], edge=pose["edge"], search=search,
                           n_heights=len(cors), cors=json.dumps([round(c, 3) for c in cors]),
                           local=json.dumps({k: round(v, 3) for k, v in local.items()}),
                           ads_height=inf.get("ads_height", e["ads_ref"]), e_ads=inf.get("e_ads"),
                           bonds_broken=inf.get("bonds_broken"), bonds_formed=inf.get("bonds_formed"),
                           converged=inf.get("converged"), desorbed=inf.get("desorbed"), win=win, file=e["file"],
                           seconds=round(time.perf_counter() - t0, 1))
                w.writerow(rec)
                f.flush()
                print(f"[{i + 1}/{len(rows)}] {r['id']:32s} {e['arm']:7s} c{e['conf']} {view:3s} r {rec['score']:.3f}"
                      f" cv {rec['cv'] if rec['cv'] != '' else '  - '} h0 {pose['h0']:.1f} {search}"
                      f"{' EDGE' if pose['edge'] else ''} ({rec['seconds']} s)", flush=True)
    f.close()


# ------------------------------------------------------------------ report

def md(df, index=False):
    """DataFrame -> markdown table (no tabulate dependency)."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)])


def softmax(x, T):
    x = np.asarray(x, float) / T
    x = np.exp(x - x.max())
    return x / x.sum()


def report(args):
    import pandas as pd
    df = pd.read_csv(scores_path(args))
    sfx = f"_{args.tag}" if args.tag else ""
    df["exp"] = df["folder"]
    # best view/conformer per (row, arm) = the candidate's score
    best = df.sort_values("score", ascending=False).groupby(["id", "arm"], as_index=False).first()
    lines = ["# Structural-relaxation scoring report", "",
             "Score = mean Pearson r between ppafm simulation and experiment over all heights (best conformer/face).",
             ""]
    # ---- controls: truth vs decoys per arm
    ctl = best[best["parent"].isin(best.loc[best["set"] == "control", "parent"])]
    rows, groups = [], []
    for (parent, arm), g in ctl.groupby(["parent", "arm"]):
        t = g[g["truth"] == 1]
        if t.empty:
            continue
        r_t = float(t["score"].max())
        dec = g[g["truth"] != 1]
        rank = int(1 + (dec["score"] > r_t).sum())
        rows.append(dict(parent=parent, arm=arm, r_truth=round(r_t, 3), cv_truth=t["cv"].iloc[0],
                         best_decoy=round(float(dec["score"].max()), 3) if len(dec) else None,
                         rank=f"{rank}/{len(g)}"))
        if len(dec):
            groups.append((arm, g["score"].to_numpy(), int(np.where(g["truth"].to_numpy() == 1)[0][0])))
    if rows:
        t = pd.DataFrame(rows)
        lines += ["## Controls: truth vs. decoys", "", md(t), ""]
        piv = t.pivot(index="parent", columns="arm", values="r_truth")
        lines += ["## Gas phase vs. surface-relaxed (r of the true structure)", "", md(piv, index=True), "",
                  "mean r per arm: " + ", ".join(f"{a} {v:.3f}" for a, v in piv.mean().items()), ""]
    # ---- temperature calibration (NLL of the truth among its decoys)
    Ts = np.geomspace(0.002, 0.3, 60)
    T_by_arm = {}
    for arm in sorted(df["arm"].unique()):
        gs = [(s, k) for a, s, k in groups if a == arm]
        if gs:
            nll = [np.mean([-np.log(softmax(s, T)[k] + 1e-12) for s, k in gs]) for T in Ts]
            T_by_arm[arm] = float(Ts[int(np.argmin(nll))])
    T_def = args.T or (float(np.median(list(T_by_arm.values()))) if T_by_arm else 0.02)
    lines += [f"Softmax temperature (fitted on controls): {json.dumps({a: round(v, 4) for a, v in T_by_arm.items()})}; "
              f"used for arms without controls: {T_def:.4f}", ""]
    # ---- meteorite fields
    met = best[best["set"] == "meteorite"]
    rank_rows = []
    for (folder, parent, arm), g in met.groupby(["folder", "parent", "arm"]):
        g = g.sort_values("score", ascending=False)
        p = softmax(g["score"], T_by_arm.get(arm, T_def))
        g = g.assign(p=p)
        rank_rows.append(g)
        lines += [f"## {parent} ({folder}), arm {arm}", "",
                  md(g.head(10)[["id", "label", "score", "cv", "p", "e_ads", "ads_height", "edge"]]), ""]
        # per-site marginals over R choices (label = R1-R2-...)
        labs = g["label"].astype(str).str.split("-")
        if labs.map(len).nunique() == 1 and labs.map(len).iloc[0] > 0:
            n_r = labs.map(len).iloc[0]
            marg = []
            for j in range(n_r):
                m = defaultdict(float)
                for lab, pj in zip(labs, p):
                    m[lab[j]] += pj
                top = sorted(m.items(), key=lambda kv: -kv[1])[:3]
                marg.append(f"R{j + 1}: " + ", ".join(f"{k} {v:.2f}" for k, v in top))
            lines += ["Per-site marginals: " + "; ".join(marg), ""]
    if rank_rows:
        pd.concat(rank_rows).to_csv(OUT / f"ranking{sfx}.csv", index=False)
    (OUT / f"report{sfx}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:80]))
    print(f"\nwrote {OUT / f'report{sfx}.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--arms", nargs="+", default=["mmff", "gas", "surface"])
    ap.add_argument("--sets", nargs="+", default=["control", "decoy", "meteorite"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--ppa", type=int, default=10, help="ppafm pixPerAngstrome (force-field grid)")
    ap.add_argument("--save-sims", action="store_true")
    ap.add_argument("--T", type=float, default=None, help="softmax temperature override (report)")
    ap.add_argument("--hp", type=float, default=0.0,
                    help="high-pass sigma in A (subtract a Gaussian blur from experiment and simulation before "
                         "fitting), so r reflects ring/bond contrast rather than the molecule's outline; 0 = off")
    ap.add_argument("--h0-max", type=float, default=None,
                    help="upper limit on the fitted tip height h0 (A); keeps fits out of far, blurry heights")
    ap.add_argument("--tag", default="", help="write/read outputs/scores_<tag>.csv (and report_<tag>.md)")
    args = ap.parse_args()
    (report if args.command == "report" else run)(args)


if __name__ == "__main__":
    main()
