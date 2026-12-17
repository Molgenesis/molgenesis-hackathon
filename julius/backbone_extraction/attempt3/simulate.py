"""Simulate R-group candidates of a paper backbone with ppafm and score them against experiment.

Pipeline per candidate (see PLAN.md):
  1. 3D geometry: RDKit ETKDG + MMFF94 (lowest of several conformers), NOT flattened, aromatic plane
     at z = 0 (heavy-atom PCA).  Both adsorption faces are simulated (the drawn sp3 CH/CH2 hydrogens
     and twisted groups point up on one face and down on the other).
  2. ppafm (OpenCL AFMulator): CO tip (dz2 quadrupole), LJ + MMFF point charges, 0.1 A pixels,
     tip heights in 0.1 A steps, peak-to-peak oscillation = df_steps * dz (amplitude 60 pm).
  3. Experiment: registered height series of the matched folder, resampled to 0.1 A/px, cropped
     around the molecule.
  4. Comparison: Pearson correlation after rotation (+translation via FFT) registration on the
     closest experimental frame; the unknown absolute height offset h0 (sim tip height at the
     closest experimental z) is fitted; the score is the mean correlation over the used heights.

    python julius/attempt3/simulate.py F10-4
"""

from __future__ import annotations

import argparse
import json
import time
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "attempt2"))  # spm_loader / stack_builder
from backbones import BACKBONES, enumerate_candidates  # noqa: E402

DATA = HERE.parents[1] / "2026-SPM-Hackaton" / "2026-SPM-Hackaton" / "HRAFM-exp-images"
OUT = HERE / "results"

PIX = 0.1           # A / px for both simulation and resampled experiment
WIN = 24.0          # A, square crop / scan window
DZ = 0.1            # A, simulated tip-height step
DF_STEPS = 12       # peak-to-peak = DF_STEPS * DZ = 1.2 A, i.e. amplitude 60 pm (P. Zahl: use ~50-70 pm)
Z_TIP = (4.5, 10.5)  # simulated tip (anchor) heights above the aromatic plane

# experimental frames used per backbone: folder + scan numbers.
# Meteorite-04: 729 is a partial sub-window with the molecule on its edge, 731 a different field of
# view, 742-744 far scans with little contrast (742 also registers badly).
EXP = {
    "F10-4": ("Meteorite-04", [733, 734, 735, 736, 737, 738, 739, 740, 741]),
}

# structural / geometry variants to simulate per backbone: (backbone variant, geometry mode).
# geometry "mmff" = relaxed gas-phase conformer, "flat" = heavy atoms projected onto the plane.
VARIANTS = {
    "F10-4": [("drawn", "mmff"), ("drawn", "flat"), ("dh-bridge", "mmff"), ("dh-5ring", "mmff"),
              ("dh-all", "mmff")],
}


def safe(name: str) -> str:
    """Candidate name -> npz key."""
    return name.replace("|", "__").replace("/", "--")


# ------------------------------------------------------------------ geometry

def geometry(mol: Chem.Mol, n_conf: int = 12, seed: int = 7, return_mol: bool = False, flat: bool = False):
    """Lowest-energy MMFF conformer, aromatic plane -> xy (z = 0), centred in xy.

    ``flat``: mimic a molecule pressed onto the surface - all heavy atoms are projected onto the
    aromatic plane (z = 0) and only the hydrogens are re-optimized with MMFF (heavy atoms fixed).
    With ``return_mol`` also returns the H-added molecule (atom order = rows of xyz).
    """
    mh = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    cids = AllChem.EmbedMultipleConfs(mh, n_conf, ps)
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
    best = int(np.argmin([e if conv == 0 else e + 1e3 for conv, e in res]))
    conf = mh.GetConformer(cids[best])
    xyz = np.array(conf.GetPositions())
    props = AllChem.MMFFGetMoleculeProperties(mh)
    q = np.array([props.GetMMFFPartialCharge(i) for i in range(mh.GetNumAtoms())])
    Z = np.array([a.GetAtomicNum() for a in mh.GetAtoms()])
    # plane from aromatic carbons (fallback: all heavy atoms)
    arom = [a.GetIdx() for a in mh.GetAtoms() if a.GetIsAromatic()]
    sel = arom if len(arom) >= 6 else [i for i in range(len(Z)) if Z[i] > 1]
    c = xyz[sel].mean(0)
    _, _, vt = np.linalg.svd(xyz[sel] - c)
    xyz = (xyz - c) @ vt.T          # rows of vt: in-plane, in-plane, normal
    if np.linalg.det(vt) < 0:       # keep a proper rotation (no mirror)
        xyz[:, 2] *= -1
    if flat:
        heavy = np.where(Z > 1)[0]
        xyz[heavy, 2] = 0.0
        for i, pos in enumerate(xyz):
            conf.SetAtomPosition(i, pos.tolist())
        ff = AllChem.MMFFGetMoleculeForceField(mh, props, confId=cids[best])
        for i in heavy:
            ff.AddFixedPoint(int(i))
        ff.Minimize(maxIts=2000)
        xyz = np.array(conf.GetPositions())
    if return_mol:
        return xyz, Z, q, mh
    return xyz, Z, q


def flip_face(xyz):
    """Other adsorption face: rotate 180 deg about x (projection is mirrored)."""
    out = xyz.copy()
    out[:, 1:] *= -1
    return out


# ------------------------------------------------------------------ ppafm

_afm = None


def afmulator():
    global _afm
    if _afm is None:
        from ppafm.ocl.AFMulator import AFMulator
        n_xy = int(round(WIN / PIX))
        n_z = int(round((Z_TIP[1] - Z_TIP[0]) / DZ))
        L = WIN + 10.0
        _afm = AFMulator(
            pixPerAngstrome=10,
            lvec=np.array([[-L / 2, -L / 2, -6.0], [L, 0, 0], [0, L, 0], [0, 0, Z_TIP[1] + 10.0]]),
            scan_dim=(n_xy, n_xy, n_z),
            scan_window=((-WIN / 2, -WIN / 2, Z_TIP[0]), (WIN / 2, WIN / 2, Z_TIP[1])),
            df_steps=DF_STEPS,
            npbc=(0, 0, 0),
        )
    return _afm


def sim_heights():
    """Tip-anchor height (A above aromatic plane) at the lower turning point of the oscillation,
    for each output slice (index 0 = closest).

    The scanner starts at Z_TIP[1] and steps down n_z times by DZ, so the lowest anchor position is
    Z_TIP[1] - DZ*(n_z-1); slice k's oscillation spans DF_STEPS positions above that + k*DZ.
    The probe particle (CO oxygen) sits roughly 3 A below the anchor.
    """
    n_z = int(round((Z_TIP[1] - Z_TIP[0]) / DZ))
    n_out = n_z - DF_STEPS + 1
    return Z_TIP[1] - DZ * (n_z - 1) + DZ * np.arange(n_out)


def simulate(xyz, Z, q) -> np.ndarray:
    """Return (n_heights, ny, nx) df in Hz, index 0 = closest; image rows = +y down."""
    X = afmulator()(xyz.astype(np.float32), Z.astype(np.int32), q.astype(np.float32))
    # AFMulator's last slice is the closest one -> reverse so that index 0 = closest
    return np.transpose(X, (2, 1, 0))[::-1].astype(np.float32).copy()   # (z, y, x)


# ------------------------------------------------------------------ experiment

@dataclass
class Exp:
    zs: np.ndarray        # ascending (closest first)
    cube: np.ndarray      # (n, ny, nx) Hz at PIX
    scans: list[str]


def load_experiment(key: str) -> Exp:
    from spm_loader import load_scan
    from stack_builder import prepare_series
    folder, nums = EXP[key]
    scans = [load_scan(next((DATA / folder).glob(f"*-{n:03d}-Xp-McBSP-Freq.nc"))) for n in nums]
    scans.sort(key=lambda s: -s.meta["z_setpoint"])          # far -> close for prepare_series
    prep = prepare_series(series=scans)
    cube = prep.cube[::-1]                                   # closest first
    zs = prep.zs[::-1]
    cube = np.stack([ndi.zoom(im, prep.dx / PIX, order=1) for im in cube])
    # level each frame (plane fit on the border)
    yy, xx = np.mgrid[: cube.shape[1], : cube.shape[2]]
    border = np.zeros(cube.shape[1:], bool)
    b = 15
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    A = np.c_[xx[border], yy[border], np.ones(border.sum())]
    for k in range(len(cube)):
        coef, *_ = np.linalg.lstsq(A, cube[k][border], rcond=None)
        cube[k] -= (coef[0] * xx + coef[1] * yy + coef[2])
    # crop WIN x WIN around the molecule (centroid of high-pass energy of the closest frame)
    hp = np.abs(cube[0] - ndi.gaussian_filter(cube[0], 1.0 / PIX))
    e = ndi.gaussian_filter(hp, 1.5 / PIX)
    lab, _ = ndi.label(e > 0.4 * e.max())
    big = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    cy, cx = (int(round(v)) for v in ndi.center_of_mass(big))
    n = int(round(WIN / PIX))
    y0 = int(np.clip(cy - n // 2, 0, cube.shape[1] - n))
    x0 = int(np.clip(cx - n // 2, 0, cube.shape[2] - n))
    cube = cube[:, y0:y0 + n, x0:x0 + n]
    return Exp(zs=zs, cube=cube.astype(np.float32), scans=[s.name for s in scans][::-1])


# ------------------------------------------------------------------ comparison

def _z(a):
    a = a - a.mean()
    return a / (a.std() + 1e-12)


def best_shift(ref, img, max_shift_px):
    """Translation maximizing correlation (circular FFT), limited to +-max_shift_px."""
    F = np.fft.fft2(_z(ref)) * np.conj(np.fft.fft2(_z(img)))
    cc = np.real(np.fft.ifft2(F)) / ref.size
    cc = np.fft.fftshift(cc)
    c = np.array(cc.shape) // 2
    m = max_shift_px
    sub = cc[c[0] - m:c[0] + m + 1, c[1] - m:c[1] + m + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub[iy, ix]), (iy - m, ix - m)


def transform(img, angle, shift, fill):
    r = ndi.rotate(img, angle, reshape=False, order=1, mode="constant", cval=fill)
    return ndi.shift(r, shift, order=1, mode="constant", cval=fill)


def pearson(a, b):
    return float(np.mean(_z(a) * _z(b)))


def register(exp_img, sim_img, angles=np.arange(0, 360, 3), max_shift=4.0):
    fill = float(np.median(sim_img))
    best = (-2, 0.0, (0, 0))
    for ang in angles:
        r = ndi.rotate(sim_img, ang, reshape=False, order=1, mode="constant", cval=fill)
        c, sh = best_shift(exp_img, r, int(max_shift / PIX))
        if c > best[0]:
            best = (c, float(ang), sh)
    # refine angle
    c0, a0, _ = best
    for ang in np.arange(a0 - 2.5, a0 + 2.6, 0.5):
        r = ndi.rotate(sim_img, ang, reshape=False, order=1, mode="constant", cval=fill)
        c, sh = best_shift(exp_img, r, int(max_shift / PIX))
        if c > best[0]:
            best = (c, float(ang), sh)
    return best


def _joint(expF, sim, ks, ang, max_shift_px):
    """Mean (over heights) correlation map for one angle; returns (best corr, shift)."""
    acc = 0.0
    for k, EF in zip(ks, expF):
        s = sim[k]
        r = ndi.rotate(s, ang, reshape=False, order=1, mode="constant", cval=float(np.median(s)))
        acc = acc + np.real(np.fft.ifft2(EF * np.conj(np.fft.fft2(_z(r))))) / r.size
    cc = np.fft.fftshift(acc / len(ks))
    c = np.array(cc.shape) // 2
    m = max_shift_px
    sub = cc[c[0] - m:c[0] + m + 1, c[1] - m:c[1] + m + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub[iy, ix]), (int(iy - m), int(ix - m))


def score_candidate(exp: Exp, sim: np.ndarray, prior: dict | None = None, blur_px=2.0, max_shift=4.0,
                    ang_window=12.0, h_window=1.0):
    """Jointly fit rotation, translation and height offset h0 over all experimental heights.

    Without ``prior``: global search (all angles in 5 deg steps, full h0 range in 0.2 A steps),
    then local refinement (1 deg, 0.1 A).  With ``prior`` (a previous result for the same face,
    e.g. the all-H candidate): only angles within +-ang_window deg and h0 within +-h_window A of it
    (2.5 deg / 0.2 A grid, then 1 deg / 0.1 A refinement).  R groups barely move the pose, so this
    gives the same optimum ~10x faster.  ``edge`` flags an optimum on the border of the window.
    """
    hs = sim_heights()
    sim = np.stack([ndi.gaussian_filter(s, blur_px) for s in sim])
    dz_exp = exp.zs - exp.zs[0]
    expF = [np.fft.fft2(_z(e)) for e in exp.cube]
    msp = int(max_shift / PIX)
    h_lo, h_hi = hs[0], hs[-1] - dz_exp[-1]

    def ks_for(h0):
        return [int(np.argmin(np.abs(hs - (h0 + d)))) for d in dz_exp]

    def grid(h0s, angs, best):
        for h0 in h0s:
            ks = ks_for(h0)
            for ang in angs:
                c, sh = _joint(expF, sim, ks, ang, msp)
                if c > best[0]:
                    best = (c, float(h0), float(ang), sh)
        return best

    def hrange(c, w, step):
        return np.round(np.arange(max(h_lo, c - w), min(h_hi, c + w) + 1e-6, step), 2)

    if prior is None:
        best = grid(np.round(np.arange(h_lo, h_hi + 1e-6, 0.2), 2), np.arange(0, 360, 5), (-2.0,))
        win_h, win_a = (h_lo, h_hi), None
    else:
        a0, hp = prior["angle"], prior["h0"]
        best = grid(hrange(hp, h_window, 0.2), np.arange(a0 - ang_window, a0 + ang_window + 1e-6, 2.5), (-2.0,))
        win_h, win_a = (max(h_lo, hp - h_window), min(h_hi, hp + h_window)), (a0 - ang_window, a0 + ang_window)
    _, h0c, angc, _ = best
    best = grid(hrange(h0c, 0.2, 0.1), np.arange(angc - 2, angc + 2.1, 1.0), best)
    _, h0, ang, sh = best
    ks = ks_for(h0)
    cors = [pearson(e, transform(sim[k], ang, sh, float(np.median(sim[k])))) for k, e in zip(ks, exp.cube)]
    edge = bool(abs(h0 - win_h[0]) < 0.05 or abs(h0 - win_h[1]) < 0.05
                or (win_a is not None and (ang <= win_a[0] + 0.5 or ang >= win_a[1] - 0.5)))
    return dict(score=float(np.mean(cors)), h0=float(h0), angle=float(ang) % 360,
                shift=[int(sh[0]), int(sh[1])], ks=ks, cors=[float(c) for c in cors], edge=edge)


def aligned(sim_slice, info, blur_px=2.0):
    s = ndi.gaussian_filter(sim_slice, blur_px)
    return transform(s, info["angle"], info["shift"], float(np.median(s)))


# ------------------------------------------------------------------ main

def run(key: str):
    """Simulate and score every (variant, geometry, R groups, face) candidate of one backbone.

    The pose prior (rotation, height offset) comes from a global search on the all-H candidate of
    the first variant, per face; every other candidate gets the fast local search around it.
    Only the slices matched to the experimental heights are stored (float16) in sims.npz.
    """
    bb = next(b for b in BACKBONES if b.key == key)
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    exp = load_experiment(key)
    np.savez_compressed(out / "experiment.npz", zs=exp.zs, cube=exp.cube, scans=np.array(exp.scans))
    print(f"{key}: experiment {exp.cube.shape}, z {exp.zs[0]:.2f}-{exp.zs[-1]:.2f} A")

    t_start = time.perf_counter()
    ref_label = "-".join(["H"] * bb.n_r)
    results, sims, priors = [], {}, {}
    for vname, gmode in VARIANTS.get(key, [("drawn", "mmff")]):
        vkey = f"{vname}/{gmode}"
        cands = list(enumerate_candidates(bb, variant=vname))
        cands.sort(key=lambda c: c[0] != ref_label)      # all-H reference first
        for label, mol in cands:
            xyz, Z, q = geometry(mol, flat=(gmode == "flat"))
            for face, coords in (("A", xyz), ("B", flip_face(xyz))):
                t0 = time.perf_counter()
                sim = simulate(coords, Z, q)
                glob = face not in priors
                info = score_candidate(exp, sim, prior=priors.get(face))
                if glob:
                    priors[face] = info                   # global search result -> pose prior
                name = f"{vkey}|{label}|{face}"
                sims[safe(name)] = sim[info["ks"]].astype(np.float16)
                results.append(dict(name=name, variant=vname, geom=gmode, vkey=vkey, rgroups=label, face=face,
                                    smiles=Chem.MolToSmiles(mol), top_z=float(coords[:, 2].max()),
                                    search="global" if glob else "local", **info))
                print(f"  {name:28s} score {info['score']:.3f}  h0 {info['h0']:.1f}  angle {info['angle']:.1f}"
                      f"{'  EDGE' if info['edge'] else ''}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    results.sort(key=lambda r: -r["score"])
    print(f"total {time.perf_counter() - t_start:.0f} s")
    (out / "scores.json").write_text(json.dumps(dict(
        key=key, folder=EXP[key][0], scans=exp.scans, zs=exp.zs.tolist(), heights=sim_heights().tolist(),
        params=dict(pix=PIX, win=WIN, dz=DZ, peak_to_peak=DF_STEPS * DZ, amplitude=DF_STEPS * DZ / 2, z_tip=Z_TIP,
                    heights_def="anchor height at lower turning point, A above aromatic plane"),
        sims_format="sims.npz[safe(name)] = (n_exp_heights, ny, nx) float16, slice i matches experiment height i",
        results=results),
        indent=1))
    np.savez_compressed(out / "sims.npz", **sims)
    print("best:", [(r["name"], round(r["score"], 3)) for r in results[:5]])
    for vk in dict.fromkeys(r["vkey"] for r in results):
        b = next(r for r in results if r["vkey"] == vk)
        print(f"  best {vk:18s} {b['rgroups']:9s} face {b['face']}  {b['score']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", nargs="?", default="F10-4")
    run(ap.parse_args().key)
