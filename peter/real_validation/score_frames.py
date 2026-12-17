"""Score real frames against simulated candidate stacks with molgenesis.validation.compare.

For each (frame, candidate) the simulated height is searched and the best fit (lowest reduced
chi2 over rotation, mirror, shift, gain > 0, offset) is written as one CSV row. The pixel size is
taken from the data, never fitted.

BNL PNG exports (Au111 TOAT and TOAT-Cl-2Br, 0.1002 A/px from the .nc headers):
    python score_frames.py --png "DATA/HRAFM-exp-images/TOAT*/*.png" --pitch 0.1002 --sims sims \
        --candidates TOAT_ether TOAT_Cl_2Br_ether_tilt TOAT_Cl_2Br_ether TOAT_co TOAT_Cl_2Br_co \
        --out results/toat_frames.csv
Processed maps from feature/resolvefusion-ai (Hz, pitch stored in each file):
    python score_frames.py --maps "ResolveFusion/maps/H2Pc_*.npz" "ResolveFusion/maps/PTCDA_*.npz" \
        --sims sims --out results/known_maps.csv
"""
import argparse
import csv
import glob
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

from molgenesis.preprocessing.loading import load_frame
from molgenesis.validation.compare import compare

SIM_PITCH = 0.18  # A/px of the team simulator (batch_config)


def standardise(x):
    return (x - x.mean()) / x.std()


def png_frame(path):
    f, _ = load_frame(path)
    # COR-TOAT exports carry a blank band at the bottom; TOAT-Cl-2Br a thin edge strip.
    f = f[: int(f.shape[0] * 0.78)] if "COR-TOAT" in Path(path).name else f[:-8]
    return standardise(f)


def map_frame(path):
    d = np.load(path)
    f = np.where(np.isfinite(d["Hz"]), d["Hz"], np.nanmedian(d["Hz"]))
    f = np.clip(f, *np.percentile(f, [1, 99]))
    return standardise(f - ndimage.gaussian_filter(f, 40)), float(d["pitch"])


def noise_sigma(x):
    """Robust noise level of the high-pass residual (MAD)."""
    r = x - ndimage.gaussian_filter(x, 2)
    return 1.4826 * np.median(np.abs(r - np.median(r)))


FRAMES, SIMS = {}, {}


def job(task):
    frame, cand, h = task
    exp, pitch = FRAMES[frame]
    sim = standardise(ndimage.zoom(SIMS[cand][h], SIM_PITCH / pitch, order=1))
    try:
        m = compare(sim, exp, noise_sigma(exp), angles=np.arange(0, 360, 6.0))
    except ValueError:  # no orientation with positive gain
        return None
    return dict(frame=frame, candidate=cand, height_index=h, r=round(m.r, 4),
                chi2_red=round(m.chi2_red, 2), angle=m.angle, mirrored=m.mirrored)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", nargs="*", default=[])
    ap.add_argument("--maps", nargs="*", default=[])
    ap.add_argument("--pitch", type=float, help="A/px for --png frames")
    ap.add_argument("--sims", type=Path, default=Path("sims"))
    ap.add_argument("--candidates", nargs="*", help="default: every stack in --sims")
    ap.add_argument("--heights", type=int, nargs="*", default=list(range(16)))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    for p in sorted(f for g in args.png for f in glob.glob(g)):
        FRAMES[Path(p).name.split("-Xp")[0]] = (png_frame(p), args.pitch)
    for p in sorted(f for g in args.maps for f in glob.glob(g)):
        FRAMES[Path(p).stem] = map_frame(p)
    names = args.candidates or sorted(p.stem for p in args.sims.glob("*.npz"))
    SIMS.update({n: np.load(args.sims / f"{n}.npz")["df"] for n in names})
    print(f"{len(FRAMES)} frames x {len(SIMS)} candidates x {len(args.heights)} heights")

    tasks = list(itertools.product(FRAMES, SIMS, args.heights))
    with Pool(args.workers) as pool:
        fits = [f for f in pool.map(job, tasks, chunksize=4) if f]
    best = {}
    for f in fits:
        key = f["frame"], f["candidate"]
        if key not in best or f["chi2_red"] < best[key]["chi2_red"]:
            best[key] = f
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fits[0]))
        w.writeheader()
        w.writerows(best[k] for k in sorted(best))
    print("wrote", args.out, len(best), "rows")


if __name__ == "__main__":
    main()
