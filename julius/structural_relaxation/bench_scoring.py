"""Benchmark image-comparison methods on the control families: does the true structure beat its decoys?

    python bench_scoring.py                           # all arms, all variants, 8 workers -> outputs/bench/
    python bench_scoring.py --arms gas --workers 10
    python bench_scoring.py --parents CPT-TS162 --max-views 2 --workers 1    # smoke test
    python bench_scoring.py report                    # truth-rank tables -> outputs/bench/bench_report.md

Only parents that have a true structure and decoys are used (the CPT-TS family, H2Pc, PP-TI033). Every
candidate geometry/view is simulated once per tip model and compared to the experiment with several
methods. Each method gets its own pose fit (rotation, shift, h0), done the same way as score.py: a global
search on the first candidate of each (parent, arm, view), a local search around that pose for the others.

Methods (columns of the report):
  raw         current score.py score: Pearson r on the (2 px blurred) raw images
  hp2         high-pass, subtract a 2 A Gaussian blur; h0 <= 10.5 A          (score.py --hp 2 --h0-max 10.5)
  dog         band-pass, difference of Gaussians 0.3 A - 2.5 A; h0 <= 10.5 A
  log         Laplacian of Gaussian, sigma 0.8 A (bond/atom-scale curvature); h0 <= 10.5 A
  hp2_mask    hp2 pose, Pearson r only inside the molecule footprint (atoms + 2.5 A)
  dog_mask    dog pose, Pearson r only inside the molecule footprint
  dog_ssim    dog pose, mean SSIM inside the footprint (local structure, insensitive to contrast scale)
  dog_grad    dog pose, correlation of image-gradient vectors inside the footprint (edge/bond directions)
  dog_k0.15, dog_k0.40   dog with a softer / stiffer CO tip (lateral k in N/m; default 0.25)
  dog_q0, dog_q2         dog without tip electrostatics / with doubled tip quadrupole (default ppafm Qs)

Report per (arm, method): parents where the truth ranks 1st, mean truth rank, mean pairwise win rate
(truth beats a decoy), mean margin (truth - best decoy) and the margin in units of the decoys' spread.
'LOO-selected' picks the method with the best win rate on the other parents and scores it on the held-out
parent: an honest estimate of what choosing a method on these controls buys.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
BENCH = HERE / "outputs" / "bench"
PARTS = BENCH / "parts"
FIELDS = ["id", "parent", "truth", "set", "label", "arm", "conf", "face", "view", "file", "method", "score", "h0",
          "angle", "edge", "search", "n_heights", "seconds"]

TIPS = {"default": (0.25, 1.0), "k0.15": (0.15, 1.0), "k0.40": (0.40, 1.0), "q0": (0.25, 0.0), "q2": (0.25, 2.0)}
QS0, QZS0 = [-10.0, 20.0, -10.0, 0.0], [0.1, 0.0, -0.1, 0.0]          # ppafm AFMulator defaults
# fitted methods: name -> (preprocessing, tip, h0 cap)
FITS = {"raw": ("raw", "default", None), "hp2": ("hp2", "default", 10.5), "dog": ("dog", "default", 10.5),
        "log": ("log", "default", 10.5)}
FITS.update({f"dog_{t}": ("dog", t, 10.5) for t in TIPS if t != "default"})
# evaluation-only methods: name -> (pose taken from, metric)
EVALS = {"hp2_mask": ("hp2", "r_mask"), "dog_mask": ("dog", "r_mask"), "dog_ssim": ("dog", "ssim"),
         "dog_grad": ("dog", "grad")}
METHODS = list(FITS) + list(EVALS)
FOOT_R = 2.5        # A, molecule-footprint radius around each atom


# ------------------------------------------------------------------ image processing

def prep(cube, kind, pix):
    if kind == "raw":
        return cube
    if kind == "hp2":
        out = [im - ndi.gaussian_filter(im, 2.0 / pix) for im in cube]
    elif kind == "dog":
        out = [ndi.gaussian_filter(im, 0.3 / pix) - ndi.gaussian_filter(im, 2.5 / pix) for im in cube]
    elif kind == "log":
        out = [-ndi.gaussian_laplace(im, 0.8 / pix) for im in cube]
    else:
        raise ValueError(kind)
    return np.stack(out).astype(np.float32)


def footprint(xyz, win, pix):
    n = int(round(win / pix))
    yy, xx = (np.mgrid[:n, :n] + 0.5) * pix - win / 2
    m = np.zeros((n, n), bool)
    for x, y, _ in xyz:
        m |= (xx - x) ** 2 + (yy - y) ** 2 < FOOT_R ** 2
    return m


def _zm(a, m):
    v = a[m]
    return (a - v.mean()) / (v.std() + 1e-12)


def metric(e, s, m, kind):
    if kind == "r":
        a, b = e - e.mean(), s - s.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-24))
    if m.sum() < 50:
        return float("nan")
    if kind == "r_mask":
        a, b = e[m] - e[m].mean(), s[m] - s[m].mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-24))
    if kind == "ssim":
        from skimage.metrics import structural_similarity
        a, b = _zm(e, m), _zm(s, m)
        _, smap = structural_similarity(a, b, data_range=8.0, gaussian_weights=True, sigma=5.0, full=True)
        return float(smap[m].mean())
    if kind == "grad":
        gy_e, gx_e = np.gradient(e)
        gy_s, gx_s = np.gradient(s)
        num = (gx_e * gx_s + gy_e * gy_s)[m].sum()
        den = np.sqrt((gx_e ** 2 + gy_e ** 2)[m].sum() * (gx_s ** 2 + gy_s ** 2)[m].sum()) + 1e-24
        return float(num / den)
    raise ValueError(kind)


def evaluate(S, E, sim, pose, mask, kind):
    vals = []
    for k, e in zip(pose["ks"], E):
        s = S.transform(sim[k], pose["angle"], pose["shift"], float(np.median(sim[k])))
        m = S.transform(mask.astype(np.float32), pose["angle"], pose["shift"], 0.0) > 0.5 if kind != "r" else None
        vals.append(metric(e, s, m, kind))
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")


# ------------------------------------------------------------------ worker

def run_task(task):
    """Score every candidate of one (parent, arm) with every method; writes PARTS/<parent>__<arm>.csv."""
    parent, arm, rows, max_views = task
    out = (BENCH / "smoke" if max_views else PARTS) / f"{parent}__{arm}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return f"{parent} {arm}: already done"
    import score as S
    t_task = time.perf_counter()
    idx = S.index_relaxed([arm])
    hs = S.sim_heights()
    recs, priors, exps = [], {}, {}
    n_views = 0
    for r in rows:
        for e in idx.get(r["struct"], []):
            for view, xyz in S.views(e):
                if max_views and n_views >= max_views:
                    break
                n_views += 1
                t0 = time.perf_counter()
                win = S.window_for(xyz)
                ekey = (r["folder"], r["scans"], win)
                try:
                    if ekey not in exps:
                        exps[ekey] = S.load_experiment(r["folder"], r["scans"].split(";"), win)
                    exp = exps[ekey]
                    shape = exp["cube"].shape[1:]
                    dz = exp["zs"] - exp["zs"][0]
                    mask = S.center_crop(footprint(xyz, win, S.PIX), shape)
                    sims = {}
                    for tip in sorted({t for _, t, _ in FITS.values()}):
                        k, qf = TIPS[tip]
                        afm = S.afmulator(win, 10)
                        afm.setStiffness([k, k, 0.0, 30.0])
                        afm.setQs([qf * q for q in QS0], QZS0)
                        raw = S.simulate(xyz, e["Z"], e["q"], win, 10)
                        sims[tip] = S.center_crop(np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in raw]), shape)
                    afm.setStiffness([0.25, 0.25, 0.0, 30.0])
                    afm.setQs(QS0, QZS0)
                    poses, pre, vr = {}, {}, []
                    for name, (kind, tip, h0max) in FITS.items():
                        if (kind, tip) not in pre:
                            pre[(kind, tip)] = (prep(exp["cube"], kind, S.PIX), prep(sims[tip], kind, S.PIX))
                        E, sim = pre[(kind, tip)]
                        S.H0_MAX = h0max
                        pkey = (view, name)
                        pose = S.fit_pose(E, dz, sim, hs, priors.get(pkey))
                        search = "local" if pkey in priors else "global"
                        priors.setdefault(pkey, pose)
                        poses[name] = pose
                        vr.append(dict(method=name, score=evaluate(S, E, sim, pose, mask, "r"), search=search,
                                       pose=pose))
                    for name, (src, kind) in EVALS.items():
                        pk, tip, _ = FITS[src]
                        E, sim = pre[(pk, tip)]
                        vr.append(dict(method=name, score=evaluate(S, E, sim, poses[src], mask, kind),
                                       search="from_" + src, pose=poses[src]))
                except Exception as ex:
                    print(f"  FAILED {r['id']} {e['file']} {view}: {type(ex).__name__}: {ex}", flush=True)
                    continue
                sec = round(time.perf_counter() - t0, 1)
                for rec in vr:
                    p = rec.pop("pose")
                    rec.update(id=r["id"], parent=parent, truth=r["truth"], set=r["set"], label=r["label"], arm=arm,
                               conf=e["conf"], face=e["face"], view=view, file=e["file"],
                               score=round(rec["score"], 4) if np.isfinite(rec["score"]) else "",
                               h0=p["h0"], angle=round(p["angle"], 1), edge=p["edge"], n_heights=len(p["ks"]),
                               seconds=sec)
                recs += vr
                print(f"  {parent:10s} {arm:7s} {r['id']:30s} c{e['conf']} {view:3s} "
                      f"raw {vr[0]['score']}  dog {vr[2]['score']}  ({sec} s)", flush=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(recs)
    tmp.replace(out)
    return f"{parent} {arm}: {n_views} views in {(time.perf_counter() - t_task) / 60:.1f} min"


def run(args):
    sys.path.insert(0, str(HERE))
    import score as S                    # only for read_rows / index (no OpenCL in the parent process)
    rows = S.read_rows(["control", "decoy"], None)
    fams = defaultdict(list)
    for r in rows:
        fams[r["parent"]].append(r)
    parents = [p for p, g in fams.items()
               if any(r["truth"] == "1" for r in g) and any(r["truth"] != "1" for r in g)
               and (not args.parents or p in args.parents)]
    PARTS.mkdir(parents=True, exist_ok=True)
    tasks = [(p, a, fams[p], args.max_views) for p in parents for a in args.arms]
    tasks.sort(key=lambda t: -len(t[2]))
    print(f"{len(tasks)} tasks ({len(parents)} parents x {args.arms}), {args.workers} workers, "
          f"{len(METHODS)} methods -> {PARTS}", flush=True)
    t0 = time.perf_counter()
    if args.workers <= 1:
        for t in tasks:
            print(run_task(t), flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for msg in pool.imap_unordered(run_task, tasks):
                print(f"[{(time.perf_counter() - t0) / 60:.1f} min] {msg}", flush=True)
    merge()
    report(args)


# ------------------------------------------------------------------ report

def merge():
    import pandas as pd
    parts = sorted(PARTS.glob("*.csv"))
    if not parts:
        return None
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(BENCH / "bench_scores.csv", index=False)
    return df


def family_stats(g):
    """g: one (parent, arm, method) with one score per candidate id. -> dict or None."""
    t = g[g["truth"] == 1]["score"]
    d = g[g["truth"] != 1]["score"].dropna()
    if t.empty or d.empty or not np.isfinite(t.max()):
        return None
    st = float(t.max())
    return dict(rank=int(1 + (d > st).sum()), n=len(d) + 1, win=float((st > d).mean() + 0.5 * (st == d).mean()),
                margin=st - float(d.max()), zmargin=(st - float(d.max())) / (float(d.std()) + 1e-9), top1=int((d < st).all()))


def report(args):
    import pandas as pd
    df = merge()
    if df is None:
        print("no results yet")
        return
    best = df.sort_values("score", ascending=False).groupby(["id", "arm", "method"], as_index=False).first()
    fam = []
    for (parent, arm, method), g in best.groupby(["parent", "arm", "method"]):
        s = family_stats(g)
        if s:
            fam.append(dict(parent=parent, arm=arm, method=method, **s))
    fam = pd.DataFrame(fam)
    fam.to_csv(BENCH / "bench_families.csv", index=False)
    lines = ["# Scoring-method benchmark (truth vs. decoys on the control families)", "",
             "top1 = parents where the truth scores best; rank = mean truth rank (1 = best); win = mean fraction "
             "of decoys the truth beats; margin = truth - best decoy (method units); zmargin = margin / decoy std.",
             ""]
    for arm in sorted(fam["arm"].unique()):
        f = fam[fam["arm"] == arm]
        agg = f.groupby("method").agg(parents=("parent", "nunique"), top1=("top1", "sum"), rank=("rank", "mean"),
                                      win=("win", "mean"), margin=("margin", "mean"), zmargin=("zmargin", "mean"))
        # leave-one-parent-out method selection
        loo = []
        for p in f["parent"].unique():
            tr = f[f["parent"] != p].groupby("method").agg(win=("win", "mean"), rank=("rank", "mean"))
            pick = tr.sort_values(["win", "rank"], ascending=[False, True]).index[0]
            row = f[(f["parent"] == p) & (f["method"] == pick)]
            if len(row):
                loo.append(row.iloc[0])
        if loo:
            L = pd.DataFrame(loo)
            agg.loc["LOO-selected"] = [L["parent"].nunique(), L["top1"].sum(), L["rank"].mean(), L["win"].mean(),
                                       float("nan"), L["zmargin"].mean()]
        agg = agg.sort_values(["win", "rank"], ascending=[False, True])
        lines += [f"## Arm: {arm}", "", _md(agg.reset_index()), ""]
        piv = f.pivot_table(index="parent", columns="method", values="rank")
        lines += [f"Truth rank per parent ({arm}):", "", _md(piv.reset_index()), ""]
    (BENCH / "bench_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {BENCH / 'bench_report.md'}")


def _md(d):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--arms", nargs="+", default=["gas", "mmff", "surface"])
    ap.add_argument("--parents", nargs="*", help="only these parents (default: all control families with decoys)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="OpenCL (pocl) threads per worker")
    ap.add_argument("--max-views", type=int, default=0, help="per task, for smoke tests (results are not reusable)")
    args = ap.parse_args()
    os.environ.setdefault("POCL_MAX_PTHREAD_COUNT", str(args.threads))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    (report if args.command == "report" else run)(args)


if __name__ == "__main__":
    main()
