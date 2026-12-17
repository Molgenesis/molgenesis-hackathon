"""Figure: experimental HR-AFM image next to the ppafm simulations of the mmff, gas and surface geometries.

    python compare_images.py                       # all scored controls -> outputs/figures/compare_images.png
    python compare_images.py --ids CPT-TS162 CPT-TS333 --out outputs/figures/ts162_vs_ts333.png

Rows are molecules (row ids from structures/*.csv), columns are experiment | mmff | gas | surface.
For every arm the best-scoring view in outputs/scores.csv is re-simulated with score.py's own
functions and placed with the rotation, shift and tip height fitted during scoring, so the images are
exactly what was scored. Shown: the closest experimental height and the matching simulated slice.
r above each simulation is the score (mean over all heights); r recomputed from the shown slice is
checked against it. Rows are sorted by surface - gas, like plot_scores.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

ARMS = ["mmff", "gas", "surface"]
INK, INK2 = "#191919", "#666666"


def best_views(df, rid):
    """{arm: best scores.csv row} for one row id."""
    g = df[df["id"] == rid]
    return {a: g[g["arm"] == a].sort_values("score").iloc[-1] for a in ARMS if (g["arm"] == a).any()}


def shown_slice(row_csv, rec, entry_views, exp, ppa):
    """(experimental image, matched simulated image, r of the shown slice) at the closest height."""
    xyz = dict(entry_views)[rec["view"]]
    win = float(rec["win"])
    raw = S.simulate(xyz, rec["_Z"], rec["_q"], win, ppa)
    sim = np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in raw])
    sim = S.center_crop(sim, exp["cube"].shape[1:])
    hs = S.sim_heights()
    k = int(np.argmin(np.abs(hs - float(rec["h0"]))))          # closest experimental height (dz = 0)
    img = S.transform(sim[k], float(rec["angle"]), (int(rec["shift_y"]), int(rec["shift_x"])),
                      float(np.median(sim[k])))
    e = exp["cube"][0]
    if S.HP_SIGMA:                      # same filtering as the score: show what is actually compared
        e = S.highpass(e[None])[0]
        img = S.transform(S.highpass(sim[k:k + 1])[0], float(rec["angle"]),
                          (int(rec["shift_y"]), int(rec["shift_x"])), 0.0)
    return e, img, S.pearson(e, img)


def norm(a):
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="row ids (default: every control with all three arms scored)")
    ap.add_argument("--tag", default="", help="read outputs/scores_<tag>.csv")
    ap.add_argument("--hp", type=float, default=0.0, help="high-pass sigma used for that scoring (shows filtered images)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ppa", type=int, default=10)
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    args.out = args.out or str(S.OUT / "figures" / f"compare_images{sfx}.png")
    S.HP_SIGMA = args.hp

    df = pd.read_csv(S.OUT / f"scores{sfx}.csv")
    if args.ids:
        ids = args.ids
    else:
        t = df[df["truth"] == 1]
        ok = t.groupby("id")["arm"].nunique()
        ids = list(ok[ok == 3].index)
    rows = {r["id"]: r for r in S.read_rows(["control", "decoy", "meteorite"], None)}
    bests = {i: best_views(df, i) for i in ids}
    ids = [i for i in ids if {"gas", "surface"} <= set(bests[i])]
    ids.sort(key=lambda i: bests[i]["surface"]["score"] - bests[i]["gas"]["score"], reverse=True)
    if not ids:
        raise SystemExit("nothing to plot yet")

    idx = S.index_relaxed(ARMS)
    n = len(ids)
    fig, axes = plt.subplots(n, 4, figsize=(9.2, 2.45 * n + 0.6), squeeze=False)
    for ri, rid in enumerate(ids):
        r = rows[rid]
        exp = None
        best_arm = max(bests[rid], key=lambda a: bests[rid][a]["score"])
        for ci, arm in enumerate(ARMS):
            ax = axes[ri, ci + 1]
            ax.axis("off")
            if arm not in bests[rid]:
                continue
            rec = bests[rid][arm].copy()
            ent = next(e for e in idx[r["struct"]] if e["file"] == rec["file"])
            rec["_Z"], rec["_q"] = ent["Z"], ent["q"]
            if exp is None:
                exp = S.load_experiment(r["folder"], r["scans"].split(";"), float(rec["win"]))
            e_img, s_img, r_shown = shown_slice(r, rec, S.views(ent), exp, args.ppa)
            ax.imshow(norm(s_img), cmap="gray", interpolation="bilinear")
            title = f"{arm}  r = {rec['score']:.3f}"
            ax.set_title(title, fontsize=9.5, color=INK, fontweight="bold" if arm == best_arm else "normal")
            if int(rec["n_heights"]) == 1 and abs(r_shown - rec["score"]) > 0.01:
                print(f"  check {rid} {arm}: shown-slice r {r_shown:.3f} vs scored {rec['score']:.3f}")
        ax = axes[ri, 0]
        ax.axis("off")
        if exp is not None:
            ax.imshow(norm(S.highpass(exp["cube"][:1])[0]), cmap="gray", interpolation="bilinear")
            nh = len(exp["zs"])
            ax.set_title("experiment" + (f" (closest of {nh})" if nh > 1 else ""), fontsize=9.5, color=INK)
            win_px = exp["cube"].shape[2]
            ax.plot([win_px * 0.06, win_px * 0.06 + 50], [exp["cube"].shape[1] * 0.93] * 2, color="white", lw=2.5)
            ax.text(win_px * 0.06 + 25, exp["cube"].shape[1] * 0.89, "5 Å", color="white", ha="center",
                    va="bottom", fontsize=8)
        d = bests[rid]["surface"]["score"] - bests[rid]["gas"]["score"]
        ax.text(-0.06, 0.5, f"{rid}\n{r['substrate']}\nΔr {d:+.3f}", transform=ax.transAxes, ha="right",
                va="center", fontsize=9.5, color=INK)
        print(f"{rid}: done")
    fig.suptitle("Experiment vs ppafm simulation of each geometry (best view, fitted pose and height; "
                 "best arm in bold)", x=0.01, ha="left", fontsize=10.5, color=INK, y=1.0)
    fig.tight_layout(rect=(0.09, 0, 1, 0.985))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
