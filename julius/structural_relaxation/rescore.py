"""Re-rank the existing scores with metrics that can see small structural differences (no new simulation).

    python rescore.py                 # near = 3 closest frames
    python rescore.py --near 2

Why: the mean r over all frames is dominated by the far frames, where every candidate is a dark blob
(r ~ 0.9-0.97 for all of them), and the fitted tip height absorbs adsorption-height differences.
Surface relaxation mainly changes side groups and non-planar parts, a small fraction of the pixels.

Metrics per scored view (all from outputs/scores.csv; frames are stored closest first):
  r_mean   mean r over all frames (the original score)
  r_near   mean r over the --near closest frames (single-scan experiments: that one frame)
  r_local  mean r inside the 3 A disks around the atom-mapped sites. Only meaningful when all
           candidates being compared carry the same sites (meteorite R groups). Control truths carry
           no sites, so it is not used for truth-vs-decoy ranks.
A candidate's value for a metric = its best view/conformer under that metric.

Writes outputs/rescore.csv (one row per candidate x arm with all metrics) and outputs/rescore.md:
  1. controls: r of the true structure per arm and metric, paired differences surface - mmff and
     surface - gas (mean, bootstrap 95 % CI over controls, wins)
  2. controls: rank of the true structure among its decoys, per arm and metric
  3. meteorite fields: top 5 per arm and metric, and the gap between #1 and #2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
METRICS = ("r_mean", "r_near", "r_local")


def _local_mean(s):
    try:
        v = [x for x in json.loads(s).values() if x is not None and np.isfinite(x)]
    except (TypeError, ValueError):
        return np.nan
    return float(np.mean(v)) if v else np.nan


def load(near=3, path=None):
    """scores.csv + metric columns (one row per scored view)."""
    df = pd.read_csv(path or OUT / "scores.csv")
    cors = df["cors"].map(json.loads)
    df["r_mean"] = df["score"].astype(float)
    df["r_near"] = cors.map(lambda c: float(np.mean(c[:near])))
    df["r_local"] = df["local"].map(_local_mean)
    df["truth"] = df["truth"].fillna(0).astype(int)
    return df


def best_per_candidate(df, metric):
    """Best view/conformer per (id, arm) under ``metric`` (rows with NaN metric dropped)."""
    d = df.dropna(subset=[metric])
    return d.loc[d.groupby(["id", "arm"])[metric].idxmax()].reset_index(drop=True)


def candidates_table(df):
    """One row per (id, arm) with each metric's best value."""
    keys = ["id", "arm", "set", "parent", "label", "truth", "folder"]
    out = None
    for m in METRICS:
        b = best_per_candidate(df, m)[keys + [m]]
        out = b if out is None else out.merge(b, on=keys, how="outer")
    return out


def bootstrap_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def md(df, index=False, digits=3):
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else \
        ("-" if isinstance(v, (float, np.floating)) else str(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--near", type=int, default=3, help="closest frames used for r_near")
    ap.add_argument("--scores", default="scores.csv", help="scores file inside outputs/")
    ap.add_argument("--tag", default="", help="use outputs/scores_<tag>.csv (as written by score.py --tag)")
    a = ap.parse_args()
    if a.tag:
        a.scores = f"scores_{a.tag}.csv"
    df = load(a.near, OUT / a.scores)
    tag = "" if a.scores == "scores.csv" else "_" + Path(a.scores).stem.replace("scores_", "")
    cand = candidates_table(df)
    cand.to_csv(OUT / f"rescore{tag}.csv", index=False)
    arms = [x for x in ("mmff", "gas", "surface") if x in set(cand["arm"])]
    L = [f"# Re-scoring {a.scores} (r_near = {a.near} closest frames)", "",
         f"{df['id'].nunique()} candidates, arms: {', '.join(arms)}, {len(df)} scored views.", ""]

    # ---------------- 1. controls: truth r per arm
    ctl_ids = set(cand.loc[(cand["set"] == "control") & (cand["truth"] == 1), "id"])
    truth = cand[cand["id"].isin(ctl_ids)]
    if len(truth):
        L += ["## 1. True structures: r per geometry arm", ""]
        for m in ("r_mean", "r_near"):
            piv = truth.pivot_table(index="id", columns="arm", values=m)[arms]
            L += [f"### {m}", "", md(piv, index=True), ""]
            for a1, a2 in (("surface", "mmff"), ("surface", "gas"), ("gas", "mmff")):
                if a1 in piv and a2 in piv:
                    diff = (piv[a1] - piv[a2]).dropna()
                    if len(diff):
                        lo, hi = bootstrap_ci(diff)
                        L.append(f"- {a1} - {a2}: mean {diff.mean():+.4f} (95 % CI {lo:+.4f} .. {hi:+.4f}), "
                                 f"{a1} better for {int((diff > 0).sum())}/{len(diff)} controls")
            L.append("")

    # ---------------- 2. controls: truth rank among decoys
    if len(truth):
        L += ["## 2. Rank of the true structure among its decoys", "",
              "rank 1 = the true structure scores highest; n = truth + decoys scored in that arm.", ""]
        rows = []
        for cid in sorted(ctl_ids):
            grp = cand[cand["parent"] == cid]
            row = {"control": cid}
            for arm in arms:
                g = grp[grp["arm"] == arm]
                for m in ("r_mean", "r_near"):
                    t = g.loc[g["truth"] == 1, m]
                    if t.empty or len(g) < 2:
                        row[f"{arm} {m}"] = "-"
                        continue
                    rk = int(1 + (g.loc[g["truth"] != 1, m] > float(t.iloc[0])).sum())
                    row[f"{arm} {m}"] = f"{rk}/{len(g)}"
            rows.append(row)
        rk = pd.DataFrame(rows)
        L += [md(rk), ""]
        for col in rk.columns[1:]:
            v = [s for s in rk[col] if s != "-"]
            if v:
                L.append(f"- {col}: truth ranked first for {sum(s.startswith('1/') for s in v)}/{len(v)} controls")
        L.append("")

    # ---------------- 3. meteorite fields
    met = cand[cand["set"].isin(["meteorite", "resolvefusion"])]
    if len(met):
        L += ["## 3. Meteorite fields", ""]
        for (folder, arm), g in met.groupby(["folder", "arm"]):
            L += [f"### {folder}, arm {arm}", ""]
            tabs = []
            for m in METRICS:
                s = g.dropna(subset=[m]).sort_values(m, ascending=False)
                if s.empty:
                    continue
                gap = float(s[m].iloc[0] - s[m].iloc[1]) if len(s) > 1 else np.nan
                top = s.head(5)
                tabs.append(pd.DataFrame({"metric": [f"{m} (gap #1-#2 {gap:.3f})"] + [""] * (len(top) - 1),
                                          "rank": range(1, len(top) + 1), "candidate": top["id"].values,
                                          "value": top[m].values}))
            if tabs:
                L += [md(pd.concat(tabs)), ""]
    (OUT / f"rescore{tag}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote outputs/rescore{tag}.md and outputs/rescore{tag}.csv")


if __name__ == "__main__":
    main()
