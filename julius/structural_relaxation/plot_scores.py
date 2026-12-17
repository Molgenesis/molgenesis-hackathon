"""Figure: does the surface-relaxed geometry match the experiment better than the gas-phase one?

    python plot_scores.py            # -> outputs/figures/scores_surface_vs_gas.png (rerun any time)

For every scored molecule (true structures of the controls; add --decoys to include decoys) it takes
the best r per arm (max over conformers, adsorption faces and mirror views) and plots
  left:  r of the mmff, gas and surface geometries side by side (dot plot)
  right: delta r = surface - gas (bar right of zero = surface matches the experiment better)
Only molecules with both a gas and a surface score are shown. Reads outputs/scores.csv, which
score.py appends to while it runs, so partial results are fine.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

# validated default categorical slots 1-3 (light surface); gas = slot 1, surface = slot 2, mmff = slot 3
COL = {"gas": "#257de0", "surface": "#f47230", "mmff": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = ["mmff", "gas", "surface"]


SET_COL = {"control": "#257de0", "decoy": "#f47230", "meteorite": "#00b894"}   # validated slots 1-3
SET_MK = {"control": "o", "decoy": "s", "meteorite": "D"}


def scatter_all(df, out, sfx):
    """Gas r (x) vs surface r (y) for every scored structure; above the diagonal = surface better."""
    best = df.groupby(["id", "arm"])["score"].max().unstack("arm").dropna(subset=["gas", "surface"])
    best["set"] = df.groupby("id")["set"].first()
    best["delta"] = best["surface"] - best["gas"]
    lo = float(min(best["gas"].min(), best["surface"].min())) - 0.02
    hi = float(max(best["gas"].max(), best["surface"].max())) + 0.02

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, zorder=1)
    ax.text(hi - 0.005, hi - 0.012, "surface = gas", rotation=45, ha="right", va="top", fontsize=8.5,
            color=INK2, rotation_mode="anchor")
    ax.text(0.03, 0.97, "surface better ↑", transform=ax.transAxes, ha="left", va="top", fontsize=9, color=INK2)
    ax.text(0.97, 0.03, "gas better →", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK2)
    for st in ("decoy", "meteorite", "control"):                      # controls drawn on top
        g = best[best["set"] == st]
        if len(g):
            up = int((g["delta"] > 0.005).sum())
            dn = int((g["delta"] < -0.005).sum())
            ax.scatter(g["gas"], g["surface"], s=46 if st == "control" else 34, marker=SET_MK[st],
                       color=SET_COL[st], edgecolor="white", lw=1.2, zorder=3 if st == "control" else 2,
                       label=f"{st} (n={len(g)}: surface higher {up}, lower {dn})")
    lab = pd.concat([g.reindex(g["delta"].abs().sort_values(ascending=False).index).head(2)
                     for _, g in best.groupby("set")])
    for j, (rid, row) in enumerate(lab.iterrows()):          # 2 largest |delta r| per set, staggered
        ax.annotate(rid, (row["gas"], row["surface"]), xytext=(-8, 10 if j % 2 else -12),
                    textcoords="offset points", fontsize=7.5, color=INK, ha="right",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("best r, gas-phase geometry (MACE)", color=INK2)
    ax.set_ylabel("best r, surface-relaxed geometry (MACE on metal)", color=INK2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), frameon=False, fontsize=8.5, labelcolor=INK)
    n_up, n_dn = int((best["delta"] > 0.005).sum()), int((best["delta"] < -0.005).sum())
    ax.set_title(f"All {len(best)} scored structures: surface higher for {n_up}, lower for {n_dn}\n"
                 f"(mean Δr {best['delta'].mean():+.3f}; scores{sfx}.csv; 2 largest |Δr| per set labelled)",
                 loc="left", fontsize=10.5, color=INK)
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"wrote {outp} ({len(best)} structures)")
    print(best.groupby("set")["delta"].describe()[["count", "mean", "min", "max"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoys", action="store_true", help="also plot decoy structures")
    ap.add_argument("--all", action="store_true",
                    help="every scored structure (controls, decoys, meteorite) as a gas-vs-surface scatter")
    ap.add_argument("--tag", default="", help="read outputs/scores_<tag>.csv (e.g. hp)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    df = pd.read_csv(OUT / f"scores{sfx}.csv")
    if args.all:
        return scatter_all(df, args.out or str(OUT / "figures" / f"scores_surface_vs_gas_all{sfx}.png"), sfx)
    args.out = args.out or str(OUT / "figures" / f"scores_surface_vs_gas{sfx}.png")
    if not args.decoys:
        df = df[df["truth"] == 1]
    best = df.groupby(["id", "struct", "arm"])["score"].max().unstack("arm")
    nh = df.groupby(["id", "struct"])["n_heights"].max()
    sub = df.groupby(["id", "struct"])["substrate"].first() if "substrate" in df else None
    best = best.dropna(subset=[a for a in ("gas", "surface") if a in best])
    if best.empty or not {"gas", "surface"} <= set(best.columns):
        raise SystemExit("no molecules with both gas and surface scores yet")
    best["delta"] = best["surface"] - best["gas"]
    best = best.sort_values("delta")
    labels = [f"{i}" + ("" if nh[(i, s)] > 1 else "  (1 scan)") for i, s in best.index]

    n = len(best)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.42 * n + 1.9), sharey=True,
                                   gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.08))
    y = range(n)
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    # left: r per arm; a thin connector shows the spread for each molecule
    for yi, (_, row) in zip(y, best.iterrows()):
        vals = [row[a] for a in ARMS if a in best and pd.notna(row[a])]
        ax1.plot([min(vals), max(vals)], [yi, yi], color="#cfcfcf", lw=2, zorder=1, solid_capstyle="round")
    for a, mk, dy in (("mmff", "s", 0.2), ("gas", "o", 0.0), ("surface", "D", -0.2)):
        if a in best:                     # small vertical offset so identical r values stay visible
            ax1.scatter(best[a], [yi + dy for yi in y], s=58, marker=mk, color=COL[a], edgecolor="white", lw=1.5,
                        zorder=3, label={"mmff": "mmff (force field)", "gas": "gas (MACE)",
                                         "surface": "surface (MACE on metal)"}[a])
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(labels, color=INK, fontsize=9.5)
    ax1.set_xlabel("best r (simulation vs experiment)", color=INK2)
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9,
               handletextpad=0.3, columnspacing=1.2, labelcolor=INK)

    # right: delta r, coloured by which arm wins (colour follows the arm, label carries the number)
    d = best["delta"]
    colors = [COL["surface"] if v > 0 else COL["gas"] for v in d]
    ax2.barh(list(y), d, height=0.55, color=colors, zorder=2)
    ax2.axvline(0, color=INK2, lw=1, zorder=3)
    lim = max(0.02, float(d.abs().max()) * 1.35)
    ax2.set_xlim(-lim, lim)
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0"))
    for yi, v in zip(y, d):
        txt = f"{v:+.3f}" if abs(v) >= 0.0005 else "0.000"
        ax2.text(v + (lim * 0.03 if v >= 0 else -lim * 0.03), yi, txt, va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax2.set_xlabel("Δr = surface − gas", color=INK2)
    ax2.text(0.98, 1.01, "surface better →", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=9, color=INK2)
    ax2.text(0.02, 1.01, "← gas better", transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=9, color=INK2)

    n_up = int((d > 0.005).sum())
    n_dn = int((d < -0.005).sum())
    fig.suptitle(f"Surface vs gas-phase geometry: surface higher for {n_up}, lower for {n_dn}, "
                 f"within ±0.005 for {n - n_up - n_dn} of {n} molecules",
                 x=0.01, ha="left", y=0.995, fontsize=11.5, color=INK)
    fig.text(0.01, 0.005, "Best r per arm over conformers, faces and mirror views; true structures of the "
             f"controls only. Scores: scores{sfx}.csv. Partial results: rerun plot_scores.py as scoring continues.",
             fontsize=8, color=INK2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"wrote {out} ({n} molecules)")
    print(best[[a for a in ARMS if a in best] + ["delta"]].round(3).to_string())


if __name__ == "__main__":
    main()
