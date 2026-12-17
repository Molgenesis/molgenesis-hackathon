"""One-page answer card per molecule: experiment vs. best simulation, residual, geometry, ranking.

    python answer_card.py                                # every molecule in scores.csv, arm surface, metric r_near
    python answer_card.py --mol PTCDA TOAT Meteorite-04 --arm surface --metric r_near
    python answer_card.py --arm gas --metric r_mean

Molecules: each control (its true structure ranked against its decoys) and each meteorite folder
(all candidates scored on it). The card shows
  left   experiment / simulation / residual (z-scored exp - sim) at up to 3 closest frames
  right  2D structure, side view of the 3D geometry used (with the metal surface for the surface
         arm), and the top candidates by the chosen metric
Controls display the TRUE structure (how well does the known answer fit, and does it win?);
meteorite folders display the #1 candidate.

The simulation is recomputed from the relaxed geometry at the pose stored in scores.csv (no saved
simulations needed); the recomputed per-frame r is checked against the stored values.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from draw_structures import draw  # noqa: E402
from rescore import best_per_candidate, load  # noqa: E402
from score import BLUR_PX, OUT, center_crop, load_experiment, pearson, sim_heights, simulate, transform, views  # noqa: E402

HERE = Path(__file__).resolve().parent
TAG = ""
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"     # categorical slots 1, 2 + neutral "other"
INK, INK2 = "#191919", "#666666"
ELEM = {1: ("#d9d9d9", 18), 6: ("#3a3a3a", 40), 7: ("#3050f8", 44), 8: ("#ff2020", 44), 9: ("#90e050", 44),
        16: ("#e6c200", 55), 17: ("#1fbf1f", 55), 35: ("#a62929", 60)}
COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 16: 1.05, 17: 1.02, 35: 1.20}
METAL_D = {"Cu111": 2.55, "Ag111": 2.89, "Au111": 2.88}      # nearest-neighbour distance (A)


def structure_rows():
    out = {}
    for name in ("controls.csv", "decoys.csv", "meteorite.csv", "resolvefusion.csv"):
        p = HERE / "structures" / name
        if p.exists():
            out.update({r["id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))})
    return out


def entry(file):
    """Relaxed geometry as score.py's index entry (incl. the surface counterpart's adsorption height)."""
    from ase.io import read
    p = OUT / "relaxed" / file
    at = read(p)
    parts = p.stem.split("__")
    arm = file.split("/")[0]
    conf, face = int(parts[2][1:]), parts[3][1:] if len(parts) > 3 else "A"
    ads = None
    if arm != "surface":
        for f in (face, "A"):
            q = OUT / "relaxed" / "surface" / f"{'__'.join(parts[:3])}__f{f}.extxyz"
            if q.exists():
                ads = read(q).info.get("ads_height")
                break
    return dict(arm=arm, file=file, conf=conf, face=face, info=dict(at.info), Z=at.numbers.copy(),
                xyz=at.positions.copy(), q=at.arrays["q_mmff"].copy(), site=at.arrays["site"].copy(), ads_ref=ads)


def render(row, meta, ppa):
    """Experiment cube, aligned simulation per frame, view coordinates, per-frame r (recomputed)."""
    e = entry(row["file"])
    xyz = dict(views(e))[row["view"]]
    win = float(row["win"])
    exp = load_experiment(row["folder"], meta[row["id"]]["scans"].split(";"), win)
    raw = simulate(xyz, e["Z"], e["q"], win, ppa)
    sim = center_crop(np.stack([ndi.gaussian_filter(s, BLUR_PX) for s in raw]), exp["cube"].shape[1:])
    hs, dz = sim_heights(), exp["zs"] - exp["zs"][0]
    ks = [int(np.argmin(np.abs(hs - (float(row["h0"]) + d)))) for d in dz]
    shift = (int(row["shift_y"]), int(row["shift_x"]))
    al = [transform(sim[k], float(row["angle"]), shift, float(np.median(sim[k]))) for k in ks]
    r = [pearson(x, s) for x, s in zip(exp["cube"], al)]
    return exp, al, xyz, e, r, [hs[k] for k in ks]


def z(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def stretch(a):
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def side_view(ax, xyz, Z, arm, substrate, info):
    """x-z projection (long axis horizontal), bonds, and the top metal layer for the surface arm."""
    c = xyz - [xyz[:, 0].mean(), 0, 0]
    _, _, vt = np.linalg.svd(c[:, :2] - c[:, :2].mean(0))
    x = (c[:, :2] - c[:, :2].mean(0)) @ vt[0]
    zz = c[:, 2]
    d = np.hypot(x[:, None] - x[None], 0) * 0 + np.linalg.norm(c[:, None] - c[None], axis=-1)
    for i in range(len(Z)):
        for j in range(i + 1, len(Z)):
            if d[i, j] < 1.25 * (COV.get(Z[i], 0.8) + COV.get(Z[j], 0.8)):
                ax.plot([x[i], x[j]], [zz[i], zz[j]], color="#9a9a9a", lw=1.0, zorder=1)
    order = np.argsort(Z)                       # H first, heavier atoms on top
    for i in order:
        col, s = ELEM.get(int(Z[i]), ("#cc66cc", 45))
        ax.scatter(x[i], zz[i], s=s, color=col, edgecolor="white", linewidth=0.5, zorder=2)
    lo, hi = x.min() - 1.5, x.max() + 1.5
    if arm == "surface":
        dm = METAL_D.get(substrate, 2.6)
        for k, zl in enumerate((0.0, -dm * 0.816)):
            xs = np.arange(lo - dm, hi + dm, dm) + (dm / 2 if k else 0)
            ax.scatter(xs, np.full_like(xs, zl), s=170, color="#d8c08a" if "Au" in substrate else
                       "#c0c0c0" if "Ag" in substrate else "#d39a6a", edgecolor="white", linewidth=0.8, zorder=0)
        ax.text(hi, -0.9, substrate, ha="right", va="top", fontsize=8, color=INK2)
    else:
        ax.axhline(0, color="#cccccc", lw=1, ls="--", zorder=0)
        ax.text(hi, -0.4, "surface plane (not simulated)", ha="right", va="top", fontsize=7, color=INK2)
    heavy = Z > 1
    txt = f"heavy-atom z range {np.ptp(zz[heavy]):.2f} Å, mean height {zz[heavy].mean():.2f} Å"
    if info.get("e_ads") not in (None, ""):
        try:
            txt += f", E_ads {float(info['e_ads']):.2f} eV"
        except (TypeError, ValueError):
            pass
    ax.set_title(f"side view ({ {'surface': 'MACE on slab', 'gas': 'MACE gas phase', 'mmff': 'MMFF gas phase'}[arm]})",
                 fontsize=9, color=INK)
    ax.text(0.0, -0.08, txt, transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-2.8 if arm == "surface" else -1.0, max(zz.max() + 1.0, 4.5))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("z above top layer (Å)", fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)


def ranking(ax, grp, metric, shown_id, control):
    g = grp.sort_values(metric, ascending=False).head(8)
    y = np.arange(len(g))[::-1]
    if control:
        cols = [BLUE if t == 1 else GRAY for t in g["truth"]]
        handles = [Patch(color=BLUE, label="true structure"), Patch(color=GRAY, label="decoy")]
    else:
        cols = [ORANGE if s == "resolvefusion" else BLUE for s in g["set"]]
        handles = [Patch(color=BLUE, label="paper backbone + R groups")]
        if (g["set"] == "resolvefusion").any():
            handles.append(Patch(color=ORANGE, label="ResolveFusion leader"))
    ax.barh(y, g[metric], height=0.7, color=cols, edgecolor="white", linewidth=0.5)
    labels = [(r["label"] if control and r["truth"] != 1 else r["id"]) for _, r in g.iterrows()]
    import os
    pre = os.path.commonprefix(labels) if len(labels) > 1 else ""
    pre = pre[:pre.rfind(".") + 1] if "." in pre else ""          # strip e.g. "F10-4.drawn."
    labels = [s[len(pre):] for s in labels]
    labels = [s if len(s) <= 26 else s[:25] + "…" for s in labels]
    if pre:
        ax.text(0, 1.0, pre + "…", transform=ax.transAxes, fontsize=7, color=INK2, ha="right", va="bottom")
    ax.set_yticks(y, labels, fontsize=7, color=INK)
    for yy, (_, r) in zip(y, g.iterrows()):
        ax.text(r[metric] + 0.002, yy, f"{r[metric]:.3f}", va="center", fontsize=7, color=INK,
                fontweight="bold" if r["id"] == shown_id else "normal")
    lo = float(g[metric].min()) - 0.03
    ax.set_xlim(max(0, lo), float(g[metric].max()) + 0.03)
    ax.set_xlabel(f"{metric} (Pearson r)", fontsize=8, color=INK2)
    ax.tick_params(axis="x", labelsize=7, colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc"), ax.spines["bottom"].set_color("#cccccc")
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
    ax.set_title(f"top candidates ({len(grp)} scored)", fontsize=9, color=INK)


def card(mol, df, meta, arm, metric, ppa):
    d = df[df["arm"] == arm]
    control = mol in set(d.loc[(d["set"] == "control") & (d["truth"] == 1), "id"])
    if control:
        pool = d[d["parent"] == mol]
    else:
        pool = d[(d["folder"] == mol) & d["set"].isin(["meteorite", "resolvefusion"])]
    if pool.empty:
        print(f"  {mol}: nothing scored in arm {arm}")
        return
    best = best_per_candidate(pool, metric if metric != "r_local" or not control else "r_near")
    best = best.sort_values(metric, ascending=False).reset_index(drop=True)
    best["rank"] = np.arange(1, len(best) + 1)
    shown = best[best["truth"] == 1].iloc[0] if control else best.iloc[0]
    exp, sims, xyz, e, r, tip = render(shown, meta, ppa)
    stored = json.loads(shown["cors"])
    if np.max(np.abs(np.array(r) - np.array(stored))) > 0.02:
        print(f"  warning {mol}: recomputed r {np.round(r, 3)} differs from stored {np.round(stored, 3)} "
              f"(different ppafm grid/GPU?)")
    n = len(exp["cube"])
    dz = exp["zs"] - exp["zs"][0]
    cols = sorted({int(np.argmin(np.abs(dz - t))) for t in (0.0, 0.4, 0.8)})   # frames near +0, +0.4, +0.8 A

    fig = plt.figure(figsize=(2.8 * len(cols) + 8.0, 8.6))
    gs = GridSpec(3, len(cols) + 2, figure=fig, width_ratios=[1] * len(cols) + [0.75, 2.1], wspace=0.06, hspace=0.18,
                  left=0.06, right=0.98, top=0.86, bottom=0.11)
    for j, k in enumerate(cols):
        a0, a1, a2 = (fig.add_subplot(gs[i, j]) for i in range(3))
        a0.imshow(stretch(exp["cube"][k]), cmap="gray")
        a1.imshow(stretch(sims[k]), cmap="gray")
        res = z(exp["cube"][k]) - z(sims[k])
        im = a2.imshow(res, cmap="RdBu_r", vmin=-3, vmax=3)
        a0.set_title(f"Δz = +{dz[k]:.2f} Å" + (" (closest)" if k == 0 else ""), fontsize=9, color=INK)
        a1.text(0.03, 0.04, f"r {r[k]:.2f}", transform=a1.transAxes, fontsize=8, color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.55), ec="none"))
        for ax in (a0, a1, a2):
            ax.set_xticks([]), ax.set_yticks([])
        if j == 0:
            a0.set_ylabel("experiment", fontsize=10, color=INK)
            a1.set_ylabel("simulation", fontsize=10, color=INK)
            a2.set_ylabel("exp − sim (z-scored)", fontsize=10, color=INK)
    cax = fig.add_axes([0.06, 0.06, 0.2, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.set_label("red: experiment brighter than simulation\nblue: experiment dimmer", fontsize=7, color=INK2)

    right = gs[:, -1].subgridspec(3, 1, height_ratios=[1.15, 0.9, 1.25], hspace=0.45)
    ax = fig.add_subplot(right[0])
    ax.imshow(np.asarray(draw(meta.get(shown["id"], {"id": shown["id"], "label": "", "smiles": "C", "substrate": ""}),
                              title=shown["id"])))
    ax.axis("off")
    side_view(fig.add_subplot(right[1]), xyz, e["Z"], arm, meta.get(shown["id"], {}).get("substrate", ""), e["info"])
    ranking(fig.add_subplot(right[2]), best, metric, shown["id"], control)

    if control:
        rk = int(shown["rank"])
        verdict = (f"true structure ranked #{rk} of {len(best)}" + (" — picked out correctly" if rk == 1 else
                   f" — beaten by {best.iloc[0]['label']}") if len(best) > 1 else "no decoys scored yet")
    else:
        gap = float(best.iloc[0][metric] - best.iloc[1][metric]) if len(best) > 1 else np.nan
        verdict = f"best candidate {shown['id']}, lead over #2: {gap:.3f}"
    fig.suptitle(f"{mol}   ·   {verdict}\n{arm} geometry, ranked by {metric} ({shown[metric]:.3f}); "
                 f"{n} experimental frame{'s' if n > 1 else ''}, tip height at closest frame {tip[0]:.1f} Å above the metal",
                 fontsize=11, color=INK, x=0.05, ha="left")
    out = OUT / "figures" / f"card_{mol}_{arm}_{metric}{TAG}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out.relative_to(HERE)}  ({verdict})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mol", nargs="*", help="control ids and/or meteorite folders (default: all)")
    ap.add_argument("--arm", default="surface", choices=["mmff", "gas", "surface"])
    ap.add_argument("--metric", default="r_near", choices=["r_mean", "r_near", "r_local"])
    ap.add_argument("--near", type=int, default=3)
    ap.add_argument("--ppa", type=int, default=10, help="ppafm pixPerAngstrome (use what score.py used)")
    ap.add_argument("--scores", default="scores.csv", help="scores file inside outputs/")
    ap.add_argument("--tag", default="", help="use outputs/scores_<tag>.csv (as written by score.py --tag)")
    a = ap.parse_args()
    if a.tag:
        a.scores = f"scores_{a.tag}.csv"
    df = load(a.near, OUT / a.scores)
    global TAG
    TAG = "" if a.scores == "scores.csv" else "_" + Path(a.scores).stem.replace("scores_", "")
    meta = structure_rows()
    mols = a.mol or (sorted(df.loc[(df["set"] == "control") & (df["truth"] == 1), "id"].unique())
                     + sorted(df.loc[df["set"].isin(["meteorite", "resolvefusion"]), "folder"].unique()))
    for m in mols:
        try:
            card(m, df, meta, a.arm, a.metric, a.ppa)
        except Exception as ex:
            print(f"  {m}: FAILED {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
