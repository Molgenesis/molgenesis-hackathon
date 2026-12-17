"""Run the raw-image backbone extractor on all test cases and score it against ground truth.

    python julius/attempt2/run_backbone.py                 # all cases
    python julius/attempt2/run_backbone.py --only TOAT PTCDA

Outputs (julius/attempt2/results/):
    <case>.png      raw closest frame | bond map + rings (colour = p) | skeleton
    <case>.json     rings, atoms, bonds, metrics
    summary.md      one row per case
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from backbone import PIX, Params, extract  # noqa: E402
from cases import all_cases  # noqa: E402
from groundtruth import compare_ring_graphs, ground_truth, ring_graph_from_mol  # noqa: E402

OUT = HERE / "results"


def plot(case, res, maps, metrics, out):
    img, A, mask = maps["img"], maps["A"], maps["mask"]
    ext = (0, img.shape[1] * PIX, img.shape[0] * PIX, 0)
    cmap = plt.get_cmap("RdYlGn")
    fig, axs = plt.subplots(1, 3, figsize=(17, 6))
    lo, hi = np.percentile(img, [1, 99.5])
    axs[0].imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    axs[0].contour(mask, levels=[0.5], colors="#00b4ff", linewidths=0.8, extent=ext, origin="upper")
    axs[0].set_title(f"closest frame z={res.zs[0]:.2f} (blue = molecule mask)", fontsize=9)
    for ax in axs[1:]:
        ax.imshow(A, cmap="gray", vmin=-2.5, vmax=2.5, extent=ext)
    for r in res.rings:
        c = cmap(r.p if r.p is not None else 1)
        axs[1].add_patch(Polygon(r.vertices(), closed=True, fc=(*c[:3], 0.35), ec=c, lw=1.5))
        axs[1].text(r.cx, r.cy, f"{r.n}\n{r.p:.2f}", ha="center", va="center", fontsize=6.5)
    for i, j in res.bonds:
        axs[2].plot(*res.atoms[[i, j]].T, "-", color="#ffb000", lw=2)
    if len(res.atoms):
        axs[2].scatter(*res.atoms.T, s=14, c="#ffb000", edgecolors="k", linewidths=0.4, zorder=3)
        x0, y0 = res.atoms.min(0) - 4
        x1, y1 = res.atoms.max(0) + 4
        for ax in axs:
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
    axs[1].set_title(f"bond map, {len(res.rings)} rings (size / p over {res.n_members} members)", fontsize=9)
    m = metrics
    verdict = "EXACT" if m.get("exact") else f"GED {m.get('ged')}"
    axs[2].set_title(f"skeleton {len(res.atoms)} atoms, b={res.b:.2f} Å | truth {m.get('n_true')} rings → {verdict}", fontsize=9)
    fig.suptitle(f"{case.name}  ({len(res.frames)} frame(s))", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="case-name prefixes")
    ap.add_argument("--which", nargs="*", default=["named", "cpt"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    P = Params()
    rows = []
    for case in all_cases(tuple(args.which)):
        if args.only and not any(case.name.startswith(o) for o in args.only):
            continue
        try:
            res, maps = extract(case.scans, P)
        except Exception as e:
            print(f"{case.name:22s} FAILED: {e}")
            rows.append((case.name, "error", str(e)))
            continue
        mol = ground_truth(case.truth)
        metrics = compare_ring_graphs(res.graph(), ring_graph_from_mol(mol)) if mol is not None else {}
        sys_pred = sorted((len(c) for c in nx.connected_components(res.graph())), reverse=True)
        sys_true = sorted((len(c) for c in nx.connected_components(ring_graph_from_mol(mol))), reverse=True) if mol else []
        metrics.update({"systems_pred": sys_pred, "systems_true": sys_true})
        plot(case, res, maps, metrics, OUT / f"{case.name}.png")
        (OUT / f"{case.name}.json").write_text(json.dumps({"case": case.name, "truth": case.truth, **res.to_dict(),
                                                           "metrics": metrics}, indent=1))
        ps = [r.p for r in res.rings]
        print(f"{case.name:22s} frames {len(res.frames)} | rings {metrics.get('n_pred')}/{metrics.get('n_true')} "
              f"systems {sys_pred} vs {sys_true} | b {res.b:.2f} | mean p {np.mean(ps) if ps else 0:.2f} | "
              f"{'EXACT' if metrics.get('exact') else 'GED ' + str(metrics.get('ged'))}" + (f" | {'; '.join(res.flags)}" if res.flags else ""))
        rows.append((case.name, metrics, res))
    lines = ["| case | frames | rings pred/true | fused systems pred vs true | bond length | mean p | exact | GED |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m, res in rows:
        if m == "error":
            lines.append(f"| {name} | error: {res} |||||||")
            continue
        ps = [r.p for r in res.rings]
        lines.append(f"| {name} | {len(res.frames)} | {m.get('n_pred')}/{m.get('n_true')} | {m.get('systems_pred')} vs {m.get('systems_true')} | "
                     f"{res.b:.2f} | {np.mean(ps) if ps else 0:.2f} | {'✓' if m.get('exact') else '✗'} | {m.get('ged')} |")
    if not args.only:
        (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
