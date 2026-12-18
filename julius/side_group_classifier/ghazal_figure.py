"""Figure: Ghazal's side-group classifier, simulated accuracy vs our experimental control sites.

    python ghazal_figure.py          # needs outputs/ghazal_sites.csv (ghazal_eval.py) and outputs/binary_sites.csv (binary.py)

A  rel2 model: her simulated held-out-core accuracy (rel2.json, 6 frames every 0.3 A) vs the same model on real sites.
B  per control molecule, share of bare C-H sites called H: her rel2 vs our binary detector.
C  substituent-vs-H ROC on the 275 experimental sites (halogen, C=O and CH3 count as substituents).
Writes outputs/ghazal_vs_experiment.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#c4c4c4", "#191919", "#666666"
CLEAN = {"TOAT", "TOAT-Cl-2Br", "PTCDA", "H2Pc", "CPT-TS282", "CPT-TS306", "CPT-TS509", "CPT-TS202"}


def clean_axes(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5)


def main():
    g = pd.read_csv(HERE / "outputs" / "ghazal_sites.csv")
    b = pd.read_csv(HERE / "outputs" / "binary_sites.csv")
    sim = json.load(open(HERE / "external_ghazal" / "rel2.json"))["test"]["6 frames every 0.3 A, start at closest"]
    fig = plt.figure(figsize=(12.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.35, 1], wspace=0.42, left=0.05, right=0.98, top=0.82, bottom=0.2)

    # ---- A: simulation vs experiment
    ax = fig.add_subplot(gs[0])
    Hs = g[g.true == "H"]
    C = g[g.true == "CH3"]
    cats = ["H sites\ncalled H", "CH$_3$ sites\ncalled CH$_3$"]
    simv = [sim["per_class"]["H"], sim["per_class"]["CH3"]]
    realv = [(Hs.rel_pred == "H").mean(), (C.rel_pred == "CH3").mean()]
    ns = [len(Hs), len(C)]
    x = np.arange(2)
    ax.bar(x - 0.19, simv, 0.36, color=BLUE, label="simulated, unseen cores")
    ax.bar(x + 0.19, realv, 0.36, color=ORANGE, label="real experiment (our controls)")
    for xi, s, r, n in zip(x, simv, realv, ns):
        ax.text(xi - 0.19, s + 0.02, f"{s:.0%}", ha="center", fontsize=7.5, color=INK)
        ax.text(xi + 0.19, r + 0.02, f"{r:.0%}\nn={n}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, cats, fontsize=8)
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0, 0.5, 1], ["0", "50 %", "100 %"])
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    ax.set_title("A  Her model: simulation vs experiment", fontsize=9, loc="left", color=INK, pad=22)
    clean_axes(ax)

    # ---- B: per molecule
    ax = fig.add_subplot(gs[1])
    rows = []
    for m, gg in g[g.true == "H"].groupby("mol"):
        bb = b[(b.mol == m) & (b.true == "H")]
        rows.append((m, (gg.rel_pred == "H").mean(), (~bb.pred).mean(), len(gg)))
    rows.sort(key=lambda r: -r[1])
    y = np.arange(len(rows))[::-1]
    for yi, (m, gv, bv, n) in zip(y, rows):
        ax.plot([gv, bv], [yi, yi], color=GREY, lw=1.2, zorder=1)
    ax.scatter([r[1] for r in rows], y, s=70, color=ORANGE, edgecolor="white", linewidth=1, zorder=3, label="Ghazal rel2")
    ax.scatter([r[2] for r in rows], y, s=34, color=AQUA, edgecolor="white", linewidth=1, zorder=3, label="ours, binary.py")
    ax.set_yticks(y, [f"{r[0]}  (n={r[3]})" for r in rows], fontsize=7)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1], ["0", "50 %", "100 %"])
    ax.set_xlabel("bare C–H sites correctly called H", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    ax.set_title("B  Per molecule: bare C–H sites called H", fontsize=9, loc="left", color=INK, pad=22)
    clean_axes(ax)

    # ---- C: ROC
    ax = fig.add_subplot(gs[2])
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    for lab, yy, s, col in [("Ghazal agnostic (1 frame)", g.true != "H", 1 - g.agn_pH, BLUE),
                            ("Ghazal rel2 (frames ≤ 1.5 Å)", g.true != "H", 1 - g.rel_pH, ORANGE),
                            ("ours, binary.py", b.true != "H", b.p_substituent, AQUA)]:
        f, t, _ = roc_curve(yy, s)
        ax.plot(f, t, color=col, lw=2, label=f"{lab}  AUC {roc_auc_score(yy, s):.2f}")
    ax.set_xlabel("H sites wrongly flagged", fontsize=8)
    ax.set_ylabel("substituents found (20 sites)", fontsize=8)
    ax.set_aspect("equal")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.set_title("C  Substituent vs H on experiment", fontsize=9, loc="left", color=INK, pad=22)
    clean_axes(ax)

    fig.suptitle("Ghazal's side-group classifier (21,724 simulated training patches) on 275 real control sites",
                 fontsize=10.5, x=0.05, ha="left", y=0.98, color=INK)
    fig.text(0.05, 0.03, "Simulated numbers: rel2.json, test cores, 6 frames every 0.3 Å. Real: sites placed from our pose fits "
             "of the known structures; her classes have no halogen or ring C=O, so those sites enter only panel C.",
             fontsize=7, color=MUTED)
    out = HERE / "outputs" / "ghazal_vs_experiment.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
