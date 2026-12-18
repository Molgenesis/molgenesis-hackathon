"""Figures for the binary detector trained on Samuel's data (run train_binary_samuel.py first).

    python make_figures.py

Writes
  outputs/examples_sim.png   input patch -> p(substituent) on Samuel's simulated val set (held-out cores), seed-0 model
  outputs/data_split.png     how many examples in simulated train, simulated val and the experimental test set
  outputs/roc_sim_vs_exp.png ROC on simulated val and on the real control sites (3-seed mean vs brightness rule)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve

import train_binary_samuel as T  # sets up sys.path to ../side_group_classifier
from binary import bootstrap_auc, brightness
from sites import CENTER_A, STEP_A, WIDTH
from train import Net

HERE = T.HERE
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
INK, MUTED, GRID, OK, BAD = "#191919", "#666666", "#d9d9d9", "#1a8a5a", "#d63b3b"
NAMES = {"CH2CH3": "ethyl", "halogen": "halogen"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def rows_for(tags):
    out = []
    for t in tags:
        out += list(csv.DictReader(open(HERE / "data" / f"{t}.csv", encoding="utf-8")))
    return out


def load_net(seed):
    ck = torch.load(HERE / "data" / f"model_seed{seed}.pt", weights_only=False)
    net = Net(1, 2)
    net.load_state_dict(ck["state"])
    net.eval()
    return T.scorer(net)


# ---------------------------------------------------------------- 1. input-output examples
def examples(Xva, yva, lab_va, rows_va, s0, t0):
    rng = np.random.default_rng(1)
    p = s0(Xva)
    pred = p >= t0
    classes = ["CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "halogen", "C=O"]
    row1 = [int(rng.choice(np.where((lab_va == c) & pred)[0])) for c in classes[:5]]
    row2 = [int(rng.choice(np.where((lab_va == c) & pred)[0])) for c in classes[5:]] + \
           [int(rng.choice(np.where((lab_va == "H") & ~pred)[0]))]
    miss = list(rng.choice(np.where(yva & ~pred)[0], 3, replace=False))
    fa = list(rng.choice(np.where(~yva & pred)[0], 2, replace=False))
    grid = [("Correct calls (9 group types + a bare C-H)", row1), ("", row2), ("Mistakes", miss + fa)]
    fig, axs = plt.subplots(3, 5, figsize=(7.6, 7.0))
    ring_col = (WIDTH - 1) / 2 - CENTER_A / STEP_A
    for r, (title, ids) in enumerate(grid):
        if title:
            axs[r, 0].annotate(title, xy=(0, 1.2), xycoords="axes fraction", fontsize=10.5, color=INK,
                               fontweight="bold", ha="left", va="bottom")
        for c, i in enumerate(ids):
            ax = axs[r, c]
            ax.imshow(Xva[i, 0], cmap="gray", vmin=-3, vmax=3)
            ax.annotate("", xy=(ring_col + 7, (WIDTH - 1) / 2), xytext=(ring_col, (WIDTH - 1) / 2),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
            ax.plot(ring_col, (WIDTH - 1) / 2, "o", ms=4, color=ORANGE, mec="white", mew=0.6)
            right = pred[i] == yva[i]
            ax.set_title(f"p = {p[i]:.2f}  {'✓' if right else '✗'}", fontsize=9, color=OK if right else BAD, pad=3)
            lab = lab_va[i]
            ax.set_xlabel(f"true: {NAMES.get(lab, lab)}\n{rows_va[i]['core']}", fontsize=7, color=MUTED, labelpad=3)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle(f"Simulated validation sites (unseen cores): input patch → p(substituent),  call if p ≥ {t0:.2f}",
                 fontsize=10, color=INK, y=0.995)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.07, wspace=0.12, hspace=0.75)
    fig.savefig(HERE / "outputs" / "examples_sim.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- 2. data diagram
def data_split(sets):
    fig, ax = plt.subplots(figsize=(9.6, 3.5))
    ax.set_xlim(0, 100), ax.set_ylim(0, 36)
    ax.axis("off")
    w, h, y0, gap = 28.5, 27, 3, 5.25
    roles = ["trains the network", "fixes the decision threshold", "final test, never seen"]
    for k, ((title, sub, n, n_sub, n_mol, n_core, kind), role) in enumerate(zip(sets, roles)):
        x = 1 + k * (w + gap)
        exp = kind == "exp"
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc="#f6f6f6" if not exp else "#eef5fd", ec=GRID if not exp else BLUE, lw=1.2))
        ax.text(x + 1.6, y0 + h - 3.2, title, fontsize=11, fontweight="bold", color=INK, va="center")
        ax.text(x + 1.6, y0 + h - 6.6, sub, fontsize=8, color=MUTED, va="center")
        ax.text(x + 1.6, y0 + h - 12.4, f"{n:,}", fontsize=22, fontweight="bold", color=INK, va="center")
        ax.text(x + 1.6 + 2.15 * len(f"{n:,}") + 0.8, y0 + h - 12.9, "sites", fontsize=9, color=MUTED, va="center")
        # proportion bar: substituent vs H
        bx, by, bw, bh = x + 1.6, y0 + 8.6, w - 3.2, 2.4
        f = n_sub / n
        ax.add_patch(FancyBboxPatch((bx, by), bw * f - 0.2, bh, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=BLUE, ec="none"))
        ax.add_patch(FancyBboxPatch((bx + bw * f + 0.2, by), bw * (1 - f) - 0.2, bh,
                                    boxstyle="round,pad=0,rounding_size=0.5", fc=GRID, ec="none"))
        ax.text(bx, by - 1.7, f"{n_sub:,} substituent ({100 * f:.0f} %)", fontsize=7.5, color=INK, va="center")
        ax.text(bx + bw, by - 1.7, f"{n - n_sub:,} H", fontsize=7.5, color=MUTED, va="center", ha="right")
        mol = f"{n_mol} molecules" + (f", {n_core} cores" if n_core else "")
        ax.text(x + 1.6, y0 + 2.6, mol, fontsize=8, color=MUTED, va="center")
        ax.text(x + w / 2, y0 + h + 2.3, role, fontsize=8.5, color=INK, ha="center", va="center", style="italic")
        if k < 2:
            ax.add_patch(FancyArrowPatch((x + w + 0.6, y0 + h / 2), (x + w + gap - 0.6, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(HERE / "outputs" / "data_split.png", dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- 3. ROC
def roc(panels):
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.4))
    for ax, (title, y, s_cnn, s_bri, groups) in zip(axs, panels):
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        for name, s, col in [("CNN", s_cnn, BLUE), ("brightness rule", s_bri, ORANGE)]:
            f_, t_, _ = roc_curve(y, s)
            lo, hi = bootstrap_auc(y, s, groups)
            auc = roc_auc_score(y, s)
            fmt = ".3f" if auc > 0.99 else ".2f"
            ax.plot(f_, t_, color=col, lw=2, label=f"{name}   AUC {auc:{fmt}}  [{lo:{fmt}}–{hi:{fmt}}]")
        ax.set_title(f"{title}\n{int(y.sum()):,} substituent / {int((~y).sum()):,} H sites", fontsize=9.5, color=INK)
        ax.set_xlabel("false-alarm rate (H called substituent)", fontsize=8.5)
        ax.set_ylabel("recall (substituents found)", fontsize=8.5)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        ax.set_aspect("equal")
        ax.set_xlim(-0.01, 1.01), ax.set_ylim(-0.01, 1.01)
        ax.tick_params(labelsize=7.5)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.text(0.5, 0.01, "CNN = mean of 3 seeds trained on Samuel's simulated data. Brackets: 95 % CI, molecule bootstrap.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(HERE / "outputs" / "roc_sim_vs_exp.png", dpi=170)
    plt.close(fig)


def main():
    rows_tr, rows_va = rows_for(["train", "train_relief"]), rows_for(["val", "val_relief"])
    Xva, yva, gva, _ = T.load_samuel(["val", "val_relief"])
    lab_va = np.array([r["label"] for r in rows_va])
    scorers = [load_net(s) for s in T.SEEDS]
    t0 = T.threshold(yva, scorers[0](Xva))
    print("examples"); examples(Xva, yva, lab_va, rows_va, scorers[0], t0)

    print("cutting real patches")
    Xe, ye, me, _ = T.real_sites()

    def summary(rows):
        y = np.array([r["label"] != "H" for r in rows])
        return len(rows), int(y.sum()), len({r["mol_id"] for r in rows}), len({r["core"] for r in rows})
    sets = [("Simulated train", "Samuel's afm-site-controls", *summary(rows_tr), "sim"),
            ("Simulated validation", "same simulator, unseen cores", *summary(rows_va), "sim"),
            ("Experimental test", "real HR-AFM control molecules", len(ye), int(ye.sum()), len(np.unique(me)), 0, "exp")]
    print("diagram"); data_split(sets)

    print("roc")
    roc([("Simulated validation (unseen cores)", yva, np.mean([s(Xva) for s in scorers], 0), brightness(Xva), gva),
         ("Experimental control sites", ye, np.mean([s(Xe) for s in scorers], 0), brightness(Xe), me)])
    print("saved outputs/examples_sim.png, outputs/data_split.png, outputs/roc_sim_vs_exp.png")


if __name__ == "__main__":
    main()
