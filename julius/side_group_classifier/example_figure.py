"""Figure: example input patches and model outputs for each class.

    python example_figure.py                 # model_f0.pt, 3 simulated + 2 experimental examples per class

Simulated examples are drawn at random from the held-out (validation) molecules; experimental examples at
random from the control molecules' sites (only H, halogen and C=O occur there). Each example shows the
input patch (closest frame, z-scored, as the network sees it; dot = ring atom, bond points right) and the
6 output probabilities (true class in blue). Writes outputs/examples_<model>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from exp_eval import PIX, control_rows, experiment_sites
from sites import CENTER_A, STEP_A, WIDTH, normalize, sample_patch
from train import KEEP, Net, load

HERE = Path(__file__).resolve().parent
BLUE, GREY, OK, BAD, INK, MUTED = "#257de0", "#c4c4c4", "#1a8a5a", "#d63b3b", "#191919", "#666666"
EXP_MOLS = ["TOAT-Cl-2Br", "TOAT", "PTCDA", "H2Pc", "CPT-TS282", "CPT-TS306"]


def experimental_patches(frames, scores):
    from answer_card import structure_rows
    meta, rows = structure_rows(), control_rows(scores)
    X, y, src = [], [], []
    for mol in EXP_MOLS:
        if mol not in rows:
            continue
        cube, zs, sites = experiment_sites(rows[mol], meta)
        ks = [int(np.argmin(np.abs((zs - zs[0]) - 0.15 * f))) for f in frames]
        for lab, xy, o in sites:
            if lab in KEEP:
                X.append(np.stack([sample_patch(cube[k], (0, 0), PIX, xy, o, blur_px=0.8)[0] for k in ks]))
                y.append(KEEP.index(lab))
                src.append(mol)
    return normalize(np.stack(X)), np.array(y), src


def draw(fig, gs_cell, patch, prob, true, label):
    sub = gs_cell.subgridspec(2, 1, height_ratios=[1, 0.62], hspace=0.08)
    ax = fig.add_subplot(sub[0])
    ax.imshow(patch, cmap="gray", vmin=-3, vmax=3)
    ring_col = (WIDTH - 1) / 2 - CENTER_A / STEP_A
    ax.annotate("", xy=(ring_col + 7, (WIDTH - 1) / 2), xytext=(ring_col, (WIDTH - 1) / 2),
                arrowprops=dict(arrowstyle="-|>", color="#f47230", lw=1))
    ax.plot(ring_col, (WIDTH - 1) / 2, "o", ms=3.5, color="#f47230", mec="white", mew=0.6)
    p = int(prob.argmax())
    ok = p == true
    ax.set_title(f"{'✓' if ok else '✗'} {KEEP[p]} {prob[p]:.2f}", fontsize=7.5, color=OK if ok else BAD, pad=2)
    ax.text(0.03, 0.03, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5, color="white",
            bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.55))
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    bx = fig.add_subplot(sub[1])
    bx.bar(range(len(KEEP)), prob, width=0.7, color=[BLUE if i == true else GREY for i in range(len(KEEP))])
    bx.set_ylim(0, 1)
    bx.set_xticks(range(len(KEEP)), ["H", "X", "C=O", "COOH", "OMe", "OH"], fontsize=5, rotation=90)
    bx.set_yticks([])
    bx.tick_params(length=0, pad=1)
    for s in ["top", "right", "left"]:
        bx.spines[s].set_visible(False)
    bx.spines["bottom"].set_color(GREY)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_f0.pt")
    ap.add_argument("--scores", default="scores_hp.csv")
    ap.add_argument("--n-sim", type=int, default=3)
    ap.add_argument("--n-exp", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ck = torch.load(HERE / "data" / a.model, weights_only=False)
    frames = ck["frames"]
    net = Net(len(frames), len(KEEP))
    net.load_state_dict(ck["state"])
    net.eval()
    rng = np.random.default_rng(a.seed)
    predict = lambda Z: torch.softmax(net(torch.from_numpy(Z)), 1).detach().numpy()

    X, y, split, group = load(frames)
    va = np.where(split == "val")[0]
    Xe, ye, src = experimental_patches(frames, a.scores)

    ncol = a.n_sim + a.n_exp
    fig = plt.figure(figsize=(1.25 * ncol + 1.1, 1.95 * len(KEEP) + 0.9))
    gs = fig.add_gridspec(len(KEEP), ncol + 1, width_ratios=[0.75] + [1] * a.n_sim + [1] * a.n_exp,
                          left=0.01, right=0.99, top=1 - 0.75 / fig.get_figheight(), bottom=0.02,
                          wspace=0.18, hspace=0.32)
    for c, cls in enumerate(KEEP):
        lab = fig.add_subplot(gs[c, 0])
        lab.axis("off")
        lab.text(0.95, 0.6, cls, ha="right", va="center", fontsize=10, weight="bold", color=INK)
        pool = va[y[va] == c]
        pick = rng.choice(pool, min(a.n_sim, len(pool)), replace=False)
        pr = predict(X[pick])
        for j, (i, q) in enumerate(zip(pick, pr)):
            draw(fig, gs[c, 1 + j], X[i, 0], q, c, f"sim · {group[i]}"[:20])
        epool = np.where(ye == c)[0]
        if len(epool) == 0:
            ax = fig.add_subplot(gs[c, 1 + a.n_sim:])
            ax.axis("off")
            ax.text(0.5, 0.6, "no experimental\nexample", ha="center", va="center", fontsize=7.5, color=MUTED)
            continue
        epick = rng.choice(epool, min(a.n_exp, len(epool)), replace=False)
        pr = predict(Xe[epick])
        for j, (i, q) in enumerate(zip(epick, pr)):
            draw(fig, gs[c, 1 + a.n_sim + j], Xe[i, 0], q, c, f"exp · {src[i]}")
    top = 1 - 0.32 / fig.get_figheight()
    x_sim = (0.75 + a.n_sim / 2) / (ncol + 0.75)
    x_exp = (0.75 + a.n_sim + a.n_exp / 2) / (ncol + 0.75)
    fig.text(x_sim, top, "simulated (held-out molecules)", ha="center", fontsize=9, color=INK)
    fig.text(x_exp, top, "experimental controls", ha="center", fontsize=9, color=INK)
    fig.text(0.01, 1 - 0.08 / fig.get_figheight(), f"Input: 5 × 5 Å patch (closest frame, z-scored); "
             f"orange = ring atom → bond.  Output: class probabilities, true class blue.  ({a.model})",
             fontsize=6.5, color=MUTED, va="top")
    out = HERE / "outputs" / f"examples_{Path(a.model).stem}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
