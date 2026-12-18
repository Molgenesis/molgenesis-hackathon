"""Figure: real input patches and outputs of the binary substituent detector (data/model_binary.pt).

    python binary_examples.py            # writes outputs/binary_examples.png

Rows: substituents found, bare C-H sites correctly passed, mistakes. Every patch is a real experimental
site on a control molecule (closest frame, z-scored, as the network sees it; dot = ring atom, arrow =
outward bond direction). The output is p(substituent); the decision threshold is the one binary.py fixes
on simulated validation molecules, applied unchanged.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

from exp_eval import PIX, control_rows, experiment_sites
from sites import CENTER_A, STEP_A, WIDTH, normalize, sample_patch
from train import Net

HERE = Path(__file__).resolve().parent
OK, BAD, INK, MUTED, ACCENT = "#1a8a5a", "#d63b3b", "#191919", "#666666", "#f47230"
CLEAN = {"TOAT-Cl-2Br", "TOAT", "PTCDA"}
NAMES = {"halogen": "Br / Cl", "C=O": "C=O", "CH3": "CH3", "H": "H"}


def load_model():
    ck = torch.load(HERE / "data" / "model_binary.pt", weights_only=False)
    net = Net(1, 2)
    net.load_state_dict(ck["state"])
    net.eval()
    return lambda Z: torch.softmax(net(torch.from_numpy(Z)), 1)[:, 1].detach().numpy()


def sim_threshold(score):
    d = np.load(HERE / "data" / "patches_sim.npz")
    va = d["split"] == "val"
    X = normalize(d["X"][va][:, [0]].astype(np.float32))
    y = d["y"][va] != list(d["classes"]).index("H")
    fpr, tpr, thr = roc_curve(y, score(X))
    return float(thr[np.argmax(tpr - fpr)])


def real_sites():
    from answer_card import structure_rows
    meta, rows = structure_rows(), control_rows("scores_hp.csv")
    P, info = [], []
    for mol in sorted(rows):
        try:
            cube, _, sites = experiment_sites(rows[mol], meta)
        except Exception:
            continue
        for lab, xy, o in sites:
            P.append(sample_patch(cube[0], (0, 0), PIX, xy, o, blur_px=0.8)[0][None])
            info.append((mol, lab))
    return normalize(np.stack(P)), info


def pick(idx, n, rng):
    idx = list(idx)
    return list(rng.choice(idx, min(n, len(idx)), replace=False)) if idx else []


def main():
    rng = np.random.default_rng(3)
    score = load_model()
    t = sim_threshold(score)
    X, info = real_sites()
    p = score(X)
    sub = np.array([lab != "H" for _, lab in info])
    clean = np.array([m in CLEAN for m, _ in info])
    pred = p >= t
    print(f"threshold {t:.3f}; {len(p)} real sites")

    rows = [
        ("Substituent found", pick(np.where(sub & pred & clean)[0], 5, rng)),
        ("Bare C-H, correctly passed", pick(np.where(~sub & ~pred & clean)[0], 5, rng)),
        ("Mistakes", pick(np.where(sub & ~pred)[0], 2, rng) + pick(np.where(~sub & pred & ~clean)[0], 3, rng)),
    ]
    ncol = max(len(r[1]) for r in rows)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(1.45 * ncol, 2.2 * len(rows)))
    ring_col = (WIDTH - 1) / 2 - CENTER_A / STEP_A
    for r, (title, ids) in enumerate(rows):
        axs[r, 0].annotate(title, xy=(0, 1.17), xycoords="axes fraction", fontsize=10, color=INK,
                           fontweight="bold", ha="left", va="bottom")
        for c in range(ncol):
            ax = axs[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c >= len(ids):
                continue
            i = ids[c]
            mol, lab = info[i]
            ax.imshow(X[i, 0], cmap="gray", vmin=-3, vmax=3)
            ax.annotate("", xy=(ring_col + 7, (WIDTH - 1) / 2), xytext=(ring_col, (WIDTH - 1) / 2),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1))
            ax.plot(ring_col, (WIDTH - 1) / 2, "o", ms=4, color=ACCENT, mec="white", mew=0.6)
            right = pred[i] == sub[i]
            ax.set_title(f"p = {p[i]:.2f}  {'✓' if right else '✗'}", fontsize=9,
                         color=OK if right else BAD, pad=3)
            ax.set_xlabel(f"{mol}\ntrue: {NAMES.get(lab, lab)}", fontsize=7, color=MUTED, labelpad=3)
    fig.suptitle(f"Binary substituent detector on real HR-AFM sites  (call 'substituent' if p ≥ {t:.2f})",
                 fontsize=10.5, color=INK, y=0.995)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.07, wspace=0.12, hspace=0.75)
    out = HERE / "outputs" / "binary_examples.png"
    fig.savefig(out, dpi=170)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
