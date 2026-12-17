"""Binary substituent detector: is anything other than H attached at this ring site?

    python binary.py

Same patches, network and augmentation as train.py, but 2 classes: H vs any substituent (all 8 non-H
groups pooled, so CH3 sites now count too). Threshold-free evaluation (ROC AUC) on the simulated
validation molecules and on every experimental control site, against two baselines:
  * always-H: accuracy = share of H sites, AUC 0.5
  * brightness rule (no ML): mean of the z-scored patch in a 1.3 x 1.3 A box where the substituent sits.
The decision threshold is fixed on simulated validation (best balanced accuracy) and then applied to the
experiment unchanged. Writes data/model_binary.pt, outputs/binary_sites.csv, outputs/binary_roc.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

from exp_eval import PIX, control_rows, experiment_sites
from sites import normalize, sample_patch
from train import Net, augment

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"


def brightness(Z):
    """Mean z-scored signal in a 7 x 7 px box at the patch centre (1.35 A outward of the ring atom)."""
    c = Z.shape[-1] // 2
    return Z[:, 0, c - 3:c + 4, c - 3:c + 4].mean((1, 2))


def bootstrap_auc(y, s, groups, n=2000, seed=0):
    """95 % CI resampling whole molecules (sites of one molecule are not independent)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    out = []
    for _ in range(n):
        idx = np.concatenate([np.where(groups == g)[0] for g in rng.choice(ug, len(ug))])
        if 0 < y[idx].sum() < len(idx):
            out.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(out, [2.5, 97.5])


def rates(y, pred):
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    return dict(recall=tp / max(1, y.sum()), false_alarm=fp / max(1, (~y).sum()),
                precision=tp / max(1, tp + fp), acc=float((pred == y).mean()), tp=tp, fp=fp)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = np.load(HERE / "data" / "patches_sim.npz")
    X = normalize(d["X"][:, [0]].astype(np.float32))
    y = d["y"] != list(d["classes"]).index("H")
    split, group = d["split"], d["group"]
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    print(f"simulated: train {len(tr)} sites ({y[tr].sum()} substituents), val {len(va)} ({y[va].sum()})")

    net = Net(1, 2)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    epochs = 30
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * 40)
    w = np.where(y[tr], 0.5 / y[tr].sum(), 0.5 / (~y[tr]).sum())
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        for _ in range(40):
            b = rng.choice(tr, 128, p=w)
            loss = lossf(net(torch.from_numpy(augment(X[b], rng))), torch.from_numpy(y[b].astype(np.int64)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    score = lambda Z: torch.softmax(net(torch.from_numpy(Z)), 1)[:, 1].detach().numpy()
    torch.save(dict(state=net.state_dict(), frames=[0], classes=["H", "substituent"]), HERE / "data" / "model_binary.pt")

    s_va, b_va = score(X[va]), brightness(X[va])
    fpr, tpr, thr = roc_curve(y[va], s_va)
    t_cnn = float(thr[np.argmax(tpr - fpr)])
    fpr_b, tpr_b, thr_b = roc_curve(y[va], b_va)
    t_bri = float(thr_b[np.argmax(tpr_b - fpr_b)])

    # ---- experiment
    from answer_card import structure_rows
    meta, rows = structure_rows(), control_rows("scores_hp.csv")
    P, ye, mols, out = [], [], [], []
    for mol in sorted(rows):
        try:
            cube, _, sites = experiment_sites(rows[mol], meta)
        except Exception as ex:
            print(f"{mol}: skipped ({type(ex).__name__})")
            continue
        for lab, xy, o in sites:
            P.append(sample_patch(cube[0], (0, 0), PIX, xy, o, blur_px=0.8)[0][None])
            ye.append(lab != "H")
            mols.append(mol)
            out.append(dict(mol=mol, true=lab, x=round(xy[0], 2), y=round(xy[1], 2)))
    Xe, ye, mols = normalize(np.stack(P)), np.array(ye), np.array(mols)
    s_ex, b_ex = score(Xe), brightness(Xe)
    for r, s, b in zip(out, s_ex, b_ex):
        r.update(p_substituent=round(float(s), 3), brightness=round(float(b), 3), pred=bool(s >= t_cnn))
    with open(HERE / "outputs" / "binary_sites.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)

    res = {}
    for name, yy, sc, bb, g in [("simulated val", y[va], s_va, b_va, group[va]), ("experiment", ye, s_ex, b_ex, mols)]:
        res[name] = (yy, sc, bb)
        print(f"\n== {name}: {len(yy)} sites, {yy.sum()} substituents, always-H accuracy {1 - yy.mean():.3f}")
        for lab, s, t in [("CNN", sc, t_cnn), ("brightness", bb, t_bri)]:
            lo, hi = bootstrap_auc(yy, s, g)
            r = rates(yy, s >= t)
            print(f"  {lab:10s} AUC {roc_auc_score(yy, s):.3f} [{lo:.2f}-{hi:.2f}]  at sim threshold: recall "
                  f"{r['tp']}/{yy.sum()}, false alarms {r['fp']}/{(~yy).sum()} ({r['false_alarm']:.2f}), "
                  f"precision {r['precision']:.2f}, accuracy {r['acc']:.3f}")
    print("\nexperiment per molecule (CNN at sim threshold): recall | false alarms")
    for m in np.unique(mols):
        k = mols == m
        r = rates(ye[k], s_ex[k] >= t_cnn)
        print(f"  {m:12s} {r['tp']}/{ye[k].sum()} | {r['fp']}/{(~ye[k]).sum()}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.2))
    for ax, (name, (yy, sc, bb)) in zip(axs, res.items()):
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
        for lab, s, col in [("CNN", sc, BLUE), ("brightness rule", bb, ORANGE)]:
            f_, t_, _ = roc_curve(yy, s)
            ax.plot(f_, t_, color=col, lw=2, label=f"{lab}  AUC {roc_auc_score(yy, s):.2f}")
        ax.set_title(f"{name}: {yy.sum()} substituent / {(~yy).sum()} H sites", fontsize=9, color=INK)
        ax.set_xlabel("false-alarm rate (H called substituent)", fontsize=8)
        ax.set_ylabel("recall (substituents found)", fontsize=8)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "binary_roc.png", dpi=150)
    print("\nsaved data/model_binary.pt, outputs/binary_sites.csv, outputs/binary_roc.png")


if __name__ == "__main__":
    main()
