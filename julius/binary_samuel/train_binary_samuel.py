"""Retrain the binary substituent detector (H vs anything else) on Samuel's afm-site-controls patches.

    python train_binary_samuel.py            # 3 seeds, ~1 min each on CPU

Identical recipe to ../side_group_classifier/binary.py (same Net, augmentation, 1,200 class-balanced steps,
closest frame only, per-patch z-score). Only the training data changes:
  * train: Samuel's train + train_relief (5,060 site views, 296 molecules, split by core)
  * threshold: picked on Samuel's val + val_relief (1,232 views, other cores), then frozen
Test: the same 275 real control sites as binary.py, with molecule-bootstrap 95 % CIs, compared with the
original model (../side_group_classifier/data/model_binary.pt) evaluated on exactly the same patches.

Data: data/{train,train_relief,val,val_relief}.{npz,csv}, smudged from Git LFS on origin/samuel/afm-site-controls.
Writes outputs/results.md, outputs/real_sites.csv, outputs/roc.png, outputs/orientation_check.png, data/model_seed*.pt.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
SG = HERE.parent / "side_group_classifier"
sys.path.insert(0, str(SG))

from binary import bootstrap_auc, brightness  # noqa: E402
from exp_eval import PIX, control_rows, experiment_sites  # noqa: E402  (also puts structural_relaxation on sys.path)
from sites import normalize, sample_patch  # noqa: E402
from train import Net, augment  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#1a8a5a", "#c4c4c4", "#191919"
SEEDS = (0, 1, 2)
LAYER = 0  # Samuel's closest height (6.8 A above the LJ envelope)


def load_samuel(tags):
    X, y, mols = [], [], []
    for t in tags:
        rows = list(csv.DictReader(open(HERE / "data" / f"{t}.csv", encoding="utf-8")))
        with np.load(HERE / "data" / f"{t}.npz") as d:
            assert d["sample_id"].tolist() == [r["sample_id"] for r in rows]
            X.append(d["noisy_hz"][:, [LAYER]].astype(np.float32))
        y += [r["label"] != "H" for r in rows]
        mols += [r["mol_id"] for r in rows]
    return normalize(np.concatenate(X)), np.array(y), np.array(mols), None


def load_julius_val():
    d = np.load(SG / "data" / "patches_sim.npz")
    va = d["split"] == "val"
    y = d["y"][va] != list(d["classes"]).index("H")
    return normalize(d["X"][va][:, [0]].astype(np.float32)), y, d["group"][va]


def real_sites():
    from answer_card import structure_rows
    meta, rows = structure_rows(), control_rows("scores_hp.csv")
    P, out = [], []
    for mol in sorted(rows):
        try:
            cube, _, sites = experiment_sites(rows[mol], meta)
        except Exception as ex:
            print(f"  {mol}: skipped ({type(ex).__name__})")
            continue
        for lab, xy, o in sites:
            P.append(sample_patch(cube[0], (0, 0), PIX, xy, o, blur_px=0.8)[0][None])
            out.append(dict(mol=mol, true=lab, x=round(xy[0], 2), y=round(xy[1], 2)))
    y = np.array([r["true"] != "H" for r in out])
    return normalize(np.stack(P)), y, np.array([r["mol"] for r in out]), out


def orientation_check(Xs, ys, Xj, yj):
    """Mean (substituent - H) patch in both datasets: the bright/dark structure must sit on the same side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = Xs[ys, 0].mean(0) - Xs[~ys, 0].mean(0)
    dj = Xj[yj, 0].mean(0) - Xj[~yj, 0].mean(0)
    r = float(np.corrcoef(ds.ravel(), dj.ravel())[0, 1])
    r_flip = float(np.corrcoef(ds.ravel(), dj[:, ::-1].ravel())[0, 1])
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.9))
    for ax, im, t in zip(axs, [dj, ds], ["original data", "Samuel's data"]):
        v = np.abs(im).max()
        ax.imshow(im, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_title(f"{t}\nmean(substituent) - mean(H)", fontsize=8, color=INK)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"patch orientation check: r = {r:.2f} (outward-flipped: {r_flip:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "orientation_check.png", dpi=150)
    plt.close(fig)
    return r, r_flip


def train(X, y, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(1, 2)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    epochs = 30
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * 40)
    w = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for _ in range(epochs * 40):
        net.train()
        b = rng.choice(len(X), 128, p=w)
        loss = lossf(net(torch.from_numpy(augment(X[b], rng))), torch.from_numpy(y[b].astype(np.int64)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return net


def scorer(net):
    @torch.no_grad()
    def f(Z):
        return np.concatenate([torch.softmax(net(torch.from_numpy(Z[i:i + 2048])), 1)[:, 1].numpy()
                               for i in range(0, len(Z), 2048)])
    return f


def threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def rates(y, pred):
    return int((pred & y).sum()), int(y.sum()), int((pred & ~y).sum()), int((~y).sum())


def main():
    print("loading data")
    Xtr, ytr, _, _ = load_samuel(["train", "train_relief"])
    Xva, yva, gva, _ = load_samuel(["val", "val_relief"])
    Xjv, yjv, gjv = load_julius_val()
    print(f"  Samuel train {len(ytr)} ({ytr.sum()} substituents), val {len(yva)} ({yva.sum()})")
    r, r_flip = orientation_check(Xtr, ytr, Xjv, yjv)
    print(f"  orientation check: r = {r:.2f}, flipped {r_flip:.2f}")
    print("cutting real control patches")
    Xe, ye, me, rows = real_sites()
    print(f"  {len(ye)} real sites, {ye.sum()} substituents, {len(np.unique(me))} molecules")

    # original model, same patches
    ck = torch.load(SG / "data" / "model_binary.pt", weights_only=False)
    old = Net(1, 2)
    old.load_state_dict(ck["state"])
    old.eval()
    so = scorer(old)
    models = {"original (4,536 patches)": (so, threshold(yjv, so(Xjv)))}

    import time
    new_scores = []
    for seed in SEEDS:
        t0 = time.time()
        net = train(Xtr, ytr, seed)
        torch.save(dict(state=net.state_dict(), frames=[LAYER], classes=["H", "substituent"], seed=seed,
                        data="samuel/afm-site-controls train+train_relief"), HERE / "data" / f"model_seed{seed}.pt")
        s = scorer(net)
        models[f"Samuel data, seed {seed}"] = (s, threshold(yva, s(Xva)))
        new_scores.append(s(Xe))
        print(f"  seed {seed}: trained in {time.time() - t0:.0f} s")

    # evaluation table
    lines = ["| model | AUC Samuel val (sim) | AUC original val (sim) | AUC real, 275 sites [95 % CI] | real: found / false alarms at frozen threshold |",
             "|---|---|---|---|---|"]
    real = {}
    for name, (s, t) in models.items():
        pe = s(Xe)
        real[name] = pe
        lo, hi = bootstrap_auc(ye, pe, me)
        tp, P, fp, N = rates(ye, pe >= t)
        lines.append(f"| {name} | {roc_auc_score(yva, s(Xva)):.3f} | {roc_auc_score(yjv, s(Xjv)):.3f} | "
                     f"**{roc_auc_score(ye, pe):.3f}** [{lo:.2f}-{hi:.2f}] | {tp}/{P} found, {fp}/{N} false alarms |")
    ens = np.mean(new_scores, 0)
    lo, hi = bootstrap_auc(ye, ens, me)
    lines.append(f"| Samuel data, mean of 3 seeds | | | **{roc_auc_score(ye, ens):.3f}** [{lo:.2f}-{hi:.2f}] | |")
    lo, hi = bootstrap_auc(ye, brightness(Xe), me)
    lines.append(f"| brightness rule (no ML) | {roc_auc_score(yva, brightness(Xva)):.3f} | {roc_auc_score(yjv, brightness(Xjv)):.3f} | "
                 f"{roc_auc_score(ye, brightness(Xe)):.3f} [{lo:.2f}-{hi:.2f}] | |")

    # per molecule, original vs seed-0 new model at their frozen thresholds
    (so_, to_), (sn_, tn_) = models["original (4,536 patches)"], models["Samuel data, seed 0"]
    po, pn = so_(Xe) >= to_, sn_(Xe) >= tn_
    mol_lines = ["| molecule | substituents | original: found / false alarms | Samuel data (seed 0): found / false alarms |",
                 "|---|---|---|---|"]
    for m in np.unique(me):
        k = me == m
        a, b = rates(ye[k], po[k]), rates(ye[k], pn[k])
        subs = ", ".join(sorted({r_["true"] for r_, kk in zip(rows, k) if kk and r_["true"] != "H"})) or "-"
        mol_lines.append(f"| {m} | {subs} | {a[0]}/{a[1]} \u00b7 {a[2]}/{a[3]} | {b[0]}/{b[1]} \u00b7 {b[2]}/{b[3]} |")

    for r_, p_old, p_new in zip(rows, real["original (4,536 patches)"], ens):
        r_.update(p_original=round(float(p_old), 3), p_samuel_mean3=round(float(p_new), 3))
    with open(HERE / "outputs" / "real_sites.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    for name, p, col in [("original data", real["original (4,536 patches)"], BLUE),
                         ("Samuel's data (3-seed mean)", ens, GREEN), ("brightness rule", brightness(Xe), ORANGE)]:
        f_, t_, _ = roc_curve(ye, p)
        ax.plot(f_, t_, color=col, lw=2, label=f"{name}  AUC {roc_auc_score(ye, p):.2f}")
    ax.set_title(f"Real control sites: {ye.sum()} substituent / {(~ye).sum()} H", fontsize=9, color=INK)
    ax.set_xlabel("false-alarm rate (H called substituent)", fontsize=8)
    ax.set_ylabel("recall (substituents found)", fontsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "roc.png", dpi=150)

    md = ["# Binary substituent detector retrained on Samuel's data", "",
          "Generated by `train_binary_samuel.py`. Same network and recipe as `../side_group_classifier/binary.py`; "
          "only the training data differs. Thresholds are frozen on each model's own simulated validation set. "
          "CIs: 2,000 bootstrap resamples of molecules.", "",
          f"Data: Samuel train {len(ytr)} views ({ytr.sum()} substituents), val {len(yva)} ({yva.sum()}); "
          f"real test {len(ye)} sites ({ye.sum()} substituents, {len(np.unique(me))} molecules). "
          f"Patch orientation check (mean substituent - H patch, original vs Samuel): r = {r:.2f} (flipped {r_flip:.2f}).",
          "", "## Results", ""] + lines + ["", "## Per molecule (real)", ""] + mol_lines
    (HERE / "outputs" / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n".join(mol_lines))


if __name__ == "__main__":
    main()
