"""Train the side-group patch classifier on simulated patches (data/patches_sim.npz).

    python train.py                       # closest frame only (works for single-scan experiments too)
    python train.py --frames 0 2 4        # three heights (0, 0.3, 0.6 A above the closest)

Model: tiny CNN (3 conv blocks, ~40k parameters), class-balanced sampling, augmentation by mirror
(left <-> right of the outward axis; a mirrored site is the same group), +-2 px shifts, gain and noise.
Baseline: ExtraTrees on 7 x 7 pooled patches. Train/val split = the dataset's molecule-grouped split.
Writes data/model_f<frames>.pt and outputs/confusion_sim_f<frames>.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sites import normalize

HERE = Path(__file__).resolve().parent
KEEP = ["H", "halogen", "C=O", "COOH", "OCH3", "OH"]     # classes with enough simulated examples


class Net(nn.Module):
    def __init__(self, c_in, n_out):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(c_in, 16), block(16, 32), block(32, 48))     # 28 -> 14 -> 7 -> 3
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(48 * 9, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.head(self.f(x))


def load(frames):
    d = np.load(HERE / "data" / "patches_sim.npz")
    classes = list(d["classes"])
    keep = np.isin(np.array(classes)[d["y"]], KEEP)
    X = normalize(d["X"][keep][:, frames].astype(np.float32))
    y = np.array([KEEP.index(classes[i]) for i in d["y"][keep]])
    return X, y, d["split"][keep], d["group"][keep]


def augment(xb, rng):
    xb = xb.copy()
    flip = rng.random(len(xb)) < 0.5
    xb[flip] = xb[flip][:, :, ::-1, :]                              # mirror across the outward axis
    for i in range(len(xb)):
        xb[i] = np.roll(xb[i], (rng.integers(-2, 3), rng.integers(-2, 3)), axis=(1, 2))
    xb = xb * rng.uniform(0.8, 1.25, (len(xb), 1, 1, 1)) + rng.normal(0, 0.15, xb.shape)
    return xb.astype(np.float32)


def confusion(y, p, n):
    m = np.zeros((n, n), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def balanced_acc(m):
    with np.errstate(invalid="ignore"):
        rec = np.diag(m) / m.sum(1)
    return float(np.nanmean(rec)), rec


def plot_conf(m, title, path, classes=KEEP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if m[i, j]:
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if rows[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X, y, split, _ = load(a.frames)
    tr, va = split == "train", split == "val"
    n = len(KEEP)
    tag = "".join(map(str, a.frames))

    # ---- baseline: ExtraTrees on pooled patches
    from sklearn.ensemble import ExtraTreesClassifier
    pool = lambda Z: Z[:, :, :28, :28].reshape(len(Z), Z.shape[1], 7, 4, 7, 4).mean((3, 5)).reshape(len(Z), -1)
    et = ExtraTreesClassifier(400, class_weight="balanced", random_state=0, n_jobs=-1).fit(pool(X[tr]), y[tr])
    m_et = confusion(y[va], et.predict(pool(X[va])), n)
    print(f"ExtraTrees  val balanced acc {balanced_acc(m_et)[0]:.3f}")

    # ---- CNN with class-balanced sampling
    net = Net(len(a.frames), n)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * 40)
    w = 1.0 / np.bincount(y[tr], minlength=n)[y[tr]]
    w = w / w.sum()
    idx_tr = np.where(tr)[0]
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xva = torch.from_numpy(X[va])
    for ep in range(a.epochs):
        net.train()
        for _ in range(40):
            b = rng.choice(idx_tr, 128, p=w)
            xb = torch.from_numpy(augment(X[b], rng))
            loss = lossf(net(xb), torch.from_numpy(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(Xva).argmax(1).numpy()
            print(f"epoch {ep + 1:3d}  loss {loss.item():.3f}  val balanced acc {balanced_acc(confusion(y[va], pv, n))[0]:.3f}")
    net.eval()
    with torch.no_grad():
        pv = net(Xva).argmax(1).numpy()
    m = confusion(y[va], pv, n)
    bacc, rec = balanced_acc(m)
    print("CNN per-class recall (val): " + ", ".join(f"{c} {r:.2f}" for c, r in zip(KEEP, rec)))
    torch.save(dict(state=net.state_dict(), frames=a.frames, classes=KEEP), HERE / "data" / f"model_f{tag}.pt")
    plot_conf(m, f"simulated validation molecules (frames {a.frames})\nCNN balanced acc {bacc:.2f}; "
                 f"ExtraTrees {balanced_acc(m_et)[0]:.2f}", HERE / "outputs" / f"confusion_sim_f{tag}.png")
    print(f"saved data/model_f{tag}.pt, outputs/confusion_sim_f{tag}.png")


if __name__ == "__main__":
    main()
