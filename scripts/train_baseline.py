"""Train the baseline stack -> atomic-disk U-Net on simulator output.

    python scripts/train_baseline.py data/benchmark --epochs 30

Samples are every folder under ROOT holding df_exp.npy and atomic_disks.npy. The validation
set is whole molecules held out (variants of a SMILES never straddle the split).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from molgenesis.inference.dataset import HRAFMDataset, find_samples, molecule_id, split_by_molecule
from molgenesis.inference.model import UNet
from molgenesis.inference.train import train_epoch, val_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="results/baseline_unet.pt")
    a = ap.parse_args()
    torch.manual_seed(0)

    samples = find_samples(a.root)
    if not samples:
        raise SystemExit(f"no df_exp.npy under {a.root}")
    train, val = split_by_molecule(samples)
    print(f"{len(samples)} samples, {len({molecule_id(s) for s in samples})} molecules; "
          f"train {len(train)}, val {len(val)} (val molecules: {sorted({molecule_id(s) for s in val})})")
    if not train:
        raise SystemExit("need at least 2 distinct molecules to hold one out")

    n_z = np.load(train[0] / "df_exp.npy", mmap_mode="r").shape[0]
    model = UNet(n_z)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    tl = DataLoader(HRAFMDataset(train, augment=True), batch_size=a.batch, shuffle=True)
    vl = DataLoader(HRAFMDataset(val), batch_size=1)

    for ep in range(a.epochs):
        loss = train_epoch(model, tl, opt)
        print(f"epoch {ep + 1:3d}  train loss {loss:.4f}  val atom F1 {val_f1(model, vl):.3f}")

    Path(a.out).parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
