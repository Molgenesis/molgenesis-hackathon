"""Train on the team's pilot-config simulator output (several folders), with named families held out as test.

    python scripts/train_pilot.py data/MolGenesis_complex_001 data/MolGenesis_hard_200 --test TOAT H2Pc PTCDA
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from molgenesis.inference.dataset import HRAFMDataset, find_samples, split_by_molecule
from molgenesis.inference.model import UNet
from molgenesis.inference.train import train_epoch, val_f1


def scaffold(sample_dir):
    # complex batches are named <core>_<group>_i<site>, hard sets <core>_<index>: first token is the core
    return Path(sample_dir).name.split("_")[0].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--test", nargs="*", default=["toat", "h2pc", "ptcda"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="results/pilot_unet.pt")
    a = ap.parse_args()
    torch.manual_seed(0)

    samples = [s for r in a.roots for s in find_samples(r)]
    test = [s for s in samples if scaffold(s) in {t.lower() for t in a.test}]
    rest = [s for s in samples if scaffold(s) not in a.test]
    train, val = split_by_molecule(rest, key=scaffold)
    print(f"{len(samples)} samples: train {len(train)}, val {len(val)} "
          f"({sorted({scaffold(s) for s in val})}), test {len(test)}", flush=True)

    model = UNet(np.load(train[0] / "df_exp.npy", mmap_mode="r").shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    tl = DataLoader(HRAFMDataset(train, augment=True), batch_size=a.batch, shuffle=True)
    vl = DataLoader(HRAFMDataset(val), batch_size=1)
    for ep in range(a.epochs):
        loss = train_epoch(model, tl, opt)
        print(f"epoch {ep + 1:3d}  train loss {loss:.4f}  val atom F1 {val_f1(model, vl):.3f}", flush=True)
    Path(a.out).parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), a.out)
    if test:
        print(f"test families {a.test}: atom F1 {val_f1(model, DataLoader(HRAFMDataset(test), batch_size=1)):.3f}")


if __name__ == "__main__":
    main()
