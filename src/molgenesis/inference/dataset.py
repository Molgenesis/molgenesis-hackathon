"""Simulator output (df_exp.npy stack, atomic_disks.npy target) as a PyTorch dataset."""

import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def find_samples(root):
    return sorted(p.parent for p in Path(root).rglob("df_exp.npy"))


def molecule_id(sample_dir):
    # randomised variants of one SMILES (…_v3, …_3) must land on the same side of a split
    return re.sub(r"(_v?\d+)$", "", Path(sample_dir).name)


def split_by_molecule(samples, val_frac=0.2, seed=0):
    ids = sorted({molecule_id(s) for s in samples})
    np.random.default_rng(seed).shuffle(ids)
    val_ids = set(ids[:max(1, round(val_frac * len(ids)))])
    train = [s for s in samples if molecule_id(s) not in val_ids]
    val = [s for s in samples if molecule_id(s) in val_ids]
    return train, val


class HRAFMDataset(Dataset):
    """x: (N_z, H, W) frequency-shift stack scaled by its own 99.5th percentile of |df|
    (sign and the relative contrast between heights are kept); y: (1, H, W) atomic disks."""

    def __init__(self, samples, augment=False):
        self.samples, self.augment = list(samples), augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        d = self.samples[i]
        x = np.load(d / "df_exp.npy").astype(np.float32)
        y = np.load(d / "atomic_disks.npy").astype(np.float32)[None]
        x = x / max(float(np.percentile(np.abs(x), 99.5)), 0.3)  # 0.3 Hz floor, as in the simulator
        if self.augment:  # the physics is rotation/mirror symmetric for a flat molecule
            k, flip = np.random.randint(4), np.random.rand() < 0.5
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (1, 2))
            if flip:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
