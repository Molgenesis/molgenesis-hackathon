import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from molgenesis.inference.dataset import HRAFMDataset, molecule_id, split_by_molecule
from molgenesis.inference.metrics import peak_f1
from molgenesis.inference.model import UNet


def _fake_sample(path, rng, n_z=4, size=48):
    path.mkdir(parents=True)
    pts = rng.integers(8, size - 8, (5, 2))
    disks = np.zeros((size, size), np.float32)
    disks[pts[:, 0], pts[:, 1]] = 1
    disks = ndimage.gaussian_filter(disks, 1.5)
    disks /= disks.max()
    stack = np.stack([ndimage.gaussian_filter(disks, 1 + k) * (3 - k) for k in range(n_z)])
    np.save(path / "df_exp.npy", (stack + 0.05 * rng.standard_normal(stack.shape)).astype(np.float32))
    np.save(path / "atomic_disks.npy", disks)


def test_split_keeps_variants_together(tmp_path):
    rng = np.random.default_rng(0)
    dirs = []
    for m in range(5):
        for v in range(3):
            d = tmp_path / f"mol{m}_v{v}"
            _fake_sample(d, rng)
            dirs.append(d)
    train, val = split_by_molecule(dirs, 0.4)
    assert {molecule_id(s) for s in train}.isdisjoint({molecule_id(s) for s in val})
    assert len(train) + len(val) == 15


def test_unet_learns_and_scores(tmp_path):
    rng = np.random.default_rng(1)
    dirs = []
    for m in range(6):
        d = tmp_path / f"m{m}"
        _fake_sample(d, rng)
        dirs.append(d)
    np.random.seed(0)  # HRAFMDataset augments with the global numpy RNG
    ds = HRAFMDataset(dirs, augment=True)
    x = torch.stack([ds[i][0] for i in range(6)])
    y = torch.stack([ds[i][1] for i in range(6)])
    torch.manual_seed(0)
    model = UNet(4, base=8, depth=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = F.binary_cross_entropy_with_logits(model(x), y, weight=1 + 9 * y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        f1 = np.mean([peak_f1(torch.sigmoid(model(x[i:i + 1]))[0, 0].numpy(), y[i, 0].numpy())[2]
                      for i in range(6)])
    assert f1 > 0.7     # fits the training atoms; says the plumbing works, not that it generalises
    assert model(x[:1, :, :45, :47]).shape == (1, 1, 45, 47)   # sizes not divisible by 2**depth
    assert peak_f1(y[0, 0].numpy(), y[0, 0].numpy())[2] == 1.0
    assert peak_f1(np.zeros((48, 48)), y[0, 0].numpy())[2] == 0.0
