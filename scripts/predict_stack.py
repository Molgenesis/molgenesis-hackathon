"""Run the trained U-Net on a real experimental_v4 stack and plot the predicted atom map.

    python scripts/predict_stack.py data/processed/experimental_v4/stacks/01a_611.npz \
        --model results/pilot_unet.pt

There is no ground truth for a real stack, so this is a visual check, not a score.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from molgenesis.inference.metrics import peaks
from molgenesis.inference.model import UNet

SIM_PITCH_A = 0.18  # batch_config scan step; the network has only seen this pixel size


def stack_to_input(hz, pitch_a, n_z):
    """Closest n_z frames, resampled to the simulator's pixel size and scaled like HRAFMDataset."""
    x = hz[:n_z].astype(np.float32)
    x = ndimage.zoom(x, (1, pitch_a / SIM_PITCH_A, pitch_a / SIM_PITCH_A), order=1)
    x = x / max(float(np.percentile(np.abs(x), 99.5)), 0.3)
    return x[:, :x.shape[1] // 8 * 8, :x.shape[2] // 8 * 8]  # U-Net halves the size three times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stack")
    ap.add_argument("--model", default="results/pilot_unet.pt")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sd = torch.load(a.model, map_location="cpu")
    n_z = next(v.shape[1] for v in sd.values() if v.ndim == 4)  # first conv: (out, in, k, k)
    model = UNet(n_z)
    model.load_state_dict(sd)
    model.eval()

    z = np.load(a.stack)
    sp = z["setpoint"]  # smallest setpoint = closest, as z=0 in the simulator
    want = sp.min() + 0.1 * np.arange(n_z)  # the simulator steps 0.1 A; real stacks space frames unevenly
    order = np.array([np.abs(sp - w).argmin() for w in want])
    x = stack_to_input(z["Hz"][order], float(z["pitch_yx_A"][0]), n_z)
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x)[None]))[0, 0].numpy()
    pk = peaks(p, a.thresh)
    print(f"{Path(a.stack).name}: {len(pk)} atoms found at heights {sp[order]}")

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    ax[0].imshow(x[0], cmap="gray"); ax[0].set_title("closest frame")
    ax[1].imshow(p, cmap="gray"); ax[1].set_title("predicted atom map")
    ax[2].imshow(x[0], cmap="gray"); ax[2].plot(pk[:, 1], pk[:, 0], "r.", ms=7)
    ax[2].set_title(f"{len(pk)} predicted atoms")
    for q in ax:
        q.axis("off")
    out = a.out or f"figures/predict_{Path(a.stack).stem}.png"
    Path(out).parent.mkdir(exist_ok=True)
    plt.tight_layout(); plt.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
