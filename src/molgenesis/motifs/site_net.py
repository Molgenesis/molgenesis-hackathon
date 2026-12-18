"""Portable inference for registered 16-height MolGenesis site packs. Requires NumPy and PyTorch."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SiteNet(nn.Module):
    """Treat heights as channels. The attachment side stays fixed at the left."""

    def __init__(self, channels, classes):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, channels, 1, 1))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.net = nn.Sequential(
            nn.Conv2d(channels, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Flatten(), nn.Dropout(.25), nn.Linear(64*4*4, classes))

    def forward(self, x):
        return self.net(torch.asinh((x-self.center)/self.scale))


def pooled(raw, sparse=False):
    a = np.asarray(raw)
    allowed = (1, 3, 5, 16) if sparse else (16,)
    if (a.ndim != 4 or a.shape[1] not in allowed or a.shape[2:] != (28, 28)
            or a.dtype != np.float32 or not np.isfinite(a).all()):
        raise ValueError(f"Expected finite float32 site patches (N,H,28,28) in Hz, H in {allowed}")
    return a.reshape(len(a), a.shape[1], 7, 4, 7, 4).mean(axis=(3, 5))


def sparse_channels(x):
    """Five input slots, with repeated observations for one or three measured heights."""
    positions = {1: [0]*5, 3: [0, 0, 1, 2, 2], 5: list(range(5))}
    if x.shape[1] not in positions:
        raise ValueError("Sparse inference needs 1, 3 or 5 planes in near-to-far order")
    return normalize_sparse(x[:, positions[x.shape[1]]])


def normalize_sparse(x):
    # One affine normalization for the whole observation preserves between-height contrast.
    dims = (1, 2, 3)
    return (x - x.mean(dims, keepdim=True)) / x.std(dims, keepdim=True).clamp(min=1e-6)


def read_pack(path, key, sparse=False):
    with np.load(path, allow_pickle=False) as data:
        ids = data["sample_id"]
        x = pooled(data[key], sparse)
        if "valid" in data:
            mask = data["valid"]
            if mask.shape not in ((len(x), 28, 28), (len(x), x.shape[1], 28, 28)) or not (mask == 1).all():
                raise ValueError("Incomplete site crops")
        if "pitch_A" in data and not np.isclose(float(data["pitch_A"]), .18):
            raise ValueError("Expected a 0.18 A site-patch pitch")
        if key == "noisy_hz" and np.any(x.std(axis=(1, 2, 3)) < 1e-6):
            raise ValueError("Constant observation")
        if "z_A" in data:
            z = data["z_A"]
            if (z.shape != (x.shape[1],) or not np.isfinite(z).all() or np.any(np.diff(z) <= 0)
                    or (not sparse and not np.allclose(z, 6.8 + np.arange(16)*.1))):
                raise ValueError("Incompatible height convention")
        if ids.shape != (len(x),) or len(set(ids)) != len(x) or not len(x):
            raise ValueError("Missing or repeated sample IDs")
    return ids, x


def read_inputs(path, delta=None, sparse=False, planes=None):
    ids, x = read_pack(path, "noisy_hz", sparse)
    if sparse:
        if delta is not None:
            raise ValueError("The sparse model uses observed patches only")
        if planes is not None:
            if not planes or sorted(set(planes)) != list(planes) or planes[0] < 0 or planes[-1] >= x.shape[1]:
                raise ValueError("Planes must be unique, increasing and in bounds")
            x = x[:, planes]
        if np.any(x.std(axis=(1, 2, 3)) < 1e-6):
            raise ValueError("Constant observation")
        return ids, sparse_channels(torch.from_numpy(x))
    if planes is not None:
        raise ValueError("Plane selection is only supported by the sparse model")
    if delta is not None:
        keys, d = read_pack(delta, "delta_hz")
        if set(ids) != set(keys):
            raise ValueError("Residual and input IDs differ")
        loc = {key: i for i, key in enumerate(keys)}
        x = np.concatenate((x, d[[loc[k] for k in ids]]), axis=1)
    return ids, torch.from_numpy(x)


@torch.inference_mode()
def logits(model, x):
    model.eval()
    return torch.cat([(model(part) + model(part.flip(2))) * .5 for part in x.split(256)])


def load_model(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = SiteNet(weights["channels"], len(weights["labels"]))
    model.load_state_dict(weights["state"])
    return model.eval(), weights


def predict(model_path, path, output, delta=None, planes=None):
    model, meta = load_model(model_path)
    ids, x = read_inputs(path, delta, meta["channels"] == 5, planes)
    if x.shape[1] != meta["channels"]:
        raise ValueError("Use a raw checkpoint for patches alone, or a combined checkpoint with --delta")
    labels = np.array(meta["labels"])
    p = (logits(model, x) / meta["temperature"]).softmax(1).numpy()
    order = np.argsort(-p, axis=1, kind="stable")
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.suffix.lower() != ".csv":
        raise ValueError("Output must be a CSV file")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "first", "second", "gap", "review", "decision"] + ["p_"+s for s in labels])
        for key, scores, ranks in zip(ids, p, order, strict=True):
            i, j = ranks[:2]
            gap = float(scores[i]-scores[j])
            review = gap < meta["review_gap"]
            writer.writerow([key, labels[i], labels[j], gap, int(review), "REVIEW" if review else labels[i], *scores])
    print(f"Wrote {len(ids)} predictions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--planes", type=int, nargs="+", help="Sparse model only. Increasing, zero-based indices.")
    parser.add_argument("--output", type=Path, default=Path("site_predictions.csv"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    predict(args.checkpoint, args.pack, args.output, args.delta, args.planes)
