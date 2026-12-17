"""Thin wrapper around the pretrained ASD-AFM model from ml-spm.

Requires ml-spm installed (``pip install --no-deps -e external/ml-spm``). Only
``mlspm.image.models`` is imported, which needs nothing beyond PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DESCRIPTORS = ("atomic_disks", "vdw_spheres", "height_map")


@dataclass
class AsdMaps:
    atomic_disks: np.ndarray  # (ny, nx)
    vdw_spheres: np.ndarray
    height_map: np.ndarray    # ~Å above the lowest resolved level (0 = below cutoff)
    pixel: float              # Å / px


_MODELS: dict = {}


def load_model(weights: str = "asdafm-heavy", device: str | None = None):
    from mlspm._weights import download_weights
    from mlspm.image.models import ASDAFMNet

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (weights, device)
    if key not in _MODELS:
        model = ASDAFMNet()
        state = torch.load(download_weights(weights), map_location=device)
        model.load_state_dict(state)
        _MODELS[key] = model.to(device).eval()
    return _MODELS[key], device


def predict(X: np.ndarray, pixel: float, weights: str = "asdafm-heavy", device: str | None = None) -> AsdMaps:
    """X: (ny, nx, 10) normalised stack, far -> close, ny and nx multiples of 8."""
    if X.ndim != 3 or X.shape[0] % 8 or X.shape[1] % 8:
        raise ValueError(f"expected (ny, nx, nz) with ny, nx multiples of 8, got {X.shape}")
    model, device = load_model(weights, device)
    x = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))[None, None].to(device)
    with torch.no_grad():
        out = [o[0].cpu().numpy() for o in model(x)]
    return AsdMaps(*out, pixel=pixel)
