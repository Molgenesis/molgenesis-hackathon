"""Signal-only descriptors and independent template alignment for site panels."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from molgenesis.site_patches import site_grid, STEP_A, WIDTH

Z = np.round(6.8 + .1 * np.arange(16), 5)
PROFILE = ("mean_hz", "min_hz", "max_hz", "std_hz", "contrast_hz",
           "asymmetry_hz", "gradient_hz_per_A", "centroid_x_A", "centroid_y_A",
           "width_x_A", "width_y_A", "near_hz", "outer_hz", "tip_hz",
           "d_contrast_dz", "d2_contrast_dz2", "d_std_dz")
SUMMARY = ("peak_contrast_z_A", "peak_std_z_A", "mean_abs_contrast_hz")
FEATURES = [f"{key}_z{i:02d}" for i in range(len(Z)) for key in PROFILE] + list(SUMMARY)


def fingerprints(patches):
    """N x 16 x 28 x 28 in Hz. +x points outward. Derivatives use ascending z in A."""
    p = np.asarray(patches, dtype=np.float32)
    if p.ndim != 4 or p.shape[1:] != (len(Z), WIDTH, WIDTH) or not np.isfinite(p).all():
        raise ValueError("Expected finite N x 16 x 28 x 28 site patches")
    x = (np.arange(WIDTH, dtype=np.float32) - 6) * STEP_A
    y = (np.arange(WIDTH, dtype=np.float32) - 13.5)[:, None] * STEP_A
    region = p[..., 9:]
    xy = (-2, -1)
    inner = p[..., :6].mean(xy)
    mean = region.mean(xy)
    std = region.std(xy)
    contrast = mean - inner
    mass = abs(region - inner[..., None, None])
    total = mass.sum(xy).clip(min=1e-8)
    cx = (mass*x[9:]).sum(xy) / total
    cy = (mass*y).sum(xy) / total
    sx = np.sqrt(((mass*x[9:]**2).sum(xy)/total - cx**2).clip(min=0))
    sy = np.sqrt(((mass*y**2).sum(xy)/total - cy**2).clip(min=0))
    slope = np.gradient(contrast, .1, axis=1)
    gradient = np.sqrt(sum((np.diff(region, axis=i)**2).mean(xy) for i in xy)) / STEP_A
    curves = np.stack([mean, region.min(xy), region.max(xy), std, contrast,
                       region[..., 14:, :].mean(xy) - region[..., :14, :].mean(xy),
                       gradient, cx, cy, sx, sy, p[..., 9:15].mean(xy),
                       p[..., 15:21].mean(xy), p[..., 21:].mean(xy), slope,
                       np.gradient(slope, .1, axis=1), np.gradient(std, .1, axis=1)], -1)
    summary = np.column_stack((Z[abs(contrast).argmax(1)], Z[std.argmax(1)],
                               abs(contrast).mean(1)))
    return np.column_stack((curves.reshape(len(p), -1), summary)).astype(np.float32)


@lru_cache(maxsize=10)
def template(path):
    with np.load(path) as a:
        if not (np.allclose(a["z_A"][2:18], Z) and np.isclose(a["pitch"], STEP_A)):
            raise ValueError(f"Wrong reference grid in {path}")
        coords = a["coords_A"][a["symbols"] != "H", :2]
        return gaussian_filter(a["df"], sigma=(0, .65, .65)), cKDTree(coords)


def interpolate(stack, y, x):
    """Shared bilinear weights for all heights. No periodic wrapping or padding."""
    if (y.min() < 0 or y.max() > stack.shape[1]-1 or
            x.min() < 0 or x.max() > stack.shape[2]-1):
        raise ValueError("Reference too narrow for this site")
    i = np.minimum(y.astype(int), stack.shape[1]-2)
    j = np.minimum(x.astype(int), stack.shape[2]-2)
    a, b = (y-i).astype("f"), (x-j).astype("f")
    return ((1-a)*((1-b)*stack[:, i, j] + b*stack[:, i, j+1])
            + a*((1-b)*stack[:, i+1, j] + b*stack[:, i+1, j+1]))


def aligned_template(path, row, fit_pixels=None):
    """Rotate a bare template into a known pose. Mask the unknown substituent."""
    stack, tree = template(path)
    center = (stack.shape[-1]-1)/2
    angle = np.deg2rad(float(row["azimuth_deg"]))
    c, s = np.cos(angle), np.sin(angle)

    def inverse(y, x):
        x, y = x-center, y-center
        return center+c*y-s*x, center+c*x+s*y

    grid, valid = site_grid(row, stack.shape)
    if not valid.all():
        raise ValueError("Site outside measured field")
    patch = interpolate(stack, *inverse(*grid))
    iy, ix = np.mgrid[0:128:2, 0:128:2].reshape(2, -1) if fit_pixels is None else fit_pixels
    y, x = inverse(iy, ix)
    if fit_pixels is None:
        dist = tree.query((np.column_stack((x, y))-center)*STEP_A)[0]
        site = np.hypot(iy-float(row["row_px"]), ix-float(row["column_px"]))*STEP_A
        keep = (dist < .9) & (site >= 2.4)
        iy, ix, y, x = iy[keep], ix[keep], y[keep], x[keep]
    if len(iy) < 12:
        raise ValueError("Insufficient independent core pixels")
    ref = interpolate(stack, y, x)
    windows = np.lib.stride_tricks.sliding_window_view(ref, len(Z), axis=0).swapaxes(1, 2)
    return (iy, ix), windows, patch


def subtract(observed, pixels, alignment):
    """Minimum core MSE with fixed unit gain. One shared z shift across heights."""
    (iy, ix), windows, ref = alignment
    core = observed[:, iy, ix]
    error = np.mean((windows - core)**2, axis=(1, 2))
    start = int(error.argmin())
    return pixels - ref[start:start+len(Z)], (start-2)*.1, float(np.sqrt(error[start]))
