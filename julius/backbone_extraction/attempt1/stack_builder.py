"""Build ASD-AFM input stacks from GXSM constant-height Δf series.

ASD-AFM (ml-spm, papers/asd-afm/generate_data.py) was trained on:
  * 128 x 128 px over 15.875 Å  ->  0.124 Å / px  (the net is fully convolutional,
    so larger windows are fine as long as both sides are multiples of 8)
  * 10 Δf slices spaced 0.1 Å, ordered far -> close
  * each slice normalised to zero mean / unit std (mlspm.preprocessing.add_norm)

Our data: one .nc file per tip height. Consecutive scan numbers in the same
frame (same offset/size) form a height series. In GXSM z_setpoint, SMALLER z
means the tip is CLOSER (repulsion grows as z decreases in every series).

Pipeline: find series -> register slices laterally (drift) -> interpolate to a
regular 0.1 Å grid ending at the chosen closest height -> resample to 0.124 Å/px
-> crop to a multiple of 8 -> per-slice normalisation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from spm_loader import Scan, find_scans, load_scan, scan_prefix

ASD_PIXEL = 15.875 / 128  # Å / px used in ASD-AFM training
ASD_NZ = 10
ASD_DZ = 0.1  # Å


def scan_number(prefix: Path) -> int:
    m = re.search(r"(\d+)$", prefix.name)
    if not m:
        raise ValueError(f"no scan number in {prefix.name}")
    return int(m.group(1))


def _frame_key(scan: Scan) -> tuple:
    m = scan.meta
    return (round(m["offset_x"], 1), round(m["offset_y"], 1), round(m["range_x"], 1), round(m["range_y"], 1), m["shape"])


def find_series(path: str | Path, max_gap: int = 2) -> list[Scan]:
    """Return the height series (sorted far -> close) that contains the given scan.

    A series is a run of scans in the same folder and frame with consecutive
    scan numbers (gaps <= ``max_gap``) whose z changes monotonically.
    """
    target = scan_prefix(path)
    target_scan = load_scan(target)
    key = _frame_key(target_scan)

    same_frame = []
    for p in find_scans(target.parent, require=("df",)):
        s = load_scan(p)
        if _frame_key(s) == key:
            same_frame.append(s)
    same_frame.sort(key=lambda s: scan_number(s.prefix))

    runs, run, direction = [], [], 0
    for s in same_frame:
        if run:
            prev = run[-1]
            gap = scan_number(s.prefix) - scan_number(prev.prefix)
            dz = s.meta["z_setpoint"] - prev.meta["z_setpoint"]
            sign = int(np.sign(round(dz, 3)))
            if gap > max_gap or (direction and sign and sign != direction):
                runs.append(run)
                run, direction = [run[-1]] if gap <= max_gap else [], 0
                if run:
                    direction = sign
            elif sign and not direction:
                direction = sign
        run.append(s)
    if run:
        runs.append(run)

    containing = [r for r in runs if any(s.prefix == target for s in r)]
    best = max(containing, key=len)
    # far -> close == descending z_setpoint; for duplicate z keep the latest scan
    by_z: dict[float, Scan] = {}
    for s in sorted(best, key=lambda s: s.meta["t_start"]):
        by_z[round(s.meta["z_setpoint"], 3)] = s
    return [by_z[z] for z in sorted(by_z, reverse=True)]


def valid_rect(img: np.ndarray, shrink: int = 3) -> tuple[int, int, int, int]:
    """Bounding rectangle (r0, r1, c0, c1; exclusive ends) of the actually measured area.

    Many GXSM frames only re-scan a sub-window; the rest of the array is zero-filled
    or smooth stale/interpolated data. Measured lines carry pixel-level noise, so the
    valid area is where local high-frequency energy is high.
    """
    # second difference along the fast-scan axis kills smooth content, keeps white noise
    hf = np.zeros_like(img)
    hf[:, 1:-1] = np.abs(img[:, 2:] - 2 * img[:, 1:-1] + img[:, :-2])
    energy = np.log10(ndimage.median_filter(hf, 9) + 1e-9)
    # measured area = top mode; stale/filled regions sit >= 1.5 decades lower
    mask = energy > np.percentile(energy, 95) - 0.9
    if mask.mean() > 0.9:
        return 0, img.shape[0], 0, img.shape[1]
    mask = ndimage.binary_opening(mask, structure=np.ones((25, 25)))  # drop thin edge stripes
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0, img.shape[0], 0, img.shape[1]
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    rows = np.where(big.mean(1) > 0.5 * big.mean(1).max())[0]
    cols = np.where(big.mean(0) > 0.5 * big.mean(0).max())[0]
    r0, r1 = rows.min() + shrink, rows.max() + 1 - shrink
    c0, c1 = cols.min() + shrink, cols.max() + 1 - shrink
    return int(r0), int(r1), int(c0), int(c1)


def _highpass(img: np.ndarray, sigma_px: float) -> np.ndarray:
    return img - ndimage.gaussian_filter(img, sigma_px)


def register_series(images: list[np.ndarray], dx: float, max_shift_A: float = 3.0,
                    rects: list[tuple[int, int, int, int]] | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """Align each slice to its neighbour (contrast changes with z, so chain-register).

    If ``rects`` are given, only the common valid area is used for correlation.
    """
    shifts = [np.zeros(2)]
    sigma = 3.0 / dx  # remove features larger than ~3 Å before correlating
    if rects:
        r0 = max(r[0] for r in rects); r1 = min(r[1] for r in rects)
        c0 = max(r[2] for r in rects); c1 = min(r[3] for r in rects)
        win = (slice(r0, r1), slice(c0, c1)) if r1 - r0 > 32 and c1 - c0 > 32 else (slice(None), slice(None))
    else:
        win = (slice(None), slice(None))
    for a, b in zip(images[:-1], images[1:]):
        s, _, _ = phase_cross_correlation(_highpass(a, sigma)[win], _highpass(b, sigma)[win], upsample_factor=10)
        if np.hypot(*s) * dx > max_shift_A:  # implausible jump -> keep previous alignment
            s = np.zeros(2)
        shifts.append(shifts[-1] + s)
    shifts = np.array(shifts)
    aligned = [ndimage.shift(img, sh, order=1, mode="nearest") for img, sh in zip(images, shifts)]
    return aligned, shifts


@dataclass
class Stack:
    X: np.ndarray                 # (ny, nx, 10) normalised Δf, far -> close
    pixel: float                  # Å / px of X
    z_targets: np.ndarray         # (10,) z_setpoint of each slice (Å, GXSM frame)
    source_z: list[float]
    source_scans: list[str]
    drift_px: np.ndarray          # registration shifts applied (source pixels)
    crop_origin_A: tuple[float, float]  # (x0, y0) of X[0,0] in the original frame, Å
    closest_raw: np.ndarray       # closest slice in Hz (same grid as X), for overlays
    warnings: list[str] = field(default_factory=list)

    @property
    def extent(self):
        ny, nx = self.X.shape[:2]
        return (0, nx * self.pixel, ny * self.pixel, 0)


@dataclass
class PreparedSeries:
    """Registered, cropped height series (expensive part, done once per series)."""
    zs: np.ndarray            # descending z_setpoint (far -> close)
    cube: np.ndarray          # (n_heights, ny, nx) Δf in Hz, registered and cropped to the common measured area
    dx: float                 # Å / px of cube
    shifts: np.ndarray
    origin_px: tuple[int, int]  # (row, col) of cube[:, 0, 0] in the original frame
    scans: list[str]
    warnings: list[str] = field(default_factory=list)


def prepare_series(path: str | Path | None = None, series: list[Scan] | None = None) -> PreparedSeries:
    series = series or find_series(path)
    if len(series) < 2:
        raise ValueError("need at least two heights to build a stack")
    warnings = []
    zs = np.array([s.meta["z_setpoint"] for s in series])  # descending (far -> close)
    dx = series[0].meta["dx"]
    imgs = [s.df.astype(np.float64) for s in series]
    rects = [valid_rect(im) for im in imgs]
    imgs, shifts = register_series(imgs, dx, rects=rects)
    # common measured area after drift correction (content of slice k moved by shifts[k])
    R0 = max(int(np.ceil(r[0] + sh[0])) for r, sh in zip(rects, shifts))
    R1 = min(int(np.floor(r[1] + sh[0])) for r, sh in zip(rects, shifts))
    C0 = max(int(np.ceil(r[2] + sh[1])) for r, sh in zip(rects, shifts))
    C1 = min(int(np.floor(r[3] + sh[1])) for r, sh in zip(rects, shifts))
    full = imgs[0].shape
    if (R1 - R0) * (C1 - C0) < 0.95 * full[0] * full[1]:
        warnings.append(f"cropped to measured sub-window rows {R0}-{R1}, cols {C0}-{C1} of {full}")
    if R1 - R0 < 64 or C1 - C0 < 64:
        raise ValueError(f"common measured area too small: rows {R0}-{R1}, cols {C0}-{C1}")
    cube = np.stack([im[R0:R1, C0:C1] for im in imgs], axis=0)
    return PreparedSeries(zs=zs, cube=cube, dx=dx, shifts=shifts, origin_px=(R0, C0),
                          scans=[s.name for s in series], warnings=warnings)


def window_candidates(prep: PreparedSeries, nz: int = ASD_NZ, dz: float = ASD_DZ, step: float = 0.1) -> np.ndarray:
    """All z_closest values whose (nz-1)*dz window lies inside the measured range."""
    span = dz * (nz - 1)
    lo, hi = prep.zs.min(), prep.zs.max() - span
    if hi < lo:
        return np.array([lo])
    return np.round(np.arange(lo, hi + 1e-6, step), 3)


def make_stack(
    prep: PreparedSeries,
    z_closest: float | None = None,
    nz: int = ASD_NZ,
    dz: float = ASD_DZ,
    pixel: float = ASD_PIXEL,
    crop_A: float | None = None,
) -> Stack:
    """Cut one ASD-AFM input stack (window ending at ``z_closest``) from a prepared series."""
    zs, dx = prep.zs, prep.dx
    warnings = list(prep.warnings)
    z_close = zs.min() if z_closest is None else z_closest
    z_targets = z_close + dz * np.arange(nz)[::-1]  # far -> close
    if z_targets.max() > zs.max() + 1e-6 or z_close < zs.min() - 1e-6:
        warnings.append(f"target z {z_targets.min():.2f}-{z_targets.max():.2f} Å extends beyond data {zs.min():.2f}-{zs.max():.2f} Å; clamped")
    zt = np.clip(z_targets, zs.min(), zs.max())
    n_meas = int(((zs >= zt.min() - 1e-6) & (zs <= zt.max() + 1e-6)).sum())
    if n_meas < 3:
        warnings.append(f"only {n_meas} measured heights fall in the {dz * (nz - 1):.1f} Å window; slices are mostly interpolated")

    # linear interpolation in z for every pixel
    zs_asc, cube = zs[::-1], prep.cube[::-1]
    idx = np.clip(np.searchsorted(zs_asc, zt) - 1, 0, len(zs_asc) - 2)
    w = ((zt - zs_asc[idx]) / (zs_asc[idx + 1] - zs_asc[idx])).clip(0, 1)
    slices = [(1 - wi) * cube[i] + wi * cube[i + 1] for i, wi in zip(idx, w)]

    zoom = dx / pixel
    slices = [ndimage.zoom(s, zoom, order=1) for s in slices]
    ny, nx = slices[0].shape
    if crop_A is not None:
        side = int(round(crop_A / pixel))
        ny, nx = min(ny, side), min(nx, side)
    ny8, nx8 = ny - ny % 8, nx - nx % 8
    y0 = (slices[0].shape[0] - ny8) // 2
    x0 = (slices[0].shape[1] - nx8) // 2
    slices = [s[y0:y0 + ny8, x0:x0 + nx8] for s in slices]

    X = np.stack(slices, axis=-1)
    closest_raw = X[..., -1].copy()
    X = (X - X.mean(axis=(0, 1), keepdims=True)) / X.std(axis=(0, 1), keepdims=True)
    R0, C0 = prep.origin_px
    return Stack(
        X=X.astype(np.float32),
        pixel=pixel,
        z_targets=z_targets,
        source_z=zs.tolist(),
        source_scans=prep.scans,
        drift_px=prep.shifts,
        crop_origin_A=(C0 * dx + x0 * pixel, R0 * dx + y0 * pixel),
        closest_raw=closest_raw,
        warnings=warnings,
    )


def build_stack(
    path: str | Path,
    z_closest: float | None = None,
    nz: int = ASD_NZ,
    dz: float = ASD_DZ,
    pixel: float = ASD_PIXEL,
    crop_A: float | None = None,
    series: list[Scan] | None = None,
) -> Stack:
    """Make an ASD-AFM input stack from the height series containing ``path``.

    z_closest: z_setpoint of the closest slice; default = closest scan in the series.
    crop_A:    side length (Å) of a centred square crop; default = whole frame.
    """
    return make_stack(prepare_series(path, series), z_closest, nz, dz, pixel, crop_A)
