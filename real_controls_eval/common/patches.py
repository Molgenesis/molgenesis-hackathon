"""Site-centred sampling shared by simulated and real frames (identical code path for both)."""
import numpy as np
from scipy.ndimage import map_coordinates


def site_grid(site_xy, outward, width=32, step_A=0.15, center_out_A=1.2,
              shift_A=(0.0, 0.0), rot_deg=0.0, flip=False):
    """Physical (x, y) of every sample of a site-centred window.

    patch[i, j]: columns j run outward from the ring, rows i run to the left of the outward direction
    (outward rotated by +90 degrees). The ring atom sits on the middle row, center_out_A inside the
    window centre. shift_A = (along outward, along left) moves the window; rot_deg rotates it about the
    ring atom; flip mirrors left/right. width=28, step_A=0.18, center_out_A=1.35 reproduces the team's
    frame (molgenesis.site_patches).
    """
    ox, oy = float(outward[0]), float(outward[1])
    n = np.hypot(ox, oy)
    if n < 1e-9:
        raise ValueError("zero outward vector")
    ox, oy = ox / n, oy / n
    if rot_deg:
        a = np.deg2rad(rot_deg)
        ox, oy = ox * np.cos(a) - oy * np.sin(a), ox * np.sin(a) + oy * np.cos(a)
    lx, ly = -oy, ox
    t = (np.arange(width) - (width - 1) / 2) * step_A
    fwd = t[None, :] + center_out_A + shift_A[0]
    left = (-t[:, None] if flip else t[:, None]) + shift_A[1]
    x = site_xy[0] + fwd * ox + left * lx
    y = site_xy[1] + fwd * oy + left * ly
    return x, y


def sample(img, pitch_A, origin_xy_A, x, y, order=1, valid_mask=None):
    """Interpolate one 2D image at physical points. Returns (values float32, inside bool)."""
    cols = (np.asarray(x) - origin_xy_A[0]) / pitch_A
    rows = (np.asarray(y) - origin_xy_A[1]) / pitch_A
    inside = (rows >= 0) & (rows <= img.shape[-2] - 1) & (cols >= 0) & (cols <= img.shape[-1] - 1)
    out = map_coordinates(np.asarray(img, np.float32), [rows, cols], order=order, mode="nearest",
                          prefilter=order > 1)
    if valid_mask is not None:
        inside &= map_coordinates(valid_mask.astype(np.float32), [rows, cols], order=1,
                                  mode="constant", cval=0.0) > 0.999
    return out.astype(np.float32), inside
