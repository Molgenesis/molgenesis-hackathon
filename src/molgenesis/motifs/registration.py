"""Single-map registration diagnostics for a known bare scaffold."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


def _scores(images, valid, templates):
    """Masked Pearson correlation for every pose/height combination."""
    weight = valid.astype("f")
    count = weight.sum(1, keepdims=True).clip(min=1)
    x = images * weight
    y = templates.T.copy()
    sx = x.sum(axis=1, keepdims=True)
    sy = weight @ y
    numerator = x @ y - sx * sy / count
    vx = ((x*x).sum(axis=1, keepdims=True) - sx*sx/count).clip(min=0)
    vy = (weight @ (y*y) - sy*sy/count).clip(min=0)
    denom = np.sqrt(vx*vy)
    good = (count >= .80 * images.shape[1]) & (denom > 1e-5)
    return np.divide(numerator, denom, out=np.full_like(numerator, -np.inf), where=good)


def _search(obs, valid, center, pitch, points, templates, angles, rows, cols):
    best = (-np.inf, None)
    poses = np.stack(np.meshgrid(angles, rows, cols, indexing="ij"), -1).reshape(-1, 3)
    x, y = points.T / pitch
    for start in range(0, len(poses), 256):
        block = poses[start:start+256]
        angle, dy, dx = block.T[:, :, None]
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        grid = [center[0]+dy/pitch + s*x + c*y, center[1]+dx/pitch + c*x - s*y]
        values = map_coordinates(obs, grid, order=1, prefilter=False)
        keep = map_coordinates(valid, grid, order=1, prefilter=False) > .999
        scores = _scores(values, keep, templates)
        i, plane = np.unravel_index(scores.argmax(), scores.shape)
        if scores[i, plane] > best[0]:
            best = float(scores[i, plane]), (*block[i], plane)
    if best[0] <= 0:
        raise ValueError("No positive contrast match with at least 80% core coverage")
    return best[1]


def _correlation(a, b, region):
    if region.sum() < 12 or min(a[region].std(), b[region].std()) < 1e-6:
        return np.nan
    return float(np.corrcoef(a[region], b[region])[0, 1])


def register(hz, valid, pitch, center, ref, exclude_atoms=()):
    """Fit pose/height on core pixels. The rim is evaluated after fitting.

    One map only. The best simulated height is a template index, not an absolute
    experimental distance. An optional excluded disk follows each candidate pose.
    """
    hz = np.asarray(hz, dtype="f")
    valid = np.asarray(valid, dtype=bool) & np.isfinite(hz)
    if hz.ndim != 2 or valid.shape != hz.shape or pitch <= 0 or valid.sum() < 100:
        raise ValueError("Need a 2D map, aligned validity mask and positive physical pitch")
    if hz[valid].std() < 1e-6:
        raise ValueError("Constant experimental frame")
    atoms = ref["coords_A"]
    heavy = cKDTree(atoms[ref["symbols"] != "H", :2])
    if any(i < 0 or i >= len(atoms) for i in exclude_atoms):
        raise ValueError("Invalid reference atom index")
    skip = cKDTree(atoms[list(exclude_atoms), :2]) if exclude_atoms else None

    def masks(points):
        distances = heavy.query(points)[0]
        core = distances < .95
        rim = (distances >= 1.4) & (distances < 2.2)
        if skip is not None:
            allowed = skip.query(points)[0] >= 2.4
            core &= allowed
            rim &= allowed
        return core, rim

    # Preserve the measured data for subtraction. Smooth only the registration copy.
    weight = valid.astype("f")
    sigma = .15 / pitch
    obs = gaussian_filter(np.where(valid, hz, 0), sigma) / gaussian_filter(weight, sigma).clip(min=1e-6)
    ref_pitch = float(ref["pitch"])
    levels = (ref["z_A"] >= 6.8) & (ref["z_A"] <= 8.3)
    templates = gaussian_filter(ref["df"][levels], sigma=(0, .65, .65))
    middle = (np.array(templates.shape[1:])-1)/2

    def search(stride, angles, shifts_y, shifts_x):
        iy, ix = np.indices(templates.shape[1:])[:, ::stride, ::stride].reshape(2, -1)
        points = np.column_stack((ix-middle[1], iy-middle[0]))*ref_pitch
        take, _ = masks(points)
        if take.sum() < 20:
            raise ValueError("Insufficient unmasked template support")
        return _search(obs, weight, center, pitch, points[take], templates[:, iy[take], ix[take]],
                       angles, shifts_y, shifts_x)

    coarse = np.arange(-2, 2.01, .5)
    theta, dy, dx, _ = search(3, np.arange(0., 360., 6.), coarse, coarse)
    fine = np.arange(-.4, .41, .1)
    theta, dy, dx, plane = search(2, theta+np.arange(-5., 5.1, 1.), dy+fine, dx+fine)

    y, x = np.indices(hz.shape)
    x, y = (x-center[1])*pitch-dx, (y-center[0])*pitch-dy
    c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))
    tx, ty = c*x+s*y, c*y-s*x
    grid = [ty/ref_pitch+middle[0], tx/ref_pitch+middle[1]]
    template = map_coordinates(templates[plane], grid, order=1, prefilter=False, cval=np.nan)
    points = np.stack((tx, ty), -1)
    fit, rim = masks(points)
    valid = valid & np.isfinite(template)
    fit &= valid
    rim &= valid
    gain, offset = np.polyfit(template[fit].astype(float), hz[fit].astype(float), deg=1)
    if gain <= 0:
        raise ValueError("No positive full-resolution gain")
    fitted = (gain*template+offset).astype("f")
    delta = np.where(valid, hz-fitted, np.nan).astype("f")
    return dict(observed_hz=hz, fitted_hz=fitted, delta_hz=delta, valid=valid, core_mask=fit,
                rim_mask=rim, pitch=pitch, center_yx=center, excluded_atoms=np.array(exclude_atoms, dtype=int),
                angle_deg=theta % 360, shift_y_A=dy, shift_x_A=dx, gain=gain, offset_hz=offset,
                template_z_A=ref["z_A"][levels][plane], r_core=_correlation(hz, fitted, fit),
                r_rim=_correlation(hz, fitted, rim), rmse_core_hz=np.sqrt((delta[fit]**2).mean()))
