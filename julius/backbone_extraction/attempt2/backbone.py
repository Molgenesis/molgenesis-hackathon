"""Backbone (ring skeleton) extraction directly from raw constant-height Δf images.

No neural network. CO-tip Δf images at close approach show bonds as bright
ridges and ring centres as dark(er) holes. That contrast is local, so it
survives tilted molecules, uneven brightness and having only one or two heights.

Per frame
---------
1. resample to 0.1 Å/px; *bond map* = band-pass (difference of Gaussians) with
   local contrast normalisation, floored so the flat substrate is not amplified,
2. molecule mask = fine-band energy above an Otsu threshold (bonds have energy at
   that scale, the smooth dark halo around a molecule does not),
3. ring candidates = local minima of the bond map; a candidate is a ring if a
   bright ridge encloses it all around (24 radial rays: ridge radius in a
   plausible range, 10th-percentile ridge height = closure, median ridge minus
   centre = contrast).

Per molecule
------------
* members = frames within ``z_window`` of the closest height x 3 band-pass widths;
  ring centres are clustered across members, ``p`` = fraction of members that
  found the ring, rings with p >= ``p_min`` are kept;
* fused pairs from the molecule's own ring spacing (median nearest-neighbour
  distance = fused distance, clamped to 2.2-3.0 Å); ring sizes from hole radius
  and fused-neighbour distances (5-rings smaller / closer, 7-rings larger);
* only rings in the mask component holding the largest fused system are kept
  (others are contamination or neighbouring molecules);
* atoms: one regular polygon per ring with a common bond length, shared
  vertices merged.

Coordinates: Å in the registered group frame, x = column * PIX, y = row * PIX.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np
from scipy import ndimage, optimize
from skimage.filters import threshold_otsu

from spm_loader import Scan
from stack_builder import prepare_series, valid_rect

PIX = 0.1        # Å / px working resolution
B_REF = 1.40     # Å aromatic C-C
SIZES = (5, 6, 7)


# --------------------------------------------------------------------------- geometry
def circumradius(n, b):
    return b / (2 * np.sin(np.pi / n))


def apothem(n, b):
    return b / (2 * np.tan(np.pi / n))


def polygon(cx, cy, th, n, b):
    R, a = circumradius(n, b), apothem(n, b)
    ang = th + 2 * np.pi * np.arange(n) / n
    v = np.c_[cx + R * np.cos(ang), cy + R * np.sin(ang)]
    m = np.c_[cx + a * np.cos(ang + np.pi / n), cy + a * np.sin(ang + np.pi / n)]
    return v, m


def sample(img, xy):
    xy = np.atleast_2d(xy)
    return ndimage.map_coordinates(img, [xy[:, 1] / PIX, xy[:, 0] / PIX], order=1, mode="nearest")


# --------------------------------------------------------------------------- data
@dataclass
class Ring:
    n: int
    cx: float
    cy: float
    th: float
    b: float
    score: float
    closure: float
    contrast: float
    p: float | None = None
    atoms: list[int] = field(default_factory=list)

    def vertices(self):
        return polygon(self.cx, self.cy, self.th, self.n, self.b)[0]


@dataclass
class Params:
    sigma_bond: float = 0.2            # Å, small DoG width (noise suppression)
    sigma_bg: tuple = (0.8, 1.0, 1.3)  # Å, large DoG widths (one ensemble member each)
    sigma_norm: float = 2.0            # Å, local contrast normalisation window
    norm_floor: float = 0.5            # normaliser floor, fraction of the median in-molecule energy
    t_closure: float = -0.3            # min ridge height (10th percentile around the hole)
    t_contrast: float = 1.2            # min (median ridge - hole depth)
    z_window: float = 0.5              # Å above the closest height used for members
    max_frames: int = 4
    p_min: float = 0.5
    min_area: float = 12.0             # Å^2, smallest mask component kept
    r_range: tuple = (0.6, 1.9)        # Å, plausible ridge radius of a 5-7 ring (incl. CO-tip enlargement)


# --------------------------------------------------------------------------- frames
def load_group(scans: list[Scan], P: Params):
    """Register the frames of one molecule and return (images at PIX, z values, names)."""
    scans = sorted(scans, key=lambda s: s.meta["z_setpoint"])  # closest first
    z0 = scans[0].meta["z_setpoint"]
    scans = [s for s in scans if s.meta["z_setpoint"] <= z0 + P.z_window + 1e-6][: P.max_frames]
    if len(scans) >= 2:
        prep = prepare_series(series=sorted(scans, key=lambda s: -s.meta["z_setpoint"]))  # far -> close
        cube, zs, dx = prep.cube[::-1], prep.zs[::-1], prep.dx  # closest first
        names = prep.scans[::-1]
    else:
        s = scans[0]
        r0, r1, c0, c1 = valid_rect(s.df)
        cube, zs, dx, names = s.df[None, r0:r1, c0:c1], np.array([z0]), s.meta["dx"], [s.name]
    imgs = [ndimage.zoom(im.astype(float), dx / PIX, order=1) for im in cube]
    return imgs, np.asarray(zs, float), names


# --------------------------------------------------------------------------- maps
def bond_map(img, P: Params, sigma_bg: float, mask=None):
    """Band-pass + local contrast normalisation.

    The normaliser is floored at ``norm_floor`` x the median local energy inside the
    molecule mask, so bright/dim parts of a molecule are equalised but the flat
    substrate is not blown up into fake ring-like texture.
    """
    px = PIX
    dog = ndimage.gaussian_filter(img, P.sigma_bond / px) - ndimage.gaussian_filter(img, sigma_bg / px)
    local = np.sqrt(ndimage.gaussian_filter(dog ** 2, P.sigma_norm / px))
    ref = np.median(local[mask]) if mask is not None and mask.any() else np.percentile(local, 75)
    return dog / np.maximum(local, P.norm_floor * ref + 1e-12), dog


def molecule_mask(img, P: Params):
    """Band-pass energy clearly above the substrate level -> molecule (and contaminant) regions."""
    # fine band: bonds carry energy here, the smooth dark halo around a molecule does not
    dog = ndimage.gaussian_filter(img, 0.15 / PIX) - ndimage.gaussian_filter(img, 0.6 / PIX)
    e = np.log10(ndimage.gaussian_filter(dog ** 2, 1.0 / PIX) + 1e-30)
    m = e > threshold_otsu(e)  # log energy is bimodal: flat substrate vs structured molecule
    m = ndimage.binary_closing(m, iterations=int(0.5 / PIX))
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, iterations=int(0.3 / PIX))
    lab, n = ndimage.label(m)
    if n:
        areas = ndimage.sum(m, lab, range(1, n + 1)) * PIX ** 2
        m = np.isin(lab, 1 + np.nonzero(areas >= P.min_area)[0])
    return m


# --------------------------------------------------------------------------- ring fitting
_COFF = np.array([[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]])


def _terms(A, cx, cy, th, n, b):
    v, m = polygon(cx, cy, th, n, b)
    ring = sample(A, np.r_[v, m])
    centre = sample(A, _COFF + [cx, cy]).mean()
    return ring, centre, v


def _obj(ring, centre):
    return 0.5 * ring.mean() + 0.5 * ring.min() - centre


def fit_ring(A, mask, c0, n, b, scale=(0.95, 1.05), max_shift=0.6):
    c0 = np.asarray(c0, float)
    period = 2 * np.pi / n
    ths = np.linspace(0, period, 15, endpoint=False)
    th0 = max(ths, key=lambda t: _obj(*_terms(A, c0[0], c0[1], t, n, b)[:2]))
    lo, hi = scale

    def f(q):
        dx, dy, th, s = q
        sc = np.clip(s, lo, hi)
        pen = 5 * max(0.0, np.hypot(dx, dy) - max_shift) + 5 * abs(s - sc)
        ring, centre, _ = _terms(A, c0[0] + dx, c0[1] + dy, th, n, b * sc)
        return -_obj(ring, centre) + pen

    res = optimize.minimize(f, [0, 0, th0, 1.0], method="Nelder-Mead",
                            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400,
                                     "initial_simplex": [[0, 0, th0, 1], [0.15, 0, th0, 1], [0, 0.15, th0, 1],
                                                         [0, 0, th0 + 0.1, 1], [0, 0, th0, 1.03]]})
    dx, dy, th, s = res.x
    s = float(np.clip(s, lo, hi))
    cx, cy = c0[0] + dx, c0[1] + dy
    ring, centre, v = _terms(A, cx, cy, th, n, b * s)
    inside = bool(sample(mask.astype(float), v).min() > 0.5)
    return Ring(n, float(cx), float(cy), float(th % period), float(b * s), float(_obj(ring, centre)),
                float(ring.min()), float(ring.mean() - centre)), inside


def seeds(A, mask, min_sep=1.0):
    As = ndimage.gaussian_filter(A, 0.25 / PIX)
    size = max(3, int(round(min_sep / PIX)) | 1)
    inner = ndimage.binary_erosion(mask, iterations=max(1, int(round(0.6 / PIX))))
    mn = (As == ndimage.minimum_filter(As, size=size)) & inner  # small bright-rimmed rings have centres > 0
    r, c = np.nonzero(mn)
    return np.c_[c * PIX, r * PIX]


_ANG = np.linspace(0, 2 * np.pi, 24, endpoint=False)
_RAD = np.arange(0.4, 2.41, 0.05)


@dataclass
class Hole:
    x: float
    y: float
    r: float          # median distance to the surrounding ridge (Å)
    closure: float    # 10th percentile of the ridge height around the hole
    contrast: float   # median ridge height - hole depth
    n: int = 6
    p: float | None = None


def probe_hole(A, x, y):
    """Ridge height / radius along 24 rays from a candidate ring centre."""
    pts = np.stack([x + _RAD[None, :] * np.cos(_ANG)[:, None], y + _RAD[None, :] * np.sin(_ANG)[:, None]], -1)
    prof = sample(A, pts.reshape(-1, 2)).reshape(len(_ANG), len(_RAD))
    k = prof.argmax(1)
    ridge, rad = prof[np.arange(len(_ANG)), k], _RAD[k]
    centre = sample(A, _COFF * 0.5 + [x, y]).mean()
    return float(np.median(rad)), float(np.percentile(ridge, 10)), float(np.median(ridge) - centre)


def assign_sizes(holes: list[Hole]):
    """Ring size from hole radius relative to the molecule's median ring (most rings are hexagons).

    Regular polygons with a common bond length: apothem(5)/apothem(6) = 0.79, apothem(7)/apothem(6) = 1.20.
    """
    if not holes:
        return
    rmed = np.median([h.r for h in holes])
    for h in holes:
        q = h.r / rmed
        h.n = 5 if q < 0.88 else 7 if q > 1.12 else 6


def detect_holes(A, mask, P: Params) -> list[Hole]:
    out = []
    for x, y in seeds(A, mask, min_sep=1.0):
        r, clo, con = probe_hole(A, x, y)
        if P.r_range[0] <= r <= P.r_range[1] and clo >= P.t_closure and con >= P.t_contrast and mask[min(int(y / PIX), mask.shape[0] - 1), min(int(x / PIX), mask.shape[1] - 1)]:
            out.append(Hole(float(x), float(y), r, clo, con))
    keep = dedupe(out)
    assign_sizes(keep)
    return keep


def dedupe(holes: list[Hole]) -> list[Hole]:
    """Two minima inside one ring: keep the better supported / higher-contrast one."""
    keep = []
    for h in sorted(holes, key=lambda h: (-(h.p or 0), -h.contrast)):
        if all(np.hypot(h.x - k.x, h.y - k.y) > 0.6 * (h.r + k.r) for k in keep):
            keep.append(h)
    return keep


def fused_pairs(holes: list[Hole], A, tol: float = 1.3):
    """Fused ring pairs from the molecule's own ring spacing.

    Most rings have a fused neighbour, so the median nearest-neighbour distance d_nn is
    the fused distance; rings that are not fused sit >= sqrt(3) d_nn apart (bay / para
    positions, rings joined by a single bond). Fused = d <= tol * d_nn with a bright
    ridge (the shared bond) at the midpoint.
    """
    if len(holes) < 2:
        return []
    xy = np.array([[h.x, h.y] for h in holes])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    d_nn = ring_spacing(holes)  # clamped: true 2.42 Å, CO-tip images enlarge ~0-25 %
    pairs = []
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            if d[i, j] > tol * d_nn:
                continue
            mid = (xy[i] + xy[j]) / 2
            between = [k for k in range(len(holes)) if k not in (i, j) and np.hypot(*(xy[k] - mid)) < 0.45 * d_nn]
            if not between:
                pairs.append((i, j))
    return pairs


def refine_sizes_by_spacing(holes: list[Hole], pairs):
    """Combine hole radius with fused-neighbour distances (shorter for 5-rings, longer for 7-rings)."""
    if len(holes) < 3:
        return
    xy = np.array([[h.x, h.y] for h in holes])
    dist = {k: [] for k in range(len(holes))}
    for i, j in pairs:
        dd = float(np.hypot(*(xy[i] - xy[j])))
        dist[i].append(dd)
        dist[j].append(dd)
    all_d = [v for vs in dist.values() for v in vs]
    rmed = np.median([h.r for h in holes])
    dmed = np.median(all_d) if all_d else None
    for k, h in enumerate(holes):
        q = h.r / rmed
        if dmed and dist[k]:
            q = 0.5 * q + 0.5 * np.mean(dist[k]) / dmed
        h.n = 5 if q < 0.9 else 7 if q > 1.1 else 6


# --------------------------------------------------------------------------- skeleton / graph
def skeleton(rings, b):
    pts, owner = [], []
    for k, r in enumerate(rings):
        for i, v in enumerate(r.vertices()):
            pts.append(v)
            owner.append((k, i))
    centres, cl = [], []
    for p in pts:
        if centres:
            d = np.hypot(*(np.array(centres) - p).T)
            j = int(d.argmin())
            if d[j] < 0.5 * b:
                cl.append(j)
                members = [q for q, c in zip(pts, cl) if c == j]
                centres[j] = np.mean(members, axis=0)
                continue
        cl.append(len(centres))
        centres.append(np.array(p, float))
    vid = dict(zip(owner, cl))
    for k, r in enumerate(rings):
        r.atoms = [vid[(k, i)] for i in range(r.n)]
    bonds = sorted({tuple(sorted((r.atoms[i], r.atoms[(i + 1) % r.n]))) for r in rings for i in range(r.n)})
    return np.array(centres), [bd for bd in bonds if bd[0] != bd[1]]


# --------------------------------------------------------------------------- ensemble
@dataclass
class Result:
    rings: list[Ring]            # one polygon per consensus hole (for drawing / atoms), p = support
    fused: list[tuple[int, int]]
    atoms: np.ndarray
    bonds: list
    b: float                     # median apparent bond length of the polygons
    n_members: int
    frames: list[str]
    zs: list[float]
    dropped_rings: int = 0
    flags: list[str] = field(default_factory=list)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        for k, r in enumerate(self.rings):
            g.add_node(k, size=r.n)
        g.add_edges_from(self.fused)
        return g

    def to_dict(self):
        return {"rings": [asdict(r) for r in self.rings], "fused": self.fused, "atoms": self.atoms.tolist(),
                "bonds": self.bonds, "b": self.b, "n_members": self.n_members, "frames": self.frames, "zs": self.zs,
                "dropped_rings": self.dropped_rings, "flags": self.flags}


def ring_spacing(holes) -> float:
    """Apparent fused-ring distance: median nearest-neighbour distance, clamped to 2.2-3.0 Å."""
    if len(holes) < 2:
        return 2.42
    xy = np.array([[h.x, h.y] for h in holes])
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.clip(np.median(d.min(1)), 2.2, 3.0))


def _polygons(holes, A, mask):
    """Regular polygon per hole; one bond length per molecule (fused hexagons are sqrt(3) b apart)."""
    b0 = ring_spacing(holes) / np.sqrt(3)
    rings = []
    for h in holes:
        r, _ = fit_ring(A, mask, (h.x, h.y), h.n, b0, scale=(0.94, 1.06), max_shift=0.3)
        r.p = h.p
        rings.append(r)
    return rings


def extract(scans: list[Scan], P: Params | None = None):
    """Backbone of one molecule from its frames. Returns (Result, maps dict for plotting)."""
    P = P or Params()
    imgs, zs, names = load_group(scans, P)
    shape = min(i.shape[0] for i in imgs), min(i.shape[1] for i in imgs)
    imgs = [i[: shape[0], : shape[1]] for i in imgs]
    mask = np.mean([molecule_mask(i, P) for i in imgs], axis=0) >= 0.5
    members, maps = [], []
    for img in imgs:
        for sb in P.sigma_bg:
            A, _ = bond_map(img, P, sb, mask)
            maps.append(A)
            members.append(detect_holes(A, mask, P))
    M = len(members)
    A_mean = np.mean(maps, axis=0)

    # cluster holes across members -> support p
    clusters: list[list] = []
    for m, hs in enumerate(members):
        for h in hs:
            for c in clusters:
                cx, cy = np.mean([q.x for _, q in c]), np.mean([q.y for _, q in c])
                if np.hypot(h.x - cx, h.y - cy) < 0.7 and all(mm != m for mm, _ in c):
                    c.append((m, h))
                    break
            else:
                clusters.append([(m, h)])
    cons = []
    for c in clusters:
        p = len(c) / M
        if p < P.p_min:
            continue
        x, y = np.mean([q.x for _, q in c]), np.mean([q.y for _, q in c])
        r, clo, con = probe_hole(A_mean, x, y)
        if P.r_range[0] <= r <= P.r_range[1]:
            cons.append(Hole(float(x), float(y), r, clo, con, p=p))
    cons = dedupe(cons)
    assign_sizes(cons)
    pairs = fused_pairs(cons, A_mean)
    refine_sizes_by_spacing(cons, pairs)

    # keep the mask component holding the largest fused ring system (others: contamination / neighbours)
    flags, dropped = [], 0
    if cons:
        g = nx.Graph()
        g.add_nodes_from(range(len(cons)))
        g.add_edges_from(pairs)
        lab, _ = ndimage.label(mask)
        comp = [int(lab[min(int(h.y / PIX), lab.shape[0] - 1), min(int(h.x / PIX), lab.shape[1] - 1)]) for h in cons]
        biggest = max(nx.connected_components(g), key=len)
        main = max({comp[i] for i in biggest}, key=lambda c: sum(1 for k in biggest if comp[k] == c))
        keep = [i for i in range(len(cons)) if comp[i] == main]
        dropped = len(cons) - len(keep)
        if dropped:
            flags.append(f"{dropped} ring(s) outside the main molecule region ignored")
        remap = {old: new for new, old in enumerate(keep)}
        cons = [cons[i] for i in keep]
        pairs = [(remap[i], remap[j]) for i, j in pairs if i in remap and j in remap]
    rings = _polygons(cons, A_mean, mask)
    b = float(np.median([r.b for r in rings])) if rings else B_REF
    atoms, bonds = skeleton(rings, b) if rings else (np.zeros((0, 2)), [])
    if rings and not 1.3 <= b <= 1.6:
        flags.append(f"apparent bond length {b:.2f} Å (expected ~1.4; CO-tip distortion or calibration)")
    res = Result(rings, pairs, atoms, bonds, b, M, names, [float(z) for z in zs], dropped, flags)
    return res, {"img": imgs[0], "A": A_mean, "mask": mask}
