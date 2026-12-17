"""Aromatic-core decoding from ASD-AFM maps via ring centres.

Idea
----
Rings are easier to find than atoms: in the atomic-disk map every aromatic ring
is a bright loop around a dark hole about 2.4 Å from its neighbours' holes. So
instead of picking atom peaks, we

1. take local minima of the atomic-disk map inside the molecule as ring-centre
   seeds,
2. fit a regular polygon (n = 5, 6, 7, common bond length b) to each seed. The fit
   moves the centre, rotation and (pass 1 only) scale to maximise brightness on the
   polygon's vertices + edge midpoints minus brightness at the centre,
3. accept polygons that are closed (every vertex/midpoint bright) and have a
   dark centre, then drop overlapping ones (non-max suppression),
4. merge shared vertices of fused rings into atoms, then refine each atom on the
   height x disks map (atoms move <= 0.3 Å, so the result stays a ring skeleton),
5. look outwards from every rim atom (atoms in exactly one ring with 2 ring
   neighbours) for density that is not part of the core. These are the
   *attachment points* for the side-group model.

Pass 1 fits hexagons with free scale and takes the median bond length ``b_fit``
(a lateral-calibration check; benzenoid C-C is ~1.40 Å). Pass 2 fits all ring
sizes at that bond length.

Confidence: if ensemble members (dihedral augmentations / height windows) are
given, every accepted ring is re-fitted in each member, starting from the
consensus centre with the same n. ``p`` is the fraction of members in which it
still passes the acceptance test. Atoms/bonds take the max p of their rings;
attachments take the fraction of members whose outward strength passes the
threshold.

Coordinates are Å in the map frame: x = column * pixel, y = row * pixel
(image y points down), as in ``reconstruct.Site``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np
from rdkit import Chem
from scipy import ndimage, optimize

from asdafm import AsdMaps
from reconstruct import Site, build_molecule, detection_map

RING_SIZES = (5, 6, 7)
B_REF = 1.40  # Å, aromatic C-C


def circumradius(n: int, b: float) -> float:
    return b / (2 * np.sin(np.pi / n))


def apothem(n: int, b: float) -> float:
    return b / (2 * np.tan(np.pi / n))


# --------------------------------------------------------------------------- data
@dataclass
class Ring:
    id: int
    n: int
    cx: float
    cy: float
    theta: float          # rad, angle of vertex 0
    b: float              # Å, fitted bond length
    score: float          # fit objective (closure-weighted brightness - centre)
    closure: float        # min normalised disk value over vertices + midpoints
    contrast: float       # mean(vertices + midpoints) - centre
    p: float | None = None
    atoms: list[int] = field(default_factory=list)

    def vertices(self) -> np.ndarray:
        return polygon(self.cx, self.cy, self.theta, self.n, self.b)[0]


@dataclass
class CoreAtom:
    id: int
    x: float
    y: float
    rings: list[int]
    degree: int           # bonds within the ring skeleton
    strength: float       # height x disks value at the atom (normalised)
    height: float         # raw height-map value
    p: float | None = None


@dataclass
class Attachment:
    atom: int
    ux: float             # outward unit vector
    uy: float
    strength: float       # max outward height x disks / median core-atom value
    dist: float           # Å from the rim atom to that maximum
    x: float              # position of the maximum
    y: float
    vdw_extent: float     # Å from the rim atom until the vdW map drops below vdw_rel
    height: float         # height-map value at the maximum, relative to the median core atom
    kind: str             # "substituent" | "H/empty"
    p: float | None = None


@dataclass
class CoreResult:
    rings: list[Ring]
    atoms: list[CoreAtom]
    bonds: list[dict]            # {"i", "j", "length", "p"}
    attachments: list[Attachment]
    systems: list[list[int]]     # ring ids per fused ring system, largest first
    b_fit: float
    n_members: int = 0
    smiles_core: str = ""        # largest ring system, substituent sites as [*]
    flags: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- map prep
@dataclass
class _Prep:
    px: float
    mask: np.ndarray
    A: np.ndarray        # smoothed atomic disks, normalised (≈1 on atoms)
    D: np.ndarray        # height x disks, normalised
    V: np.ndarray        # vdW, normalised
    H: np.ndarray        # raw height map


def _prep(maps: AsdMaps, vdw_rel: float = 0.3, smooth_A: float = 0.12) -> _Prep:
    px = maps.pixel
    vdw = maps.vdw_spheres
    V = vdw / max(np.percentile(vdw, 99.9), 1e-9)
    mask = V > vdw_rel
    A = ndimage.gaussian_filter(maps.atomic_disks, smooth_A / px)
    A = A / max(np.percentile(A[mask], 99.5), 1e-9) if mask.any() else A
    D = detection_map(maps, mask)
    D = D / max(np.percentile(D[mask], 99.5), 1e-9) if mask.any() else D
    return _Prep(px, mask, A, D, V, maps.height_map)


def _sample(img: np.ndarray, xy: np.ndarray, px: float) -> np.ndarray:
    xy = np.atleast_2d(xy)
    return ndimage.map_coordinates(img, [xy[:, 1] / px, xy[:, 0] / px], order=1, mode="nearest")


def polygon(cx, cy, theta, n, b):
    """(vertices, edge midpoints) of a regular n-gon, each (n, 2)."""
    R, a = circumradius(n, b), apothem(n, b)
    ang = theta + 2 * np.pi * np.arange(n) / n
    v = np.c_[cx + R * np.cos(ang), cy + R * np.sin(ang)]
    m = np.c_[cx + a * np.cos(ang + np.pi / n), cy + a * np.sin(ang + np.pi / n)]
    return v, m


_CENTRE_OFFS = np.array([[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]])


def _terms(P: _Prep, cx, cy, theta, n, b):
    v, m = polygon(cx, cy, theta, n, b)
    ring = _sample(P.A, np.r_[v, m], P.px)
    centre = _sample(P.A, _CENTRE_OFFS + [cx, cy], P.px).mean()
    return ring, centre, v


def _objective(ring, centre):
    return 0.5 * ring.mean() + 0.5 * ring.min() - centre


# --------------------------------------------------------------------------- ring fitting
def fit_ring(P: _Prep, c0, n: int, b: float, scale_range=(0.96, 1.04), max_shift: float = 0.6):
    """Fit a regular n-gon near c0. Returns (cx, cy, theta, b, score, closure, contrast, inside)."""
    c0 = np.asarray(c0, float)
    period = 2 * np.pi / n
    # coarse rotation search, then local refinement of centre / rotation / scale
    thetas = np.linspace(0, period, 15, endpoint=False)
    th0 = max(thetas, key=lambda t: _objective(*_terms(P, c0[0], c0[1], t, n, b)[:2]))
    lo, hi = scale_range

    def f(q):
        dx, dy, th, s = q
        shift = np.hypot(dx, dy)
        s_c = np.clip(s, lo, hi)
        pen = 5 * max(0.0, shift - max_shift) + 5 * abs(s - s_c)
        ring, centre, _ = _terms(P, c0[0] + dx, c0[1] + dy, th, n, b * s_c)
        return -_objective(ring, centre) + pen

    res = optimize.minimize(f, [0, 0, th0, 1.0], method="Nelder-Mead",
                            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400,
                                     "initial_simplex": [[0, 0, th0, 1.0], [0.15, 0, th0, 1.0], [0, 0.15, th0, 1.0],
                                                         [0, 0, th0 + 0.1, 1.0], [0, 0, th0, 1.02]]})
    dx, dy, th, s = res.x
    s = float(np.clip(s, lo, hi))
    cx, cy = c0[0] + dx, c0[1] + dy
    ring, centre, v = _terms(P, cx, cy, th, n, b * s)
    inside = bool(_sample(P.mask.astype(float), v, P.px).min() > 0.5)
    return (float(cx), float(cy), float(th % period), float(b * s), float(_objective(ring, centre)),
            float(ring.min()), float(ring.mean() - centre), inside)


def ring_seeds(P: _Prep, min_sep: float = 1.0) -> np.ndarray:
    """Local minima of the disk map inside the (eroded) molecule mask, in Å."""
    As = ndimage.gaussian_filter(P.A, 0.2 / P.px)
    size = max(3, int(round(min_sep / P.px)) | 1)
    inner = ndimage.binary_erosion(P.mask, iterations=max(1, int(round(0.8 / P.px))))
    minima = (As == ndimage.minimum_filter(As, size=size)) & inner
    rows, cols = np.nonzero(minima)
    return np.c_[cols * P.px, rows * P.px]


def _accept(closure, contrast, inside, t_closure, t_contrast):
    return inside and closure >= t_closure and contrast >= t_contrast


def detect_rings(P: _Prep, b: float | None = None, t_closure: float = 0.35, t_contrast: float = 0.2,
                 sizes=RING_SIZES, max_overlap: float = 0.35) -> tuple[list[Ring], float, list[str]]:
    flags = []
    seeds = ring_seeds(P)
    if b is None:  # pass 1: hexagons, free scale -> bond length
        fits = [fit_ring(P, c, 6, B_REF, scale_range=(0.85, 1.2)) for c in seeds]
        bs = [f[3] for f in fits if _accept(f[5], f[6], f[7], t_closure, t_contrast)]
        if len(bs) >= 2:
            b = float(np.median(bs))
        else:
            b = B_REF
            flags.append("fewer than 2 hexagons in pass 1; bond length fixed at 1.40 Å")
    if not 1.30 <= b <= 1.52:
        flags.append(f"fitted ring bond length {b:.2f} Å is far from 1.40 Å: lateral calibration (pixel size) or wrong ring assignment?")

    cands = []
    for c in seeds:  # pass 2: every ring size at the common bond length
        best = None
        for n in sizes:
            fr = fit_ring(P, c, n, b)
            if _accept(fr[5], fr[6], fr[7], t_closure, t_contrast) and (best is None or fr[4] > best[1][4]):
                best = (n, fr)
        if best:
            n, (cx, cy, th, bb, score, clo, con, _) = best
            cands.append(Ring(-1, n, cx, cy, th, bb, score, clo, con))

    # non-max suppression: fused rings touch along an edge (centre distance = sum of apothems)
    cands.sort(key=lambda r: -r.score)
    rings: list[Ring] = []
    for r in cands:
        ok = True
        for q in rings:
            d = np.hypot(r.cx - q.cx, r.cy - q.cy)
            if d < apothem(r.n, r.b) + apothem(q.n, q.b) - max_overlap:
                ok = False
                break
        if ok:
            rings.append(r)
    rings = refine_sizes(P, rings, b, sizes, t_closure, t_contrast)
    for k, r in enumerate(rings):
        r.id = k
    return rings, b, flags


def _fusion_mismatch(v: np.ndarray, others: list[np.ndarray], reach: float) -> float:
    """Mean distance (Å) of the two closest vertex pairs to each fused neighbour (0 if no neighbours)."""
    vals = []
    c = v.mean(0)
    for w in others:
        if np.hypot(*(w.mean(0) - c)) > reach:
            continue
        d = np.sort(np.linalg.norm(v[:, None] - w[None], axis=-1).min(1))
        vals.append(d[:2].mean())
    return float(np.mean(vals)) if vals else 0.0


def refine_sizes(P: _Prep, rings: list[Ring], b: float, sizes, t_closure, t_contrast,
                 lam: float = 0.15, hex_bonus: float = 0.01, n_iter: int = 2) -> list[Ring]:
    """Re-pick each ring's size using its fused neighbours.

    On blurry maps the brightness score barely separates 5/6/7 rings, but fused rings
    must share an edge: a wrong ring size leaves its vertices off the neighbours'
    vertices. Each ring takes the size that maximises
    ``score + hex_bonus*[n == 6] - lam * mismatch``, with neighbours held fixed.
    """
    reach = 2 * circumradius(7, b) + 0.2
    for _ in range(n_iter):
        changed = False
        for r in rings:
            others = [q.vertices() for q in rings if q is not r]
            best = None
            for n in sizes:
                fr = fit_ring(P, (r.cx, r.cy), n, b)
                if not _accept(fr[5], fr[6], fr[7], t_closure, t_contrast):
                    continue
                v = polygon(fr[0], fr[1], fr[2], n, fr[3])[0]
                total = fr[4] + hex_bonus * (n == 6) - lam * _fusion_mismatch(v, others, reach)
                if best is None or total > best[0]:
                    best = (total, n, fr)
            if best and (best[1] != r.n or best[2][4] != r.score):
                _, n, (cx, cy, th, bb, score, clo, con, _) = best
                changed |= n != r.n
                r.n, r.cx, r.cy, r.theta, r.b, r.score, r.closure, r.contrast = n, cx, cy, th, bb, score, clo, con
        if not changed:
            break
    return rings


# --------------------------------------------------------------------------- skeleton
def _refine_atom(P: _Prep, xy, radius=0.35, max_move=0.3):
    r = int(np.ceil(radius / P.px))
    ci, cj = xy[1] / P.px, xy[0] / P.px
    i0, j0 = int(round(ci)), int(round(cj))
    ii, jj = np.mgrid[i0 - r:i0 + r + 1, j0 - r:j0 + r + 1]
    ok = (ii >= 0) & (jj >= 0) & (ii < P.D.shape[0]) & (jj < P.D.shape[1])
    ok &= (ii - ci) ** 2 + (jj - cj) ** 2 <= r * r
    if not ok.any():
        return np.asarray(xy, float)
    w = P.D[ii[ok], jj[ok]].clip(0, None) ** 2
    if w.sum() <= 0:
        return np.asarray(xy, float)
    new = np.array([(jj[ok] * w).sum() / w.sum(), (ii[ok] * w).sum() / w.sum()]) * P.px
    move = new - xy
    nm = np.hypot(*move)
    return xy + move * min(1.0, max_move / nm) if nm > 0 else new


def build_skeleton(P: _Prep, rings: list[Ring], b: float, refine: bool = True):
    """Merge ring vertices into atoms; bonds = polygon edges."""
    pts, owner = [], []
    for r in rings:
        for k, v in enumerate(r.vertices()):
            pts.append(v)
            owner.append((r.id, k))
    pts = np.array(pts) if pts else np.zeros((0, 2))
    # greedy clustering of coincident vertices (shared by fused rings)
    cluster = -np.ones(len(pts), int)
    centres = []
    for i, p in enumerate(pts):
        if centres:
            d = np.hypot(*(np.array(centres) - p).T)
            j = int(d.argmin())
            if d[j] < 0.5 * b:
                cluster[i] = j
                members = np.nonzero(cluster == j)[0]
                centres[j] = pts[members].mean(0)
                continue
        cluster[i] = len(centres)
        centres.append(p.copy())
    vid = {o: int(c) for o, c in zip(owner, cluster)}
    for r in rings:
        r.atoms = [vid[(r.id, k)] for k in range(r.n)]
    bonds = set()
    for r in rings:
        for k in range(r.n):
            a, c = r.atoms[k], r.atoms[(k + 1) % r.n]
            if a != c:
                bonds.add((min(a, c), max(a, c)))
    xy = np.array([_refine_atom(P, c) if refine else c for c in centres]) if centres else np.zeros((0, 2))
    deg = np.zeros(len(xy), int)
    for a, c in bonds:
        deg[a] += 1
        deg[c] += 1
    s = _sample(P.D, xy, P.px) if len(xy) else np.array([])
    h = _sample(P.H, xy, P.px) if len(xy) else np.array([])
    atoms = [CoreAtom(i, float(x), float(y), [r.id for r in rings if i in r.atoms], int(deg[i]), float(s[i]), float(h[i]))
             for i, (x, y) in enumerate(xy)]
    bond_list = [{"i": a, "j": c, "length": float(np.hypot(*(xy[a] - xy[c]))), "p": None} for a, c in sorted(bonds)]
    return atoms, bond_list


def ring_systems(rings: list[Ring], atoms: list[CoreAtom]) -> list[list[int]]:
    g = nx.Graph()
    g.add_nodes_from(r.id for r in rings)
    for i, r in enumerate(rings):
        for q in rings[i + 1:]:
            if len(set(r.atoms) & set(q.atoms)) >= 2:
                g.add_edge(r.id, q.id)
    comps = [sorted(c) for c in nx.connected_components(g)]
    return sorted(comps, key=lambda c: -len({a for rid in c for a in rings[rid].atoms}))


# --------------------------------------------------------------------------- attachments
def _outward(atom: CoreAtom, rings: list[Ring]) -> np.ndarray:
    c = np.mean([[rings[r].cx, rings[r].cy] for r in atom.rings], axis=0)
    u = np.array([atom.x, atom.y]) - c
    return u / max(np.hypot(*u), 1e-9)


def probe_attachment(P: _Prep, atom: CoreAtom, u: np.ndarray, core_ref: float, h_ref: float,
                     t_range=(0.9, 2.8), vdw_rel: float = 0.3):
    t = np.arange(t_range[0], t_range[1] + 1e-9, 0.05)
    a = np.array([atom.x, atom.y])
    line = a + t[:, None] * u
    prof = _sample(P.D, line, P.px)
    k = int(prof.argmax())
    tv = np.arange(0, 6.0, 0.05)
    vprof = _sample(P.V, a + tv[:, None] * u, P.px)
    below = np.nonzero(vprof < vdw_rel)[0]
    extent = float(tv[below[0]]) if len(below) else float(tv[-1])
    hmax = float(_sample(P.H, line[k], P.px)[0]) - h_ref
    return float(prof[k] / max(core_ref, 1e-9)), float(t[k]), line[k], extent, hmax


def find_attachments(P: _Prep, rings, atoms, t_sub: float = 0.35, dist_range=(1.1, 2.4)) -> list[Attachment]:
    core_ref = float(np.median([a.strength for a in atoms])) if atoms else 1.0
    h_ref = float(np.median([a.height for a in atoms])) if atoms else 0.0
    out = []
    for at in atoms:
        if at.degree != 2 or len(at.rings) != 1:
            continue  # fusion atoms (3 ring bonds) cannot carry a substituent
        u = _outward(at, rings)
        s, d, xy, ext, hmax = probe_attachment(P, at, u, core_ref, h_ref)
        kind = "substituent" if (s >= t_sub and dist_range[0] <= d <= dist_range[1]) else "H/empty"
        out.append(Attachment(at.id, float(u[0]), float(u[1]), s, d, float(xy[0]), float(xy[1]), ext, hmax, kind))
    return out


# --------------------------------------------------------------------------- confidence
def member_support(members: list[AsdMaps], rings, atoms, bonds, attachments, b, t_closure, t_contrast, t_sub,
                   dist_range=(1.1, 2.4), vdw_rel: float = 0.3):
    M = len(members)
    ring_hits = np.zeros(len(rings))
    att_hits = np.zeros(len(attachments))
    for m in members:
        P = _prep(m, vdw_rel)
        for k, r in enumerate(rings):
            fr = fit_ring(P, (r.cx, r.cy), r.n, b, max_shift=0.5)
            ring_hits[k] += _accept(fr[5], fr[6], fr[7], t_closure, t_contrast)
        sm = _sample(P.D, np.array([[a.x, a.y] for a in atoms]), P.px) if atoms else []
        core_ref = float(np.median(sm)) if len(sm) else 1.0
        h_ref = float(np.median(_sample(P.H, np.array([[a.x, a.y] for a in atoms]), P.px))) if atoms else 0.0
        for k, at in enumerate(attachments):
            s, d, *_ = probe_attachment(P, atoms[at.atom], np.array([at.ux, at.uy]), core_ref, h_ref)
            att_hits[k] += s >= t_sub and dist_range[0] <= d <= dist_range[1]
    for r, h in zip(rings, ring_hits):
        r.p = float(h / M)
    for a in atoms:
        a.p = max((rings[r].p for r in a.rings), default=0.0)
    for bd in bonds:
        bd["p"] = max((r.p for r in rings if bd["i"] in r.atoms and bd["j"] in r.atoms), default=0.0)
    for at, h in zip(attachments, att_hits):
        frac = h / M
        at.p = float(frac if at.kind == "substituent" else 1 - frac)  # p of the reported kind


# --------------------------------------------------------------------------- molecule
def core_smiles(rings, atoms, bonds, attachments, system: list[int]) -> tuple[str, list[str]]:
    """Carbon skeleton of one ring system with [*] at substituent attachment points."""
    keep = sorted({a for rid in system for a in rings[rid].atoms})
    remap = {old: new for new, old in enumerate(keep)}
    sites = [Site(remap[i], atoms[i].x, atoms[i].y, 0.0, 0, 0, 0, 0) for i in keep]
    bl = [(remap[bd["i"]], remap[bd["j"]], bd["length"]) for bd in bonds if bd["i"] in remap and bd["j"] in remap]
    els = ["C"] * len(sites)
    for at in attachments:
        if at.kind == "substituent" and at.atom in remap:
            sites.append(Site(len(sites), at.x, at.y, 0.0, 0, 0, 0, 0))
            els.append("*")
            bl.append((remap[at.atom], len(sites) - 1, at.dist))
    try:
        mol, flags = build_molecule(sites, bl, els)
        return Chem.MolToSmiles(mol), flags
    except Exception as e:  # e.g. over-coordinated atoms from overlapping rings: report the bare skeleton
        rw = Chem.RWMol()
        for el in els:
            rw.AddAtom(Chem.Atom(el))
        for i, j, _ in bl:
            rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        return Chem.MolToSmiles(rw.GetMol(), canonical=False), [f"no valid Kekulé structure ({e}); SMILES is the single-bond skeleton"]


# --------------------------------------------------------------------------- entry point
def decode_core(mean: AsdMaps, members: list[AsdMaps] | None = None, b: float | None = None,
                t_closure: float = 0.35, t_contrast: float = 0.2, t_sub: float = 0.35,
                vdw_rel: float = 0.3, refine: bool = True) -> CoreResult:
    P = _prep(mean, vdw_rel)
    rings, b_fit, flags = detect_rings(P, b, t_closure, t_contrast)
    atoms, bonds = build_skeleton(P, rings, b_fit, refine)
    systems = ring_systems(rings, atoms)
    attachments = find_attachments(P, rings, atoms, t_sub)
    if members:
        member_support(members, rings, atoms, bonds, attachments, b_fit, t_closure, t_contrast, t_sub, vdw_rel=vdw_rel)
    res = CoreResult(rings, atoms, bonds, attachments, systems, b_fit, len(members or []), flags=flags,
                     params={"t_closure": t_closure, "t_contrast": t_contrast, "t_sub": t_sub, "vdw_rel": vdw_rel,
                             "refine": refine, "pixel_A": mean.pixel})
    if not rings:
        res.flags.append("no rings found")
        return res
    if len(systems) > 1:
        res.flags.append(f"{len(systems)} separate ring systems (sizes in rings: {[len(s) for s in systems]}); "
                         "the largest is reported as the core, others may be aryl side groups or false rings")
    try:
        res.smiles_core, f2 = core_smiles(rings, atoms, bonds, attachments, systems[0])
        res.flags += f2
    except Exception as e:  # sanitisation can fail for odd skeletons
        res.flags.append(f"core SMILES failed: {e}")
    lengths = np.array([bd["length"] for bd in bonds])
    if len(lengths) and ((lengths < 1.15) | (lengths > 1.7)).any():
        res.flags.append(f"{int(((lengths < 1.15) | (lengths > 1.7)).sum())} skeleton bond(s) outside 1.15-1.70 Å after refinement")
    return res
