"""Substituent sites, labels and aligned patches (shared by training and experimental evaluation).

A *site* is a ring atom with exactly one exocyclic neighbour (an H or a substituent). Its label is the
substituent class; its outward direction is the in-plane vector from the ring atom to that neighbour.
Patches follow the teammates' site frame (src/molgenesis/site_patches.py): 28 x 28 samples at 0.18 A,
columns pointing outward from the ring atom, centre 1.35 A outward.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from scipy.ndimage import gaussian_filter, map_coordinates

WIDTH, STEP_A, CENTER_A = 28, 0.18, 1.35
CLASSES = ["H", "CH3", "OH", "NH2", "halogen", "C=O", "COOH", "CHO", "OCH3"]


def substituent_class(mol, ring_atom, sub):
    """Class of the exocyclic neighbour ``sub`` (Atom) of ring atom ``ring_atom`` (Atom), or None."""
    z = sub.GetAtomicNum()
    bond = mol.GetBondBetweenAtoms(ring_atom.GetIdx(), sub.GetIdx())
    heavy = [n for n in sub.GetNeighbors() if n.GetIdx() != ring_atom.GetIdx() and n.GetAtomicNum() > 1]
    nH = sub.GetTotalNumHs(includeNeighbors=True)
    if z == 1:
        return "H"
    if z in (9, 17, 35, 53):
        return "halogen"
    if z == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
        return "C=O"
    if z == 8 and nH == 1 and not heavy:
        return "OH"
    if z == 8 and len(heavy) == 1 and heavy[0].GetAtomicNum() == 6 and heavy[0].GetTotalNumHs(includeNeighbors=True) == 3:
        return "OCH3"
    if z == 7 and nH == 2 and not heavy:
        return "NH2"
    if z == 6 and not sub.IsInRing():
        if nH == 3 and not heavy:
            return "CH3"
        os_ = [n for n in heavy if n.GetAtomicNum() == 8]
        dbl = [n for n in os_ if mol.GetBondBetweenAtoms(sub.GetIdx(), n.GetIdx()).GetBondType() == Chem.BondType.DOUBLE]
        if len(heavy) == 2 and len(os_) == 2 and len(dbl) == 1:
            single = [n for n in os_ if n not in dbl][0]
            if single.GetTotalNumHs(includeNeighbors=True) == 1:
                return "COOH"
        if len(heavy) == 1 and len(dbl) == 1 and nH == 1:
            return "CHO"
    return None


def find_sites(mol_h, xyz, min_inplane=0.5):
    """[(ring atom idx, label, unit outward (dx, dy))] for an H-explicit mol with coordinates xyz (A)."""
    out = []
    for a in mol_h.GetAtoms():
        if not a.IsInRing() or a.GetAtomicNum() not in (6, 7):
            continue
        exo = [n for n in a.GetNeighbors() if not mol_h.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).IsInRing()]
        if len(exo) != 1:
            continue
        lab = substituent_class(mol_h, a, exo[0])
        if lab is None:
            continue
        v = xyz[exo[0].GetIdx(), :2] - xyz[a.GetIdx(), :2]
        nv = float(np.hypot(*v))
        if nv < min_inplane:                     # substituent points mostly up/down: no in-plane direction
            continue
        out.append((a.GetIdx(), lab, v / nv))
    return out


def sample_patch(img, origin_xy, pix, site_xy, outward, blur_px=0.0):
    """Bilinear 28 x 28 patch from one image in the site frame.

    img[row, col] with col = (x - origin_x) / pix, row = (y - origin_y) / pix (A).
    Columns of the patch point outward, rows to the left of the outward direction.
    """
    if blur_px > 0:
        img = gaussian_filter(img, blur_px)
    t = (np.arange(WIDTH) - (WIDTH - 1) / 2) * STEP_A
    fwd = t[None, :] + CENTER_A                 # along outward
    left = t[:, None]                            # perpendicular
    dx, dy = outward
    x = site_xy[0] + fwd * dx - left * dy
    y = site_xy[1] + fwd * dy + left * dx
    cols, rows = (x - origin_xy[0]) / pix, (y - origin_xy[1]) / pix
    valid = (rows >= 0) & (rows <= img.shape[0] - 1) & (cols >= 0) & (cols <= img.shape[1] - 1)
    p = map_coordinates(img, [rows, cols], order=1, mode="nearest")
    return p.astype(np.float32), valid


def normalize(patches):
    """Per patch and channel: zero mean, unit std (signed contrast kept), clipped to +-4."""
    p = patches - patches.mean(axis=(-2, -1), keepdims=True)
    p = p / (p.std(axis=(-2, -1), keepdims=True) + 1e-6)
    return np.clip(p, -4, 4).astype(np.float32)
