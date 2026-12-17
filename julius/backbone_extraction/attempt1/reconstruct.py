"""Stage-1 reconstruction: ASD-AFM maps -> atom sites -> bonds -> RDKit molecule -> 3D.

Stage-1 simplifications (to be replaced in later stages):
  * one deterministic candidate, every heavy atom is carbon
  * bonds purely from 3D distance + max-valence pruning
  * bond orders from a Kekulé matching over ring atoms; non-ring atoms are sp3
  * 3D: observed (x, y, z) restrained, hydrogens added, MMFF relaxation

Handoff formats (JSON-serialisable): ``Site`` list and ``Candidate``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Geometry import Point3D
from scipy import ndimage
from skimage.feature import peak_local_max

from asdafm import AsdMaps


# --------------------------------------------------------------------------- sites
@dataclass
class Site:
    id: int
    x: float          # Å, map frame (x right, y down as in the image)
    y: float
    z: float          # Å, relative to the median site height (core plane ~ 0)
    disk: float       # atomic-disk peak value
    height: float     # raw height-map value at the site
    vdw: float        # vdW-map value at the site
    strength: float   # detection-map value / threshold (>1 = detected)
    p_exist: float | None = None  # fraction of ensemble members that detect this site (ensemble.py)


def detection_map(maps: AsdMaps, mask: np.ndarray, mode: str = "height*disks") -> np.ndarray:
    """Map whose local maxima are atoms.

    On experimental data the atomic-disk map blurs neighbouring atoms into blobs,
    while the height map has sharp per-atom peaks (hexagons resolved). The product
    keeps the height map's sharpness and suppresses height-map noise outside atoms.
    """
    def norm(m):
        return (m / max(np.percentile(m[mask], 99.5), 1e-9)).clip(0, None) if mask.any() else m

    if mode == "disks":
        return maps.atomic_disks
    if mode == "height":
        return maps.height_map
    if mode == "height*disks":
        return norm(maps.height_map) * norm(maps.atomic_disks)
    raise ValueError(mode)


def detect_sites(
    maps: AsdMaps,
    min_sep_A: float = 0.8,
    rel_threshold: float = 0.08,
    vdw_rel: float = 0.25,
    border_A: float = 1.0,
    mode: str = "height*disks",
) -> list[Site]:
    """Local maxima of the detection map inside the molecule mask (vdW map)."""
    px = maps.pixel
    disks, vdw, hmap = maps.atomic_disks, maps.vdw_spheres, maps.height_map
    mask = vdw > vdw_rel * np.percentile(vdw, 99.9)
    det = detection_map(maps, mask, mode)
    robust_max = np.percentile(det[mask], 99.5) if mask.any() else det.max()
    thr = rel_threshold * robust_max

    peaks = peak_local_max(
        np.where(mask, det, det.min()),
        min_distance=max(1, int(round(min_sep_A / px))),
        threshold_abs=thr,
        exclude_border=max(1, int(round(border_A / px))),
    )
    sites = []
    r = 2
    for k, (i, j) in enumerate(peaks):
        win = det[max(i - r, 0): i + r + 1, max(j - r, 0): j + r + 1]
        w = np.clip(win - thr, 0, None)
        ii, jj = np.mgrid[max(i - r, 0): i + r + 1, max(j - r, 0): j + r + 1]
        ci, cj = (ii * w).sum() / w.sum(), (jj * w).sum() / w.sum()
        sites.append(Site(
            id=k, x=float(cj * px), y=float(ci * px), z=0.0,
            disk=float(disks[i, j]), height=float(ndimage.map_coordinates(hmap, [[ci], [cj]], order=1)[0]),
            vdw=float(vdw[i, j]), strength=float(det[i, j] / thr),
        ))
    if sites:
        h0 = np.median([s.height for s in sites])
        for s in sites:
            s.z = float(s.height - h0)
    return sites


# --------------------------------------------------------------------------- bonds
def find_bonds(sites: list[Site], max_len: float = 2.0, max_valence: int = 4, max_valence_flat: int = 3) -> list[tuple[int, int, float]]:
    """Distance-based bonds; prune the longest bonds of over-coordinated atoms."""
    xyz = np.array([[s.x, s.y, s.z] for s in sites])
    if len(xyz) < 2:
        return []
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    cand = sorted((d[i, j], i, j) for i in range(len(sites)) for j in range(i + 1, len(sites)) if d[i, j] < max_len)
    # atoms near the core plane are treated as flat (sp2) -> max 3 neighbours
    cap = [max_valence_flat if abs(s.z) < 0.3 else max_valence for s in sites]
    deg = [0] * len(sites)
    bonds = []
    for dist, i, j in cand:  # shortest first: greedy keeps the most plausible bonds
        if deg[i] < cap[i] and deg[j] < cap[j]:
            bonds.append((i, j, float(dist)))
            deg[i] += 1
            deg[j] += 1
    return bonds


def prune_fragments(sites: list[Site], bonds, min_size: int = 3):
    """Keep connected fragments with >= min_size atoms.

    Returns (sites, bonds, unassigned_sites, kept_old_indices); kept sites are re-numbered 0..n-1
    and ``kept_old_indices[new] = old``.
    """
    g = nx.Graph([(i, j) for i, j, _ in bonds])
    g.add_nodes_from(range(len(sites)))
    keep = sorted(a for comp in nx.connected_components(g) if len(comp) >= min_size for a in comp)
    remap = {old: new for new, old in enumerate(keep)}
    kept = []
    for old in keep:
        s = sites[old]
        kept.append(Site(**{**asdict(s), "id": remap[old]}))
    kept_bonds = [(remap[i], remap[j], d) for i, j, d in bonds if i in remap and j in remap]
    unassigned = [sites[a] for a in range(len(sites)) if a not in remap]
    return kept, kept_bonds, unassigned, keep


# --------------------------------------------------------------------------- molecule
@dataclass
class Candidate:
    smiles: str
    formula: str
    atoms: list[dict]          # {"id", "element", "x", "y", "z", "site"} (site=None for H)
    bonds: list[dict]          # {"i", "j", "order"}
    score: float | None = None
    flags: list[str] = field(default_factory=list)
    source: dict = field(default_factory=dict)

    def to_json(self, path: str | Path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))


def build_molecule(sites: list[Site], bonds: list[tuple[int, int, float]], elements: list[str] | None = None) -> tuple[Chem.Mol, list[str]]:
    """Heavy-atom graph -> sanitised RDKit molecule (implicit H), plus flags."""
    flags = []
    elements = elements or ["C"] * len(sites)
    rw = Chem.RWMol()
    for el in elements:
        rw.AddAtom(Chem.Atom(el))
    for i, j, _ in bonds:
        rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)

    # bond orders: maximum matching (Kekulé structure) on atoms in 5-7 membered rings
    g = nx.Graph([(i, j) for i, j, _ in bonds])
    g.add_nodes_from(range(len(sites)))
    ring_atoms = {a for cyc in nx.minimum_cycle_basis(g) if 5 <= len(cyc) <= 7 for a in cyc}
    odd_rings = [cyc for cyc in nx.minimum_cycle_basis(g) if len(cyc) not in (5, 6, 7)]
    if odd_rings:
        flags.append(f"{len(odd_rings)} ring(s) of unusual size {sorted({len(c) for c in odd_rings})}")
    flat = {a for a in ring_atoms if g.degree(a) <= 3}
    sub = g.subgraph(flat)
    matching = nx.max_weight_matching(sub, maxcardinality=True)
    for i, j in matching:
        rw.GetBondBetweenAtoms(int(i), int(j)).SetBondType(Chem.BondType.DOUBLE)
    unmatched = [a for a in flat if not any(a in e for e in matching)]
    tri_unmatched = [a for a in unmatched if g.degree(a) == 3]
    if tri_unmatched:
        flags.append(f"{len(tri_unmatched)} ring atom(s) with 3 bonds but no Kekulé partner (sp3/radical) -> missing or extra atom? sites {sorted(tri_unmatched)}")

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        flags.append(f"{len(frags)} disconnected fragments (sizes {sorted(len(f) for f in frags)})")
    return mol, flags


def embed_3d(mol: Chem.Mol, sites: list[Site], restraint_A: float = 0.25, force: float = 100.0) -> tuple[Chem.Mol, list[str]]:
    """Place heavy atoms at the observed sites, add H, MMFF-relax with position restraints."""
    flags = []
    conf = Chem.Conformer(mol.GetNumAtoms())
    for a, s in enumerate(sites):
        conf.SetAtomPosition(a, Point3D(s.x, -s.y, s.z))  # flip y -> right-handed frame (image y points down)
    mol = Chem.Mol(mol)
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    molH = Chem.AddHs(mol, addCoords=True)

    props = AllChem.MMFFGetMoleculeProperties(molH)
    ff = AllChem.MMFFGetMoleculeForceField(molH, props) if props is not None else None
    if ff is None:
        ff = AllChem.UFFGetMoleculeForceField(molH)
        flags.append("MMFF unavailable, used UFF")
    if ff is None:
        flags.append("no force field; coordinates unrelaxed")
        return molH, flags
    for a in range(mol.GetNumAtoms()):
        ff.MMFFAddPositionConstraint(a, restraint_A, force) if props is not None else ff.UFFAddPositionConstraint(a, restraint_A, force)
    ff.Minimize(maxIts=2000)
    return molH, flags


def make_candidate(sites: list[Site], bonds, source: dict | None = None,
                   bond_probs: dict[tuple[int, int], float] | None = None) -> tuple[Candidate, Chem.Mol]:
    mol, flags = build_molecule(sites, bonds)
    molH, f2 = embed_3d(mol, sites)
    flags += f2
    molH = Chem.Mol(molH)
    Chem.Kekulize(molH, clearAromaticFlags=True)  # explicit 1/2 bond orders in outputs
    pos = molH.GetConformer().GetPositions()
    atoms = [
        {"id": a.GetIdx(), "element": a.GetSymbol(), "x": round(float(pos[a.GetIdx(), 0]), 3),
         "y": round(float(pos[a.GetIdx(), 1]), 3), "z": round(float(pos[a.GetIdx(), 2]), 3),
         "site": a.GetIdx() if a.GetIdx() < len(sites) else None,
         "p_exist": sites[a.GetIdx()].p_exist if a.GetIdx() < len(sites) else None}
        for a in molH.GetAtoms()
    ]
    bp = bond_probs or {}
    bonds_out = []
    for b in molH.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p = bp.get((min(i, j), max(i, j))) if i < len(sites) and j < len(sites) else None
        bonds_out.append({"i": i, "j": j, "order": b.GetBondTypeAsDouble(), "p_bond": p})
    cand = Candidate(
        smiles=Chem.MolToSmiles(mol),
        formula=rdMolDescriptors.CalcMolFormula(molH),
        atoms=atoms, bonds=bonds_out, flags=flags, source=source or {},
    )
    return cand, molH


def write_outputs(cand: Candidate, molH: Chem.Mol, outdir: Path, stem: str = "candidate_0"):
    outdir.mkdir(parents=True, exist_ok=True)
    cand.to_json(outdir / f"{stem}.json")
    Chem.MolToXYZFile(molH, str(outdir / f"{stem}.xyz"))
    molH.SetProp("_Name", cand.smiles)
    with Chem.SDWriter(str(outdir / f"{stem}.sdf")) as w:
        w.write(molH)
