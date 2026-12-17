"""Ground-truth structures and ring graphs for backbone evaluation.

Sources
-------
* Named molecules (TOAT, TOAT-Cl-2Br, PTCDA, H2Pc): SMILES from their names.
  TOAT-Cl-2Br halogen positions are inferred (they do not affect the ring graph).
* CPTsample: the organisers' ChemDraw files. Each structure is labelled with its
  scan number ("CPT-TS 162", "PP-TI108"); a label is assigned to the fragment
  whose bounding box is closest to the label position. When several fragments
  share a label (e.g. "PP-TI112.1 / PP-TI112.n") the one with most rings is kept.

Ring graph
----------
Nodes = rings of size 5-7 from RDKit's SSSR (macrocycles such as the inner ring
of phthalocyanine are ignored: an AFM backbone extractor sees 5-7 rings), with
node attribute ``size``. Edges = fused rings (sharing a bond).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from paths import DEFAULT as DATA  # noqa: E402  (HRAFM_DATA overrides, see paths.py)
import os  # noqa: E402

DATA = Path(os.environ.get("HRAFM_DATA", DATA))
CDX = DATA / "CPTsample" / "CDXMLs"

NAMED = {
    "TOAT": "c1cc2C(=O)c3cccc4C(=O)c5cccc6C(=O)c(c1)c2n(c34)c56",  # C21H9NO3, carbonyl bridges (organizers' reference)
    "TOAT-Cl-2Br": "Clc1cc2C(=O)c3cc(Br)cc4C(=O)c5cc(Br)cc6C(=O)c(c1)c2n(c34)c56",  # C21H6Br2ClNO3
    "PTCDA": "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56",
    "H2Pc": "C1=CC=C2C(=C1)C3=NC4=C5C=CC=CC5=C(N4)N=C6C7=CC=CC=C7C(=N6)N=C8C9=CC=CC=C9C(=N8)N=C2N3",
}


def ring_graph_from_mol(mol: Chem.Mol, sizes=(5, 6, 7)) -> nx.Graph:
    mol = Chem.Mol(mol)
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    rings = [set(r) for r in Chem.GetSymmSSSR(mol) if len(r) in sizes]
    g = nx.Graph()
    for i, r in enumerate(rings):
        g.add_node(i, size=len(r))
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 2:
                g.add_edge(i, j)
    return g


def _frag_info(root):
    """fragment id -> (atom xy array) for top-level fragments."""
    out = {}
    for frag in root.iter("fragment"):
        pts = []
        for n in frag.findall("n"):
            p = n.get("p")
            if p:
                pts.append([float(v) for v in p.split()[:2]])
        if pts:
            out[frag.get("id")] = np.array(pts)
    return out


def _labels(root):
    out = []
    for t in root.iter("t"):
        txt = "".join(s.text or "" for s in t.iter("s")).strip()
        if re.search(r"(TS|TI)\s*\d", txt) and t.get("p"):
            out.append((txt, np.array([float(v) for v in t.get("p").split()[:2]])))
    return out


def _bbox_dist(pt, xy):
    lo, hi = xy.min(0), xy.max(0)
    d = np.maximum(np.maximum(lo - pt, pt - hi), 0)
    return float(np.hypot(*d))


@lru_cache(maxsize=None)
def cdxml_structures(fname: str) -> dict[str, Chem.Mol]:
    """label (normalised, e.g. 'CPT-TS162', 'PP-TI112') -> RDKit mol."""
    path = CDX / fname
    mols = [m for m in Chem.MolsFromCDXMLFile(str(path), sanitize=False, removeHs=False) if m is not None]
    by_id = {m.GetProp("CDXML_FRAG_ID"): m for m in mols if m.HasProp("CDXML_FRAG_ID")}
    root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff \r\n\t"))
    frags = {k: v for k, v in _frag_info(root).items() if k in by_id}
    out = {}
    for txt, pt in _labels(root):
        cands = sorted(frags, key=lambda k: _bbox_dist(pt, frags[k]))[:3]
        best_d = _bbox_dist(pt, frags[cands[0]])
        near = [k for k in cands if _bbox_dist(pt, frags[k]) <= best_d + 15]  # ~ one bond length in pt units
        k = max(near, key=lambda k: ring_graph_from_mol(by_id[k]).number_of_nodes())
        for line in txt.splitlines():
            m = re.search(r"(CPT|PP)-?\s*(TS|TI|I)\s*(\d+)", line)
            if m:
                key = f"{m.group(1)}-{m.group(2)}{int(m.group(3)):03d}"
                out.setdefault(key, by_id[k])
    return out


def ground_truth(key: str) -> Chem.Mol | None:
    """key: a NAMED molecule or a scan label like 'CPT-TS162' / 'PP-TI033'."""
    if key in NAMED:
        return Chem.MolFromSmiles(NAMED[key])
    for f in ("CPT-TS-structures.cdxml", "PP-TI-structures.cdxml", "CPT-TI-structures.cdxml", "PP-TS-structures.cdxml"):
        if (CDX / f).exists():
            s = cdxml_structures(f)
            if key in s:
                return s[key]
    return None


def compare_ring_graphs(pred: nx.Graph, true: nx.Graph, timeout: float = 5.0) -> dict:
    """Exact match (isomorphic incl. ring sizes) and graph edit distance."""
    nm = lambda a, b: a["size"] == b["size"]  # noqa: E731
    iso = nx.is_isomorphic(pred, true, node_match=nm)
    ged = 0.0 if iso else nx.graph_edit_distance(
        pred, true, node_subst_cost=lambda a, b: 0 if a["size"] == b["size"] else 1, timeout=timeout)
    hist = lambda g: {s: sum(1 for _, d in g.nodes(data=True) if d["size"] == s) for s in (5, 6, 7)}  # noqa: E731
    return {"exact": bool(iso), "ged": None if ged is None else float(ged),
            "n_pred": pred.number_of_nodes(), "n_true": true.number_of_nodes(),
            "sizes_pred": hist(pred), "sizes_true": hist(true)}


if __name__ == "__main__":
    import sys
    keys = sys.argv[1:] or list(NAMED) + ["CPT-TS162", "CPT-TS202", "CPT-TS206", "CPT-TS282", "CPT-TS306", "CPT-TS333",
                                          "CPT-TS382", "CPT-TS509", "PP-TI033", "PP-TI108", "PP-TI112", "PP-TI132", "PP-TI160"]
    for k in keys:
        m = ground_truth(k)
        if m is None:
            print(f"{k:12s} -- not found")
            continue
        g = ring_graph_from_mol(m)
        print(f"{k:12s} rings {g.number_of_nodes():2d} sizes {sorted(d['size'] for _, d in g.nodes(data=True))} "
              f"systems {sorted((len(c) for c in nx.connected_components(g)), reverse=True)}  {Chem.MolToSmiles(m)[:70]}")
