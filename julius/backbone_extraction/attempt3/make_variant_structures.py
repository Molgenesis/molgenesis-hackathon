"""Figure: the backbone variants of one paper structure (2D graph + side view of the simulated geometry).

    python julius/attempt3/make_variant_structures.py F10-4

Writes results/<key>/variant_structures.png. Top row: 2D structure with the atoms that differ between
variants highlighted (amber = sp3 CH/CH2 as drawn, cyan = dehydrogenated sp2). Bottom row: side view
(long in-plane axis vs height) of the R = H geometry exactly as it is fed to ppafm.
"""

from __future__ import annotations

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from backbones import BACKBONES, substitute
from simulate import OUT, VARIANTS, geometry

INK, MUTED = "#1a1a1a", "#5f6368"
SP3, DEH = "#f59f00", "#22d3ee"          # amber: sp3 as drawn, cyan: dehydrogenated
ELEM = {6: "#3c4043", 8: "#d93025", 7: "#1a73e8", 1: "#bdc1c6"}

DESCR = {
    ("drawn", "mmff"): "as drawn in the paper,\nMMFF gas-phase geometry",
    ("drawn", "flat"): "as drawn, heavy atoms pressed\nonto the plane, H re-optimized",
    ("dh-bridge", "mmff"): "bridge CH2-CH (C25, C26)\ndehydrogenated (-2H)",
    ("dh-5ring", "mmff"): "five-ring CH2-CH2 (C27, C28)\ndehydrogenated (-2H)",
    ("dh-all", "mmff"): "both dehydrogenated (-4H),\nfully conjugated",
}


def atom_index(spec):
    """Spec atom label -> RDKit atom index (build() adds graph nodes in ring order)."""
    g = nx.Graph()
    for ring in spec.rings:
        names = ring.split()
        g.add_edges_from(zip(names, names[1:] + names[:1]))
    g.add_edges_from(spec.edges)
    return {a: i for i, a in enumerate(g)}


def draw_2d(mol, coords_from, hl):
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    m.AddConformer(Chem.Conformer(coords_from.GetConformer()), assignId=True)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", f"R{a.GetAtomMapNum()}")
            a.SetAtomMapNum(0)
    d = rdMolDraw2D.MolDraw2DCairo(460, 400)
    o = d.drawOptions()
    o.addStereoAnnotation = False
    o.highlightRadius = 0.45
    o.bondLineWidth = 2
    colors = {i: matplotlib.colors.to_rgb(c) for i, c in hl.items()}
    d.DrawMolecule(m, highlightAtoms=list(hl), highlightAtomColors=colors, highlightBonds=[])
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


def side_view(ax, mh, xyz, hl, xlim):
    for b in mh.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        h = 1 in (mh.GetAtomWithIdx(u).GetAtomicNum(), mh.GetAtomWithIdx(v).GetAtomicNum())
        ax.plot(xyz[[u, v], 0], xyz[[u, v], 2], color="#dadce0" if h else "#80868b", lw=0.8 if h else 1.4,
                zorder=1)
    Z = np.array([a.GetAtomicNum() for a in mh.GetAtoms()])
    order = np.argsort(xyz[:, 1])                     # paint back-to-front (y = depth)
    for i in order:
        c = hl.get(i, ELEM.get(Z[i], INK))
        ax.scatter(xyz[i, 0], xyz[i, 2], s=16 if Z[i] == 1 else 30, color=c, edgecolor="white", linewidths=0.5,
                   zorder=2 + (i in hl))
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 3)), zorder=0)
    heavy, hyd = Z > 1, Z == 1
    zh, zH = np.abs(xyz[heavy, 2]).max(), xyz[hyd, 2].max()
    ax.set_title(f"heavy atoms |z| ≤ {zh:.2f} Å\nhighest H z = {zH:.2f} Å", fontsize=8.5, color=INK, pad=4)
    ax.set_xlim(*xlim)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect(2.5)                                 # vertical exaggeration x2.5
    ax.set_yticks([-1.5, 0, 1.5])
    ax.set_xlabel("long in-plane axis (Å)", fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main(key):
    bb = next(b for b in BACKBONES if b.key == key)
    lab2idx = atom_index(bb.spec)
    drawn_sp3 = {lab2idx[a] for a in bb.spec.sp3.split()}
    ref = Chem.Mol(bb.mol)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(ref)
    variants = VARIANTS.get(key, [("drawn", "mmff")])

    geoms = []
    for vname, gmode in variants:
        mol = bb.variant_mol(vname)
        sp3 = {lab2idx[a] for a in (bb.spec.sp3 if vname == "drawn" else bb.variants[vname]).split()}
        hl = {i: SP3 for i in sp3} | {i: DEH for i in drawn_sp3 - sp3}
        choice = {k: "H" for k in range(1, len(bb.spec.r_sites) + 1)}
        xyz, Z, q, mh = geometry(substitute(mol, choice), return_mol=True, flat=(gmode == "flat"))
        geoms.append((vname, gmode, mol, hl, xyz, mh))
    xmax = max(np.abs(g[4][:, 0]).max() for g in geoms) + 0.8

    n = len(variants)
    fig, axs = plt.subplots(2, n, figsize=(3.4 * n, 6.6), gridspec_kw=dict(height_ratios=[1.45, 1], hspace=0.22,
                                                                           wspace=0.12))
    for c, (vname, gmode, mol, hl, xyz, mh) in enumerate(geoms):
        ax = axs[0, c]
        ax.imshow(draw_2d(mol, ref, hl))
        ax.axis("off")
        ax.set_title(f"{vname}/{gmode}\n{CalcMolFormula(substitute(mol, {1: 'H', 2: 'H'}))} (R = H)",
                     fontsize=10, color=INK)
        ax.text(0.5, -0.02, DESCR.get((vname, gmode), ""), transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color=MUTED)
        side_view(axs[1, c], mh, xyz, {i: hl[i] for i in hl}, (-xmax, xmax))
        if c == 0:
            axs[1, c].set_ylabel("height above\naromatic plane (Å)", fontsize=8, color=MUTED)
    handles = [plt.Line2D([], [], marker="o", ls="", color=SP3, ms=8, label="sp3 carbon (CH / CH2)"),
               plt.Line2D([], [], marker="o", ls="", color=DEH, ms=8, label="dehydrogenated (sp2)"),
               plt.Line2D([], [], marker="o", ls="", color=ELEM[8], ms=6, label="O"),
               plt.Line2D([], [], marker="o", ls="", color=ELEM[1], ms=5, label="H")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{bb.paper}: backbone variants simulated with ppafm (top: graph, bottom: side view of the "
                 f"R = H geometry, height exaggerated x2.5; tip approaches from +z)", fontsize=12, color=INK, y=0.995)
    out = OUT / key / "variant_structures.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", nargs="?", default="F10-4")
    main(ap.parse_args().key)
