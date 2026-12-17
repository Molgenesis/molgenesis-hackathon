"""Figure: ASD-AFM -> ring-centre skeleton extraction on the four molecules with known structures.

Rows: TOAT-Cl-2Br, TOAT (COR-TOAT), H2Pc, PTCDA.
Columns: closest Δf input slice | ASD-AFM atomic disks (ensemble mean) |
         extracted skeleton on height x disks | true structure.
Verdict per row from a ring-graph comparison (rings of size 5-7, fused = sharing a bond).

    python julius/attempt1/figures/make_known_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE.parents[1] / "attempt2"))  # ground-truth helpers
from groundtruth import NAMED, compare_ring_graphs, ring_graph_from_mol  # noqa: E402

ROWS = [  # (results folder, ground-truth key, title)
    ("TOAT-Cl-2Br_411-434", "TOAT-Cl-2Br", "TOAT-Cl-2Br"),
    ("Au111-COR-TOAT182", "TOAT", "TOAT (COR-TOAT)"),
    ("H2Pc_115-124", "H2Pc", "H2Pc"),
    ("PTCDA_Z3-12", "PTCDA", "PTCDA"),
]
INK, MUTED, ACCENT = "#1a1a1a", "#5f6368", "#f28c28"


def pred_graph(core):
    g = nx.Graph()
    rings = core["rings"]
    for k, r in enumerate(rings):
        g.add_node(k, size=r["n"])
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(set(rings[i]["atoms"]) & set(rings[j]["atoms"])) >= 2:
                g.add_edge(i, j)
    return g


def hist(g):
    sizes = [d["size"] for _, d in g.nodes(data=True)]
    return ", ".join(f"{sizes.count(s)}×{s}" for s in (5, 6, 7) if sizes.count(s)) or "none"


def structure_image(smiles):
    m = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(m)
    opts = Draw.MolDrawOptions()
    opts.bondLineWidth = 2
    opts.clearBackground = True
    return Draw.MolToImage(m, size=(520, 520), options=opts)


def main():
    fig, axs = plt.subplots(len(ROWS), 4, figsize=(15, 3.9 * len(ROWS)),
                            gridspec_kw={"wspace": 0.06, "hspace": 0.32, "top": 0.935})
    cols = ["closest Δf slice (ASD-AFM input)", "ASD-AFM atomic disks", "extracted rings + bonds", "true structure"]
    for c, t in enumerate(cols):
        axs[0, c].set_title(t, fontsize=11, color=INK, pad=10)

    for r, (folder, key, title) in enumerate(ROWS):
        d = RES / folder
        z = np.load(d / "maps.npz")
        core = json.loads((d / "core.json").read_text())
        px = float(z["pixel"])
        X, disks, hmap, vdw = z["X"], z["mean_atomic_disks"], z["mean_height_map"], z["mean_vdw_spheres"]
        mask = vdw > 0.3 * np.percentile(vdw, 99.9)
        norm = lambda a: np.clip(a / max(np.percentile(a[mask], 99.5), 1e-9), 0, None)  # noqa: E731
        det = norm(hmap) * norm(disks)
        ext = (0, disks.shape[1] * px, disks.shape[0] * px, 0)

        atoms = np.array([[a["x"], a["y"]] for a in core["atoms"]])
        # common crop around the molecule (vdW mask), not around the extracted atoms
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min() * px - 1, xs.max() * px + 1, ys.min() * px - 1, ys.max() * px + 1
        side = max(x1 - x0, y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

        axs[r, 0].imshow(X[..., -1], cmap="gray", extent=ext)
        axs[r, 1].imshow(disks, cmap="gray", extent=ext)
        axs[r, 2].imshow(det, cmap="gray", extent=ext, vmax=np.percentile(det, 99.7))
        for b in core["bonds"]:
            p, q = atoms[b["i"]], atoms[b["j"]]
            axs[r, 2].plot([p[0], q[0]], [p[1], q[1]], "-", color=ACCENT, lw=2.2, solid_capstyle="round")
        if len(atoms):
            axs[r, 2].scatter(*atoms.T, s=22, c=ACCENT, edgecolors="white", linewidths=0.8, zorder=3)
        for c in range(3):
            axs[r, c].set_xlim(cx - side / 2, cx + side / 2)
            axs[r, c].set_ylim(cy + side / 2, cy - side / 2)

        axs[r, 3].imshow(structure_image(NAMED[key]))

        # verdict from ring graphs
        gp, gt = pred_graph(core), ring_graph_from_mol(Chem.MolFromSmiles(NAMED[key]))
        m = compare_ring_graphs(gp, gt)
        sp = sorted((len(c) for c in nx.connected_components(gp)), reverse=True)
        st = sorted((len(c) for c in nx.connected_components(gt)), reverse=True)
        ok = m["exact"]
        verdict = "Correct ring skeleton" if ok else "Wrong ring skeleton"
        detail = (f"found {m['n_pred']} rings ({hist(gp)}), fused systems {sp}\n"
                  f"true  {m['n_true']} rings ({hist(gt)}), fused systems {st}\n"
                  f"fitted bond length {core['b_fit']:.2f} Å (true ≈ 1.40)")
        axs[r, 0].text(-0.08, 0.5, title, transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center",
                       fontsize=12, fontweight="bold", color=INK)
        axs[r, 2].text(0.0, -0.04, f"{verdict}\n{detail}", transform=axs[r, 2].transAxes, ha="left", va="top",
                       fontsize=8.3, color=INK if ok else INK, family="DejaVu Sans",
                       bbox=dict(boxstyle="round,pad=0.35", fc="#eef6ee" if ok else "#fbeeee", ec="none"))
        for a in axs[r]:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)

    fig.suptitle("ASD-AFM + ring-centre decoding: works on the triangulenes, fails on H2Pc and PTCDA",
                 fontsize=14, color=INK, y=0.995)
    fig.text(0.5, 0.965,
             "TOAT rows use full multi-height GXSM series; H2Pc has one usable height window plus contamination; "
             "PTCDA only exists as 8-bit per-slice-scaled PNG slices with unknown height step.",
             ha="center", fontsize=9.5, color=MUTED)
    out = HERE / "asdafm_known_molecules.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
