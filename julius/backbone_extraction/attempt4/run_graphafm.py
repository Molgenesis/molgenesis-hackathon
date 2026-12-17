"""Zero-shot test of the pretrained Graph-AFM model (Oinonen et al., MRS Bulletin 2022) on our data.

    python julius/attempt4/run_graphafm.py

Inputs (128 x 128 px x 10 slices, 0.125 A/px = 16 A, dz = 0.1 A, far -> close, per-slice normalized):
  * controls simulated with ppafm at Graph-AFM's training settings (PTCDA = Graph-AFM's own example;
    Fig. 10 #4 with R = H, flattened); closest tip height H_SIM calibrated on PTCDA (--calibrate)
  * experimental molecules with known structure (TOAT-Cl-2Br, TOAT, H2Pc, PTCDA) and Meteorite-04
    (scans 729-743), every 1 A height window of each series (step WIN_STEP); crop centred on the
    ASD-AFM atom map of the same data
  * ASD-AFM results for the same data from the attempt-1 pipeline (julius/attempt1/results, and
    results/asdafm/ for Meteorite-04), scored with the same ring-graph metric

Each input is predicted 5 times: weights 'random' (clean, + 2 noise draws), 'y' and 'z' (with their
build orders). Output: results/graphafm_vs_asdafm.{png,json}, results/graphafm_height_windows.png,
results/graphafm_position_grids.png (+ position_grids.npz); `--calibrate` writes results/calibration_ptcda.json.

Fixes needed to run the 2022 code here (see also Graph-AFM/src patches marked 'numpy>=1.25 fix'):
  * the per-call multiprocessing pool in the C template matcher is replaced by a serial loop (Windows)
  * the image must be exactly 128 x 128 px and the prediction box must start at (2, 2) A, as in training:
    the attention query is a spatial map interpolated to the image size and the query MLP sees absolute
    coordinates; with other crops atom positions stay right but classes and bonds break

Frames: Graph-AFM works in X[x, y, z] with y pointing up (ProbeParticleModel convention); our image
stacks are [row, col] with rows pointing down, so X_graph = X_img[::-1].transpose(1, 0, 2).
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
J = HERE.parent
GA = HERE / "Graph-AFM"
sys.path[:0] = [str(GA / "src"), str(J / "attempt1"), str(J / "attempt2"), str(J / "attempt3")]
torch.load = functools.partial(torch.load, weights_only=False, map_location="cpu")  # 2022 pickles

from models import load_pretrained_model  # noqa: E402  (Graph-AFM)
import utils as _ga_utils  # noqa: E402
from c.bindings import match_template as _match_template  # noqa: E402

# Graph-AFM spins up an mp.Pool(cpu_count) on every peak search; on Windows (spawn) every worker
# re-imports torch/matplotlib and the system runs out of handles. Batch size is 1 -> run serially.
_ga_utils.match_template_pool = lambda arrays, template, method="mad": np.stack(
    [_match_template(a, template, method) for a in arrays], axis=0)

from groundtruth import NAMED, compare_ring_graphs, ring_graph_from_mol  # noqa: E402

OUT = HERE / "results"
DATA = J.parent / "2026-SPM-Hackaton" / "2026-SPM-Hackaton" / "HRAFM-exp-images"
PIX = 0.125            # Graph-AFM training pixel (16 A / 128 px)
CROP = 16.0            # A, square crop (128 px): the attention query is a spatial map interpolated to the
                       # image size, so the image must span exactly the training extent (16 A)
BOX0 = 2.0             # training scan windows started at (2, 2) A; the query MLP sees absolute coordinates
H_SIM = 6.0            # A, closest tip height above the top atom for the ppafm controls (calibrated on PTCDA,
                       # see calibrate_height(); ppafm's z reference differs from the 2022 ProbeParticleModel)
CLASSES = ["H", "C", "N", "O", "X"]   # Graph-AFM classes: H | C,Si | N,P | O,S | F,Cl,Br
CLASS_OF = {1: 0, 6: 1, 14: 1, 7: 2, 15: 2, 8: 3, 16: 3, 9: 4, 17: 4, 35: 4}
COL = {0: "#ffffff", 1: "#22d3ee", 2: "#4c6ef5", 3: "#f03e3e", 4: "#94d82d"}
RUNS = [("random", 0), ("random", 1), ("random", 2), ("y", 0), ("z", 0)]
INK, MUTED = "#1a1a1a", "#5f6368"

# ------------------------------------------------------------------ model

_models = {}


def model(weights):
    if weights not in _models:
        m = load_pretrained_model(weights, device="cpu")
        m.eval()
        _models[weights] = m
    return _models[weights]


def predict(Xg, pix, weights="random", seed=0):
    """Xg: (128, 128, 10) Graph-AFM frame, far -> close. Returns atoms [(x, y, z, class)] in A (image frame,
    origin at the lower-left corner) and bonds [(i, j)]."""
    assert Xg.shape == (128, 128, 10), Xg.shape
    X = Xg.astype(np.float32).copy()
    X = (X - X.mean(axis=(0, 1))) / X.std(axis=(0, 1))
    if seed > 0:   # seed 0 = clean input; other seeds add Graph-AFM's training noise (uniform, 0.1 x range)
        rng = np.random.default_rng(seed)
        X = X + 0.1 * (X.max() - X.min()) * (rng.random(X.shape, dtype=np.float32) - 0.5)
    nx_, ny_ = X.shape[:2]
    box = ((BOX0, BOX0, -1.5), (BOX0 + nx_ * pix, BOX0 + ny_ * pix, 0.5))
    torch.manual_seed(seed)
    np.random.seed(seed)
    order = None if weights == "random" else weights      # 'y'/'z' weights were trained with that build order
    with torch.no_grad():
        g, dist, seq, done = model(weights).predict_sequence(torch.from_numpy(X)[None, None], box, order=order)
    g = g[0]
    atoms = [(float(a.xyz[0]) - BOX0, float(a.xyz[1]) - BOX0, float(a.xyz[2]), int(a.class_index)) for a in g.atoms]
    # dist: CNN position grid (128, 128, 20) over the box, z voxels centred at -1.45 ... +0.45 A (top atom = 0)
    return dict(atoms=atoms, bonds=[tuple(map(int, b)) for b in g.bonds], completed=bool(done[0]),
                weights=weights, seed=seed, _dist=np.asarray(dist[0], np.float32))


# ------------------------------------------------------------------ graph analysis

def ring_graph_pred(p):
    """Ring graph (5-7 membered cycles, fused if sharing >= 2 atoms) of the predicted heavy-atom graph."""
    g = nx.Graph()
    heavy = [i for i, a in enumerate(p["atoms"]) if a[3] != 0]
    g.add_nodes_from(heavy)
    g.add_edges_from((i, j) for i, j in p["bonds"] if i in g and j in g)
    rings = [set(c) for c in nx.minimum_cycle_basis(g) if 5 <= len(c) <= 7]
    rg = nx.Graph()
    for k, r in enumerate(rings):
        rg.add_node(k, size=len(r))
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            if len(rings[a] & rings[b]) >= 2:
                rg.add_edge(a, b)
    return rg


def counts_pred(p):
    c = np.bincount([a[3] for a in p["atoms"]], minlength=5)
    return {CLASSES[k]: int(c[k]) for k in range(1, 5) if c[k]}


def counts_true(mol):
    c = np.zeros(5, int)
    for a in mol.GetAtoms():
        c[CLASS_OF.get(a.GetAtomicNum(), 1)] += 1
    return {CLASSES[k]: int(c[k]) for k in range(1, 5) if c[k]}


def evaluate(preds, mol):
    gt = ring_graph_from_mol(mol)
    out = []
    for p in preds:
        m = compare_ring_graphs(ring_graph_pred(p), gt, timeout=2.0)
        out.append(dict(exact=m["exact"], ged=m["ged"], n_rings=m["n_pred"], sizes=m["sizes_pred"],
                        counts=counts_pred(p)))
    return dict(true_rings=gt.number_of_nodes(), true_sizes=m["sizes_true"], true_counts=counts_true(mol),
                runs=out)


# ------------------------------------------------------------------ inputs

def crop_molecule(X, pix, side=CROP, centre_A=None):
    """Resample to PIX and take a 128 px square crop centred on the molecule: centre_A = (x, y) in A of the
    input frame (row 0 = top) if given, else the high-pass energy of the closest slice."""
    if abs(pix - PIX) > 1e-6:
        X = ndi.zoom(X, (pix / PIX, pix / PIX, 1), order=1)
        pix = PIX
    if centre_A is not None:
        cx, cy = (int(round(v / pix)) for v in centre_A)
    else:
        img = X[..., -1]
        hp = np.abs(img - ndi.gaussian_filter(img, 1.0 / pix))
        e = ndi.gaussian_filter(hp, 1.5 / pix)
        e[:4], e[-4:], e[:, :4], e[:, -4:] = 0, 0, 0, 0        # edge columns of unmeasured/flattened data
        lab, _ = ndi.label(e > 0.4 * e.max())
        big = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        cy, cx = (int(round(v)) for v in ndi.center_of_mass(big))
    n = int(round(side / pix))
    assert X.shape[0] >= n and X.shape[1] >= n, (X.shape, n)
    y0 = int(np.clip(cy - n // 2, 0, X.shape[0] - n))
    x0 = int(np.clip(cx - n // 2, 0, X.shape[1] - n))
    return X[y0:y0 + n, x0:x0 + n]


def img_to_graph_frame(X):
    return np.ascontiguousarray(X[::-1].transpose(1, 0, 2))


ASD1 = J / "attempt1" / "results"
ASD4 = OUT / "asdafm"
# label, truth (NAMED key or None), ASD-AFM result folder (attempt-1 pipeline), windows source
CASES = [
    ("TOAT-Cl-2Br", "TOAT-Cl-2Br", ASD1 / "TOAT-Cl-2Br_411-434", "series"),
    ("TOAT", "TOAT", ASD1 / "Au111-COR-TOAT182", "series"),
    ("H2Pc", "H2Pc", ASD1 / "H2Pc_115-124", "series"),
    ("PTCDA", "PTCDA", ASD1 / "PTCDA_Z3-12", ["PTCDA_Z0-9", "PTCDA_Z3-12", "PTCDA_Z5-14"]),
    ("Meteorite-04", "F10-4", ASD4 / "Meteorite-04_733-741", "series"),
]
WIN_STEP = 0.2         # A between scanned height windows (each window = 10 slices x 0.1 A)


def asd_centre_abs(asd_dir):
    """Molecule centre (x, y) in A, in the frame of the ASD stack: centroid of ASD-AFM's mean atom map.
    Used only for positioning the 16 A crop."""
    z = np.load(asd_dir / "maps.npz")
    m = np.clip(z["mean_atomic_disks"], 0, None)
    m = np.where(m > 0.3 * m.max(), m, 0)
    cy, cx = ndi.center_of_mass(m)
    return np.array([cx, cy]) * float(z["pixel"])


def experimental_windows(asd_dir, src):
    """[(z_label, X_graph_frame)] for every 1 A height window of the series (closest first)."""
    centre = asd_centre_abs(asd_dir)
    if isinstance(src, list):                       # ready-made stacks in the ASD frame (PTCDA)
        out = []
        for name in src:
            X = np.load(J / "attempt1" / "inputs" / f"{name}.npy")
            X = X[0] if X.ndim == 4 else X
            out.append((name.split("_")[1], img_to_graph_frame(crop_molecule(X, 0.1244, centre_A=centre))))
        return out
    from stack_builder import make_stack, prepare_series
    cand = json.loads((asd_dir / "candidate_0.json").read_text())["source"]
    prep = prepare_series(DATA / cand["scans"][0])
    asd_origin = np.asarray(cand["crop_origin_A"])
    zs = np.sort(prep.zs)
    gap = np.nonzero(np.diff(zs) > 0.5)[0]           # do not interpolate across large height gaps
    zmax = zs[gap[0]] if len(gap) else zs[-1]
    out = []
    for zc in np.arange(zs[0], zmax - 0.9 + 1e-6, WIN_STEP):
        st = make_stack(prep, z_closest=float(zc), pixel=PIX)
        c = centre + asd_origin - np.asarray(st.crop_origin_A)
        out.append((f"{zc:.2f}", img_to_graph_frame(crop_molecule(st.X, st.pixel, centre_A=c))))
    return out


def simulated(xyz, Z, q, side=CROP, h=None, zref=None):
    """ppafm at Graph-AFM's training settings: 0.125 A/px, CO tip (dz2 quadrupole), closest tip position
    h A above the top atom (or above zref), 19 z steps of 0.1 A, df_steps 10 (1.0 A peak-to-peak) -> 10 slices, far -> close."""
    h = H_SIM if h is None else h
    from ppafm.ocl.AFMulator import AFMulator
    xyz = xyz - np.r_[xyz[:, :2].mean(0), 0.0]
    ztop = xyz[:, 2].max()
    zplane = ztop if zref is None else zref
    n = int(round(side / PIX))
    L = side + 8.0
    zmin = zplane + h
    afm = AFMulator(pixPerAngstrome=10,
                    lvec=np.array([[-L / 2, -L / 2, ztop - 6.0], [L, 0, 0], [0, L, 0], [0, 0, 16.0]]),
                    scan_dim=(n, n, 19), scan_window=((-side / 2, -side / 2, zmin), (side / 2, side / 2, zmin + 1.8)),
                    df_steps=10, npbc=(0, 0, 0))
    X = afm(xyz.astype(np.float32), Z.astype(np.int32), q.astype(np.float32))    # (nx, ny, 10), last = closest
    true = [(x + side / 2, y + side / 2, z - ztop, CLASS_OF.get(int(zz), 1)) for (x, y, z), zz in zip(xyz, Z)]
    return np.asarray(X, np.float32), true


def ptcda_sim(h=None):
    rows = [l.split() for l in (GA / "data" / "ptcda.xyz").read_text().splitlines()[2:] if l.strip()]
    sym = [r[0] for r in rows]
    Z = np.array([Chem.GetPeriodicTable().GetAtomicNumber(s) for s in sym])
    xyz = np.array([[float(v) for v in r[1:4]] for r in rows])
    q = np.array([float(r[4]) for r in rows])
    return simulated(xyz, Z, q, h=h)


def f10_4_mol():
    from backbones import BACKBONES, substitute
    bb = next(b for b in BACKBONES if b.key == "F10-4")
    return substitute(bb.mol, {1: "H", 2: "H"})


def f10_4_sim():
    """Fig. 10 #4 (R = H) as an adsorbed molecule: the force-field conformer is rotated into its best plane and
    the heavy atoms are flattened onto it (the free conformer buckles by +-0.6 A); the CH2 hydrogens keep their
    out-of-plane offsets. Tip height is measured from the heavy-atom plane."""
    from simulate import geometry
    mol = f10_4_mol()
    xyz, Z, q = geometry(mol)
    heavy = Z > 1
    c = xyz[heavy].mean(0)
    _, _, vt = np.linalg.svd(xyz[heavy] - c)
    xyz = (xyz - c) @ vt.T                          # columns: in-plane, in-plane, normal
    xyz[heavy, 2] = 0.0
    for i in np.nonzero(~heavy)[0]:                 # hydrogens follow their (flattened) heavy neighbour
        j = np.nonzero(heavy)[0][np.argmin(np.linalg.norm(xyz[heavy, :2] - xyz[i, :2], axis=1))]
        dz = xyz[i, 2]
        xyz[i, 2] = dz if abs(dz) > 0.5 else 0.0     # sp3 H keep +-0.9 A, aromatic H go into the plane
    return simulated(xyz, Z, q, zref=0.0), Chem.RemoveHs(mol)


def calibrate_height(hs=(5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6)):
    """Graph-AFM's own example molecule (PTCDA) as a function of the closest tip height of the ppafm controls."""
    mol = Chem.MolFromSmiles(NAMED["PTCDA"])
    rows = []
    for h in hs:
        X, _ = ptcda_sim(h)
        ev = evaluate(run_all(X, PIX), mol)
        n_ok = sum(e["exact"] for e in ev["runs"])
        rows.append(dict(h=h, exact=n_ok, rings=[e["n_rings"] for e in ev["runs"]],
                         counts=[e["counts"] for e in ev["runs"]]))
        print(f"calib h={h:.1f}  exact {n_ok}/5  rings {rows[-1]['rings']}  atoms(random s0) "
              f"{fmt_counts(ev['runs'][0]['counts'])}", flush=True)
    (OUT / "calibration_ptcda.json").write_text(json.dumps(rows, indent=1))
    return rows


# ------------------------------------------------------------------ figure

def draw_graph(ax, p, ms=16, lw=1.3, color=None):
    a = np.array([x[:2] for x in p["atoms"]]) if p["atoms"] else np.zeros((0, 2))
    for i, j in p["bonds"]:
        ax.plot(*a[[i, j]].T, color=color or "#f59f00", lw=lw, solid_capstyle="round", zorder=2)
    for (x, y, z, c) in p["atoms"]:
        if c == 0:
            continue
        ax.scatter(x, y, s=ms, color=color or COL[c], edgecolor="black", linewidths=0.4, zorder=3)


def show(ax, Xg, pix, k):
    img = Xg[..., k].T
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=(0, Xg.shape[0] * pix, 0, Xg.shape[1] * pix))
    ax.set_xticks([])
    ax.set_yticks([])


def mol_image(mol):
    m = Chem.Mol(mol)
    AllChem.Compute2DCoords(m)
    return Draw.MolToImage(m, size=(420, 420))


def asd_result(asd_dir, mol):
    """ASD-AFM (attempt-1 pipeline: 8x TTA ensemble over the top-3 height windows + ring-centre core decoding)
    scored with the same ring-graph metric."""
    core = json.loads((asd_dir / "core.json").read_text())
    rings = [set(r["atoms"]) for r in core["rings"]]
    rg = nx.Graph()
    for k, r in enumerate(rings):
        rg.add_node(k, size=len(r))
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            if len(rings[a] & rings[b]) >= 2:
                rg.add_edge(a, b)
    m = compare_ring_graphs(rg, ring_graph_from_mol(mol), timeout=2.0)
    return dict(n_rings=m["n_pred"], sizes=m["sizes_pred"], exact=m["exact"], ged=m["ged"],
                n_atoms=len(core["atoms"]), smiles_core=core.get("smiles_core"), flags=core.get("flags", []),
                ring_p=[r.get("p") for r in core["rings"]])


def summarize_runs(ev):
    runs = ev["runs"]
    geds = [0.0 if e["exact"] else e["ged"] for e in runs if e["exact"] or e["ged"] is not None]
    return dict(exact=sum(e["exact"] for e in runs), mean_ged=float(np.mean(geds)) if geds else None,
                rings=[e["n_rings"] for e in runs])


def draw_asd(ax, asd_dir):
    z = np.load(asd_dir / "maps.npz")
    core = json.loads((asd_dir / "core.json").read_text())
    m, px = z["mean_atomic_disks"], float(z["pixel"])
    ny, nx_ = m.shape
    ax.imshow(m, cmap="gray", extent=(0, nx_ * px, ny * px, 0))
    xy = {a["id"]: (a["x"], a["y"]) for a in core["atoms"]}
    cmap = plt.get_cmap("RdYlGn")
    for r in core["rings"]:
        pts = np.array([xy[a] for a in r["atoms"]])
        ax.fill(*pts.T, color=cmap(r.get("p") or 0.5), alpha=0.45, lw=0)
        ax.plot(*np.vstack([pts, pts[:1]]).T, color="#f59f00", lw=1.0)
    ax.set_xticks([])
    ax.set_yticks([])


def text_panel(ax, lines, good):
    ax.axis("off")
    ax.text(0.0, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
            family="DejaVu Sans Mono", color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="#eef6ee" if good else "#fbeeee", ec="none"))


def figure(rows):
    n = len(rows)
    fig, axs = plt.subplots(n, 5, figsize=(17, 3.3 * n), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.45],
                                                                          wspace=0.05, hspace=0.2))
    titles = ["closest slice (input 10/10)", "Graph-AFM (weights 'random', clean)\nbest height window",
              "ASD-AFM ring decoding\n(attempt-1 pipeline)", "reference structure", "ring-skeleton scores"]
    for c, t in enumerate(titles):
        axs[0, c].set_title(t, fontsize=10.5, color=INK, pad=8)
    for r, row in enumerate(rows):
        w = row["windows"][row["best"]]
        show(axs[r, 0], w["X"], PIX, -1)
        if row.get("true_atoms"):
            ta = [a for a in row["true_atoms"] if a[3] != 0]
            axs[r, 0].scatter([a[0] for a in ta], [a[1] for a in ta], s=5, color="#22d3ee", alpha=0.7)
        show(axs[r, 1], w["X"], PIX, -1)
        draw_graph(axs[r, 1], w["preds"][0])
        if row.get("asd_dir"):
            draw_asd(axs[r, 2], row["asd_dir"])
        else:
            axs[r, 2].axis("off")
            axs[r, 2].text(0.5, 0.5, "simulated control\n(no ASD-AFM run)", ha="center", va="center",
                           color=MUTED, fontsize=9, transform=axs[r, 2].transAxes)
        axs[r, 3].imshow(mol_image(row["mol"]))
        axs[r, 3].axis("off")
        axs[r, 0].set_ylabel(row["label"], fontsize=10.5, color=INK)
        ev = w["eval"]
        lines = [f"reference: {ev['true_rings']} rings {fmt_sizes(ev['true_sizes'])}", ""]
        c0, cb = row["windows"][0]["summary"], w["summary"]
        lines.append("Graph-AFM (5 runs each, exact = ring graph")
        lines.append("  isomorphic incl. ring sizes; GED = edit dist.)")
        if len(row["windows"]) > 1:
            lines.append(f"  closest window {row['windows'][0]['z']}: exact {c0['exact']}/5, GED {fmt_ged(c0['mean_ged'])}")
            lines.append(f"     rings {c0['rings']}")
        lines.append(f"  best window {w['z']} (of {len(row['windows'])}): exact {cb['exact']}/5, GED {fmt_ged(cb['mean_ged'])}")
        lines.append(f"     rings {cb['rings']}")
        a = row.get("asd")
        if a:
            lines += ["", "ASD-AFM:", f"  {a['n_rings']} rings {fmt_sizes(a['sizes'])}",
                      f"  exact {'yes' if a['exact'] else 'no'}, GED {fmt_ged(0.0 if a['exact'] else a['ged'])}"]
        if row.get("note"):
            lines += ["", row["note"]]
        text_panel(axs[r, 4], lines, cb["exact"] >= 3 or bool(a and a["exact"]))
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[k], mec="black", mew=0.4, ms=6, label=CLASSES[k])
               for k in (1, 2, 3, 4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               title="Graph-AFM atom class (ASD rings coloured by ensemble p, red→green)", title_fontsize=9,
               bbox_to_anchor=(0.45, -0.005))
    fig.suptitle("Graph-AFM (pretrained, zero-shot) vs ASD-AFM ring decoding: simulated controls, known molecules, "
                 "Meteorite-04", fontsize=13, color=INK, y=0.995)
    fig.savefig(OUT / "graphafm_vs_asdafm.png", dpi=105, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "graphafm_vs_asdafm.png")


def window_figure(rows):
    rows = [r for r in rows if len(r["windows"]) > 1]
    nw = max(len(r["windows"]) for r in rows)
    fig, axs = plt.subplots(len(rows), nw, figsize=(2.6 * nw, 2.9 * len(rows)), squeeze=False,
                            gridspec_kw=dict(wspace=0.04, hspace=0.25))
    for r, row in enumerate(rows):
        for c in range(nw):
            ax = axs[r, c]
            if c >= len(row["windows"]):
                ax.axis("off")
                continue
            w = row["windows"][c]
            show(ax, w["X"], PIX, -1)
            draw_graph(ax, w["preds"][0], ms=8, lw=0.9)
            sm = w["summary"]
            ax.set_title(f"z≥{w['z']}: rings {sm['rings'][0]}, exact {sm['exact']}/5", fontsize=8.5,
                         color="#2b8a3e" if sm["exact"] else INK)
        axs[r, 0].set_ylabel(row["label"], fontsize=10, color=INK)
    fig.suptitle("Graph-AFM per height window (closest slice, 'random' clean run; window = closest z, 10 x 0.1 Å)",
                 fontsize=12, color=INK)
    fig.savefig(OUT / "graphafm_height_windows.png", dpi=95, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "graphafm_height_windows.png")


GRID_Z = -1.5 + 0.1 * (np.arange(20) + 0.5)       # z centres of the position-grid voxels (A, top atom = 0)


def position_figure(rows, zs=(0.35, 0.15, -0.05, -0.25, -0.45, -0.65, -0.85, -1.15)):
    """Graph-AFM's intermediate output: the 3D atom-position grid predicted by the U-Net (weights 'random',
    clean input, best window), before peak finding and graph construction."""
    ks = [int(np.argmin(np.abs(GRID_Z - z))) for z in zs]
    nc = 2 + len(ks)
    fig, axs = plt.subplots(len(rows), nc, figsize=(2.15 * nc, 2.3 * len(rows)), squeeze=False,
                            gridspec_kw=dict(wspace=0.03, hspace=0.12))
    ext = (0, 128 * PIX, 0, 128 * PIX)
    for r, row in enumerate(rows):
        w = row["windows"][row["best"]]
        p = w["preds"][0]
        d = p["_dist"]
        vmax = max(float(d.max()), 1e-6)
        show(axs[r, 0], w["X"], PIX, -1)
        axs[r, 1].imshow(d.max(-1).T, origin="lower", cmap="magma", vmin=0, vmax=vmax, extent=ext)
        heavy = [a for a in p["atoms"]]
        axs[r, 1].scatter([a[0] for a in heavy], [a[1] for a in heavy], s=9, facecolors="none",
                          edgecolors=[COL[a[3]] for a in heavy], linewidths=0.7)
        for c, k in enumerate(ks):
            axs[r, 2 + c].imshow(d[..., k].T, origin="lower", cmap="magma", vmin=0, vmax=vmax, extent=ext)
        for ax in axs[r]:
            ax.set_xticks([])
            ax.set_yticks([])
        axs[r, 0].set_ylabel(f"{row['label']}\nwindow {w['z']}", fontsize=8.5, color=INK)
    axs[0, 0].set_title("input, closest slice", fontsize=9, color=INK)
    axs[0, 1].set_title("grid, max over z\n(○ = extracted atoms)", fontsize=9, color=INK)
    for c, k in enumerate(ks):
        axs[0, 2 + c].set_title(f"z = {GRID_Z[k]:+.2f} Å", fontsize=9, color=INK)
    fig.suptitle("Graph-AFM 3D atom-position grid (U-Net output, before peak finding / graph construction); "
                 "z relative to the predicted top atom, colour scale per row", fontsize=11.5, color=INK)
    fig.savefig(OUT / "graphafm_position_grids.png", dpi=100, bbox_inches="tight", facecolor="white")
    np.savez_compressed(OUT / "position_grids.npz", z=GRID_Z,
                        **{row["label"].splitlines()[0]: row["windows"][row["best"]]["preds"][0]["_dist"]
                           for row in rows})
    print("wrote", OUT / "graphafm_position_grids.png")


def fmt_ged(g):
    return "n/a" if g is None else f"{g:.1f}"


def fmt_sizes(s):
    return "(" + ", ".join(f"{v}×{k}" for k, v in s.items() if v) + ")" if any(s.values()) else ""


def fmt_counts(c):
    return " ".join(f"{k}{v}" for k, v in c.items()) or "none"


# ------------------------------------------------------------------ main

def run_all(Xg, pix):
    return [predict(Xg, pix, w, s) for w, s in RUNS]


def run_window(z, X, mol):
    preds = run_all(X, PIX)
    for q in preds[1:]:
        q.pop("_dist")              # keep the grid only for the clean 'random' run
    ev = evaluate(preds, mol)
    return dict(z=z, X=X, preds=preds, eval=ev, summary=summarize_runs(ev))


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    X, true = ptcda_sim()
    mol = Chem.MolFromSmiles(NAMED["PTCDA"])
    rows.append(dict(label="PTCDA\n(ppafm sim)", mol=mol, true_atoms=true,
                     windows=[run_window(f"h={H_SIM}", X, mol)]))
    (X, true), mol = f10_4_sim()
    rows.append(dict(label="Fig. 10 #4, R = H\n(ppafm sim, flat)", mol=mol, true_atoms=true,
                     windows=[run_window(f"h={H_SIM}", X, mol)]))
    for label, key, asd_dir, src in CASES:
        mol = Chem.RemoveHs(f10_4_mol()) if key == "F10-4" else Chem.MolFromSmiles(NAMED[key])
        wins = [run_window(z, X, mol) for z, X in experimental_windows(asd_dir, src)]
        rows.append(dict(label=f"{label}\n(experiment)", mol=mol, windows=wins, asd_dir=asd_dir,
                         asd=asd_result(asd_dir, mol),
                         note="reference = paper backbone (Fig. 10 #4), R = H;\nnot a measured ground truth"
                         if key == "F10-4" else None))
    for row in rows:   # best window = lowest mean GED to the reference (an upper bound: uses the answer)
        sc = [(-(w["summary"]["exact"]), w["summary"]["mean_ged"] if w["summary"]["mean_ged"] is not None else 99)
              for w in row["windows"]]
        row["best"] = min(range(len(sc)), key=lambda i: sc[i])
        b, c0 = row["windows"][row["best"]], row["windows"][0]
        a = row.get("asd")
        print(f"{row['label'].splitlines()[0]:20s} true {b['eval']['true_rings']:2d} rings | Graph-AFM closest "
              f"{c0['summary']['rings']} exact {c0['summary']['exact']}/5 GED {fmt_ged(c0['summary']['mean_ged'])} | best "
              f"{b['z']} {b['summary']['rings']} exact {b['summary']['exact']}/5 GED {fmt_ged(b['summary']['mean_ged'])}"
              + (f" | ASD {a['n_rings']} rings exact {a['exact']} GED {fmt_ged(0.0 if a['exact'] else a['ged'])}" if a else ""),
              flush=True)
    summary = [dict(label=r["label"].replace("\n", " "), best=r["best"], asd=r.get("asd"),
                    windows=[dict(z=w["z"], summary=w["summary"], eval=w["eval"],
                                  preds=[{k: v for k, v in q.items() if k != "_dist"} for q in w["preds"]])
                             for w in r["windows"]]) for r in rows]
    (OUT / "graphafm_vs_asdafm.json").write_text(json.dumps(summary, indent=1, default=str))
    np.savez_compressed(OUT / "inputs.npz", **{f"{r['label'].splitlines()[0]}|{w['z']}": w["X"]
                                               for r in rows for w in r["windows"]})
    figure(rows)
    window_figure(rows)
    position_figure(rows)


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        OUT.mkdir(exist_ok=True)
        calibrate_height()
    else:
        main()
