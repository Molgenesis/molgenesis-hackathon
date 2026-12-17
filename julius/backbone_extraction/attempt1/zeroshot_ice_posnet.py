"""Zero-shot check: run the pretrained ice GraphImgNet (PosNet + graph net) on our stacks.

Purpose: before fine-tuning PosNet on organic molecules, check that (1) our input
format is accepted, (2) the pretrained features respond to our data. The model
was trained on water clusters (classes H, O), so predicted elements/spacings are
expected to be water-like; what matters is where it puts atoms.

Positive control: one of the authors' own experimental ice stacks (--control).

Usage:
    python julius/zeroshot_ice_posnet.py --scan <any .nc of a series> [--z-closest Z] [--name NAME]
    python julius/zeroshot_ice_posnet.py --control <path to Ying_Jiang_1.npz from zenodo 10054847>

Outputs: julius/results/zeroshot_ice/<name>.png and <name>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ICE_RES = 0.125          # Å / px expected by the ice model
ICE_Z_RANGE = (-3.5, 0.5)  # position-grid z range of the au111-bilayer weights
CLASSES = ["H", "O"]       # class index -> element in the ice model


def load_ice_model(weights: str = "au111-bilayer", device: str = "cpu"):
    from mlspm._weights import download_weights
    from mlspm.graph.models import GraphImgNetIce

    z_ranges = {"cu111": (-2.9, 0.5), "au111-monolayer": (-2.9, 0.5), "au111-bilayer": (-3.5, 0.5)}
    model = GraphImgNetIce(pretrained_weights=None, grid_z_range=z_ranges[weights], device=device)
    state = torch.load(download_weights(f"graph-ice-{weights}"), map_location=device)  # library omits map_location
    model.load_state_dict(state)
    return model.eval()


def run(model, X: np.ndarray, match_threshold: float = 0.6):
    """X: (nx, ny, nz) normalised, far -> close. Returns dict with grid, atoms, bonds."""
    from mlspm import graph

    with torch.no_grad():
        box = graph.make_box_borders(X.shape[:2], (ICE_RES, ICE_RES), z_range=model.posnet.grid_z_range)
        xt = torch.from_numpy(np.ascontiguousarray(X)).float()[None]
        grid, _ = model.posnet(xt.unsqueeze(1))
        pos, _, _ = graph.find_gaussian_peaks(grid, box, match_threshold=match_threshold,
                                              std=model.posnet.peak_std, method=model.posnet.match_method)
        graphs, _ = model.predict_graph(xt, pos=pos)
    g = graphs[0]
    xyz = g.array(xyz=True) if len(g) else np.zeros((0, 3))
    cls = g.array(class_index=True)[:, 0].astype(int) if len(g) else np.zeros(0, int)
    return {"grid": grid[0].numpy(), "xyz": xyz, "elements": [CLASSES[c] for c in cls], "bonds": list(g.bonds), "box": box}


def nn_dists(xyz):
    if len(xyz) < 2:
        return np.array([])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return d.min(1)


def plot(X, res, title, out):
    xyz, el = res["xyz"], np.array(res["elements"])
    grid = res["grid"]
    zlo, zhi = ICE_Z_RANGE
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.6))
    img = X[..., -1]
    # array axis 0 = model x, axis 1 = model y  ->  imshow row = x / res, col = y / res
    axs[0].imshow(img, cmap="gray")
    axs[0].set_title("closest input slice")
    axs[1].imshow(img, cmap="gray")
    for i, j in res["bonds"]:
        axs[1].plot([xyz[i, 1] / ICE_RES, xyz[j, 1] / ICE_RES], [xyz[i, 0] / ICE_RES, xyz[j, 0] / ICE_RES], "-", c="#ffb000", lw=1)
    for e, c in (("O", "red"), ("H", "white")):
        m = el == e
        axs[1].scatter(xyz[m, 1] / ICE_RES, xyz[m, 0] / ICE_RES, c=c, s=18 if e == "O" else 8, edgecolors="k", linewidths=0.4, label=e, zorder=3)
    axs[1].legend(fontsize=7, loc="lower left")
    axs[1].set_title(f"predicted graph: {int((el == 'O').sum())} 'O', {int((el == 'H').sum())} 'H', {len(res['bonds'])} bonds")
    im = axs[2].imshow(grid.max(-1), cmap="viridis")
    fig.colorbar(im, ax=axs[2], shrink=0.75)
    axs[2].set_title("position grid, max over z")
    nn = nn_dists(xyz)
    nn_o = nn_dists(xyz[el == "O"])
    axs[3].hist(nn, bins=np.arange(0.5, 4.01, 0.1), alpha=0.6, label="all atoms")
    axs[3].hist(nn_o, bins=np.arange(0.5, 4.01, 0.1), alpha=0.6, label="'O' only")
    for x, lab in ((1.0, "O–H"), (1.4, "C–C arom."), (2.8, "O–O ice")):
        axs[3].axvline(x, ls="--", c="k", lw=0.8)
        axs[3].text(x, axs[3].get_ylim()[1] * 0.95, lab, rotation=90, va="top", fontsize=7)
    axs[3].set_xlabel("nearest-neighbour distance (Å)")
    axs[3].legend(fontsize=7)
    axs[3].set_title(f"z of atoms: {xyz[:, 2].min():.2f} to {xyz[:, 2].max():.2f} Å" if len(xyz) else "no atoms")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return nn, nn_o


def plot_grid_slices(res, title, out, ncols=7):
    """Every z level of the 3D position grid (shared colour scale) with the detected atoms in that level."""
    grid, xyz, el = res["grid"], res["xyz"], np.array(res["elements"])
    zlo, zhi = ICE_Z_RANGE
    nz = grid.shape[-1]
    zs = np.linspace(zlo, zhi, nz)
    nrows = int(np.ceil(nz / ncols))
    h, w = grid.shape[:2]
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 2.4, nrows * 2.4 * h / w + 0.8), squeeze=False)
    vmax = grid.max()
    for k, ax in enumerate(axs.ravel()):
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= nz:
            ax.axis("off")
            continue
        ax.imshow(grid[..., k], cmap="viridis", vmin=0, vmax=vmax)
        m = np.abs(xyz[:, 2] - zs[k]) < 0.05 if len(xyz) else np.zeros(0, bool)
        for e, c in (("O", "red"), ("H", "white")):
            mm = m & (el == e)
            ax.scatter(xyz[mm, 1] / ICE_RES, xyz[mm, 0] / ICE_RES, s=10, c=c, edgecolors="k", linewidths=0.3)
        ax.set_title(f"z = {zs[k]:+.1f} Å   max {grid[..., k].max():.2f}", fontsize=7)
    fig.suptitle(f"{title}\nposition grid z-slices (shared colour scale 0–{vmax:.2f}); dots = detected atoms at that level (red 'O', white 'H')", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scan")
    src.add_argument("--control", help="authors' experimental ice .npz (keys data, lengthX, lengthY)")
    ap.add_argument("--z-closest", type=float, default=None)
    ap.add_argument("--weights", default="au111-bilayer", choices=["au111-bilayer", "au111-monolayer", "cu111"])
    ap.add_argument("--threshold", type=float, default=0.6, help="peak match threshold (authors: 0.6 bilayer, 0.5 others)")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.control:
        import mlspm.preprocessing as pp

        d = np.load(args.control)
        Xs = pp.interpolate_and_crop([d["data"][None]], (float(d["lengthX"]), float(d["lengthY"])))
        pp.add_norm(Xs)
        X = Xs[0][0]
        name = args.name or f"control_{Path(args.control).stem}"
    else:
        from stack_builder import make_stack, prepare_series

        st = make_stack(prepare_series(args.scan), z_closest=args.z_closest, pixel=ICE_RES)
        X = st.X
        name = args.name or Path(st.source_scans[-1]).name
        for w in st.warnings:
            print("WARNING:", w)

    model = load_ice_model(args.weights)
    res = run(model, X, args.threshold)
    outdir = HERE / "results" / "zeroshot_ice"
    outdir.mkdir(parents=True, exist_ok=True)
    title = f"{name}  |  ice PosNet ({args.weights}), zero-shot  |  input {X.shape}"
    nn, nn_o = plot(X, res, title, outdir / f"{name}.png")
    plot_grid_slices(res, title, outdir / f"{name}_grid_slices.png")
    np.savez_compressed(outdir / f"{name}_grid.npz", grid=res["grid"], X=X, xyz=res["xyz"], elements=np.array(res["elements"]),
                        z_levels=np.linspace(*ICE_Z_RANGE, res["grid"].shape[-1]), pixel=ICE_RES)
    summary = {
        "name": name, "input_shape": list(X.shape), "weights": args.weights, "n_atoms": len(res["xyz"]),
        "n_O": res["elements"].count("O"), "n_H": res["elements"].count("H"), "n_bonds": len(res["bonds"]),
        "nn_median_all_A": float(np.median(nn)) if len(nn) else None,
        "nn_median_O_A": float(np.median(nn_o)) if len(nn_o) else None,
        "z_range_A": [float(res["xyz"][:, 2].min()), float(res["xyz"][:, 2].max())] if len(res["xyz"]) else None,
        "grid_max": float(res["grid"].max()),
    }
    (outdir / f"{name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
