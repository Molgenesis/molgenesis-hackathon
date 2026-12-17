"""Figures: ppafm simulations of all R-group candidates vs the experimental height series.

    python julius/attempt3/make_figure.py F10-4

Writes results/<key>/rgroup_grid.png   (R1 x R2 grid at the closest height, scores annotated)
       results/<key>/height_series.png (experiment vs best / reference candidates over heights)
With --overlay the same figures get the carbon skeleton and R sites drawn on every image
(*_skeleton.png).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

from backbones import BACKBONES, R_OPTIONS, substitute
from simulate import OUT, PIX, WIN, aligned, flip_face, geometry, safe

INK, MUTED, ACCENT = "#1a1a1a", "#5f6368", "#d9480f"
SKEL, RCOL = "#22d3ee", "#f59f00"     # overlay: skeleton (cyan), R groups (amber)

_geom_cache = {}


def sim_slice(sims, r, k):
    """Simulated image of candidate r matched to experimental height index k (old and new storage)."""
    if "vkey" in r:                                   # compact: slice k <-> experiment height k
        return sims[safe(r["name"])][k].astype(float)
    return sims[r["name"].replace("|", "__")][r["ks"][k]]


def candidate_geometry(bb, r):
    """Heavy-atom bonds and R-site points (in sim-frame A) for one candidate, as simulated."""
    rgroups, face = r["rgroups"], r["face"]
    variant, gmode = r.get("variant", "drawn"), r.get("geom", "mmff")
    key = (bb.key, variant, gmode, rgroups, face)
    if key not in _geom_cache:
        choice = dict(enumerate(rgroups.split("-"), 1))
        mol = substitute(bb.variant_mol(variant), choice)
        xyz, Z, q, mh = geometry(mol, return_mol=True, flat=(gmode == "flat"))
        if face == "B":
            xyz = flip_face(xyz)
        bonds, rbonds, rpts = [], [], {}
        for b in mh.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
                continue
            in_r = a1.HasProp("rsite") or a2.HasProp("rsite")
            (rbonds if in_r else bonds).append((a1.GetIdx(), a2.GetIdx()))
        for k, opt in choice.items():
            att = next(a for a in mh.GetAtoms() if a.HasProp("rattach") and a.GetIntProp("rattach") == k)
            if opt == "H":
                h = next(n for n in att.GetNeighbors() if n.GetAtomicNum() == 1)
                rpts[k] = (opt, att.GetIdx(), [h.GetIdx()])
            else:
                rpts[k] = (opt, att.GetIdx(),
                           [a.GetIdx() for a in mh.GetAtoms() if a.HasProp("rsite") and a.GetIntProp("rsite") == k])
        _geom_cache[key] = (xyz, bonds, rbonds, rpts)
    return _geom_cache[key]


def to_plot(xy, info, n):
    """Sim-frame (x, y) in A -> plot coords (A) of the rotated/shifted image `aligned` produces."""
    j = (xy[:, 0] + WIN / 2) * (n - 1) / WIN       # column (scan grid is linspace(-W/2, W/2, n))
    i = (xy[:, 1] + WIN / 2) * (n - 1) / WIN       # row
    c = (n - 1) / 2
    a = np.deg2rad(info["angle"])
    di, dj = i - c, j - c
    ri = c + np.cos(a) * di - np.sin(a) * dj + info["shift"][0]   # matches scipy.ndimage.rotate
    rj = c + np.sin(a) * di + np.cos(a) * dj + info["shift"][1]
    return np.c_[(rj + 0.5) * PIX, (ri + 0.5) * PIX]


def draw_overlay(ax, bb, r, n, labels=True, fs=7):
    xyz, bonds, rbonds, rpts = candidate_geometry(bb, r)
    P = to_plot(xyz[:, :2], r, n)
    for u, v in bonds:
        ax.plot(*P[[u, v]].T, color=SKEL, lw=0.9, alpha=0.8, solid_capstyle="round")
    for u, v in rbonds:
        ax.plot(*P[[u, v]].T, color=RCOL, lw=1.6, alpha=0.95, solid_capstyle="round")
    for k, (opt, att, idx) in rpts.items():
        pts = P[idx]
        ax.plot(*P[[att, idx[0]]].T, color=RCOL, lw=1.6, alpha=0.95, ls=(0, (1.5, 1)) if opt == "H" else "-")
        ax.scatter(*pts.T, s=26, facecolor="none" if opt == "H" else RCOL, edgecolor=RCOL if opt == "H" else "white",
                   linewidths=1.2 if opt == "H" else 0.6, zorder=4)
        if labels:
            ctr = P[[u for bnd in bonds for u in bnd]].mean(0)
            d = pts.mean(0) - ctr
            d = d / (np.linalg.norm(d) + 1e-9)
            tx, ty = pts.mean(0) + 1.6 * d
            ax.text(tx, ty, f"R{k}={opt}", color="white", fontsize=fs, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc=RCOL, ec="none", alpha=0.9))
    ax.set_xlim(0, n * PIX)
    ax.set_ylim(n * PIX, 0)


def show(ax, img, title=None, color=INK, lw=None):
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(0, img.shape[1] * PIX, img.shape[0] * PIX, 0))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(lw is not None)
        if lw:
            s.set_color(color)
            s.set_linewidth(lw)
    if title:
        ax.set_title(title, fontsize=9, color=color, pad=3)


def structure(bb):
    m = Chem.Mol(bb.mol)
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetProp("atomLabel", f"R{a.GetAtomMapNum()}")
            a.SetAtomMapNum(0)
    return Draw.MolToImage(m, size=(420, 420))


def main(key, overlay=False, d=None):
    d = Path(d) if d else OUT / key
    S = json.loads((d / "scores.json").read_text())
    exp = np.load(d / "experiment.npz")
    sims = np.load(d / "sims.npz")
    bb = next(b for b in BACKBONES if b.key == key)
    res = S["results"]
    by = {r["name"]: r for r in res}
    best = res[0]
    vk = best.get("vkey")                       # grid / reference use the best variant
    pre = f"{vk}|" if vk else ""
    vtag = f" [{vk}]" if vk else ""
    opts = list(R_OPTIONS)
    zs = exp["zs"]
    npx = exp["cube"].shape[-1]
    sfx = "_skeleton" if overlay else ""

    # ---------------- figure 1: R1 x R2 grid at the closest experimental height
    n = len(opts)
    fig = plt.figure(figsize=(3.0 + 2.1 * n, 2.35 * n + 0.9))
    gs = fig.add_gridspec(n, n + 2, width_ratios=[1.35, 0.12] + [1] * n, wspace=0.08, hspace=0.32,
                          left=0.02, right=0.99, top=0.86, bottom=0.03)
    axe = fig.add_subplot(gs[0:2, 0])
    show(axe, exp["cube"][0], f"experiment, z = {zs[0]:.1f} Å\n{S['folder']} (closest frame)"
         + (f"\noverlay: best candidate {best['rgroups']}" if overlay else ""))
    if overlay:
        draw_overlay(axe, bb, best, npx, fs=7)
    axs = fig.add_subplot(gs[2:4, 0])
    axs.imshow(structure(bb))
    axs.axis("off")
    axs.set_title(f"{bb.paper} backbone", fontsize=9, color=INK)
    for i, r1 in enumerate(opts):
        for j, r2 in enumerate(opts):
            lab = f"{r1}-{r2}"
            cand = [by[f"{pre}{lab}|{f}"] for f in "AB" if f"{pre}{lab}|{f}" in by]
            r = max(cand, key=lambda c: c["score"])
            ax = fig.add_subplot(gs[i, j + 2])
            rank = res.index(r) + 1
            is_best = r["name"] == best["name"]
            show(ax, aligned(sim_slice(sims, r, 0), r),
                 f"R1={r1}, R2={r2}\nr = {r['score']:.3f}  (#{rank}, face {r['face']})",
                 color=ACCENT if is_best else INK, lw=2.5 if is_best else None)
            if overlay:
                draw_overlay(ax, bb, r, npx, fs=5.5)
    fig.suptitle(f"{bb.paper}{vtag}: ppafm candidates (rows R1, columns R2) vs experiment", fontsize=13,
                 color=INK, y=0.985)
    fig.text(0.5, 0.925,
             "Each tile: better of the two adsorption faces, rotated/shifted and height-matched to the experiment; "
             "r = mean Pearson correlation over all heights. Best candidate outlined."
             + ("\nOverlay: heavy-atom skeleton of that candidate (cyan) and R sites (amber, labelled; hollow ring = H)."
                if overlay else ""),
             ha="center", fontsize=9, color=MUTED)
    fig.savefig(d / f"rgroup_grid{sfx}.png", dpi=130, facecolor="white")
    plt.close(fig)

    # ---------------- figure 2: height series, experiment vs best / reference / worst
    show_rows = [res[0], res[1], res[2]]
    hh = "-".join(["H"] * len(best["rgroups"].split("-")))
    ref = max((by[f"{pre}{hh}|{f}"] for f in "AB"), key=lambda c: c["score"])
    if ref not in show_rows:
        show_rows.append(ref)
    show_rows.append(res[-1])
    idx = np.linspace(0, len(zs) - 1, min(6, len(zs))).round().astype(int)
    fig, axs = plt.subplots(len(show_rows) + 1, len(idx), figsize=(2.0 * len(idx) + 1.6, 2.1 * (len(show_rows) + 1)),
                            gridspec_kw=dict(wspace=0.05, hspace=0.25))
    for c, k in enumerate(idx):
        show(axs[0, c], exp["cube"][k], f"z = {zs[k]:.1f} Å")
        if overlay:
            draw_overlay(axs[0, c], bb, best, npx, labels=(c == 0), fs=6.5)
    axs[0, 0].set_ylabel("experiment" + (f"\n(overlay: #1 {best['rgroups']})" if overlay else ""), fontsize=10, color=INK)
    for r_i, r in enumerate(show_rows, 1):
        for c, k in enumerate(idx):
            show(axs[r_i, c], aligned(sim_slice(sims, r, k), r), f"r = {r['cors'][k]:.2f}", color=MUTED)
            if overlay:
                draw_overlay(axs[r_i, c], bb, r, npx, labels=(c == 0), fs=6.5)
        rank = res.index(r) + 1
        tag = "worst" if r is res[-1] else ("all-H reference" if r is ref and rank > 3 else f"#{rank}")
        axs[r_i, 0].set_ylabel(f"{tag}" + (f" {r['vkey']}" if "vkey" in r else "")
                               + f"\nR1,R2 = {r['rgroups'].replace('-', ', ')}\nface {r['face']}, "
                               f"mean r {r['score']:.3f}", fontsize=8.5, color=INK)
    fig.suptitle(f"{bb.paper} vs {S['folder']}: height series (sim heights fitted, amplitude "
                 f"{S['params']['amplitude'] * 100:.0f} pm)", fontsize=12, color=INK, y=0.995)
    fig.savefig(d / f"height_series{sfx}.png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", d / f"rgroup_grid{sfx}.png", "and", d / f"height_series{sfx}.png")
    if vk:
        variants_figure(d, S, exp, sims, bb, res, overlay, sfx)


def variants_figure(d, S, exp, sims, bb, res, overlay, sfx):
    """Best candidate of each backbone variant across heights + score distribution per variant."""
    zs, npx = exp["zs"], exp["cube"].shape[-1]
    vks = list(dict.fromkeys(r["vkey"] for r in res))
    vks.sort(key=lambda v: -max(r["score"] for r in res if r["vkey"] == v))
    bests = [next(r for r in res if r["vkey"] == v) for v in vks]
    idx = np.linspace(0, len(zs) - 1, min(6, len(zs))).round().astype(int)
    nr, nc = len(vks) + 1, len(idx)
    fig = plt.figure(figsize=(2.0 * nc + 5.8, 2.05 * nr + 0.6))
    gs = fig.add_gridspec(nr, nc + 2, width_ratios=[1] * nc + [0.75, 2.3], wspace=0.05, hspace=0.28,
                          left=0.07, right=0.98, top=0.93, bottom=0.04)
    for c, k in enumerate(idx):
        ax = fig.add_subplot(gs[0, c])
        show(ax, exp["cube"][k], f"z = {zs[k]:.1f} Å")
        if c == 0:
            ax.set_ylabel(f"experiment\n{S['folder']}", fontsize=10, color=INK)
    for i, r in enumerate(bests, 1):
        for c, k in enumerate(idx):
            ax = fig.add_subplot(gs[i, c])
            show(ax, aligned(sim_slice(sims, r, k), r), f"r = {r['cors'][k]:.2f}", color=MUTED,
                 lw=2.5 if i == 1 else None)
            if overlay:
                draw_overlay(ax, bb, r, npx, labels=(c == 0), fs=6)
            if c == 0:
                ax.set_ylabel(f"{r['vkey']}\nbest {r['rgroups']} (face {r['face']})\nmean r {r['score']:.3f}",
                              fontsize=8.5, color=ACCENT if i == 1 else INK)
    # score distribution: every candidate as a dot, per variant (rows aligned with image rows)
    ax = fig.add_subplot(gs[1:, nc + 1])
    for i, v in enumerate(vks):
        rv = [r for r in res if r["vkey"] == v]
        for f, mk in (("A", "o"), ("B", "s")):
            sc = [r["score"] for r in rv if r["face"] == f]
            ax.scatter(sc, np.full(len(sc), i) + (0.12 if f == "B" else -0.12), s=22, marker=mk,
                       facecolor="none" if f == "B" else "#9aa0a6", edgecolor="#5f6368", linewidths=0.8,
                       label=f"face {f}" if i == 0 else None)
        b = bests[i]
        ax.scatter([b["score"]], [i - 0.12 if b["face"] == "A" else i + 0.12], s=60, color=ACCENT, zorder=3,
                   label="best per variant" if i == 0 else None)
    ax.set_yticks(range(len(vks)))
    ax.set_yticklabels(vks, fontsize=9)
    ax.set_ylim(len(vks) - 0.5, -0.5)
    ax.set_xlabel("mean Pearson r over heights", fontsize=9, color=INK)
    ax.grid(axis="x", color="#e8eaed", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("all R-group candidates per variant", fontsize=9, color=INK)
    fig.suptitle(f"{bb.paper} vs {S['folder']}: backbone variants (drawn sp3 ring, flattened, dehydrogenated)",
                 fontsize=12, color=INK, y=0.985)
    fig.savefig(d / f"variants{sfx}.png", dpi=120, facecolor="white")
    plt.close(fig)
    print("wrote", d / f"variants{sfx}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", nargs="?", default="F10-4")
    ap.add_argument("--overlay", action="store_true", help="draw skeleton + R sites (writes *_skeleton.png)")
    ap.add_argument("--dir", default=None, help="results folder (default results/<key>)")
    a = ap.parse_args()
    main(a.key, overlay=a.overlay, d=a.dir)
