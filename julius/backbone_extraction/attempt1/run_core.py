"""Ring-centre core decoding on stage-1 results.

Reads julius/results/<name>/maps.npz (mean ASD-AFM maps from run_stage1.py). For
ring/attachment confidence it rebuilds the ensemble members (same height windows
x 8 dihedral augmentations as stage 1) from the raw series named in
candidate_0.json, and caches them in members.npz.

Examples
--------
    python julius/run_core.py TOAT-Cl-2Br_411-434
    python julius/run_core.py H2Pc_115-124 --no-members        # mean maps only, no p values
    python julius/run_core.py results/Meteorite-01_611-629 --b 1.40

Outputs in the same results folder: core.json, core.png, core_structure.png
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
from matplotlib.patches import Polygon
from rdkit import Chem
from rdkit.Chem import Draw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from asdafm import AsdMaps  # noqa: E402
from core_decode import decode_core  # noqa: E402

DATA_ROOT = HERE.parent.parent / "2026-SPM-Hackaton" / "2026-SPM-Hackaton" / "HRAFM-exp-images"
MAPS = ("atomic_disks", "vdw_spheres", "height_map")


def load_mean(d: Path) -> AsdMaps:
    z = np.load(d / "maps.npz")
    return AsdMaps(*[z[f"mean_{k}"] for k in MAPS], pixel=float(z["pixel"]))


def load_members(d: Path, rebuild: bool, aug: int) -> list[AsdMaps] | None:
    cache = d / "members.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache)
        return [AsdMaps(*[z[k][i] for k in MAPS], pixel=float(z["pixel"])) for i in range(z["atomic_disks"].shape[0])]
    cand = d / "candidate_0.json"
    src = json.loads(cand.read_text())["source"] if cand.exists() else {}
    from ensemble import predict_tta  # noqa: E402  (imports torch)

    if "scans" not in src:  # .npy input (or no candidate): dihedral members of the stored stack
        z = np.load(d / "maps.npz")
        members = predict_tta(z["X"], float(z["pixel"]), aug)
    else:
        from stack_builder import make_stack, prepare_series  # noqa: E402

        prep = prepare_series(DATA_ROOT / src["scans"][0])
        members = []
        for zc in src["windows_z_closest"]:
            st = make_stack(prep, z_closest=float(zc))
            members += predict_tta(st.X, st.pixel, aug)
    np.savez_compressed(cache, pixel=members[0].pixel, **{k: np.stack([getattr(m, k) for m in members]) for k in MAPS})
    print(f"  rebuilt {len(members)} members ({len(src.get('windows_z_closest', [0]))} window(s) x {aug} aug) -> {cache.name}")
    return members


def plot_core(mean: AsdMaps, res, out: Path, title: str):
    px = mean.pixel
    ny, nx = mean.atomic_disks.shape
    ext = (0, nx * px, ny * px, 0)
    cmap = plt.get_cmap("RdYlGn")
    pcol = lambda p: cmap(1.0 if p is None else p)  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.3))
    axs[0].imshow(mean.atomic_disks, cmap="gray", extent=ext)
    from reconstruct import detection_map
    vdw = mean.vdw_spheres
    det = detection_map(mean, vdw > 0.3 * np.percentile(vdw, 99.9))
    axs[1].imshow(det, cmap="gray", extent=ext, vmax=np.percentile(det, 99.7))
    core = set(res.systems[0]) if res.systems else set()
    for r in res.rings:
        v = r.vertices()
        axs[0].add_patch(Polygon(v, closed=True, fill=True, fc=(*pcol(r.p)[:3], 0.35), ec=pcol(r.p), lw=1.5,
                                 ls="-" if r.id in core else "--"))
        lab = f"{r.n}" + ("" if r.p is None else f"\n{r.p:.2f}")
        axs[0].text(r.cx, r.cy, lab, ha="center", va="center", fontsize=7, color="k")
    ax = axs[1]
    for bd in res.bonds:
        a, c = res.atoms[bd["i"]], res.atoms[bd["j"]]
        ax.plot([a.x, c.x], [a.y, c.y], "-", color=pcol(bd["p"]), lw=2)
    ax.scatter([a.x for a in res.atoms], [a.y for a in res.atoms], c=[pcol(a.p) for a in res.atoms], s=28,
               edgecolors="k", linewidths=0.5, zorder=3)
    for at in res.attachments:
        a = res.atoms[at.atom]
        if at.kind == "substituent":
            ax.annotate("", xy=(at.x, at.y), xytext=(a.x, a.y),
                        arrowprops=dict(arrowstyle="-|>", color="#00b4ff", lw=1.8))
            ax.text(at.x + 0.25 * at.ux, at.y + 0.25 * at.uy,
                    f"R{at.atom}\n{at.strength:.2f}" + ("" if at.p is None else f" p{at.p:.2f}"),
                    fontsize=6.5, color="#00b4ff", ha="center", va="center")
        else:
            ax.plot([a.x, a.x + 1.0 * at.ux], [a.y, a.y + 1.0 * at.uy], ":", color="#b0b0b0", lw=1)
    if res.atoms:
        xs, ys = [a.x for a in res.atoms], [a.y for a in res.atoms]
        for a_ in axs:
            a_.set_xlim(min(xs) - 4, max(xs) + 4)
            a_.set_ylim(max(ys) + 4, min(ys) - 4)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axs, shrink=0.7, label="p (fraction of ensemble members)")
    axs[0].set_title(f"rings on atomic disks (size / p)\ndashed = outside core; b = {res.b_fit:.2f} Å", fontsize=10)
    n_sub = sum(a.kind == "substituent" for a in res.attachments)
    axs[1].set_title(f"skeleton on height×disks: {len(res.atoms)} atoms\nblue = substituent sites (strength, p)", fontsize=10)
    fig.suptitle(f"{title}\n{res.smiles_core}", fontsize=9)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="ring-centre core decoding on ASD-AFM stage-1 maps")
    ap.add_argument("result", help="results folder name or path (contains maps.npz)")
    ap.add_argument("--no-members", action="store_true", help="mean maps only (no confidence)")
    ap.add_argument("--rebuild", action="store_true", help="recompute members.npz even if cached")
    ap.add_argument("--aug", type=int, default=8)
    ap.add_argument("--b", type=float, default=None, help="fix ring bond length (Å); default: fit")
    ap.add_argument("--t-closure", type=float, default=0.35)
    ap.add_argument("--t-contrast", type=float, default=0.2)
    ap.add_argument("--t-sub", type=float, default=0.35, help="outward strength (rel. to core atoms) for a substituent")
    args = ap.parse_args()

    d = Path(args.result)
    if not (d / "maps.npz").exists():
        d = HERE / "results" / args.result
    name = d.name
    print(name)
    mean = load_mean(d)
    members = None if args.no_members else load_members(d, args.rebuild, args.aug)
    if members:
        recon = np.mean([m.atomic_disks for m in members], axis=0)
        if recon.shape != mean.atomic_disks.shape or np.abs(recon - mean.atomic_disks).max() > 1e-3:
            print("  members differ from stored mean maps -> using the members' mean")
            mean = AsdMaps(*[np.mean([getattr(m, k) for m in members], axis=0) for k in MAPS], pixel=members[0].pixel)

    res = decode_core(mean, members, b=args.b, t_closure=args.t_closure, t_contrast=args.t_contrast, t_sub=args.t_sub)
    (d / "core.json").write_text(json.dumps(res.to_dict(), indent=1))
    plot_core(mean, res, d / "core.png", name)
    if res.smiles_core:
        try:
            Draw.MolToFile(Chem.MolFromSmiles(res.smiles_core), str(d / "core_structure.png"), size=(600, 600))
        except Exception as e:
            print("  drawing failed:", e)

    core = res.systems[0] if res.systems else []
    print(f"  b_fit {res.b_fit:.3f} Å | {len(res.rings)} rings (sizes {[r.n for r in res.rings]}) in {len(res.systems)} system(s); "
          f"core = {len(core)} rings")
    if res.n_members:
        print("  ring p:", " ".join(f"{r.n}:{r.p:.2f}" for r in res.rings))
    for at in res.attachments:
        if at.kind == "substituent":
            print(f"  R-site at atom {at.atom}: strength {at.strength:.2f}, peak {at.dist:.2f} Å out, "
                  f"vdW extent {at.vdw_extent:.2f} Å, rel. height {at.height:+.2f}" + ("" if at.p is None else f", p {at.p:.2f}"))
    print(f"  {sum(a.kind != 'substituent' for a in res.attachments)} rim atoms look H/empty")
    print("  core SMILES:", res.smiles_core)
    for f in res.flags:
        print("  flag:", f)
    print(f"  -> {d / 'core.png'}")


if __name__ == "__main__":
    main()
