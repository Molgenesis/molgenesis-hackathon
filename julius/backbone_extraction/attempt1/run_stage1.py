"""Pipeline: Δf height series -> ASD-AFM ensemble -> one candidate structure with per-atom/bond confidence.

Default for a series: scan every 0.9 Å height window, score each with the
dihedral (8x) augmentation ensemble, pool the members of the top-k windows,
and build the candidate from the consensus sites (p_exist >= --p-min).

Examples
--------
    # any scan of a height series (the whole series is found automatically)
    python julius/run_stage1.py --scan "<data>/H2Pc/Au111-clean+1zp-HPc124-Xp-McBSP-Freq.nc"

    # fixed window, no scan; or the plain single-prediction behaviour of stage 1
    python julius/run_stage1.py --scan <file> --z-closest 36.2
    python julius/run_stage1.py --scan <file> --windows closest --aug 1

    # a ready-made ASD-AFM input (1, ny, nx, 10): augmentation ensemble only
    python julius/run_stage1.py --npy external/ml-spm/papers/asd-afm/afm_camphor/1.npy

Outputs in julius/results/<name>/ : stack.png, maps.png (mean + std), overlay.png (colour = p_exist),
window_scan.png/.json, structure.png, sites.json, candidate_0.{json,xyz,sdf}, maps.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Geometry import Point3D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ensemble import consensus, ensemble_from_windows, predict_tta, scan_windows  # noqa: E402
from reconstruct import Site, find_bonds, make_candidate, prune_fragments, write_outputs  # noqa: E402
from stack_builder import ASD_PIXEL, prepare_series  # noqa: E402


# --------------------------------------------------------------------------- plots
def plot_stack(X, z, out):
    n = X.shape[-1]
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(2.2 * ((n + 1) // 2), 4.6))
    for k, ax in enumerate(axs.ravel()):
        ax.axis("off")
        if k < n:
            ax.imshow(X[..., k], cmap="afmhot")
            ax.set_title(f"z={z[k]:.2f} Å" if z is not None else f"slice {k}", fontsize=8)
    fig.suptitle("ASD-AFM input, best window (far → close, normalised Δf)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_maps(res, out):
    mean, std = res.mean, res.std
    ext = (0, mean.atomic_disks.shape[1] * mean.pixel, mean.atomic_disks.shape[0] * mean.pixel, 0)
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.6))
    for c, name in enumerate(("atomic_disks", "vdw_spheres", "height_map")):
        for r, (lab, m) in enumerate((("mean", mean), ("std", std))):
            im = axs[r, c].imshow(getattr(m, name), extent=ext, cmap="viridis" if r == 0 else "magma")
            axs[r, c].set_title(f"{name.replace('_', ' ')} — {lab} of {res.n_members}")
            fig.colorbar(im, ax=axs[r, c], shrink=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_overlay(background, pixel, sites, bonds, bond_p, cand, out, title, unassigned=()):
    ext = (0, background.shape[1] * pixel, background.shape[0] * pixel, 0)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    lo, hi = np.percentile(background, [1, 99.5])
    for ax in axs:
        ax.imshow(background, cmap="gray", extent=ext, vmin=lo, vmax=hi)
    ax = axs[1]
    if len(unassigned):
        ax.scatter([s.x for s in unassigned], [s.y for s in unassigned], marker="x", c="#00c0ff", s=20, zorder=3,
                   label="site not in a bonded fragment / below p_min")
        ax.legend(loc="lower left", fontsize=7)
    for i, j, _ in bonds:
        p = bond_p.get((min(i, j), max(i, j)), 0.0)
        ax.plot([sites[i].x, sites[j].x], [sites[i].y, sites[j].y], "-", color="#ffb000", lw=0.8 + 2.2 * p, alpha=0.35 + 0.65 * p)
    pe = [s.p_exist if s.p_exist is not None else 1.0 for s in sites]
    sc = ax.scatter([s.x for s in sites], [s.y for s in sites], c=pe, cmap="RdYlGn", vmin=0, vmax=1, s=30,
                    edgecolors="k", linewidths=0.5, zorder=3)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="p_exist (site)   |   bond width/opacity = p_bond")
    if sites:
        xs, ys = [s.x for s in sites], [s.y for s in sites]
        pad = 3
        for a in axs:
            a.set_xlim(min(xs) - pad, max(xs) + pad)
            a.set_ylim(max(ys) + pad, min(ys) - pad)
    axs[0].set_title("closest Δf slice (best window)")
    ax.set_title(f"{len(sites)} bonded sites, {len(bonds)} bonds, {len(unassigned)} unassigned")
    fig.suptitle(f"{title}\n{cand.formula}   {cand.smiles}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_window_scan(scan, chosen, out):
    z = scan.z_closest
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, style in (("score", "k-o"), ("mean_p", "-"), ("geom_frac", "-"), ("agreement", "--")):
        ax.plot(z, [m[key] for m in scan.metrics], style, label=key, ms=4)
    n = np.array([m["n_conf"] for m in scan.metrics], float)
    ax.plot(z, n / max(n.max(), 1), ":", label="n_conf / max")
    for zc in chosen:
        ax.axvline(zc, color="tab:red", alpha=0.3)
    ax.set_xlabel("z_closest of 0.9 Å window (GXSM z, smaller = closer)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("height-window scan (red = windows pooled into the ensemble)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def draw_structure(cand, sites, out):
    mol = Chem.RWMol()
    heavy = [a for a in cand.atoms if a["site"] is not None]
    for a in heavy:
        mol.AddAtom(Chem.Atom(a["element"]))
    for b in cand.bonds:
        if b["i"] < len(heavy) and b["j"] < len(heavy):
            bt = {1.0: Chem.BondType.SINGLE, 2.0: Chem.BondType.DOUBLE, 3.0: Chem.BondType.TRIPLE}[b["order"]]
            mol.AddBond(b["i"], b["j"], bt)
    conf = Chem.Conformer(len(heavy))
    for k, s in enumerate(sites):
        conf.SetAtomPosition(k, Point3D(s.x, -s.y, 0.0))  # same layout as the AFM image
    mol.AddConformer(conf)
    m = mol.GetMol()
    Chem.SanitizeMol(m)
    for a in m.GetAtoms():
        p = sites[a.GetIdx()].p_exist
        if p is not None:
            a.SetProp("atomNote", f"{p:.2f}")
    Draw.MolToFile(m, str(out), size=(700, 700), kekulize=True, wedgeBonds=False)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Δf series -> ASD-AFM ensemble -> candidate structure")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scan", help="any .nc file (or prefix) of a height series")
    src.add_argument("--npy", help="ready ASD-AFM input array (1, ny, nx, 10) or (ny, nx, 10)")
    ap.add_argument("--pixel", type=float, default=ASD_PIXEL, help="Å/px of --npy input (default: ASD-AFM training value)")
    ap.add_argument("--windows", default="scan", choices=["scan", "closest"], help="scan all height windows, or use the closest one")
    ap.add_argument("--z-closest", type=float, default=None, help="use this single window (overrides --windows)")
    ap.add_argument("--window-step", type=float, default=0.1, help="Å between scanned windows")
    ap.add_argument("--top-k", type=int, default=3, help="number of best windows pooled into the ensemble")
    ap.add_argument("--aug", type=int, default=8, choices=range(1, 9), metavar="1-8", help="dihedral augmentations per window")
    ap.add_argument("--p-min", type=float, default=0.5, help="minimum p_exist for a site to enter the candidate")
    ap.add_argument("--p-rescue", type=float, default=0.2,
                    help="sites with p_rescue <= p_exist < p_min are kept if they have >= 2 confident neighbours at bond distance")
    ap.add_argument("--crop", type=float, default=None, help="centred square crop (Å)")
    ap.add_argument("--weights", default="asdafm-heavy", choices=["asdafm-heavy", "asdafm-light"])
    ap.add_argument("--threshold", type=float, default=0.08, help="site detection threshold (fraction of robust max)")
    ap.add_argument("--detect", default="height*disks", choices=["height*disks", "height", "disks"], help="map used for atom detection")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    detect_kw = {"rel_threshold": args.threshold, "mode": args.detect}

    scan = None
    if args.scan:
        prep = prepare_series(args.scan)
        name = args.name or Path(prep.scans[-1]).name
        print(f"{name}: {len(prep.scans)} heights, z {prep.zs.min():.2f}-{prep.zs.max():.2f} Å")
        for w in prep.warnings:
            print("WARNING:", w)
        if args.z_closest is not None:
            z_list = [args.z_closest]
        elif args.windows == "closest":
            z_list = [float(prep.zs.min())]
        else:
            scan = scan_windows(prep, n_aug=args.aug, step=args.window_step, weights=args.weights,
                                crop_A=args.crop, detect_kw=detect_kw)
            z_list = [float(scan.z_closest[i]) for i in scan.order[: args.top_k]]
        print(f"  ensemble windows (z_closest): {', '.join(f'{z:.2f}' for z in z_list)}  x {args.aug} augmentations")
        res, stacks = ensemble_from_windows(prep, z_list, n_aug=args.aug, weights=args.weights,
                                            crop_A=args.crop, detect_kw=detect_kw)
        best = stacks[0]
        X, pixel, zt, background = best.X, best.pixel, best.z_targets, best.closest_raw
        source = {"scans": prep.scans, "source_z": prep.zs.tolist(), "windows_z_closest": z_list,
                  "best_window_z": [round(z, 3) for z in zt], "crop_origin_A": best.crop_origin_A,
                  "max_drift_px": float(np.abs(prep.shifts).max()), "warnings": best.warnings}
    else:
        X = np.load(args.npy).astype(np.float32)
        X = X[0] if X.ndim == 4 else X
        X = (X - X.mean(axis=(0, 1), keepdims=True)) / X.std(axis=(0, 1), keepdims=True)
        pixel, zt, background = args.pixel, None, X[..., -1]
        name = args.name or Path(args.npy).stem
        res = consensus(predict_tta(X, pixel, args.aug, args.weights), detect_kw=detect_kw)
        source = {"npy": str(args.npy)}

    outdir = Path(args.out) / name.replace("/", "_")
    outdir.mkdir(parents=True, exist_ok=True)
    source.update({"weights": args.weights, "pixel_A": pixel, "input_shape": list(X.shape), "n_members": res.n_members,
                   "augmentations": args.aug, "p_min": args.p_min, "ensemble_metrics": res.metrics})

    np.savez_compressed(outdir / "maps.npz", X=X, pixel=pixel,
                        **{f"mean_{k}": getattr(res.mean, k) for k in ("atomic_disks", "vdw_spheres", "height_map")},
                        **{f"std_{k}": getattr(res.std, k) for k in ("atomic_disks", "vdw_spheres", "height_map")})
    plot_stack(X, zt, outdir / "stack.png")
    plot_maps(res, outdir / "maps.png")
    if scan is not None:
        plot_window_scan(scan, z_list, outdir / "window_scan.png")
        (outdir / "window_scan.json").write_text(json.dumps(
            [{"z_closest": float(z), **m} for z, m in zip(scan.z_closest, scan.metrics)], indent=1))

    # confident consensus sites -> bonds -> bonded fragments
    conf_idx = [i for i, s in enumerate(res.sites) if s.p_exist >= args.p_min]
    # geometry rescue: weakly supported sites with >= 2 confident neighbours at bond distance
    xy = np.array([[s.x, s.y, s.z] for s in res.sites]) if res.sites else np.zeros((0, 3))
    rescued = []
    for i, s in enumerate(res.sites):
        if i in conf_idx or s.p_exist < args.p_rescue:
            continue
        d = np.linalg.norm(xy[conf_idx] - xy[i], axis=1) if conf_idx else np.array([])
        if ((d >= 1.15) & (d <= 1.75)).sum() >= 2:
            rescued.append(i)
    conf_idx = sorted(conf_idx + rescued)
    low = [res.sites[i] for i in range(len(res.sites)) if i not in set(conf_idx)]
    conf = [Site(**{**asdict(res.sites[i]), "id": n}) for n, i in enumerate(conf_idx)]
    sites, bonds, unassigned, kept = prune_fragments(conf, find_bonds(conf), min_size=3)
    orig = [conf_idx[k] for k in kept]  # final site index -> res.sites index
    bond_p = {}
    for i, j, _ in bonds:
        a, b = sorted((orig[i], orig[j]))
        bond_p[(min(i, j), max(i, j))] = float(res.bond_probs.get((a, b), 0.0))

    (outdir / "sites.json").write_text(json.dumps({
        "pixel_A": pixel, "p_min": args.p_min, "sites": [asdict(s) for s in sites],
        "bonds": [{"i": i, "j": j, "length": round(d, 3), "p_bond": round(bond_p[(min(i, j), max(i, j))], 3)} for i, j, d in bonds],
        "unassigned": [asdict(s) for s in unassigned], "below_p_min": [asdict(s) for s in low],
    }, indent=1))
    if not sites:
        print(f"no bonded fragments (>=3 atoms) among {len(conf)} confident sites ({len(res.sites)} detected)")
        return
    source["n_unassigned_sites"] = len(unassigned) + len(low)
    cand, molH = make_candidate(sites, bonds, source=source, bond_probs=bond_p)
    n_resc = sum(1 for k in orig if k in set(rescued))
    if n_resc:
        cand.flags.append(f"{n_resc} site(s) with p_exist < {args.p_min} included by geometry rescue (>=2 confident neighbours at bond distance)")
    write_outputs(cand, molH, outdir)
    plot_overlay(background, pixel, sites, bonds, bond_p, cand, outdir / "overlay.png", name, list(unassigned) + low)
    try:
        draw_structure(cand, sites, outdir / "structure.png")
    except Exception as e:  # drawing is cosmetic
        print("structure drawing failed:", e)

    pe = np.array([s.p_exist for s in sites])
    pb = np.array(list(bond_p.values())) if bond_p else np.array([np.nan])
    print(f"  {len(sites)} sites (mean p_exist {pe.mean():.2f}), {len(bonds)} bonds (mean p_bond {np.nanmean(pb):.2f}), "
          f"{len(unassigned) + len(low)} unassigned")
    print(f"  formula {cand.formula}\n  SMILES  {cand.smiles}")
    for f in cand.flags:
        print("  flag:", f)
    print(f"  -> {outdir}")


if __name__ == "__main__":
    main()
