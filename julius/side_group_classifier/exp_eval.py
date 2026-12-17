"""Evaluate the classifier on experimental sites with known labels (the control molecules).

    python exp_eval.py                          # closest-frame model, all controls
    python exp_eval.py --model model_f024.pt --mol TOAT TOAT-Cl-2Br PTCDA H2Pc

Site positions in the experiment come from the pose fits of the structural-relaxation run
(../structural_relaxation/outputs/scores_hp.csv, tip height capped): every atom of the known structure
is pushed through exactly the transform (rotation + shift) that aligned its simulation to the
experiment. Labels come from the known structure's graph. Sites whose class the model was not
trained on (e.g. CH3) are listed but not scored.

Writes outputs/exp_sites_<model>.csv, outputs/confusion_exp_<model>.png and one overlay per molecule
outputs/overlay_<mol>.png (experiment + sites coloured by correct / wrong, predicted label).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
SR = HERE.parent / "structural_relaxation"
sys.path.insert(0, str(SR))
sys.path.insert(0, str(SR / "lib"))
RDLogger.DisableLog("rdApp.*")

from sites import CLASSES, find_sites, normalize, sample_patch  # noqa: E402
from train import Net, balanced_acc, confusion, plot_conf  # noqa: E402

PIX = 0.1  # score.py experiment pixel (A)


def control_rows(scores_file):
    rows = list(csv.DictReader(open(SR / "outputs" / scores_file, encoding="utf-8")))
    best = {}
    for r in rows:
        if r["set"] == "control" and r["truth"] == "1":
            if r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"]):
                best[r["id"]] = r
    return best


def map_points(pts_px, shape, angle, shift):
    """Push sim-frame pixel points (row, col) through score.transform via blob images (robust to conventions)."""
    from score import transform
    out = []
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for r, c in pts_px:
        blob = np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * 1.5 ** 2)).astype(np.float32)
        t = np.clip(transform(blob, angle, shift, 0.0), 0, None)
        s = t.sum()
        out.append((np.nan, np.nan) if s < 1e-3 else ((t * yy).sum() / s, (t * xx).sum() / s))
    return np.array(out)


def experiment_sites(row, meta):
    """Experiment cube (closest first), zs, and [(label, (x, y) A, outward)] in experiment coordinates."""
    from answer_card import entry
    from score import load_experiment, views
    e = entry(row["file"])
    xyz = dict(views(e))[row["view"]]
    win = float(row["win"])
    exp = load_experiment(row["folder"], meta[row["id"]]["scans"].split(";"), win)
    cube = exp["cube"]
    n = int(round(win / PIX))
    step = win / (n - 1)
    oy, ox = (n - cube.shape[1]) // 2, (n - cube.shape[2]) // 2
    m = Chem.MolFromSmiles(meta[row["id"]]["smiles"])
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    mol = Chem.AddHs(m)
    assert mol.GetNumAtoms() == len(xyz), "atom order mismatch"
    angle, shift = float(row["angle"]), (int(row["shift_y"]), int(row["shift_x"]))
    out = []
    for idx, lab, o in find_sites(mol, xyz):
        p0 = xyz[idx, :2]
        p1 = p0 + o                                   # 1 A outward, to carry the direction through
        px = [((p[1] + win / 2) / step - oy, (p[0] + win / 2) / step - ox) for p in (p0, p1)]
        (r0, c0), (r1, c1) = map_points(px, cube.shape[1:], angle, shift)
        if not np.isfinite([r0, c0, r1, c1]).all():
            continue
        v = np.array([c1 - c0, r1 - r0])
        out.append((lab, (c0 * PIX, r0 * PIX), v / (np.linalg.norm(v) + 1e-9)))
    return cube, exp["zs"], out


def overlay(cube, sites, preds, probs, classes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = cube[0]
    lo, hi = np.percentile(img, [1, 99])
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    for (lab, (x, y), o), p, pr in zip(sites, preds, probs):
        r, c = y / PIX, x / PIX
        scored = lab in classes
        ok = scored and classes[p] == lab
        col = "#00b894" if ok else ("#ec4647" if scored else "#f2a600")
        ax.annotate("", xy=(c + o[0] * 14, r + o[1] * 14), xytext=(c, r),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
        ax.text(c + o[0] * 24, r + o[1] * 24, f"{classes[p]}\n{pr:.2f}" if ok or not scored else f"{classes[p]}\n(true {lab})",
                color="white", fontsize=7, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none", alpha=0.85))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.text(0.02, 0.01, "green: correct   red: wrong   yellow: class not in training set (prediction shown)",
             fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_f0.pt")
    ap.add_argument("--scores", default="scores_hp.csv", help="structural_relaxation/outputs file with control poses")
    ap.add_argument("--mol", nargs="*")
    a = ap.parse_args()
    ck = torch.load(HERE / "data" / a.model, weights_only=False)
    classes, frames = ck["classes"], ck["frames"]
    net = Net(len(frames), len(classes))
    net.load_state_dict(ck["state"])
    net.eval()
    from answer_card import structure_rows
    meta = structure_rows()
    rows = control_rows(a.scores)
    mols = a.mol or sorted(rows)
    out_rows, ys, ps = [], [], []
    (HERE / "outputs").mkdir(exist_ok=True)
    for mol_id in mols:
        if mol_id not in rows:
            print(f"{mol_id}: no pose")
            continue
        try:
            cube, zs, sites = experiment_sites(rows[mol_id], meta)
        except Exception as ex:
            print(f"{mol_id}: FAILED {type(ex).__name__}: {ex}")
            continue
        dz = zs - zs[0]
        ks = [int(np.argmin(np.abs(dz - 0.15 * f))) for f in frames]   # sim frames are 0.15 A apart
        if len(set(ks)) < len(ks) and len(frames) > 1:
            print(f"{mol_id}: not enough heights for frames {frames}, skipped")
            continue
        P = np.stack([np.stack([sample_patch(cube[k], (0, 0), PIX, xy, o, blur_px=0.8)[0] for k in ks])
                      for _, xy, o in sites])
        with torch.no_grad():
            pr = torch.softmax(net(torch.from_numpy(normalize(P))), 1).numpy()
        pred = pr.argmax(1)
        for (lab, xy, o), p, q in zip(sites, pred, pr):
            out_rows.append(dict(mol=mol_id, true=lab, pred=classes[p], prob=round(float(q[p]), 3),
                                 scored=lab in classes, x=round(xy[0], 2), y=round(xy[1], 2)))
            if lab in classes:
                ys.append(classes.index(lab))
                ps.append(p)
        n_ok = sum(1 for (lab, _, _), p in zip(sites, pred) if lab in classes and classes[p] == lab)
        n_sc = sum(1 for lab, _, _ in sites if lab in classes)
        print(f"{mol_id:12s} {n_ok}/{n_sc} correct  (sites: " +
              ", ".join(f"{l}:{sum(1 for s in sites if s[0] == l)}" for l in dict.fromkeys(s[0] for s in sites)) + ")")
        overlay(cube, sites, pred, pr.max(1), classes, f"{mol_id}: {n_ok}/{n_sc} sites correct ({a.model})",
                HERE / "outputs" / f"overlay_{mol_id}.png")
    tag = Path(a.model).stem
    with open(HERE / "outputs" / f"exp_sites_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    m = confusion(ys, ps, len(classes))
    bacc, rec = balanced_acc(m)
    present = m.sum(1) > 0
    print(f"\nexperimental sites scored: {len(ys)}, accuracy {np.trace(m) / max(1, m.sum()):.2f}, balanced acc over "
          f"present classes {np.nanmean(rec[present]):.2f}")
    print("per-class recall: " + ", ".join(f"{c} {r:.2f} (n={int(k)})" for c, r, k in zip(classes, rec, m.sum(1)) if k))
    plot_conf(m, f"experimental control sites ({tag})\nbalanced acc over present classes {np.nanmean(rec[present]):.2f}",
              HERE / "outputs" / f"confusion_exp_{tag}.png", classes)


if __name__ == "__main__":
    main()
