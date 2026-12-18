"""Binary detector on known vs unknown (meteorite) molecules: ROC on each.

    python meteorite_eval.py

Known molecules: the 16 control molecules (275 sites, truth from their known structures), as in
train_binary_samuel.py.
Unknown molecules: the 7 published meteorite backbones (Frye-Jones et al., PSJ 2026, Fig. 10 / C2), all-H
variant, posed on their experiments by score.py (MMFF geometry, --hp 2 --h0-max 10.5, written to
../structural_relaxation/outputs/scores_met_hp.csv). Weak labels from the experimentalists' drawings:
  positive = site marked R (possibly substituted), negative = drawn as H. Drawn non-H substituents (e.g. COOH)
  are scored but left out of the ROC. R sites can be H in truth, so this measures agreement with the
  experimentalists' suspicion, not accuracy.
Pose quality matters: backbones are also reported gated to pose r >= 0.34 (the worst control pose).

Model: mean of the 3 seeds trained on Samuel's data (data/model_seed*.pt); brightness rule as baseline.
Writes outputs/meteorite_sites.csv, outputs/meteorite.md, outputs/roc_known_unknown.png,
outputs/meteorite_overlays.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from sklearn.metrics import roc_auc_score, roc_curve

import train_binary_samuel as T  # sys.path -> side_group_classifier, structural_relaxation
from binary import bootstrap_auc, brightness
from exp_eval import PIX, map_points
from make_figures import AQUA, BLUE, GRID, INK, MUTED, ORANGE, load_net
from sites import find_sites, normalize, sample_patch

HERE = T.HERE
SR = HERE.parent / "structural_relaxation"
IDS = ["F10-1.drawn.H-H-H", "F10-4.drawn.H-H", "F10-5.drawn.H-H", "F10-12.drawn.H-H",
       "F10-13.drawn.H-H-H", "F10-14.drawn.H", "C2-1.drawn.H"]
GATE = 0.34


def best_poses():
    best = {}
    for r in csv.DictReader(open(SR / "outputs" / "scores_met_hp.csv", encoding="utf-8")):
        if r["id"] in IDS and (r["id"] not in best or float(r["score"]) > float(best[r["id"]]["score"])):
            best[r["id"]] = r
    return best


def meteorite_sites(row, meta):
    """Like exp_eval.experiment_sites, but keeps the atom-map number (R site) of every site."""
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
    rmap = {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms()}
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    mol = Chem.AddHs(m)
    assert mol.GetNumAtoms() == len(xyz)
    angle, shift = float(row["angle"]), (int(row["shift_y"]), int(row["shift_x"]))
    out = []
    for idx, lab, o in find_sites(mol, xyz):
        p0 = xyz[idx, :2]
        px = [((p[1] + win / 2) / step - oy, (p[0] + win / 2) / step - ox) for p in (p0, p0 + o)]
        (r0, c0), (r1, c1) = map_points(px, cube.shape[1:], angle, shift)
        if not np.isfinite([r0, c0, r1, c1]).all():
            continue
        v = np.array([c1 - c0, r1 - r0])
        tag = f"R{rmap.get(idx, 0)}" if rmap.get(idx, 0) else ("H" if lab == "H" else lab)
        out.append((tag, (c0 * PIX, r0 * PIX), v / (np.linalg.norm(v) + 1e-9)))
    return cube, out


def roc_panel(ax, title, y, s_cnn, s_bri, groups, note=None):
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    for name, s, col in [("CNN", s_cnn, BLUE), ("brightness rule", s_bri, ORANGE)]:
        f_, t_, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        fmt = ".3f" if auc > 0.99 else ".2f"
        ci = ""
        if len(np.unique(groups)) > 2:
            lo, hi = bootstrap_auc(y, s, groups)
            ci = f"  [{lo:{fmt}}–{hi:{fmt}}]"
        ax.plot(f_, t_, color=col, lw=2, label=f"{name}   AUC {auc:{fmt}}{ci}")
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.set_xlabel("false-alarm rate", fontsize=8.5)
    ax.set_ylabel("recall", fontsize=8.5)
    ax.legend(fontsize=7.3, frameon=False, loc="lower right")
    if note:
        ax.text(0.02, 0.97, note, transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
    ax.set_aspect("equal")
    ax.set_xlim(-0.01, 1.01), ax.set_ylim(-0.01, 1.01)
    ax.tick_params(labelsize=7.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def main():
    from answer_card import structure_rows
    meta = structure_rows()
    scorers = [load_net(s) for s in T.SEEDS]
    score = lambda Z: np.mean([s(Z) for s in scorers], 0)

    # ---- unknown molecules
    poses = best_poses()
    recs, P, cubes = [], [], {}
    for mid in IDS:
        row = poses[mid]
        cube, sites = meteorite_sites(row, meta)
        cubes[mid] = (cube, sites, float(row["score"]))
        for tag, xy, o in sites:
            P.append(sample_patch(cube[0], (0, 0), PIX, xy, o, blur_px=0.8)[0][None])
            recs.append(dict(backbone=mid.split(".")[0], folder=row["folder"], pose_r=round(float(row["score"]), 3),
                             site=tag, x=round(xy[0], 2), y=round(xy[1], 2)))
    Xm = normalize(np.stack(P))
    pm, bm = score(Xm), brightness(Xm)
    for r, p, b in zip(recs, pm, bm):
        r.update(p_substituent=round(float(p), 3), brightness=round(float(b), 3))
    with open(HERE / "outputs" / "meteorite_sites.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    tag = np.array([r["site"] for r in recs])
    bb = np.array([r["backbone"] for r in recs])
    pr = np.array([r["pose_r"] for r in recs])
    use = np.array([t.startswith("R") or t == "H" for t in tag])
    yR = np.array([t.startswith("R") for t in tag])
    gate = pr >= GATE

    # ---- known molecules
    Xe, ye, me, _ = T.real_sites()
    pe, be = score(Xe), brightness(Xe)
    Xva, yva, gva, _ = T.load_samuel(["val", "val_relief"])

    # ---- tables
    lines = ["| backbone | folder | pose r | R sites: p(substituent) | drawn-H sites: median p (n) | drawn substituents |",
             "|---|---|---|---|---|---|"]
    for mid in IDS:
        b = mid.split(".")[0]
        k = bb == b
        rs = ", ".join(f"{t} {p:.2f}" for t, p in zip(tag[k], pm[k]) if t.startswith("R")) or "(not in frame)"
        hs = pm[k & (tag == "H")]
        ds = ", ".join(f"{t} {p:.2f}" for t, p in zip(tag[k], pm[k]) if not (t.startswith("R") or t == "H")) or "-"
        lines.append(f"| {b} | {cubes[mid][0] is not None and recs[np.where(k)[0][0]]['folder']} | {cubes[mid][2]:.2f} | "
                     f"{rs} | {np.median(hs):.2f} ({len(hs)}) | {ds} |")

    def auc_line(name, k):
        y, s, b_, g = yR[k], pm[k], bm[k], bb[k]
        lo, hi = bootstrap_auc(y, s, g) if len(np.unique(g)) > 2 else (np.nan, np.nan)
        return (f"| {name} | {int(y.sum())} / {int((~y).sum())} | {len(np.unique(g))} | {roc_auc_score(y, s):.2f} "
                f"[{lo:.2f}–{hi:.2f}] | {roc_auc_score(y, b_):.2f} |")
    lo, hi = bootstrap_auc(ye, pe, me)
    auc_lines = ["| test set | positives / negatives | molecules | CNN AUC [95 % CI] | brightness AUC |",
                 "|---|---|---|---|---|",
                 f"| known molecules (truth) | {int(ye.sum())} / {int((~ye).sum())} | {len(np.unique(me))} | "
                 f"{roc_auc_score(ye, pe):.2f} [{lo:.2f}–{hi:.2f}] | {roc_auc_score(ye, be):.2f} |",
                 auc_line("unknown molecules, all 7 backbones (R vs drawn H)", use),
                 auc_line(f"unknown molecules, pose r ≥ {GATE} (R vs drawn H)", use & gate)]
    md = ["# Binary detector on known vs unknown molecules", "", "Generated by `meteorite_eval.py`. Model: mean of "
          "3 seeds trained on Samuel's simulated data. Unknown-molecule labels are the experimentalists' drawings "
          "(R = possibly substituted, H = drawn as H), so the unknown AUC measures agreement with their suspicion. "
          "CIs: molecule bootstrap (not shown with 2 or fewer molecules).", "", "## ROC AUC", ""] + auc_lines + \
         ["", "## Per backbone", "", "Control poses range r = 0.34–0.72; below that the site positions are unreliable.",
          ""] + lines
    (HERE / "outputs" / "meteorite.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(auc_lines))
    print("\n".join(lines))

    # ---- ROC figure: simulated val | known | unknown
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.6))
    roc_panel(axs[0], f"Simulated validation (unseen cores)\n{int(yva.sum()):,} substituent / {int((~yva).sum()):,} H",
              yva, score(Xva), brightness(Xva), gva)
    roc_panel(axs[1], f"Known molecules (real, 16)\n{int(ye.sum())} substituent / {int((~ye).sum())} H", ye, pe, be, me)
    k = use & gate
    roc_panel(axs[2], f"Unknown meteorite molecules (real)\n{int(yR[k].sum())} R / {int((~yR[k]).sum())} drawn-H sites, "
              f"{len(np.unique(bb[k]))} backbones with pose r ≥ {GATE}", yR[k], pm[k], bm[k], bb[k],
              note="labels = experimentalists' drawings\n(R may still be H)")
    fig.text(0.5, 0.01, "CNN = mean of 3 seeds trained on Samuel's simulated data. Brackets: 95 % CI, molecule bootstrap.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(HERE / "outputs" / "roc_known_unknown.png", dpi=170)
    plt.close(fig)

    # ---- overlays
    fig, axs = plt.subplots(2, 4, figsize=(13, 7))
    for ax, mid in zip(axs.flat, IDS):
        cube, sites, r = cubes[mid]
        k = bb == mid.split(".")[0]
        img = cube[0]
        lo_, hi_ = np.percentile(img, [1, 99])
        ax.imshow(img, cmap="gray", vmin=lo_, vmax=hi_)
        for (t, (x, y), o), p in zip(sites, pm[k]):
            r_, c_ = y / PIX, x / PIX
            col = AQUA if t.startswith("R") else (ORANGE if t != "H" else "white")
            ax.plot(c_ + o[0] * 13.5, r_ + o[1] * 13.5, "o", ms=4 + 10 * p, mfc="none", mec=col, mew=1.6)
            if t.startswith("R"):
                ax.text(c_ + o[0] * 26, r_ + o[1] * 26, f"{t}\n{p:.2f}", color="white", fontsize=6.5, ha="center",
                        va="center", bbox=dict(boxstyle="round,pad=0.15", fc=AQUA, ec="none", alpha=0.9))
        ax.set_title(f"{mid.split('.')[0]}  (pose r = {r:.2f})", fontsize=9, color=INK if r >= GATE else MUTED)
        ax.axis("off")
    axs.flat[-1].axis("off")
    axs.flat[-1].text(0.05, 0.6, "circle size = p(substituent)\n\ngreen: site marked R by the experimentalists\n"
                      "white: drawn as H\norange: drawn substituent\n\ngrey title: pose worse than every control\n"
                      "(site positions unreliable)", fontsize=8.5, color=INK, va="center", transform=axs.flat[-1].transAxes)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "meteorite_overlays.png", dpi=150)
    plt.close(fig)
    print("saved outputs/meteorite.md, meteorite_sites.csv, roc_known_unknown.png, meteorite_overlays.png")


if __name__ == "__main__":
    main()
