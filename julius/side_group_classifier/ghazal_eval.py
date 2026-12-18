"""Ghazal's side-group classifier (branch ghazal/sidegroup-classifier) on our 16 experimental control molecules.

    python ghazal_eval.py

Her models and code are copied (git show) into external_ghazal/ (gitignored). Same patch convention as ours
(28 x 28, 0.18 A, columns outward, centre 1.35 A outward), so our site positions (exp_eval.experiment_sites) are
used unchanged. Her classes: H CH3 CH2CH3 OH NH2 CHO COOH OCH3 (no halogen, no ring C=O).
  * agnostic.pt: one frame, closest plane only (her recommended real-data setting), both mirrors averaged.
  * rel2.pt: ordered frames with relative heights (0.1 A grid, up to 1.5 A above the closest frame).
Scored: H sites called H; CH3 sites called CH3; and, as for binary.py, substituent detection with
p_substituent = 1 - p(H) (ROC AUC over all sites; halogen and C=O sites count as substituents).
Writes outputs/ghazal_sites.csv.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "external_ghazal"))
from site_predict import Net, extract_site_patch  # noqa: E402

from binary import bootstrap_auc  # noqa: E402
from exp_eval import PIX, control_rows, experiment_sites  # noqa: E402

CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
W = 28


def load(name, c):
    ck = torch.load(HERE / "external_ghazal" / name, map_location="cpu", weights_only=False)
    assert list(ck["classes"]) == CLASSES, ck["classes"]
    m = Net(c)
    m.load_state_dict(ck["state"])
    return m.eval()


def p_agnostic(net, patch):
    x = torch.tensor(patch, dtype=torch.float32)[None, None]
    x = (x - x.mean()) / (x.std() + 1e-6)
    with torch.no_grad():
        return (0.5 * (F.softmax(net(x), 1) + F.softmax(net(x.flip(2)), 1)))[0].numpy()


def p_rel(net, patches, rel_A):
    """Copy of real_sites.p_rel (rel2 branch): channel c = frame at c * 0.1 A above the closest, plus a presence mask."""
    ch = np.round(np.asarray(rel_A) / 0.1).astype(int)
    keep = [i for i, c in enumerate(ch) if 0 <= c <= 15]
    chs = [int(ch[k]) for k in keep]
    sel = np.asarray(patches, np.float32)[keep]
    sel = (sel - sel.mean()) / (sel.std() + 1e-6)
    x = torch.zeros(2, 32, W, W)
    for i, c in enumerate(chs):
        x[0, c] = torch.tensor(sel[i])
        x[0, 16 + c] = 1.0
    x[1] = x[0].flip(1)
    with torch.no_grad():
        return F.softmax(net(x), 1).mean(0).numpy()


def main():
    agn, rel = load("agnostic.pt", 1), load("rel2.pt", 32)
    from answer_card import structure_rows
    meta, rows = structure_rows(), control_rows("scores_hp.csv")
    out = []
    for mol in sorted(rows):
        try:
            cube, zs, sites = experiment_sites(rows[mol], meta)
        except Exception as ex:
            print(f"{mol}: skipped ({type(ex).__name__})")
            continue
        rel_A = np.asarray(zs) - zs[0]
        use = np.where((rel_A >= -0.05) & (rel_A <= 1.55))[0]
        for lab, (x, y), o in sites:
            rc = (y / PIX, x / PIX)
            pa = p_agnostic(agn, extract_site_patch(cube[0], PIX, rc, o)[0])
            pr = p_rel(rel, [extract_site_patch(cube[k], PIX, rc, o)[0] for k in use], rel_A[use])
            out.append(dict(mol=mol, true=lab, n_frames_rel=len(use),
                            agn_pred=CLASSES[int(pa.argmax())], agn_pH=round(float(pa[0]), 3), agn_p=round(float(pa.max()), 3),
                            rel_pred=CLASSES[int(pr.argmax())], rel_pH=round(float(pr[0]), 3), rel_p=round(float(pr.max()), 3)))
    with open(HERE / "outputs" / "ghazal_sites.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    lab = np.array([r["true"] for r in out])
    mols = np.array([r["mol"] for r in out])
    sub = lab != "H"
    print(f"\n{len(out)} sites on {len(set(mols))} molecules: " +
          ", ".join(f"{c} {int((lab == c).sum())}" for c in dict.fromkeys(lab)))
    for key, name in [("agn", "agnostic (closest frame)"), ("rel", "rel2 (ordered frames <= 1.5 A)")]:
        pred = np.array([r[f"{key}_pred"] for r in out])
        pH = np.array([r[f"{key}_pH"] for r in out])
        conf = np.array([r[f"{key}_p"] for r in out])
        lo, hi = bootstrap_auc(sub, 1 - pH, mols)
        print(f"\n== {name}")
        print(f"  H sites called H: {int((pred[~sub] == 'H').sum())}/{int((~sub).sum())}"
              f"   confident (p>=0.9) H calls right: {int(((pred == 'H') & (conf >= 0.9) & ~sub).sum())}/"
              f"{int(((pred == 'H') & (conf >= 0.9)).sum())}")
        for c in ["CH3", "halogen", "C=O"]:
            k = lab == c
            if k.any():
                vals, cnt = np.unique(pred[k], return_counts=True)
                print(f"  true {c:8s} (n={k.sum()}): predicted " + ", ".join(f"{v} {n}" for v, n in zip(vals, cnt)))
        print(f"  substituent detection AUC (1 - p(H)): {roc_auc_score(sub, 1 - pH):.3f} [{lo:.2f}-{hi:.2f}]"
              f"   flagged non-H: {int((pred[sub] != 'H').sum())}/{int(sub.sum())} substituents, "
              f"{int((pred[~sub] != 'H').sum())}/{int((~sub).sum())} H sites")
        print("  per molecule, H sites called H: " + "  ".join(
            f"{m} {int(((pred == 'H') & ~sub & (mols == m)).sum())}/{int((~sub & (mols == m)).sum())}" for m in np.unique(mols)))


if __name__ == "__main__":
    main()
