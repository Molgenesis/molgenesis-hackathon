"""Real test set: site patches of the control molecules with known structure.

Uses the teammate pipeline unchanged for loading the scans and for the pose of each known structure
(structural_relaxation/outputs/scores_hp.csv, side_group_classifier/exp_eval.py), so the sites are the
same 275 labelled real sites as in his published baseline. We only crop a larger window (36x36 at 0.18 A)
and keep every height of each molecule.
"""
import sys, pathlib, os
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from common import envfix  # noqa: F401
from common.paths import JULIUS, BNL, DATA
os.environ["HRAFM_DATA"] = str(BNL)
SG, SR = JULIUS / "side_group_classifier", JULIUS / "structural_relaxation"
for p in (SG, SR, SR / "lib"):
    sys.path.insert(0, str(p))
import numpy as np
from scipy.ndimage import gaussian_filter
import exp_eval as ee
from answer_card import structure_rows
from common.patches import site_grid, sample

meta = structure_rows()
rows = ee.control_rows("scores_hp.csv")
P, L, M, K, Z, S, X, Y = [], [], [], [], [], [], [], []
for mol_id in sorted(rows):
    try:
        cube, zs, sites = ee.experiment_sites(rows[mol_id], meta)
    except Exception as ex:
        print(f"{mol_id}: FAILED {type(ex).__name__}: {ex}")
        continue
    counts = {}
    for lab, _, _ in sites:
        counts[lab] = counts.get(lab, 0) + 1
    print(f"{mol_id:12s} frames {cube.shape[0]} shape {cube.shape[1:]} dz {np.round(zs - zs[0], 2).tolist()} sites {counts}", flush=True)
    for k in range(cube.shape[0]):
        img = gaussian_filter(cube[k].astype(np.float32), 0.8)      # same anti-alias blur as the baseline (0.8 px of 0.1 A)
        for si, (lab, xy, o) in enumerate(sites):
            x, y = site_grid(xy, o, width=36, step_A=0.18, center_out_A=1.35)
            patch, inside = sample(img, ee.PIX, (0.0, 0.0), x, y)
            if not np.isfinite(patch).all():
                continue
            P.append(patch.astype(np.float16)); L.append(lab); M.append(mol_id); K.append(k); Z.append(float(zs[k] - zs[0]))
            S.append(si); X.append(xy[0]); Y.append(xy[1])
np.savez_compressed(DATA / "sprint" / "real_patches.npz", patch=np.stack(P), label=np.array(L), mol=np.array(M),
                    k=np.array(K), dz=np.array(Z, np.float32), site=np.array(S), x=np.array(X, np.float32), y=np.array(Y, np.float32))
import collections
first = [(m, s, l) for m, s, l, k in zip(M, S, L, K) if k == 0]
print("site-frames:", len(L), "| closest-frame sites:", len(first), collections.Counter(l for _, _, l in first))
