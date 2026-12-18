# Binary substituent detector retrained on Samuel's data

Does a better simulated training set help the "H or substituent?" detector on real images? This run retrains `../side_group_classifier/binary.py` with exactly the same network, augmentation, step budget (1,200 class-balanced steps) and input (closest frame, per-patch z-score). Only the training data changes: Samuel's `afm-site-controls` site views. The new data has realistic noise, panels anchored at a fixed site, and 24× more methyl examples.

## Run

```
# data (about 630 MB, Git LFS, no checkout needed) — from the repo root:
B=origin/samuel/afm-site-controls
for t in train train_relief val val_relief; do
  git show $B:afm_controls/dataset/$t.npz | git lfs smudge > julius/binary_samuel/data/$t.npz
  git show $B:afm_controls/dataset/$t.csv > julius/binary_samuel/data/$t.csv
done
cd julius/binary_samuel && python train_binary_samuel.py   # 3 seeds, about 90 s each on CPU
```

The script needs `../side_group_classifier` (model, helpers, `data/patches_sim.npz`) and `../structural_relaxation` (pose fits for the real sites).

## Result: same real-data performance

| model | AUC, own simulated val | AUC, real (275 sites, 20 substituents) [95 % CI] |
|---|---|---|
| original (4,536 patches) | 0.91 | 0.77 [0.57–0.94] |
| Samuel's data, 3 seeds | 0.997 | 0.73–0.77; mean 0.76 [0.56–0.92] |
| brightness rule (no ML) | – | 0.52 |

- **In simulation, Samuel's data makes the task almost perfect** (AUC 0.997). On real images the result is unchanged. A better simulated score does not carry over: the gap between simulation and experiment is the bottleneck, not the training data.
- **Methyls:** on PP-TI108 the new model finds 3 of 5 CH3 (the original found 0 of 5). It also raises 21 of 35 false alarms there, so it is not a clean win.
- **Clean controls are the same:** PTCDA 4/4, TOAT-Cl-2Br 5–6/6, zero false alarms on both.
- **Crowded Cu images get worse:** for example, PP-TI112 has 15 of 24 false alarms (original: 6 of 24).

The patch orientation matches the original data: the mean "substituent minus H" patch correlates at r = 0.53, and at −0.47 when flipped (`outputs/orientation_check.png`).

Figures (`python make_figures.py`, after training): `outputs/examples_sim.png` (simulated input patches → model output), `outputs/data_split.png` (example counts per set), `outputs/roc_sim_vs_exp.png` (ROC, simulated val vs real).

## Known vs unknown (meteorite) molecules (`meteorite_eval.py`)

The 7 published meteorite backbones (all-H variants, MMFF geometry) were posed on their experiments with `../structural_relaxation/score.py --arms mmff --sets meteorite --ids <7 ids> --hp 2 --h0-max 10.5 --tag met_hp`, which writes `scores_met_hp.csv`. The MMFF geometries for F10-5, F10-12 and F10-14 had to be written first, using relax.py's own functions. The labels are the experimentalists' drawings: R (possibly substituted) vs drawn H. Positive sites are the ones marked R, not ones known to carry a group.

| test | positives / negatives | CNN AUC | brightness AUC |
|---|---|---|---|
| known molecules (truth) | 20 / 255 | 0.76 | 0.52 |
| unknown, all 7 backbones (R vs drawn H) | 12 / 123 | 0.45 | 0.43 |
| unknown, pose r ≥ 0.34 (3 backbones) | 6 / 50 | 0.34 | 0.49 |

**Not a usable test yet.** Most meteorite poses are poor (r = 0.12–0.37; the controls range 0.34–0.72), and the overlays (`outputs/meteorite_overlays.png`) show many predicted sites landing off the molecule. Only F10-4 is posed convincingly. There both R sites are called H (p = 0.20, 0.04), matching Ghazal's gated call, and the drawn COOH scores p = 0.98. The drawn substituents, which the experimentalists were sure of, mostly score high (COOH 0.98, OH 0.89, CH3 0.64, COOH 0.58; only F10-1's COOH, on its failed pose, is low at 0.29). Better poses are needed before the R sites can be read. Details: `outputs/meteorite.md`, `outputs/meteorite_sites.csv`, `outputs/roc_known_unknown.png`.

Full tables, including per molecule: `outputs/results.md`. Per-site scores: `outputs/real_sites.csv`. ROC curves: `outputs/roc.png`. Models: `data/model_seed*.pt` (git-ignored, as is the data).
