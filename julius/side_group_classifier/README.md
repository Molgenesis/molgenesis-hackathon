# Side-group patch classifier

This small CNN takes the Δf patch around one substituent site and predicts which group sits there. It is trained only on simulated data and tested on real HR-AFM sites whose labels are known.

## Pipeline

1. **Data.** `data/train_ai3d_handoff.zip` (git LFS on `main`, 490 MB) holds 384 simulated stacks of 77 molecules. Each stack has 10 heights, 128 × 128 px at 0.15 Å/px, and coordinates plus SMILES. Fetch and unzip it into `data/`:

   ```
   git lfs fetch origin origin/main --include=data/train_ai3d_handoff.zip
   git show origin/main:data/train_ai3d_handoff.zip | git lfs smudge > data/train_ai3d_handoff.zip
   ```

2. **`python extract_patches.py`** cuts one patch per site and writes `data/patches_sim.npz`.
   - A site is a ring atom with exactly one exocyclic neighbour.
   - The label comes from the molecule graph.
   - Patches use the team's site frame (`src/molgenesis/site_patches.py`): 28 × 28 at 0.18 Å, columns pointing outward, centre 1.35 Å out from the ring atom.
   - Result: 4536 patches.

3. **`python train.py`** trains a 3-block CNN on the closest frame (`--frames 0 2 4` uses three heights).
   - Classes: H, halogen, C=O, COOH, OCH3, OH. CH3, NH2 and CHO barely occur in the dataset (10 / 0 / 0 training examples).
   - Sampling is class-balanced; augmentation is mirror, shifts, gain and noise.
   - The train/validation split groups samples by molecule, as the dataset's manifest does.

4. **`python exp_eval.py`** runs the experimental test.
   - The known control structures are placed on the experiment using the pose fits from `../structural_relaxation` (`scores_hp.csv`).
   - Every site is classified and compared with the known structure.
   - Writes `outputs/overlay_<mol>.png`, `outputs/confusion_exp_model_f0.png` and `outputs/exp_sites_model_f0.csv`.

## Binary substituent detector (`binary.py`) — the result to use

The 6-class model above is **not useful on experiment**: 95 % of the experimental sites are plain H, so
"always H" scores 0.95 accuracy, better than its 0.67. `binary.py` asks only "is anything other than H
attached here?" (all non-H groups pooled, so CH3 counts too) and is evaluated threshold-free (ROC AUC),
against a no-ML brightness rule. The threshold is fixed on simulated validation, then applied unchanged.

| test | sites (substituent / H) | CNN AUC [95 % CI, molecule bootstrap] | brightness rule AUC |
|---|---|---|---|
| simulated, held-out molecules | 190 / 556 | **0.91** [0.84–0.96] | 0.56 |
| experimental controls | 20 / 255 | **0.77** [0.57–0.94] | 0.52 |

At the simulation threshold, on experiment: 13/20 substituents found, 61/255 H sites falsely flagged (24 %).

- **Works on clean images:** TOAT-Cl-2Br 6/6 found, 0/6 false alarms; PTCDA 4/4, 0/8; TOAT 2/3, 2/9.
- **Fails on methyls and crowded Cu images:** PP-TI108 CH3 0/5 (only 10 CH3 training examples); CPT-TS333/382
  and PP-TI160 have 50–65 % false alarms.
- The brightness rule is at chance, so the CNN uses shape, not just "something bright".
- Uncertainty is large: 20 experimental substituents on 5 molecules; the CI lower bound is just above 0.5.

Outputs: `outputs/binary_roc.png`, `outputs/binary_sites.csv` (per-site probability), `data/model_binary.pt`.

## Ghazal's classifier on the same experimental sites (`ghazal_eval.py`)

Her models (branch `ghazal/sidegroup-classifier`, copied into the gitignored `external_ghazal/`) were trained on
21,724 simulated site patches with 8 groups (H, CH3, ethyl, OH, NH2, CHO, COOH, OCH3; no halogen, no ring C=O) and
reach 90-95 % on simulated held-out cores. Same patch frame as ours, so our 275 experimental control sites are used
unchanged.

| model | real H sites called H | real CH3 called CH3 | substituent vs H, AUC [95 % CI] | confident H calls (p >= 0.9) right |
|---|---|---|---|---|
| agnostic (closest frame) | 118/255 (46 %) | 0/7 | 0.72 [0.56-0.82] | 56/56 |
| rel2 (ordered frames <= 1.5 A) | 122/255 (48 %) | 0/7 | 0.77 [0.57-0.88] | 43/43 |
| ours, `binary.py` | 194/255 (76 %) | (binary only) | 0.77 [0.57-0.94] | - |

- Her simulated accuracy does not transfer: on real images more than half of the bare C-H sites get a substituent,
  and no CH3 is named correctly (they come out as OH, ethyl, NH2).
- Clean images are fine (TOAT 8-9/9, PTCDA 7-8/8, TOAT-Cl-2Br 5-6/6, CPT-TS282/509 all H); the crowded Cu images
  (CPT-TS333/382, PP-TI033/108/112/160) are where it breaks, as for our model.
- Its confident H calls are always right, which matches her H2Pc check (59/59).
- Substituent detection is no better than our 1-hour binary model: the bottleneck is the simulation-to-experiment
  gap, not the amount of simulated training data.

## Six-class model (superseded)

| test | sites | result |
|---|---|---|
| simulated, held-out molecules | 746 | balanced accuracy 0.46 (chance 0.17) |
| experimental controls | 268 | accuracy 0.67 — worse than always-H (0.95); halogen 3/3, C=O 5/10, H 172/255 |

COOH, OCH3 and OH are mostly wrong even on simulated data; `outputs/examples_model_f0.png` shows random examples.

## Limits

- **Missing classes.** CH3, NH2 and CHO are absent from the training data, so the meteorite R options {CH3, NH2} can't be predicted yet.
- **Site positions.** On experiments they come from a pose fit of the known structure (`exp_eval.py`). For unknowns they would come from the candidate backbone's best pose.
- **Few experimental examples.** Only 13 experimental sites carry a substituent (3 halogen, 10 C=O); everything else is H.
