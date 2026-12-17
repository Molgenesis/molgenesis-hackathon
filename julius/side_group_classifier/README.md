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

## Results (closest-frame model)

| test | sites | result |
|---|---|---|
| simulated, held-out molecules | 746 | balanced accuracy 0.46 (chance 0.17); H 0.91, C=O 0.66, OCH3 0.55, halogen 0.42 |
| **experimental controls** | 268 | **accuracy 0.67**; halogen 3/3, C=O 5/10, H 172/255 |
| TOAT-Cl-2Br | 12 | 12/12 |
| TOAT | 12 | 11/12 |
| experimental, prediction probability ≥ 0.8 | 145 | accuracy 0.83 |
| experimental, prediction probability ≥ 0.9 | 99 | accuracy 0.87 |

- The predicted probability carries real confidence information: wrong predictions average 0.65 and correct H predictions 0.83.
- The main experimental failure is H read as halogen (42 of 255). This happens on the crowded single-scan Cu images (CPT/PP), where neighbouring bright features sit near the edge.
- The three-height model is better on simulated data (0.50) but worse on experiment. Simulated and experimental height spacings don't match, so use the closest-frame model.

## Limits

- **Missing classes.** CH3, NH2 and CHO are absent from the training data, so the meteorite R options {CH3, NH2} can't be predicted yet.
- **Site positions.** On experiments they come from a pose fit of the known structure (`exp_eval.py`). For unknowns they would come from the candidate backbone's best pose.
- **Few experimental examples.** Only 13 experimental sites carry a substituent (3 halogen, 10 C=O); everything else is H.
