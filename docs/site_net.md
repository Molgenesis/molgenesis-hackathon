# Portable MolGenesis side-group classifiers

These small, independent PyTorch models rank substituents at **known, registered sites**. They do not localize a backbone or replace ResolveFusion. Use the supplied classifiers for synthetic data. Treat any experimental output as a hypothesis that needs a separate check.

## Run the portable ZIP

Extract the ZIP, open PowerShell in its directory and use a Python environment with NumPy and a current CPU build of PyTorch supporting `weights_only=True`. The package needs no repository, database, network, GPU or model training. The included demonstration uses eight labeled pentacene cases from a held-out scaffold. Labels are in a separate CSV.

~~~powershell
python site_net.py eight_raw.pt demo.npz --output predictions.csv
Import-Csv .\predictions.csv | Format-Table sample_id,first,second,gap,decision
python site_net.py eight_sparse.pt demo.npz --planes 0 5 10 --output three.csv
python site_net.py eight_combined.pt demo.npz --delta demo.npz --output combined.csv
~~~

For a full demonstration with 100 examples, extract [site pack 004](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-site-v2/MolGenesis_sites_004.zip) into this same directory.

~~~powershell
python site_net.py eight_raw.pt .\index\MolGenesis_complex_004\patches.npz --output batch004.csv
~~~

Start with `eight_raw.pt` for standard matched panels. Use `extended_raw.pt` when S/F or halogens are plausible. The first eight labels are H, OH, NH2, CH3, CH2CH3 (ethyl), COOH, OCH3 and CHO. Extended models also include Br, CF3, CHF2, Cl, F, OCF3, SCH3, SH, SO2CH3 and SO3H. Every model ranks a closed list. An unseen group can still receive a high score.

| Checkpoint | Inputs | Intended use |
| --- | --- | --- |
| eight_raw.pt | 16 planes | Default for the eight matched groups |
| eight_jitter.pt | 16 planes | Alternative for uncertain radial position, trained with small translations |
| eight_sparse.pt | 1, 3 or 5 planes | Short series in near-to-far order. Use `--planes` to select from a longer pack |
| eight_combined.pt | 16 planes plus signed residuals | Fitted H-terminated reference available |
| extended_raw.pt | 16 planes | All 18 groups |
| extended_combined.pt | 16 planes plus signed residuals | All 18 groups with a reference |

## Data contract

- Input NPZ keys are `sample_id` (unique string array) and `noisy_hz` (finite float32, shape N × heights × 28 × 28). Optional `valid` must be true throughout. Optional `z_A` gives one increasing value per height.
- Each site points outward along increasing columns. The attachment carbon is at row 13.5, column 6. Pixel pitch is 0.18 Å. Full stacks use 16 closest support heights from 6.8 to 8.3 Å. Keep the acquisition orientation fixed. Full-image arrays need site extraction first.
- Sparse models repeat observed planes into five slots. They normalize the whole observation with a shared mean and standard deviation. For 1 or 3 planes this introduces no new height measurements. A short NPZ may omit `--planes` when it already contains 1, 3 or 5 ordered observations.
- Combined models additionally require `--delta` pointing to an NPZ with `sample_id` and `delta_hz` of the same dimensions and units. Join by ID. Subtract an independently simulated, registered bare scaffold using the project’s differential workflow. Never subtract the target's own H scan.
- Output contains two ranked labels, temperature-scaled scores, their difference, a review flag and a decision. A small gap returns REVIEW. Scores reflect synthetic validation data and have no established probability interpretation on experimental images.

## What was measured

The networks train on noisy patches only, with disjoint training and held-out scaffolds. The target identities, graph descriptors, ground-truth heights and file names are excluded from the input. The combined variant uses tilt metadata to build standard residuals. The separate fitted test estimates tilt using the core mask. The training splits include variant controls and exclude stressed panels. Each network uses 25 epochs, vertical reflection, small gain changes and validation-based checkpoint selection. Extended models use inverse-frequency sampling raised to 0.55 and select by mean accuracy and macro recall. Other models select by accuracy. Validation also sets temperature and the 20th-percentile score-gap threshold. No test cases were used to fit weights. The jitter experiment was prompted by a test-set failure, so its follow-up measurements are exploratory.

The single-frame control uses the seven H2Pc and PTCDA frames from `ResolveFusion/maps` at commit `4abec6d`. Each fit excludes a 2.4 Å neighborhood of the tested carbon on the template. The same geometry locates the C–H crop. Only complete, valid crops are scored. Repeated sites and frames are correlated. This tests false positives on presumed H sites only. It cannot establish sensitivity to substituted groups, prove an adsorption geometry or calibrate real-data confidence.

Read `index.html` offline and inspect `site_net/scores.csv`, `groups.csv`, `robustness.csv` and `real_controls.csv`. The Extra Trees baseline uses a different estimator. The reported comparisons describe this simulator and these splits.

## Reproduce from the repository

First follow `docs/motifs.md`, including the fitted-tilt evaluation and the seven experimental maps for optional controls. Then run the following from the repository root in the molgenesis environment.

~~~powershell
python scripts/train_site_net.py
python scripts/evaluate_site_net.py
python scripts/check_site_robustness.py
python scripts/check_real_sites.py
python scripts/report_motifs.py
python scripts/package_site_net.py
~~~

The portable bundle is written under `data/MolGenesis_motifs`. Loading a released pack for inference does not require these build steps.
