# ResolveSites | MolGenesis compact site classifier

This is a nine-class classifier for a supplied attachment site in Sam’s S/F series. It is an independent prototype for ResolveFusion. It does not locate sites, reconstruct the full molecule, or assign calibrated probabilities.

## Run on your Mac and TUM

Keep the existing batches.py in Downloads. The Mac needs your tum-gpu SSH alias, Python 3, and GitHub CLI access to Molgenesis/molgenesis-hackathon. On the host, the S/F index and sites_232 ZIP should already be in ~/MolGenesis_batches. Asset ID prefixes are fine. Open the downloaded ZIP once in Downloads. When the TUM host has a GPU available for your use, run in Mac Terminal

    cd ~/Downloads/ResolveSites
    bash mac_train.sh

The script checks the remote data directory and NVIDIA status, requests compact archives 233, 236 and 234 only if missing (about 30.4 MiB total), and uses a fresh remote folder ResolveSites_TIMESTAMP. It runs setup.sh in this folder and uses a private Python virtual environment at ~/.venvs/molgenesis-geometry. Installing CUDA-enabled PyTorch 2.9.1 for CUDA 12.8 requires several GB on TUM if uncached. setup.sh uses python3 -m venv. The environment needs python3-venv, an allocated CUDA GPU, an appropriate driver and outbound HTTPS. It does not change the GPU driver. If the machine already has suitable PyTorch and NumPy, you can instead run local_model.py directly in that environment. Keep the computer and SSH connections active until the run finishes.

The script trains two CNNs on the 240 base scans from 232, 233 and 236. It uses validation batch 234 to choose the epoch and model with the highest macro recall on 80 base scans. Macro recall averages the nine class recalls equally. The other 20 variants are scored separately. A tied score keeps the earlier epoch, with closest chosen on a model tie. The default run uses 40 epochs and seed 2026. A separate clean-signal run can use --signal clean and a new output directory. Set your model selection rule before looking at test results.

The local timestamped folder receives selected.pt, both candidate checkpoints and validation CSV and JSON files. The remote run1 directory retains the originals. The script does not use batch 235. Once the model has been frozen, you may test once. Replace TIMESTAMP with the printed run suffix.

    cd ~/Downloads
    export SSL_CERT_FILE="$(python3 -m certifi)"
    python3 batches.py --tag afm-sf-232-236 --asset MolGenesis_sites_235.zip --ssh tum-gpu
    ssh tum-gpu 'cd ~/ResolveSites_TIMESTAMP && ~/.venvs/molgenesis-geometry/bin/python local_model.py test --out run1'
    scp -r tum-gpu:ResolveSites_TIMESTAMP/run1 ~/Downloads/ResolveSites/test_TIMESTAMP

Test has one scaffold, pentacene. Four of its baseline scans share a graph with an earlier pilot dataset. Report base_without_pilot as a sensitivity check when using any previous training data. Reserve validation and test scaffolds across every other source. Site labels can differ across positions in one molecular graph.

## Verified inputs and limitations

Only Sam's index and site archive 232 were available here. The other archives must pass the same checks. This release's patches_sha256 covers the inner patches.npz. The loader validates archive tables against the index, uses a sample_id join and requires clean_hz and noisy_hz with float32 shape 100 × 16 × 28 × 28 and a fully valid boolean 100 × 28 × 28 mask. It uses the supplied oriented site patches. Clean and noisy arrays are two representations of the same observations. The default noisy_hz arrays are simulated. No target-dependent H residuals, filenames, metadata, atomic labels or graph information enter the CNN. Use this model only for the S/F labels in local_model.LABELS. OH, NH2 and ethyl are absent.

The input includes the nearest height or all 16 heights as channels. Normalization uses a scalar mean and standard deviation estimated from training data. Three convolution blocks and adaptive pooling precede the output layer. The optimizer is AdamW with inverse-frequency weighted cross-entropy, random row-axis mirroring and shuffled training batches. The reference linear classifier uses per-height spatial centering, whole-example L2 normalization and ridge regression with penalty 0.1. No control variants enter the fit.

## Reproduce the exploratory results

Use a fresh working copy if you want to preserve the bundled results. CPU commands below only need the index and batch 232. Set ROOT to the directory containing both. Install NumPy and PyTorch 2.6+ in your active environment. RDKit is optional for chemistry.py.

    ROOT="$HOME/Downloads"
    python3 inspect_sites.py "$ROOT"
    python3 check_patch.py "$ROOT"
    python3 smoke.py "$ROOT"
    python3 pilot232.py --root "$ROOT" --out pilot_cpu
    python3 pilot232.py --root "$ROOT" --out pilot_cpu_2027 --seed 2027
    python3 pilot232.py --root "$ROOT" --out pilot_cpu_2028 --seed 2028
    python3 summarize.py
    python3 ridge.py "$ROOT"
    python3 fit232.py "$ROOT"

The smoke test uses random data. Its scores have no scientific interpretation. The pilot scripts use real uploaded simulation arrays. They hold out panels 00–02, 03–04, 05, 06–07 and 08–09 in five folds. For each fold, all remaining examples with a held-out graph are removed before fitting. Every one of 80 base observations receives one prediction per seed and method. The same observations recur across seeds. There are 61 graphs, one scaffold, and no experimental measurements here. Each CNN runs 25 fixed epochs without using the held fold to select a checkpoint.

| Method | Top 1 | Top 3 | Macro recall |
|---|---:|---:|---:|
| Closest CNN, 3 seeds | 27.9% | 59.2% | 26.7% |
| Stack CNN, 3 seeds | 39.6% | 78.3% | 39.6% |
| Closest ridge | 27.5% | 50.0% | 24.4% |
| Stack ridge | 26.3% | 57.5% | 23.3% |

pilot_groups.csv contains per-group hit counts and mean recall. pilot_cpu* and ridge_cpu contain all predictions and summaries. The separate perylene/perylene.pt checkpoint was fit to all 80 base observations using seed 2026. In perylene/controls.csv, 16 of 20 predictions stayed the same as the base prediction under a change of tip stiffness, oscillation amplitude or rotamer. Only 7 of 20 were correct. All controls share graphs with training. The checkpoint is a research baseline. Use the independent scaffold validation before judging performance elsewhere. No GPU or SSH training run was made here.
