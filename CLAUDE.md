# CLAUDE.md

This file guides Claude Code when it works in this repository. It covers **every branch** on GitHub (`Molgenesis/molgenesis-hackathon`). Most of the work lives on unmerged feature branches. Before you edit anything, check which branch is checked out (`git branch --show-current`).

## Project

This is the team repo for SPM Hackathon 2026, challenge **1.4** (Altman/Yale, Zahl/BNL). The task is to determine the chemical structure of unknown molecules, mostly meteorite-derived PAHs, from HR-AFM data: CO-tip nc-AFM frequency-shift (Δf) image stacks plus tunnelling-current maps. The output should be atoms and connectivity, with the focus on the slightly out-of-plane **side groups**, and each answer needs a **statistical confidence**. The main validation tool is the simulator **ppafm**, used to simulate a candidate and compare it with the experiment.

- Experimental data is the BNL box dataset (GXSM NetCDF `.nc` files plus rendered PNGs). It is **not in the repo**.
  - Local copy: `../2026-SPM-Hackaton/2026-SPM-Hackaton/HRAFM-exp-images/`.
  - Scripts find it through the env var `HRAFM_DATA` (Julius/Ghazal code) or `data/raw/HRAFM-exp-images` (main's explore scripts).
- Reference paper for the unknowns: Frye-Jones et al., PSJ 7:213 (2026). Fig. 10 and Fig. C2 propose backbones with unresolved R groups.
- Known/control molecules are TOAT, TOAT-Cl-2Br, H2Pc and PTCDA (`data/known_molecules.csv`), plus CPT-TS* and PP-TI* scans that come with drawn structures.

## Instrument and array conventions (apply across all branches)

- **Amplitude:** 50–70 pm zero-to-peak, per the organisers. ppafm's `amplitude` and `df_steps*dz` are **peak-to-peak**, so 60 pm → `amplitude = 1.2` Å (`amplitude_pm/50`). Ignore `AMPLITUDE_FB_SETPOINT` in the `.nc` files: it is in mV.
- **Current:** values in the `.nc` files are in nA.
- **Height (`z_setpoint`):** lower means the tip is closer. The experimental setpoint is **not** an absolute height in Å.
- **Contrast:** bright means more positive Δf (repulsive).
- **Arrays on main:** stacks are `(Nz, H, W)` float32, `[height,row,col] = (+z,+y,+x)`, **index 0 = closest/lowest tip height**. Display with `origin="lower"`. `df_clean` is raw Δf in Hz.
- **Heights on main:** tip support heights (e.g. 6.8–8.3 Å in 0.1 Å steps) are measured relative to the carbon-equivalent LJ envelope, not the metal. The unrelaxed O sits 4 Å below the support.
- **Pixel pitch differs between sources, so match it before any comparison:**

  | Source | Pitch (Å/px) |
  |---|---|
  | BNL PNG exports | 0.1002 |
  | experimental_v4 stacks | 0.137 |
  | main's pilot | 0.16 |
  | complex/site batches | 0.18 |
  | Graph-AFM | 0.125 |

- **Atom indices** are zero-based, in explicit-H SDF/XYZ order.
- **Molecule IDs:** `mol_id = "mol_" + sha256(canonical_smiles)[:20]`. Splits are **by core/molecule**, never by sample. Benchmark cores (TOAT, H2Pc, PTCDA) are held out as the "challenge" split.

## Environment and commands (main)

```powershell
conda env create -f environment.yml; conda activate molgenesis      # py3.11, conda-forge; pip-installs ppafm
pip install -e . --no-build-isolation --no-deps                     # src layout; extra: .[site] = psutil, scikit-learn
molgenesis-sim --input data/known_molecules.csv --output data/benchmark --workers 4 --preview 4
python -m molgenesis.simulation ...                                 # same CLI
python -m pytest -q                                                 # all tests
python -m pytest -q tests/test_site_series.py::<name>               # single test
```

Test dependencies:
- Every test needs rdkit.
- `test_afm_pilot.py` imports ppafm.
- `test_dataset.py` needs torch.
- No test runs a full ppafm scan, but many run MMFF embedding, so the suite is slow-ish.

Scripts:
- Run them from the repo root as `python scripts/X.py`, with the package installed or `$env:PYTHONPATH="$PWD\src"`.
- Scripts import each other (e.g. `from generate_afm_pilot import ROOT`).
- On some branches tests import scripts through importlib, so keep scripts importable (logic under `main()`).

Platform notes:
- **Windows:** `molgenesis._env.configure_runtime_env()` puts the conda env's `Library/bin` etc. first on PATH (DLL lookup) and sets `MPLBACKEND=Agg`. It must run before numpy/rdkit/ppafm are imported, so new modules that import those should call it at the top like the existing ones do.
- Smart App Control can block RDKit DLLs. `julius/structural_relaxation/setup_wsl.sh` is the WSL2 fallback.
- **Git Bash:** `git show origin/main:.gitignore`-style paths get mangled, so set `MSYS_NO_PATHCONV=1`.

## Main branch architecture (`src/molgenesis`)

Only `simulation/`, `dataset.py`, `site_patches.py` and `_env.py` contain code. `chemistry/`, `inference/`, `preprocessing/`, `reconstruction/`, `validation/` and `visualization/` are empty placeholders on main; feature branches fill some of them (see below).

- `simulation/config.py`: `SimulationConfig` dataclass.
  - Covers the grid, scan range, CO tip (`probe="O"`, `tip_multipole="dz2"`, `tip_charge=-0.025`, `klat=0.34`), `amplitude` (peak-to-peak Å), pose (`z_anchor` = `center|top|lj_envelope`, tilt, flatten) and noise.
  - Presets: `default`, `large`, `fast`, `ai_3d` (10×128×128).
  - `scan_z_reference`: `legacy` vs `closest`.
  - `to_params_ini()` writes ppafm params.
- `simulation/molecule.py`: `build_adsorbed_molecule(smiles, cfg, seed)`.
  - Runs ETKDGv3 → MMFF94 (falls back to UFF/Gasteiger), SVD-aligns, flattens, applies a random azimuth and tilt, then anchors z.
  - Returns `AdsorbedMolecule`.
  - `lj_reference_height()` defines the height reference.
- `simulation/afm_engine.py`: `run_ppafm_scan(s)`.
  - Computes one LJ + point-charge force field and relaxes it once per config. Configs sharing a field may differ **only in `klat` and `amplitude`**.
  - Then converts Fz → Δf.
  - **ppafm keeps process-global native state, so parallelise with processes, never threads.**
- `simulation/targets.py`: atomic-disk targets, an experimental-noise model (`df_exp`) and preview panels.
- `simulation/pipeline.py`: `simulate_molecule()` and `run_batch_generation()` (ProcessPoolExecutor, resumable).
  - Writes `config.json` and `manifest.csv`.
  - Per sample it writes `df_clean.npy`, `df_exp.npy`, `atomic_disks.npy` and `metadata.json`.
- `simulation/cli.py`: `molgenesis-sim`. Sets the OMP/MKL thread env vars before importing anything.
- `simulation/pilot.py`, `complex_batch.py`, `site_series.py`: dataset designs.
  - The pilot is 20 cases.
  - Complex batches: 001 scaffolds, 002 matched series, 003 perylene matrix.
  - Site batches 004–241, 100 cases each: matched substituent panels, tip controls (k025/k050/A50/A70) and rotamers. Batches 232–236 are the S/F series and 237–241 the mixed series.
- `site_patches.py`: the **shared site-patch frame** used by every classifier branch.
  - 28×28 patches at 0.18 Å, centred 1.35 Å outward from the attachment site.
  - Heights (0,5,10) out of a (16,·,·) stack.
  - `core_split` defines the train/val/test/challenge split.
- `dataset.py`: `HRAMFDataset` (note the spelling) is a torch dataset over generator output, split by `mol_id`.

Scripts (`scripts/`):
- Generate and package: `generate_afm_pilot.py`, `generate_complex_batch.py --batch N`, `package_*`, `complex_gallery.py`.
- Long site-batch runner: `run_site_batches.py`. It uses psutil disk/battery guards, a Windows sleep block, and a `STOP` file to halt.
- `index_site_batches.py` builds `patches.npz`.
- `evaluate_site_patches.py` is the ExtraTrees baseline.
- `prepare_ai3d_handoff.py` builds `data/train_ai3d_handoff.zip`.

Docs:
- Each batch has a doc in `docs/*.md` (`afm_pilot`, `complex_batch`, `matched_batch`, `perylene_batch`, `site_batch`, `site_generation`, `sf_batch`, `mixed_batch`, `ai3d_training_handoff`).
- Big datasets are published as **GitHub releases** (e.g. `afm-pilot-v1`, `afm-site-v2`), not committed.

Data and git rules:
- `data/*`, `*.npy`, `*.npz`, `*.xsf`, `*.zip`, `results/*` and `figures/*` are git-ignored, with exceptions for `figures/*.png`, `data/known_molecules.csv` and `data/challenging_molecules.csv`.
- `data/train_ai3d_handoff.zip` is in **Git LFS**.
- Generated batches go to `data/MolGenesis_*`.
- Never commit `.env`.

## Branch map

`peter/stack-analysis` and `gizi/data-exploration` are fully merged and stale. Every other branch below is unmerged. Several branches fork from old main commits, so check `git merge-base` before rebasing or merging.

| Branch | Owner | Location | What it is |
|---|---|---|---|
| `main` | Gizi / Samuel | `src/molgenesis`, `scripts/` | Simulator plus synthetic datasets |
| `feature/resolvefusion-ai` | Ghazal | `ResolveFusion/` | Library retrieval over 192 candidates (physics + CNN + pairwise ranker) |
| `feature/experimental-preprocessing-v4` | Ghazal | `scripts/experimental_v4`, `data/processed/experimental_v4` | Registered experimental Meteorite stacks plus a torch loader |
| `research-handoff-235` | Ghazal | `MolGenesisHandoff/` | Research snapshot; superseded by v3 |
| `research-handoff-v3` | Ghazal | `MolGenesisResearchV3/` | Superset of 235: Fusion + V4 + ResolveSites + audits |
| `ghazal/sidegroup-classifier` | Ghazal | `sidegroup_classifier/` | Site CNN (8–10 classes), real-data controls, gated abstention |
| `amit/confidence-calibration` | Amit | `scripts/`, `docs/confidence*.md` | Calibrated and open-set confidence on top of ResolveFusion |
| `amit/valency-bond` | Amit | `scripts/valency_literature.py`, `docs/literature/` | Literature grounding through the Valency MCP |
| `peter/edge-sites` | Peter | `src/molgenesis/{preprocessing,validation,inference}`, `peter/real_validation/` | Stack alignment, noise, compare/confidence, U-Net, real-data validation |
| `samuel/afm-site-controls` | Samuel | `afm_controls/` | 10-class simulated site dataset (10,676 views) plus diagnostics |
| `julius/structural-relaxation` | Julius | `julius/structural_relaxation/`, `julius/side_group_classifier/` | MACE gas/surface relaxation → ppafm scoring; H/non-H site detector |
| `julius/backbone-extraction-attempts` | Julius | `julius/backbone_extraction/attempt1..4` | Ring decoding, bond maps, paper backbones + R enumeration, Graph-AFM; mostly unsuccessful |

### Cross-branch dependencies (read before running anything)

- `amit/confidence-calibration` reads `ResolveFusion/` (`fusion_results/predictions.csv`, `catalog.json`, `physics.npz`, `fusion_cache/`) from `feature/resolvefusion-ai`. **Never edit `ResolveFusion/` in place.** Rescoring runs on a copy.
- `ghazal/sidegroup-classifier` real-data scripts need the Julius tree. Pass `$J=<repo>/julius` and provide `structural_relaxation/lib`, `scores.csv`, and the 275-site table and poses from `julius/side_group_classifier`. They also need `HRAFM_DATA`. Edit the path constants at the top of `real_sites.py`.
- `julius/side_group_classifier` needs main's LFS `data/train_ai3d_handoff.zip` and `../structural_relaxation/outputs/scores_hp.csv`.
- `samuel/afm-site-controls` simulates Julius's MACE geometries (`afm_controls/inputs/{gas,surface}`).
- Some scripts expect sibling checkouts.
- **Duplicated code, not imports:**
  - `afm_controls/engine/` copies main's `simulation/*` and `site_patches.py`. They are identical apart from CRLF line endings, plus a `min_atom_z` tweak.
  - `julius/structural_relaxation/lib/` copies the attempt2/3 helpers.
  - None of the feature folders import `molgenesis`.
  - If you fix a bug in main's engine, check the copies too.
- `experimental_v4` lacks its upstream scripts (`preprocess.py`, `phase2.py`, `stacks.py`). They exist only under `*/evidence/V4/` in the handoffs. The full pipeline is `preprocess → phase2 → stacks → inputs → check_inputs`.
- ResolveFusion does **not** use the experimental_v4 outputs; it has its own `prepare.py` → `maps/`. The two file sets have different members, so never join them by row.

### Shared modules on peter/edge-sites and both amit branches (not on main)

All three branches carry the same Peter/Amit base commits:
- `preprocessing/alignment.py`: `align_stack`, with frames ordered by height.
- `preprocessing/loading.py`: `load_frame` paints over burned-in red height labels. `load_v4_stack` is on edge-sites only.
- `preprocessing/noise.py`: `estimate_noise`.
- `preprocessing/sites.py`: `find_sites`, `site_brightness`.
- `validation/compare.py`: `compare(sim, exp, noise_sigma, ...)` → `Match`. It fits rotation, mirror, shift, gain and offset, and **requires equal pixel pitch**.
- `validation/confidence.py`: a pairwise probability with correlated noise, using the FFT noise spectrum.

Inference modules (edge-sites only):
- `inference/{dataset,model,train,metrics}.py`: a small U-Net and atom peak-F1.
- `inference/dataset.HRAFMDataset` duplicates main's `HRAMFDataset`.

Merge advice:
- `docs/confidence.md` exists in three different versions and will conflict.
- Merge order with the fewest conflicts: edge-sites, then confidence-calibration (keep its `docs/confidence.md`), then valency-bond (take only `docs/literature/` and the valency scripts).

### Per-branch entry points

- **ResolveFusion**:
  - Latest stage; see `FUSION.md`. CPU only.
  - `pip install -r fusion_requirements.txt; python fusion.py [check|rebuild --workers 2|predict <dir_of_npz>]`.
  - Older stages each have their own README: `AI_README.md`, `CORE_README.md`, `README.md` (Resolve3D), `START.md`, `MULTI.md`, `VALIDATION.md`, `SAM_EXTENSION.md`.
  - "SAM" means **teammate Sam's simulation ZIPs**, not Segment Anything.
  - Generation steps reuse existing `.npy` files by name, so regenerate in a fresh copy.
  - The docs call the project root `ResolveMulti`.
- **sidegroup_classifier**:
  - `gh release download afm-site-v2 -R Molgenesis/molgenesis-hackathon -p MolGenesis_site_index.zip`, then `python code/fetch_sites.py sites/packs`, then `python code/site_cnn.py sites/packs sites/index results`.
  - Inference: `site_predict.SiteClassifier(...).classify(frames, pitch_A, site_rc_px, outward_xy)`.
  - Decision layer: `gated_sites.decide`, which can return abstain.
  - macOS ppafm needs `code/ppafm_macos_opencl_include.patch`.
- **experimental_v4**:
  - `scripts/experimental_v4/inputs.py` (`AFM(augment=True, seed=7)`; set `dataset.epoch` each epoch) and `check_inputs.py [--torch]`.
  - Combine both masks, because 0 is a valid Δf.
  - Folds are provisional.
- **amit/confidence-calibration**:
  - `pytest -q tests`, then the "Reproduce" block in `docs/confidence.md`.
  - Many scripts run with `python -P`.
- **amit/valency-bond**:
  - `python scripts/valency_literature.py describe|evaluation|families ResolveFusion/catalog.json`.
  - Needs `VALENCY_TOKEN` from an env var or the root `.env`. Never commit it.
  - Valency's terms allow storing titles, IDs and links only, never abstracts.
- **peter/edge-sites**:
  - `scripts/edge_sites.py <folder|.npz>`, `scripts/train_pilot.py ...`, `scripts/predict_stack.py <v4 npz> --model results/pilot_unet.pt`. The model has only seen 0.18 Å/px input.
  - `peter/real_validation/{simulate_references,score_frames,summarize}.py` takes about 25 minutes on 2 cores. Its PNG inputs are log-scaled exports, not raw Δf.
- **samuel/afm-site-controls**:
  - `cd afm_controls; python package_data.py; python validate.py`.
  - `load_sites.load("train")` returns `(N,3,28,28)` in signed Hz.
  - Baselines: `evaluate.py`, `two_stage.py`.
  - `.npz`/`.zip` files are in LFS, and `* -text` keeps the `SHA256SUMS` valid.
- **julius/structural-relaxation**:
  - Uses its own conda env, `julius/structural_relaxation/environment.yml` (`hrafm-relax`: MACE-MP-0, torch-dftd, pyopencl, ppafm). RTX 50xx needs torch cu128.
  - Pipeline: `candidates.py`, then `relax.py` (arms `mmff|gas|surface`, resumable; `--calc emt --device cpu` is the smoke test), then `score.py` (fits pose and h0 jointly; `--hp 2 --tag hp`; then `report`), then `rescore.py` and `benchmark.py`.
  - `run_queue.sh` is a GPU-reset watchdog for WSL.
  - Only molecule-only extxyz files, CSVs and reports are committed. `full/`, `slabs/`, `traj/`, `exp_cache/` and `sims/` are ignored.
- **julius/backbone-extraction-attempts**:
  - attempt1: `run_stage1.py --scan <.nc>`. Needs ml-spm.
  - attempt2: `run_backbone.py`.
  - attempt3: `simulate.py F10-4`. `PLAN.md` maps folders to paper figures.
  - attempt4: `run_graphafm.py`. Needs a vendored, patched Graph-AFM. Input must be 128×128 px at 0.125 Å with the box origin at (2,2) Å. Use a serial matcher on Windows. Calibrated tip height is ≈6.0 Å above the top atom.
  - Docstrings still say `python julius/run_*.py`, which is stale.

## Team findings to keep in mind

These are claims from branch docs. They are not re-verified here.

- **Sim-to-real gap is the bottleneck:**
  - Simulation accuracies are high: 94.9% site CNN, 0.98 AUC site detection, and 134/162 top-1 retrieval for ResolveFusion.
  - Real-data side-group *typing* fails: 1/10 correct, and there is no real methyl test site.
  - Bare-vs-substituted *detection* partly works (AUC 0.77–0.90; gated sites answer 116/149, all correct).
- **Geometry:**
  - Simulating candidates in a flat pose that matches the experiment matters a lot (median r 0.86 flat vs 0.66 tilted). Flattened cores fixed the real controls (3/3).
  - Surface relaxation (MACE on Cu/Ag/Au) gave **no** gain over MMFF (Δr ≈ −0.005).
  - Simulated benchmarks cannot detect a wrong geometry model. Only real controls (H2Pc, PTCDA, TOAT family) can.
- **Confidence:**
  - Treating pixels as independent overstates certainty, so use the correlated-noise model.
  - Real-scan score temperature is about 7× wider than in simulation.
  - Always quote a confidence together with its prior `pi` (the chance the truth is in the library).
  - Abstaining is the honest answer for unknown side groups.
  - Fit thresholds on calibration families only, never on test families.
- **Unknowns:** all 13 meteorite fields are unresolved. F10-4's R1 reads as bare C–H across fits, field 02's leader is `pentacene_Me_4`, and field 07 (perylene with methyl and hydroxyl side by side) is a stable lead but not an identification.
- **Reference inconsistencies were flagged.** Check them before trusting the ground truth:
  - The TOAT trione (C21H9NO3) does not match the legacy core in `data/known_molecules.csv`.
  - The H2Pc NH placement differs between sources.
  - The archived H2Pc charges sum to −6 e.

## Working conventions

- Keep each person's work in its own top-level folder on its own branch (`julius/`, `peter/`, `afm_controls/`, `sidegroup_classifier/`, `ResolveFusion/`). Shared, reusable code belongs in `src/molgenesis`.
- Commit large data as GitHub release assets or LFS. Do not commit raw arrays: the `*.npy`/`*.npz`/`*.zip` ignore rules exist for this reason.
- New generators must keep main's output schema (`manifest.csv` + per-sample `df_clean/df_exp/atomic_disks.npy` + `metadata.json`) and the `site_patches` frame, so that the classifiers on other branches stay compatible.
