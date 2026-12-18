# Side-group classifier, project summary and submission documents

Added on 17 December 2026 (branch `ghazal/sidegroup-classifier`). This folder is self-contained: it does not change any existing file of the repository.

## Start here

| If you want | Read |
|---|---|
| The one-to-two page summary for the judges | [docs/SUBMISSION_SUMMARY.md](docs/SUBMISSION_SUMMARY.md) |
| The full project story, with every difficulty and number (for slides) | [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) |
| The script for the two-minute video | [docs/VIDEO_SCRIPT.md](docs/VIDEO_SCRIPT.md) |
| Where the project stands and what to do next | [docs/STATUS_AND_NEXT_STEPS.md](docs/STATUS_AND_NEXT_STEPS.md) |
| The reading list (about 55 papers, each with how it was verified) | [docs/literature_websearch.md](docs/literature_websearch.md) |
| The Valency literature pass (32 papers, what each changed in the method) | [docs/VALENCY_READING_LIST.md](docs/VALENCY_READING_LIST.md) |

## What is new here

A local classifier for the side group at a known attachment site, trained on the matched side-group release `afm-site-v2` (21,724 simulated 16-height patches, eight groups: H, CH3, ethyl, OH, NH2, CHO, COOH, OCH3), split by core.

| Held-out set (base scans) | Tree baseline in the release | CNN, 16 heights |
|---|---|---|
| Validation cores | 91.3 % | 97.8 % |
| Test cores (never seen) | 85.6 % | **94.9 %** |
| Challenge cores (TOAT, H2Pc, PTCDA) | 77.7 % | **90.4 %** |

Simulation only, site given. Details, calibration and limits are in `docs/PROJECT_SUMMARY.md`, section 6.

Further results:

- **A model shaped for real stacks** (`rel2`: frames in order, relative heights known, absolute height and Hz scale unknown, with blur, background slope and noise): 90.7 % from 16 frames, 86.6 % from 5 frames, 73.5 % from 1 frame on unseen cores.
- **First real-data check** (negative control): on real H2Pc, where every peripheral site is a bare C-H, 91 of 105 sites are called H in frames within 0.3 Å of the closest one, and 59 of 59 confident calls are right. Frames higher up fail (36 of 96).
- **Positive control on real scans (late on 17 December).** 275 labelled sites on the 16 known control molecules (site table and poses from `julius/side_group_classifier`; raw scans from the Brookhaven share). Question: bare site or substituted site?

  | Real sites | Julius's binary detector | Eight-class model + element prior | Ten-class union model + element prior |
  |---|---|---|---|
  | All 275 | 0.77 | 0.84 | 0.84 |
  | Pose fits (r ≥ 0.5) and tip at nominal height (149) | 0.96 | 0.95 | **1.00** |
  | Tip not at nominal height around the site (83) | 0.46 | 0.54 | 0.42 |

  ROC AUC; 0.5 is chance. In the gated set, 91 of 91 confident calls are right. **The type of the group is still wrong on real sites (1 of 10), and no methyl site could be tested.**
- **Three additions that came from the challenge owner's notes:** the sample's element list as a prior (`gated_sites.element_prior`; real sites AUC 0.71 → 0.84), a per-pixel height mask from the raw tip-height channel (`topo_qc.py`, `real_zmask.py`), and a wrong tautomer in the H2Pc reference (see `docs/PROJECT_SUMMARY.md`, section 5.9).
- **One model for both training sets** (`site_cnn_union.py`, `results/union.pt`): ten classes, the eight above plus halogen and C=O.

### Night of 18 December: matched training set, real examples in training, first unknown

Full account with all numbers: `docs/STATUS_AND_NEXT_STEPS.md`, section "Night of 18 Dec".

- **The simulator runs on a laptop** (`code/simlib.py`; ppafm on the Apple GPU, 0.2 s per molecule) and reproduces the control scores of `julius/structural_relaxation` to four digits.
- **A training set made exactly like the real-data fits** (`code/gen_matched.py`): 22,955 sites, 3,415 molecules, 57 cores, 3D geometries, pose errors, halogen and C=O in quantity. Simulation: 94 % on unseen cores. On the real sites it detects as before and still does not name the type (0 to 1 of 10). The type problem is therefore not a mismatch of simulation settings.
- **A few labelled real sites in training** (`code/finetune_real.py`, scored leave-one-molecule-out): bare C-H sites wrongly flagged fall from 15 to 3 of 139 (gated) and from 50 to 9 of 255 (all); AUC on all 275 sites 0.84 → 0.90.
- **One decision rule without an error on the controls**: mean of the union and the fine-tuned model, "substituted" at ≥ 0.8, "bare" at ≤ 0.2, else abstain. 116 of 149 gated sites answered, 116 right, 8 of 10 substituted sites found, no false alarm. The combined rule was selected after inspecting these controls.
- **Unknown molecules** (`code/meteorite_sites.py`): F10-4 has six fits at or above the pose gate across four backbones and two mirror poses. The rule calls R1 bare in five of six, the drawn COOH position substituted in four of six, and R2 substituted in one of six. The other fits abstain at the respective sites. Five other unknowns fail the pose gate.

  ![F10-4](figures/meteorite_F10-4.png)

  Closest frame of F10-4 with the site calls for the drawn backbone (orange substituted, blue bare, grey ring abstain).
- **What limits the type** (four tests, `docs/STATUS_AND_NEXT_STEPS.md`, "Four strategy tests"): in coarse classes (bare, alkyl, polar O/N, halogen) the union model is right at 6 of 10 gated real substituted sites (all-polar baseline 7 of 10, exact model output 1 of 10); changing the simulated tip improves patch correlation without consistently improving the swap rankings (the true structure already correlates 0.85 to 0.95 with the real patch at carbonyl sites, `code/tip_calib.py`); simulating the candidates in place does not separate them (`code/swap_test.py`: candidates differ by 0.01 to 0.03 in r, simulation and experiment by 0.1 to 0.3); and the share has scans for only 13 of its 109 expert-drawn pitch structures (`code/make_more_controls.py`).
- **Still open:** the exact group on real data (1 of 10), any real methyl, hydroxyl or amino site, and a pose above the gate for five of the six unknowns.

![accuracy](figures/fig1_accuracy.png)
![height](figures/fig3_height_value.png)
![real control](figures/fig6_real_h2pc_controls.png)
![real positive control](figures/fig7_real_controls.png)

## Reproduce

Needs Python 3.10 or later with numpy, pandas, torch, scipy and matplotlib, and the GitHub CLI (`gh`) signed in. About 1 GB of disk and 5 minutes per model on a laptop.

```bash
cd sidegroup_classifier
# 1. site index (catalog.csv with the fixed split by core)
gh release download afm-site-v2 -R Molgenesis/molgenesis-hackathon -p MolGenesis_site_index.zip
mkdir -p sites/index && unzip -q MolGenesis_site_index.zip -d sites/index
# 2. all compact site packs, kept as float16 patches
python code/fetch_sites.py sites/packs
# 3. train and evaluate
python code/site_cnn.py sites/packs sites/index results                     # 16 heights
python code/site_cnn.py sites/packs sites/index results --heights one --tag cnn1 --epochs 16
python code/site_cnn_agnostic.py sites/packs sites/index results            # one frame, height unknown
python code/site_cnn_rel.py sites/packs sites/index results                 # ordered frames, relative heights
# 4. real-data negative control (edit the path constants at the top of the script first)
python code/real_sites.py
# 5. real positive control (needs branch julius/structural-relaxation checked out at JULIUS=<repo>/julius, the raw scans, and rdkit + scikit-image)
BNL_SHARE=<share id of the organisers' data link> python code/fetch_bnl.py get bnl '^HRAFM-exp-images/(CPTsample|H2Pc|PTCDA|TOAT-Cl-2Br|TOAT_exp)/.*\.nc$'
export HRAFM_DATA=$PWD/bnl/HRAFM-exp-images
python code/real_controls.py $JULIUS results            # eight-class models on the 275 labelled sites
python code/real_zmask.py $JULIUS results               # tip-at-height fraction per site
python code/extract_ai3d.py <train_ai3d folder> ai3d_patches.npz $JULIUS
python code/site_cnn_union.py sites/packs sites/index ai3d_patches.npz results
python code/real_controls_union.py $JULIUS results      # run from inside code/
python code/real_controls_report.py results $JULIUS     # table, intervals, gates
python code/topo_qc.py $JULIUS/structural_relaxation/lib results/topo_qc_controls.csv bnl/HRAFM-exp-images/*
# 6. figures
python code/make_figures.py .
```

`make_figures.py` expects `results/`, `sites/` and, for figure 5, Julius's `scores.csv` (path at the top of that block; the figure is skipped if the file is absent).

## Night-of-18-December chain

```bash
PY=python                       # an environment with rdkit, ppafm, pyopencl, torch, scipy, scikit-image
J=<repo>/julius                 # branch julius/structural-relaxation
export HRAFM_DATA=<HRAFM-exp-images>      # raw scans incl. the Topo files (code/fetch_bnl.py)
$PY code/gen_matched.py $J matched_patches.npz --per-core 60        # 16 min
$PY code/site_cnn_matched.py matched_patches.npz results            # 6 min -> results/matched.pt
(cd code && $PY -c "import sys, runpy; sys.argv=['x','$J','../results']; runpy.run_path('real_patches.py', run_name='__main__')")
$PY code/eval_real.py results results/matched.pt                    # also: results/union.pt, --bn-adapt
$PY code/finetune_real.py matched_patches.npz results               # 16 folds + matched_real.pt, 5 min
$PY code/eval_real.py results results/matched.pt --lomo results/lomo
$PY code/refit_controls.py $J results/refit_controls.csv
$PY code/meteorite_sites.py $J results figures --parents F10-4 C2-1 F10-5 F10-13 F10-1 F10-14
for v in dh-5ring dh-all dh-bridge; do $PY code/meteorite_sites.py $J results figures --parents F10-4 --variant $v --tag _$v; done
```

The [binary and extract follow-up](docs/BINARY_AND_EXTRACT_FOLLOWUP.md) reports the full F10-4 acetone formula comparison and the optional pose-stable H-versus-substituted detector.

The [control credibility audit](docs/CONTROL_CREDIBILITY.md) reports positive-site chemistry, per-molecule errors, Cu transfer, paired height masking, and the timestamped unknown predictions.

The [same-molecule bare-site benchmark](docs/RELATIVE_BARE_FOLLOWUP.md) compares relative scoring, a held-out false-alarm budget, and weighting for out-of-plane bare H, with results by substrate.

To audit the committed control and F10-4 results and enumerate the neutral F10-4 formulas from Julius's candidate library:

```bash
$PY code/audit_real_results.py results --structures "$J/structural_relaxation/structures/meteorite.csv"
```

Append `--height-slack 0.5` to either fit command to record a second, fixed-pose score and per-frame simulated height shifts. This diagnostic uses valid pixels and preserves height ordering. Its score is fitted on the measured frames. Site calls use the original pose score. Use a separate output path or tag for a diagnostic run.

**ppafm on macOS.** Three things were needed on an Apple-silicon laptop, all done in a private copy of the package placed first on `sys.path` (`simlib.py` looks for a folder `pyfirst/` next to `code/`): (1) `pip install pyopencl`; (2) build the four C++ libraries in `ppafm/cpp` with `g++ -fPIC -std=c++11 -O2 -Xclang -fopenmp -I$(brew --prefix libomp)/include … -L$(brew --prefix libomp)/lib -lomp`, because Apple clang rejects plain `-fopenmp`; (3) apply `code/ppafm_macos_opencl_include.patch`, because Apple's OpenCL compiler ignores `-I` and the kernels include `splines.cl`. On Linux none of this is needed.

## Use the classifier on a stack

```python
from site_predict import SiteClassifier          # code/site_predict.py
clf = SiteClassifier("results/agnostic.pt")
post = clf.classify(frames, pitch_A, site_rc_px=(row, col), outward_xy=(ux, uy))
print(post["top"], post["p"])
```

On a real scan, wrap the answer in the decision layer (element prior, pose gate, height gate, abstention):

```python
from gated_sites import element_prior, at_height_mask, decide   # code/gated_sites.py
p = element_prior(post["p"], elements="CHN")                    # elements the sample contains (mass spectrometry)
zok = at_height_mask(topo, z_setpoint)[rows, cols].mean()       # was the patch scanned at the frame's height?
print(decide(p, pose_r=0.62, zok=zok))                          # a class, or "abstain" with the reason
```

`frames` is a list of 2D arrays in any units. The site (row, column of the attachment carbon) and the outward direction must come from the fitted backbone, not from the candidate side group. Running `python code/site_predict.py results/agnostic.pt <pilot folder>` repeats the end-to-end check on the 20 pilot stacks (18 of 20 correct).

## Files

| Path | Content |
|---|---|
| `code/site_cnn.py` | 16-height classifier: training, calibration, conformal sets, breakdowns |
| `code/site_cnn_agnostic.py` | One frame, unknown height and Hz scale |
| `code/site_cnn_rel.py` | Ordered frames on a relative height grid, unknown absolute height |
| `code/site_predict.py` | Patch extraction from any image and the classifier interface |
| `code/real_sites.py`, `code/flat_coords.py` | Real-data chain: backbone fit to real frames, site patches, classification of every C-H site |
| `code/fetch_sites.py` | Downloads the site packs |
| `code/real_controls.py`, `code/real_controls_report.py` | Positive control: our models on Julius's 275 labelled real sites; AUC, intervals, gates |
| `code/real_zmask.py`, `code/topo_qc.py` | Height mask from the raw tip-height channel, per site and per frame |
| `code/gated_sites.py` | Element prior, pose gate, height gate, answer or abstain |
| `code/extract_ai3d.py`, `code/site_cnn_union.py`, `code/real_controls_union.py` | Ten-class union model: patches from the AI3D stacks, training, real-site test |
| `code/fetch_bnl.py` | Lists and downloads the public Brookhaven share |
| `code/simlib.py`, `code/ppafm_macos_opencl_include.patch` | Julius's simulation and scoring driven without ase or pandas; the one-line ppafm change that Apple OpenCL needs (see "ppafm on macOS" below) |
| `code/gen_matched.py`, `code/site_cnn_matched.py` | Training set matched to the real-data fits (written to `matched_patches.npz`, 570 MB, not in the repository; 16 minutes to rebuild) and the nine-class single-frame model trained on it |
| `code/real_patches.py`, `code/eval_real.py` | The 275 real site patches cut once; any model scored on them (AUC, gates, hydrogens called H, type) |
| `code/finetune_real.py` | Gated real sites mixed into training, leave-one-molecule-out models and the final `matched_real.pt` |
| `code/refit_controls.py` | Pose refit of the controls on at-height pixels only |
| `code/tip_calib.py`, `code/swap_test.py`, `code/make_more_controls.py` | The strategy tests: tip settings against the real site patches; candidates simulated in place; the unused expert-drawn structures |
| `code/meteorite_sites.py` | Gated detector on the unknown molecules: fit, sites, call or abstain, figure |
| `code/make_figures.py` | The seven figures |
| `code/valency_sidegroups.py` | Token-based script for a Valency pass (the pass of 18 December was run through the Valency plugin instead; see `docs/VALENCY_READING_LIST.md`) |
| `results/*.pt` | Trained weights: `cnn16` (16 heights), `cnn1` (closest plane), `agnostic` (one frame), `rel2` (real-stack model), `union` (one frame, ten classes) |
| `results/real_controls_sites.csv`, `real_controls_union.csv`, `real_controls*.json` | Every labelled real site with all model outputs, pose fit, height-mask fraction and site geometry; summary numbers |
| `results/matched.pt`, `matched_real.pt`, `matched.json` | Matched model, the same after fine-tuning with all gated real sites, simulation metrics |
| `results/real_eval_*.csv`, `real_eval_*.json`, `real_eval_ensemble.json` | Every real site under each model (`union`, `matched`, `matched_bn`, `matched_lomo`) and the decision-rule comparison |
| `results/meteorite_sites*.csv`, `meteorite_fits*.csv`, `figures/meteorite_*.png` (suffix `_dh-*`: alternative backbones of F10-4) | Unknown molecules: every site with the three model outputs, the call and the reason for abstaining; every pose fit |
| `results/refit_controls.csv` | Masked pose refit of the 16 controls |
| `results/topo_qc_controls.csv`, `topo_qc_meteorite.csv` | Per frame: valid rectangle from the tip-height channel and whether the noise-based window agrees |
| `results/element_prior_sim.json`, `union.json` | Element prior in simulation; union model metrics |
| `results/real_sites.csv`, `real_sites.json` | Every real-frame site call with probabilities and fit quality |
| `results/*.json`, `*_confusion_*.csv`, `cnn16_predictions.csv` | Metrics, confusion matrices, every prediction |
| `figures/` | Figures used in the summaries |
