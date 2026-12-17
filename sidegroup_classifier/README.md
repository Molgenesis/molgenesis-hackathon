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
| `code/make_figures.py` | The seven figures |
| `code/valency_sidegroups.py` | Second Valency literature pass (not yet run; needs `VALENCY_TOKEN` and the client from branch `amit/valency-bond`) |
| `results/*.pt` | Trained weights: `cnn16` (16 heights), `cnn1` (closest plane), `agnostic` (one frame), `rel2` (real-stack model), `union` (one frame, ten classes) |
| `results/real_controls_sites.csv`, `real_controls_union.csv`, `real_controls*.json` | Every labelled real site with all model outputs, pose fit, height-mask fraction and site geometry; summary numbers |
| `results/topo_qc_controls.csv`, `topo_qc_meteorite.csv` | Per frame: valid rectangle from the tip-height channel and whether the noise-based window agrees |
| `results/element_prior_sim.json`, `union.json` | Element prior in simulation; union model metrics |
| `results/real_sites.csv`, `real_sites.json` | Every real-frame site call with probabilities and fit quality |
| `results/*.json`, `*_confusion_*.csv`, `cnn16_predictions.csv` | Metrics, confusion matrices, every prediction |
| `figures/` | Figures used in the summaries |
