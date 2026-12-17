# MolGenesis | AFM site data for Claude Code

**Question**  Can we tell whether an *already located* ring carbon carries H or a substituent, and then name that group? This collection lets us test those decisions separately. Every AFM image here is simulated. The 275 experimental sites remain a separate evaluation.

**Start with the full training split.** It contains 5,060 site views, including 572 carbonyls, 168 halogens, 364 methyl groups and 3,620 bare hydrogens. Use the matched subsets for controlled comparisons. Keep the simulated controls, TOAT probe and H₂Pc pairs out of training and model selection.

![Clean simulated AFM patches at three heights](preview.png)

## First experiment for Claude

1. Run `python package_data.py`, `python validate.py` and `python load_sites.py` from this folder. These only require NumPy and Python 3.11. The first verifies file checksums. The second checks the arrays and recreates `dataset/counts.json`.
2. Compare the team's current training recipe with the same recipe plus these training views. Keep architecture, evaluation molecules, height choices, optimizer budget and random seeds fixed. Include a separate run with the shifted training crops. Match string labels to the checkpoint's class order.
3. Learn to detect substitutions on **all sites**. For identification, use just the substituted training sites and compare class-balanced sampling with the natural mix. Score the type classifier with known presence and again after detection. Report missed groups and false alarms separately.
4. Choose settings on validation only. For experimental testing, use the team's independently determined pose and pixelwise nominal-height masks. Keep records of abstentions. Stratify by molecule, height validity and fit quality. Report counts for each type and coverage at each confidence threshold. Test with and without independently known sample elements. Never infer the prior from the true molecule.
5. The exploratory synthetic tests below have been inspected. Reserve new experimental molecules for a final blind evaluation. Repeated sites, scan heights, shifted crops and different tips are correlated. Count molecules and use molecule-level uncertainty estimates when sufficient independent molecules exist.

```python
from load_sites import load, shift_training, read_tag

x, labels, rows = load("train")               # (5060, 3, 28, 28), signed Hz
x_epoch, shift = shift_training(x, rows, seed=7)  # one position per example
x_val, y_val, meta_val = load("val")
x16, y16, meta16 = load("train", layers=None)     # all 16 heights
x_pair, y_pair, pairs = load("val", focus=True)
controls, control_rows = read_tag("control")      # diagnostics only
```

The loader reads both ordinary and twisted cores, checks ID order and returns label strings. Default heights are indices 0, 5 and 10. For single-frame experiments use `layers=(0,)`. Never supply IDs, coordinates, true elements, molecule names, simulated heights of atoms or other answer-bearing metadata to a pixel classifier.

## What was generated

| Partition | Parent cores | Distinct graphs | Geometries | Site views | Focus subset |
|---|---:|---:|---:|---:|---:|
| Train | 16 | 296 | 308 | 5,060 | 1,012 |
| Validation | 4 | 74 | 77 | 1,232 | 242 |
| Test | 5 | 95 | 99 | 1,584 | 330 |
| Simulated controls | 15 | 15 | 52 | 1,744 | — |
| TOAT trione probe | 1 | 42 | 44 | 1,056 | 176 |

The table includes **10,676 site views** from 580 geometries with two probe settings each. Another 300 H₂Pc cases have one new scan each and an archived comparison patch. In total there are 1,460 newly simulated 16-height stacks, or 23,360 image planes. Only the first three rows form the development dataset. Two graphs intentionally overlap between the last two diagnostics.

- The 44 matched development panels each vary one site across H, CH3, CH2CH3, OH, NH2, CHO, COOH, OCH3, F, Cl and Br. The last three map to `halogen` with the element retained. The tenth class, `C=O`, requires a double bond between ring carbon and oxygen. It comes from a distinct site and is separate from CHO.
- Each main panel uses the same reference position and direction across all 11 substitutions. The second position on each of 19 cores also has a fixed methyl elsewhere. Six extra backbones in `_relief` test large height differences across the molecule. Their sites use the projected local backbone because the pose can change substantially.
- The 262 training H views with a bond rising more than 0.5 Å from carbon to H cover tilted rings. None protrudes more than 0.5 Å normal to its **local** three-atom plane. The simulated controls contain 52 H views above that absolute local-plane distance. These definitions matter for interpreting the team's out-of-plane result.

## What the tests showed

These are **small exploratory Extra Trees baselines on simulated images**, independent of the team's production classifier. ROC AUC here measures how well the score ranks substituted sites above bare H. Macro recall averages the fraction correctly identified for each represented class. The control set contains four true classes and 1,620 of its 1,744 views are H, so overall accuracy alone is misleading.

| Three-height training recipe | Test detection AUC | Test macro recall | Simulated control AUC | Control macro recall |
|---|---:|---:|---:|---:|
| Matched focus subset | 0.820 | 67.8% | 0.697 | 49.0% |
| All sites | 0.981 | 74.4% | 0.853 | 67.9% |
| All sites with shifts | 0.986 | 75.5% | 0.874 | 63.0% |
| Separate detection and typing with shifts | 0.989 | 81.7% | 0.863 | 61.1% |

**Keep the difficult background sites.** On simulated controls the all-site model caught far more bare H, but its C=O recall fell from 32/40 to 22/40. Shifting crops also had mixed effects. With no shift training, the focus model fell from 87.9% to 76.4% accuracy after a two-pixel inward shift on the 165 nominal-tip focus test views. Compare the recipes on the same real molecules before adopting one.

**Investigate detection and typing separately.** In the two-stage experiment, the type classifier got 88/124 simulated control substitutions right when told a group was present. Only 57/124 survived detection with the correct type. The detector also made 34 false alarms on 1,620 bare sites. Its synthetic validation cutoff of 0.411 is specific to this experiment.

| Simulated control type | Right if presence supplied | Right after both stages | Diagnostic |
|---|---:|---:|---|
| C=O | 40/40 | 23/40 | 17 rejected as H |
| Halogen | 6/12 | 6/12 | Six called C=O |
| CH3 | 42/72 | 28/72 | All 40 PP-TI108 views rejected as H. PP-TI160 gave 28/32 correct |

PP-TI108 only has gas-phase poses here. In 22/40 of its methyl views the nearest clean patch has a standard deviation below 0.1 Hz. Check pose and signal before forcing a label. PP-TI160 includes gas and surface poses. Neither result establishes real methyl performance.

## Reference issues to resolve with the team

- **TOAT**  All 300 legacy TOAT challenge entries in batches 98, 152 and 206 contain the oxygen-bridged core in `data/known_molecules.csv`. It has formula C18H9NO3 and zero carbonyls. Julius's `structures/controls.csv` uses C21H9NO3 with three carbonyls. The halogenated references differ the same way. Keep separate structure IDs and verify the experimental assignment before combining datasets. The new `toat_probe` uses Julius's trione, with 44 geometries and 264 carbonyl views. T2_Cl and T3_Br reproduce the halogenated graph. This is diagnostic only.
- **H₂Pc**  The archived synthetic molecules have opposite inner NH positions. Julius's control entry has adjacent NH positions. Independently, all 300 archived neutral molecular graphs checked here have stored partial charges summing to −6 e. Replacing the charges with approximately neutral Gasteiger estimates at fixed geometry lowered the frozen eight-class model's base score from 182/240 to 175/240. NH₂ dropped from 2/30 to 0/30. Keep these pairs as a sensitivity check. They establish neither a better charge model nor a corrected experimental pose.

See [the data guide](DATA_GUIDE.md) for array schemas, simulation settings, reproduction and limitations. The [source audit](dataset/references.json), [class counts](dataset/counts.json), [baseline comparisons](dataset/sanity_scores.json), [two-stage results](dataset/two_stage.json) and [per-view predictions](dataset/two_stage_predictions.csv) are machine-readable.

**Team use only.** No raw experimental images are included. The package contains derivatives of private project data and code. Check permissions before publishing.
