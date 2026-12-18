# A model can learn the tip-height convention

**Recommendation for the next training run**  Mix heights tied to the molecular envelope with heights tied to the ring plane. Keep the number of views per molecule fixed. Then compare both recipes on the same held-out experimental molecules, without changing the pose fit, eligibility mask or element prior. This is a simulation result and real transfer remains untested.

![Height comparison on isatin and held-out identification counts](ring_heights/height_comparison.png)

## What changes

In the original simulation, the highest part of the molecular interaction envelope determines height zero. Replacing a hydrogen with a bulky group can lift the probe above the entire backbone. A model may use that global brightness change to identify the group. In the new series, all ten substitutions at one site share the same heights above the average ring plane. The resolution, pose and tip settings stay paired across comparisons.

We tested the same Extra Trees classifier with 180 trees, three signed frames pooled to 7 × 7 each, absolute contrast preserved, and seed 20261218. The distinction between F, Cl and Br is intentional. This experiment uses **ten choices at one site**, H, CH3, OH, NH2, CHO, COOH, OCH3, F, Cl and Br. The main ten-class benchmark instead merges halogens and includes ethyl and a ring carbonyl. Do not compare the two accuracies directly.

## Counts on four held-out cores

| Training heights | Training views | Original heights | Fixed ring heights, direct PPAFM | Fixed ring heights, new tip |
|---|---:|---:|---:|---:|
| Original only | 480 | 152 / 160 | 80 / 160 | 32 / 80 |
| Fixed ring only | 480 | 51 / 160 | 150 / 160 | 75 / 80 |
| Both, equal training budget | 480 | 150 / 160 | 151 / 160 | 72 / 80 |
| Both, all views | 960 | 153 / 160 | 153 / 160 | 73 / 80 |

With the same 480 training views, mixing the references recovered 71 calls on the fixed-ring test at a cost of two on the original test. In the equal-budget run, each molecule contributes one tip at the original reference and the other tip at the fixed ring reference. Which one uses the nominal tip alternates across a deterministic panel ordering. The extra probe uses 0.42 N/m lateral stiffness and 65 pm amplitude. Its noise is drawn independently. Its training-partition crops were generated for completeness and excluded from fitting.

**Two checks help interpret the result.**

- The original classifier dropped from 152 to 81 correct with interpolation and to 80 with direct simulation. Across the 160 test views the median clean difference between the two ring-height methods was 0.73% of the direct patch standard deviation. The 95th percentile was 2.28%. This makes interpolation alone an unlikely explanation for the drop.
- In the negative control the input is a different, always bare H site at least 4.5 Å from the changed carbon. The task is still to name the remote substitution. The original-reference model got 24/120 right at original heights and the matched-reference model got 13/120 at matched heights, against 12/120 expected by chance. There are only three contributing test cores. Real geometric changes and residual long-range contrast are also possible explanations.

**Limits**  The 160 views come from 80 geometries and two tips. They share four cores. The exploratory design and the sample-budget check were developed after inspecting earlier results. The model still struggles on the separate TOAT trione probes. The equal-budget mixture got 45/80 at original heights, 56/80 at fixed ring heights and 27/40 at the new tip. This study does not demonstrate performance on real molecules, carbonyl identification, or automated site finding.

## Data and reproduction

Download just this experiment with `git lfs pull --include="afm_controls/ring_heights/*.npz"` from the repository root. Files take about 103 MB. From `afm_controls`, run `python load_heights.py` for alignment and shape checks. The reader needs NumPy.

```python
from load_heights import load
x, z, y, info = load("train", view="direct")   # 480 × 5 × 28 × 28
original, z0, y0, meta = load("train", view="envelope")
assert (y == y0).all()
direct_three = x[:, [0, 2, 4]]                  # same spacing as original
```

- The main comparison uses 42 panels and 420 previously generated geometries. There are 24 training, 6 validation, 8 test and 4 diagnostic TOAT panels. The comparison excludes twisted cores and ethyl. Ethyl can cause the common height window to exceed the existing 16 planes. Every compared arm has three common heights without extrapolation.
- `ring_heights/<split>.npz` has the original envelope views at 6.8, 7.0 and 7.2 Å above the interaction envelope, and linearly interpolated ring views. For each panel the first shared ring height is 6.85 Å plus the largest envelope-to-mean-ring offset of any arm, with 0.2 Å spacing. The same blur and additive noise field are applied to each pair. The scale uses the panel median per height. The first bare H site farthest from the target supplies the background crop. `background_distance_A` records separation. Filter to at least 4.5 Å for the negative control.
- `direct_<split>.npz` stores fresh PPAFM scans at five exact ring heights separated by 0.1 Å. It retains only the target and background crops. `clean_hz` indexes views, area, height, row, column. `unseen_clean_hz` has one additional tip per geometry and joins to the nominal-tip row via `unseen_parent_id`. Altogether this adds 1,260 simulated five-height scans, each sampled at two sites, on existing geometries.
- `load_heights.load` always returns ring-relative heights. `area="background"` still returns the **remote target labels** for the negative control. It does not turn the always-bare site into a new positive training example. Keep the original and new data grouped by the supplied IDs. Never feed heights, metadata or true elements to the classifier when reproducing these experiments.

The direct study can be rerun with the eight height packs alone. Install the packages described in the [data guide](DATA_GUIDE.md). The evaluations use NumPy, SciPy and scikit-learn. Plotting also uses Matplotlib.

```text
python -m unittest test_controls
python load_heights.py
python evaluate_height.py
python evaluate_direct.py
python plot_heights.py
```

To regenerate the interpolated packs first run `python height_match.py` with the standard site arrays available. To regenerate all exact PPAFM crops from the archived field metadata, run `python exact_height.py` in a fresh copy. It reuses cached crops in `tmp/direct_ring` if present. No experimental imagery or original full-field ZIP is required for this step.

Check the [direct scores and confusion matrices](ring_heights/direct_results.json), [individual direct predictions](ring_heights/direct_predictions.csv), [interpolation and background controls](ring_heights/height_results.json) and [individual control predictions](ring_heights/height_predictions.csv).
