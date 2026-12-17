# Retrieval audit
Open validation.html. To reproduce the summary from the included scores run python audit_report.py. To regenerate all queries and scores run python validate.py in ResolveMulti. Requires NumPy >=1.22, SciPy and Pillow. No native PPAFM or Torch build needed for this stage.

The synthetic task measures robustness to image degradation with a fixed library. It is intentionally easier than physical structure determination. The simulator, graph coordinates, probe geometry and nominal pixel scale are shared. Each query averages adjacent simulated heights at 50 or 70 pm. Templates use 60 pm. Each map undergoes a random in-plane rotation, translation up to 1.2 Å per axis and shear. Mild and strong settings respectively use shear limits 2% and 8%, blur sigma 0.45 and 1.2 pixels, Gaussian noise 15% and 50% of image SD and row offsets 5% and 20%. Strong also drops five adjacent lines. These are chosen stress scenarios, not measured noise distributions. Two views of one graph are dependent.

The physics baseline uses benchmark.evaluate with zero current, dividing the remaining score by 0.95. All 192 graphs compete over angles, offsets and simulated heights. Family score is the mean over graph maxima. For the missing case remove the actual graph before choosing the top two. Scores are per candidate so removal requires no refit. The margin threshold uses calibration cases only. The test families are held out of threshold selection only. The rule should not be used for experimental identification without further calibration.

## New blind experimental challenge
A teammate should assign opaque IDs to new, independently identified compounds, hold back the key and prepare one cropped NPZ per ID using the same array convention as maps. Record the prespecified scan selection rule. Include known compounds outside the library, matched close analogues and independently verified substitutions. Keep previously used compounds outside the primary evaluation.

    python blind.py predict new_maps
    python blind.py score key.csv

The first command writes frozen_predictions.csv and a SHA-256 digest. Share the digest with a teammate before unblinding. The second verifies it locally. key.csv must have columns sample,truth where sample is the filename without .npz and truth is a catalog ID or OUTSIDE. One file per compound. The margin flag is experimental and reported only to measure transfer. Neither the digest nor the filenames enforce scientific blinding without an independent key holder.
