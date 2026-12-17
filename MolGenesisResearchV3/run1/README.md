# ResolveSites held-out pentacene results

The selected 16-channel model was evaluated on batch 235 in evaluation mode on CPU, once, without fitting, tuning or recalibration. The network received noisy_hz from 100 aligned 16 x 28 x 28 patches at known sites. The batch 235 archive and its inner NPZ were checked against the GitHub SHA-256 supplied by the team and the release index respectively. The index hash, model hash and software versions are in run.json. No other model was evaluated on the reserved batch.

Primary results use 80 base scans from 61 molecular graphs. The comparisons use the existing validation results on batch 234. Both are simulated data and each set has only one core. The 20 controls share eight underlying reference examples. Pair sets overlap the baseline. Do not pool any of these as independent observations. The blind test is complete. For future selection or tuning based on these results, use a fresh held-out evaluation.

- test.json and test.csv are the original evaluation outputs.
- ranked.csv gives each site's first three predictions, true rank, corresponding baseline ID and repeat stability.
- matrix.csv has true groups on rows and predictions in columns. Only the 80 base scans appear.
- groups.csv contains baseline counts per group. Validation and test denominators are equal per class.
- controls.csv counts exact agreement with the corresponding base prediction separately from correct chemical labels.
- pairs.csv reports both members of each depth change, site swap or matched comparison.
- logits.npy follows test.csv order. Column order appears in run.json. Raw scores are not probabilities of chemical identity.
- validation_stack.csv and validation_stack.json come from the selected architecture's original validation run.

Four unsubstituted pentacene examples correspond to a graph present in an earlier pilot. This graph is held out from the S/F training split. Excluding the four gives 41/76 Top-1 and 67/76 Top-3. This sensitivity check does not alter the primary benchmark.

## Reproducing the analysis

See ../RESEARCH_HANDOFF.md for the CPU replay. This bundle contains the original model weights here and replay scripts under ../ResolveSites/. The input archives are separate. Work in a fresh directory.
