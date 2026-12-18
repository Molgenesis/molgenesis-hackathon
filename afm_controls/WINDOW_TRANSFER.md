# Testing different heights with the team's ten classes

**For a real-data comparison, try a randomized starting height alongside the current training recipe.** Keep the close-height baseline. The new recipe improves later-window performance in simulation and loses some halogen calls.

This experiment uses the full set of 5,060 training views, including surrounding bare H, methyl, ethyl and ring carbonyl sites. It is separate from the [paired height study](HEIGHT_STUDY.md), which distinguishes F, Cl and Br at a single matched site. In this experiment a correct substitution requires both detection and the correct group. Experimental performance remains unmeasured.

## Use it in training

Download the standard site packs using the [setup instructions](START_HERE.md). The data loader only requires NumPy. Call it once per epoch or keep the 16-height input in memory and call `select` with new `train_starts`.

```python
from window_transfer import training_views
x, labels, rows, first = training_views(mode="random_mix", epoch=0)
# x has shape (5060, 3, 28, 28). Labels are strings. first contains source indices.
```

All recipes use the same poses, tip settings, training count, normalization, model seed and features. Every crop from one field uses the same three frames. The model sees only the pixel data.

- `fixed` uses frames 0, 2 and 4 for both tips.
- `random_mix` keeps one tip at the close window and chooses the starting index of the other from 0 to 11 by a deterministic hash of geometry ID and epoch. The assignment of the two tips alternates each epoch.
- `ring_mix` also keeps one close view. The other starts at the nearest available plane to an estimated common ring reference. The reference uses the second-highest envelope offset in each panel plus 0.05 Å to reduce sensitivity to a single tall conformer. Out-of-range positions are clamped to valid windows. This approximate method includes ethyl and twisted geometries and does not guarantee exact physical matching.

The reported runs use epoch 0 and a fixed 180-tree Extra Trees model with class balancing. Signed patches are standardized jointly over three heights and spatially pooled, following `evaluate.py`. The output is a single ten-way prediction. All height indices refer to the original 0.1 Å grid. The three windows are 0/2/4, 5/7/9 and 10/12/14. For experimental use, check physical spacing, independent frame registration and pixelwise height validity before combining frames.

## Results on the same simulated views

| Training | Close | Middle | Far |
|---|---:|---:|---:|
| Fixed, synthetic test | 371 / 488 | 247 / 488 | 221 / 488 |
| Approximate ring mix, synthetic test | 342 / 488 | 281 / 488 | 218 / 488 |
| Random mix, synthetic test | 358 / 488 | 285 / 488 | 295 / 488 |
| Fixed, simulated controls | 50 / 124 | 33 / 124 | 16 / 124 |
| Approximate ring mix, simulated controls | 47 / 124 | 37 / 124 | 23 / 124 |
| Random mix, simulated controls | 54 / 124 | 47 / 124 | 52 / 124 |

The same 124 substituted control views and 1,620 bare-H views recur in every window. The 124 comprise 40 carbonyl, 72 methyl and 12 halogen views. Counts are correlated across tips and geometries.

| Simulated control outcome | Fixed close | Random close | Fixed far | Random far |
|---|---:|---:|---:|---:|
| Correct C=O | 22 / 40 | 22 / 40 | 14 / 40 | 31 / 40 |
| Correct CH3 | 16 / 72 | 25 / 72 | 2 / 72 | 21 / 72 |
| Correct halogen | 12 / 12 | 7 / 12 | 0 / 12 | 0 / 12 |
| False positives on H | 0 / 1,620 | 1 / 1,620 | 4 / 1,620 | 6 / 1,620 |

On the far simulated controls, randomized starts recovered 36 correct substitutions and added two false positives. At close range the total improved by four despite losing five halogen calls. The 12 halogen views come from one molecule, so this is a reason to check additional controls before selecting a model. Score all classes, false-positive counts and abstentions on the same fixed set of eligible real sites. Treat these comparisons as exploratory.

Run `python window_transfer.py` from this folder to regenerate the [full results](ring_heights/window_transfer.json) including validation, TOAT probes, detection AUC, macro recall, histograms and confusion matrices. Run `python -m unittest test_controls` to check the ordering, split boundaries and window selection.
