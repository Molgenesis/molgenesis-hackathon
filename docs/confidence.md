# Confidence estimates: what the scores can and cannot claim

The challenge asks for "statistical confidence estimates for the proposed structures". This note adds two
pieces and tests each on held-out or simulated data. Both are additions; no existing file is changed.

## 1. From a score margin to a probability, when the truth may be missing from the library

`scripts/open_set_confidence.py`, run on `ResolveFusion/fusion_results/predictions.csv`
(branch `feature/resolvefusion-ai`). Fitted on the 5 calibration families only (108 cases per stage);
tested on the 8 held-out test families (162 cases per stage: 81 graphs x 2 stress settings).
`pi` is the prior probability that the true molecule is in the library. Each test case enters once with the
truth present (weight pi) and once with it removed (weight 1 - pi; the top pick is then wrong).
Intervals: 1000 bootstrap resamples of the 81 test graphs.

| Stage | pi | Mean stated confidence % | Actually right % | Stated minus right, 95% interval (points) | Log loss | Log loss of a constant guess | Cases given >= 90% (%) | Of those, right % |
|---|---|---|---|---|---|---|---|---|
| Single | 1.00 | 65 | 69 | -11 to +2 | 0.552 | 0.618 | 15 | 100 |
| Single | 0.75 | 50 | 52 | -7 to +3 | 0.671 | 0.692 | 0 | - |
| Single | 0.50 | 34 | 35 | -4 to +3 | 0.639 | 0.645 | 0 | - |
| Independent | 1.00 | 86 | 83 | -2 to +9 | 0.370 | 0.460 | 56 | 99 |
| Independent | 0.75 | 64 | 62 | -2 to +6 | 0.613 | 0.664 | 0 | - |
| Independent | 0.50 | 43 | 41 | -1 to +4 | 0.644 | 0.678 | 0 | - |
| Shared | 1.00 | 85 | 83 | -3 to +8 | 0.358 | 0.451 | 47 | 100 |
| Shared | 0.75 | 63 | 62 | -3 to +5 | 0.607 | 0.662 | 0 | - |
| Shared | 0.50 | 42 | 42 | -3 to +3 | 0.644 | 0.679 | 0 | - |

What this shows:
- **The probability is calibrated on families it never saw**, at every prior: the interval for
  "stated minus right" contains zero in all nine rows.
- **With the truth known to be in the library (pi = 1)**, the selected stage (Independent) can state
  >= 90% for 56% of test cases and is right in 99% of them (89 of 90). The existing accept gate passes 30 of 162.
  The two use the same margin; the gate is simply a stricter cut (it equals about 95% on this scale).
- **If there is even a 1-in-4 chance the truth is absent (pi = 0.75), no case reaches 90%.** With the true
  graph removed, the runner-up still leads by a similar margin: 62 of 162 removed-truth cases keep a margin
  that would read >= 90% under pi = 1. The margin separates right from wrong among library members; it
  barely separates "right" from "not in the library".
- So any confidence quoted for an experimental unknown should be quoted with its prior, for example
  "86% if the molecule is in our 192-graph library; 64% if that is 3-to-1 likely; 43% at even odds".

Limits: synthetic queries from the same simulator as the library (the benchmark's own caveat); families
are few (5 and 8); two-parameter logistic fits; the removed-truth test removes one graph only.

## 2. Comparing two candidates against one image: pixels are not independent

`src/molgenesis/validation/confidence.py` takes two `Match` results from `compare()` and returns the
probability that A rather than B explains the image, using the noise correlations measured from the
residual. `compare()`'s docstring already warns that chi2 differences "overstate how decisive the
difference is"; this measures by how much and corrects most of it.

Toy test (`scripts/confidence_calibration_study.py`, 1000 trials per row, truth A or B at random, all
noise at the same per-pixel sigma):

| Noise | Top pick right % (± s.e.) | Stated, independent pixels % | Stated, correlation-aware % | Log loss, independent | Log loss, aware | Wrong among claims > 99%, independent | Wrong among claims > 99%, aware |
|---|---|---|---|---|---|---|---|
| white | 71 ± 1 | 89 | 88 | 0.96 | 0.89 | 66 of 278 | 56 of 240 |
| smooth | 84 ± 1 | 99 | 86 | 2.72 | 0.37 | 133 of 940 | 4 of 211 |
| lines | 80 ± 1 | 98 | 90 | 2.53 | 0.65 | 148 of 903 | 38 of 401 |
| mismatch | 51 ± 2 | 83 | 77 | 1.31 | 0.98 | 46 of 120 | 2 of 9 |

What this shows:
- With correlated noise (smoothing, scan-line offsets) the independent-pixel figure claims 98-99% while the
  pick is right 80-84% of the time. The correlation-aware figure cuts log loss by a factor of 4 to 7.
- **It is still overconfident** (white: 88% stated, 71% right; lines: 90% against 80%). The remaining gap is
  not noise correlation: `compare()` searches rotation and shift separately for each candidate, so each
  candidate gets its own chances to fit noise, and when the model image does not match the data exactly
  (row "mismatch": cubic instead of linear interpolation) both figures are far too sure. Treat the output as
  an upper bound on confidence until it is checked on labelled experimental pairs.
- Tried and dropped: replaying the whole search on surrogate noise (parametric bootstrap). 200 trials per
  noise kind, 60 times the cost, no gain in log loss (0.59 against 0.55; 0.90 against 0.88).

## Reproduce

    pytest -q tests                      # 11 tests, 5 of them new
    python scripts/open_set_confidence.py ResolveFusion/fusion_results/predictions.csv docs/confidence_results/open_set_calibration.json
    python scripts/confidence_calibration_study.py docs/confidence_results/image_pair_calibration.json 1000
