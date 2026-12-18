# Same-molecule references for binary site detection

Tested on the 275 real Brookhaven control sites with the frozen union image score, with no element prior. The pose and nominal-height gates retain 149 sites, including 10 substituted sites and 139 bare sites.

## Same-molecule calibration

For each molecule, we used the lowest third of its valid site scores as the reference and subtracted their mean. Only site scores and the quality gates were used to build the reference. The low-scoring sites were provisional bare references. The rule screened for substitution and left low scores unflagged. It did not use reference labels to call them bare.

We set each threshold using bare sites from other families, with a calibration budget of 3/139. The two TOAT variants were held out together, as were the two methyl controls. Ties at the cutoff were left unflagged.

| Frozen score | Substituted flagged | False alarms | Within-molecule AUROC |
| --- | ---: | ---: | ---: |
| Absolute | 10/10 | 4/139 | 1.000 |
| Relative to the lowest third | 6/10 | 4/139 | 1.000 |

All four misses from subtracting the reference were on PTCDA. Centering preserves each molecule's ranks, so the 68 within-molecule positive/negative pairs rank identically. The threshold failed to transfer to PTCDA after centering. The observed false-alarm rate was 4/139 for both scores. The training-side budget is an operating target and can be exceeded on held-out families.

## Substrate results

Substrates come from Julius's control table and were checked against the scan filenames. The **TOAT and TOAT-Cl-2Br scans used here are Au(111)**. PTCDA is Ag(111), and the pitch controls are Cu(111).

| Substrate | All sites (substituted) | Sites passing gates (substituted) | Absolute flagged | Relative flagged | False alarms, each rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ag(111) | 12 (4) | 12 (4) | 4/4 | 0/4 | 0/8 |
| Au(111) | 42 (9) | 12 (6) | 6/6 | 6/6 | 0/6 |
| Cu(111) | 221 (7) | 125 (0) | 0/0 | 0/0 | 4/125 |

These calls use the same calibration protocol across the three substrates. Requiring calibration sites from the **same substrate**, while holding out the molecule's family, leaves every gate-passing Ag(111) and Au(111) site untested. Cu(111) has calibration support for bare sites, and both scores still flag 4 of its 125 retained bare sites. Its seven methyl sites are outside the gates. Molecule and substrate are entangled in this dataset, so these rows cannot estimate a substrate effect independently.

## Out-of-plane bare H

We also recentered the two frozen patch encoders' features on the same provisional reference sites. A binary readout trained on those relative features had gated AUROC **0.950**, versus **0.991** for the absolute-feature readout on the same family holdouts. At the illustrative 0.5 operating point it flagged 4 of 10 substituted sites, versus 8 of 10 for the absolute readout, with zero false alarms for both.

Within each training family's bare class, we then weighted sites with a reference exocyclic height difference greater than 0.5 Å in magnitude three times as heavily. There were 15 such sites in the gated cohort. The geometry was used only for training weights and retrospective error analysis. The relative readout's AUROC was **0.948** after reweighting, and its 0.5 calls were unchanged. This test reused measured bare-H patches. It did not generate displaced geometries.

## Implication for the next measurement

Keep the pose-stable detector as the main binary result. The relative score is a useful diagnostic for shifts between molecules, but this benchmark provides no basis for replacing the current rule. The missing control is a known substituted molecule with a usable height series on Cu(111), alongside a similar bare molecule under the same tip and substrate conditions. On those controls, compare site-local height profiles after fitting the backbone. A Δf-minimum feature is interpretable only where valid measurements bracket the minimum. The recorded TopoZ channel in the current workflow checks scan-height validity. A local height cue from tunneling current would require its own calibration. [Δf-minimum maps](https://pubmed.ncbi.nlm.nih.gov/27508403/) · [AFM with tunneling feedback](https://pubmed.ncbi.nlm.nih.gov/31144947/)

The measured substrate can influence both adsorption geometry and force contrast. The local binary test should keep the substrate and tip conditions matched when comparing gas-phase and relaxed structures. [PTCDA force contrast and substrate](https://arxiv.org/abs/2510.11929)

[Full metrics](../results/relative_bare_eval.json) · [Per-site results and abstentions](../results/relative_bare_sites.csv)

```bash
python code/relative_bare.py results/real_site_patches.npz results \
  "$J/structural_relaxation/structures/controls.csv" results
```
