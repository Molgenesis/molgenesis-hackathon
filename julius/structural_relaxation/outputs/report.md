# Structural-relaxation scoring report

Score = mean Pearson r between ppafm simulation and experiment over all heights (best conformer/face).

## Controls: truth vs. decoys

| parent | arm | r_truth | cv_truth | best_decoy | rank |
|---|---|---|---|---|---|
| PTCDA | gas | 0.877 | nan | None | 1/1 |
| PTCDA | mmff | 0.875 | nan | None | 1/1 |
| PTCDA | surface | 0.876 | nan | None | 1/1 |

## Gas phase vs. surface-relaxed (r of the true structure)

| parent | gas | mmff | surface |
|---|---|---|---|
| PTCDA | 0.877 | 0.875 | 0.876 |

mean r per arm: gas 0.877, mmff 0.875, surface 0.876

Softmax temperature (fitted on controls): {}; used for arms without controls: 0.0200
