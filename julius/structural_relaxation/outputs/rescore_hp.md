# Re-scoring scores_hp.csv (r_near = 3 closest frames)

16 candidates, arms: mmff, gas, surface, 152 scored views.

## 1. True structures: r per geometry arm

### r_mean

| id | mmff | gas | surface |
|---|---|---|---|
| CPT-TS162 | 0.653 | 0.669 | 0.667 |
| CPT-TS202 | 0.559 | 0.558 | 0.569 |
| CPT-TS206 | 0.660 | 0.538 | 0.563 |
| CPT-TS282 | 0.531 | 0.529 | 0.463 |
| CPT-TS306 | 0.647 | 0.648 | 0.524 |
| CPT-TS333 | 0.691 | 0.695 | 0.719 |
| CPT-TS382 | 0.568 | 0.552 | 0.534 |
| CPT-TS509 | 0.682 | 0.680 | 0.619 |
| H2Pc | 0.338 | 0.337 | 0.332 |
| PP-TI033 | 0.537 | 0.540 | 0.498 |
| PP-TI108 | 0.336 | 0.373 | - |
| PP-TI112 | 0.346 | 0.349 | 0.435 |
| PP-TI160 | 0.410 | 0.388 | 0.453 |
| PTCDA | 0.581 | 0.585 | 0.593 |
| TOAT | 0.453 | 0.458 | 0.452 |
| TOAT-Cl-2Br | 0.600 | 0.601 | 0.538 |

- surface - mmff: mean -0.0198 (95 % CI -0.0471 .. +0.0068), surface better for 6/15 controls
- surface - gas: mean -0.0112 (95 % CI -0.0370 .. +0.0139), surface better for 6/15 controls
- gas - mmff: mean -0.0058 (95 % CI -0.0235 .. +0.0071), gas better for 9/16 controls

### r_near

| id | mmff | gas | surface |
|---|---|---|---|
| CPT-TS162 | 0.653 | 0.669 | 0.667 |
| CPT-TS202 | 0.559 | 0.558 | 0.569 |
| CPT-TS206 | 0.660 | 0.538 | 0.563 |
| CPT-TS282 | 0.531 | 0.529 | 0.463 |
| CPT-TS306 | 0.647 | 0.648 | 0.524 |
| CPT-TS333 | 0.691 | 0.695 | 0.719 |
| CPT-TS382 | 0.568 | 0.552 | 0.534 |
| CPT-TS509 | 0.683 | 0.680 | 0.619 |
| H2Pc | 0.627 | 0.623 | 0.636 |
| PP-TI033 | 0.538 | 0.540 | 0.498 |
| PP-TI108 | 0.336 | 0.373 | - |
| PP-TI112 | 0.346 | 0.349 | 0.435 |
| PP-TI160 | 0.410 | 0.388 | 0.453 |
| PTCDA | 0.580 | 0.585 | 0.593 |
| TOAT | 0.309 | 0.311 | 0.345 |
| TOAT-Cl-2Br | 0.510 | 0.511 | 0.533 |

- surface - mmff: mean -0.0107 (95 % CI -0.0403 .. +0.0165), surface better for 9/15 controls
- surface - gas: mean -0.0016 (95 % CI -0.0291 .. +0.0232), surface better for 9/15 controls
- gas - mmff: mean -0.0062 (95 % CI -0.0239 .. +0.0066), gas better for 9/16 controls

## 2. Rank of the true structure among its decoys

rank 1 = the true structure scores highest; n = truth + decoys scored in that arm.

| control | mmff r_mean | mmff r_near | gas r_mean | gas r_near | surface r_mean | surface r_near |
|---|---|---|---|---|---|---|
| CPT-TS162 | - | - | - | - | - | - |
| CPT-TS202 | - | - | - | - | - | - |
| CPT-TS206 | - | - | - | - | - | - |
| CPT-TS282 | - | - | - | - | - | - |
| CPT-TS306 | - | - | - | - | - | - |
| CPT-TS333 | - | - | - | - | - | - |
| CPT-TS382 | - | - | - | - | - | - |
| CPT-TS509 | - | - | - | - | - | - |
| H2Pc | - | - | - | - | - | - |
| PP-TI033 | - | - | - | - | - | - |
| PP-TI108 | - | - | - | - | - | - |
| PP-TI112 | - | - | - | - | - | - |
| PP-TI160 | - | - | - | - | - | - |
| PTCDA | - | - | - | - | - | - |
| TOAT | - | - | - | - | - | - |
| TOAT-Cl-2Br | - | - | - | - | - | - |

