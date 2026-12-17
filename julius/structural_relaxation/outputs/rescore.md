# Re-scoring scores.csv (r_near = 3 closest frames)

91 candidates, arms: mmff, gas, surface, 960 scored views.

## 1. True structures: r per geometry arm

### r_mean

| id | mmff | gas | surface |
|---|---|---|---|
| CPT-TS162 | 0.746 | 0.762 | 0.806 |
| CPT-TS202 | 0.785 | 0.784 | 0.822 |
| CPT-TS206 | 0.767 | 0.635 | 0.646 |
| CPT-TS282 | 0.576 | 0.574 | 0.518 |
| CPT-TS306 | 0.627 | 0.635 | 0.635 |
| CPT-TS333 | 0.627 | 0.645 | 0.574 |
| CPT-TS382 | 0.775 | 0.781 | 0.771 |
| CPT-TS509 | 0.749 | 0.748 | 0.728 |
| H2Pc | 0.635 | 0.638 | 0.642 |
| PP-TI033 | 0.777 | 0.782 | 0.795 |
| PP-TI108 | 0.477 | 0.483 | - |
| PP-TI112 | 0.521 | 0.510 | 0.587 |
| PP-TI160 | 0.732 | 0.748 | 0.755 |
| PTCDA | 0.875 | 0.877 | 0.876 |
| TOAT | 0.741 | 0.742 | 0.735 |
| TOAT-Cl-2Br | 0.818 | 0.818 | 0.791 |

- surface - mmff: mean -0.0047 (95 % CI -0.0283 .. +0.0181), surface better for 8/15 controls
- surface - gas: mean +0.0001 (95 % CI -0.0178 .. +0.0185), surface better for 7/15 controls
- gas - mmff: mean -0.0041 (95 % CI -0.0225 .. +0.0073), gas better for 10/16 controls

### r_near

| id | mmff | gas | surface |
|---|---|---|---|
| CPT-TS162 | 0.746 | 0.762 | 0.806 |
| CPT-TS202 | 0.785 | 0.784 | 0.822 |
| CPT-TS206 | 0.767 | 0.635 | 0.646 |
| CPT-TS282 | 0.576 | 0.574 | 0.518 |
| CPT-TS306 | 0.627 | 0.635 | 0.635 |
| CPT-TS333 | 0.627 | 0.645 | 0.574 |
| CPT-TS382 | 0.775 | 0.781 | 0.771 |
| CPT-TS509 | 0.749 | 0.748 | 0.728 |
| H2Pc | 0.465 | 0.472 | 0.479 |
| PP-TI033 | 0.777 | 0.782 | 0.795 |
| PP-TI108 | 0.477 | 0.483 | - |
| PP-TI112 | 0.521 | 0.510 | 0.587 |
| PP-TI160 | 0.732 | 0.748 | 0.755 |
| PTCDA | 0.875 | 0.877 | 0.876 |
| TOAT | 0.686 | 0.684 | 0.713 |
| TOAT-Cl-2Br | 0.751 | 0.752 | 0.780 |

- surface - mmff: mean +0.0017 (95 % CI -0.0227 .. +0.0239), surface better for 10/15 controls
- surface - gas: mean +0.0063 (95 % CI -0.0128 .. +0.0242), surface better for 9/15 controls
- gas - mmff: mean -0.0039 (95 % CI -0.0224 .. +0.0074), gas better for 10/16 controls

## 2. Rank of the true structure among its decoys

rank 1 = the true structure scores highest; n = truth + decoys scored in that arm.

| control | mmff r_mean | mmff r_near | gas r_mean | gas r_near | surface r_mean | surface r_near |
|---|---|---|---|---|---|---|
| CPT-TS162 | 3/7 | 3/7 | 2/7 | 2/7 | 3/7 | 3/7 |
| CPT-TS202 | 2/7 | 2/7 | 2/7 | 2/7 | 2/7 | 2/7 |
| CPT-TS206 | 1/7 | 1/7 | 2/7 | 2/7 | 4/7 | 4/7 |
| CPT-TS282 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 |
| CPT-TS306 | 3/7 | 3/7 | 1/7 | 1/7 | 3/7 | 3/7 |
| CPT-TS333 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 |
| CPT-TS382 | 3/7 | 3/7 | 3/7 | 3/7 | 4/7 | 4/7 |
| CPT-TS509 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 | 1/7 |
| H2Pc | 1/7 | 1/7 | 1/7 | 1/7 | 3/7 | 1/7 |
| PP-TI033 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 | 1/6 |
| PP-TI108 | - | - | - | - | - | - |
| PP-TI112 | - | - | - | - | - | - |
| PP-TI160 | - | - | - | - | - | - |
| PTCDA | - | - | - | - | - | - |
| TOAT | - | - | - | - | - | - |
| TOAT-Cl-2Br | - | - | - | - | - | - |

- mmff r_mean: truth ranked first for 6/10 controls
- mmff r_near: truth ranked first for 6/10 controls
- gas r_mean: truth ranked first for 6/10 controls
- gas r_near: truth ranked first for 6/10 controls
- surface r_mean: truth ranked first for 4/10 controls
- surface r_near: truth ranked first for 5/10 controls

## 3. Meteorite fields

### Meteorite-04, arm gas

| metric | rank | candidate | value |
|---|---|---|---|
| r_mean (gap #1-#2 0.002) | 1 | F10-4.drawn.NH2-OH | 0.834 |
|  | 2 | F10-4.drawn.NH2-NH2 | 0.832 |
|  | 3 | F10-4.drawn.H-OH | 0.826 |
|  | 4 | F10-4.drawn.CH3-OH | 0.823 |
|  | 5 | F10-4.drawn.NH2-H | 0.819 |
| r_near (gap #1-#2 0.012) | 1 | F10-4.drawn.CH3-OH | 0.833 |
|  | 2 | F10-4.drawn.NH2-NH2 | 0.822 |
|  | 3 | F10-4.drawn.OH-OH | 0.816 |
|  | 4 | F10-4.drawn.OH-H | 0.815 |
|  | 5 | F10-4.drawn.NH2-H | 0.815 |
| r_local (gap #1-#2 0.040) | 1 | F10-4.drawn.NH2-H | 0.853 |
|  | 2 | F10-4.drawn.CH3-H | 0.812 |
|  | 3 | F10-4.drawn.OH-OH | 0.802 |
|  | 4 | F10-4.drawn.CH3-NH2 | 0.758 |
|  | 5 | F10-4.drawn.NH2-NH2 | 0.745 |

### Meteorite-04, arm mmff

| metric | rank | candidate | value |
|---|---|---|---|
| r_mean (gap #1-#2 0.007) | 1 | F10-4.drawn.NH2-NH2 | 0.844 |
|  | 2 | F10-4.drawn.CH3-OH | 0.837 |
|  | 3 | F10-4.drawn.NH2-OH | 0.818 |
|  | 4 | F10-4.drawn.NH2-H | 0.813 |
|  | 5 | F10-4.drawn.CH3-H | 0.806 |
| r_near (gap #1-#2 0.010) | 1 | F10-4.drawn.CH3-OH | 0.831 |
|  | 2 | F10-4.drawn.NH2-NH2 | 0.821 |
|  | 3 | F10-4.drawn.NH2-H | 0.816 |
|  | 4 | F10-4.drawn.CH3-H | 0.807 |
|  | 5 | F10-4.drawn.OH-OH | 0.795 |
| r_local (gap #1-#2 0.013) | 1 | F10-4.drawn.NH2-H | 0.799 |
|  | 2 | F10-4.drawn.H-NH2 | 0.786 |
|  | 3 | F10-4.drawn.CH3-H | 0.776 |
|  | 4 | F10-4.drawn.NH2-NH2 | 0.754 |
|  | 5 | F10-4.drawn.CH3-NH2 | 0.753 |

### Meteorite-04, arm surface

| metric | rank | candidate | value |
|---|---|---|---|
| r_mean (gap #1-#2 0.001) | 1 | F10-4.drawn.NH2-NH2 | 0.618 |
|  | 2 | F10-4.drawn.NH2-OH | 0.617 |
|  | 3 | F10-4.drawn.CH3-CH3 | 0.614 |
|  | 4 | F10-4.drawn.NH2-H | 0.608 |
|  | 5 | F10-4.drawn.CH3-OH | 0.601 |
| r_near (gap #1-#2 0.002) | 1 | F10-4.drawn.NH2-H | 0.735 |
|  | 2 | F10-4.drawn.NH2-CH3 | 0.733 |
|  | 3 | F10-4.drawn.CH3-H | 0.728 |
|  | 4 | F10-4.drawn.NH2-OH | 0.726 |
|  | 5 | F10-4.drawn.NH2-NH2 | 0.712 |
| r_local (gap #1-#2 0.054) | 1 | F10-4.drawn.H-NH2 | 0.750 |
|  | 2 | F10-4.drawn.NH2-OH | 0.697 |
|  | 3 | F10-4.drawn.OH-NH2 | 0.697 |
|  | 4 | F10-4.drawn.NH2-NH2 | 0.694 |
|  | 5 | F10-4.drawn.NH2-H | 0.691 |
