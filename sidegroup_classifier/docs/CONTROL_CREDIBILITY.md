# What the binary result supports

## The relative score is a negative result

Keep the absolute, pose-stable detector. Under the fixed-budget protocol the absolute score found 10/10 substituted control sites and the relative score found 6/10, with four bare-site flags each. Subtracting a molecule-specific baseline preserved within-molecule ranks but moved all four PTCDA positives below the threshold learned from other families. This comparison uses a different threshold from the pose-stable result below. [Relative-score benchmark](RELATIVE_BARE_FOLLOWUP.md)

## Uncertainty and which positives count

The pose-stable rule called **10 of 10 labelled positives**, all from two known molecules, and raised **0 false alarms among 139 eligible bare sites**, with **89 bare calls and 50 bare-site abstentions**. The two-sided exact 95% binomial interval is **69.2%–100% if the sites are treated as independent**. Sites on the same molecule share geometry, tip, and scan conditions. Two positive molecules are too few for a reliable molecule-level recall interval. Thresholds and spatial perturbations were examined on these controls. They need a fresh positive molecule for an independent recall test.

| Count | Accepted positive sites | Relevance to an unknown side chain |
| ---: | --- | --- |
| 4 | PTCDA terminal carbonyl oxygens on its two anhydride groups | Exocyclic O atoms on fused anhydride motifs. Core-associated carbonyls in the narrow side-group analysis. |
| 3 | Carbonyl oxygens integral to the trioxoazatriangulene scaffold in TOAT-Cl-2Br | Exocyclic atoms on a core functionality. |
| 3 | Aryl halogens on TOAT-Cl-2Br, one Cl and two Br | Peripheral substitutions of aromatic H. All three are on the same molecule. |

Under the narrow peripheral-substitution definition the result is **3/3 on one molecule**. The controls supply no gate-passing methyl, hydroxyl, or amino positive. The broad binary benchmark labels attachment sites and includes terminal carbonyl oxygens. [Per-site results](../results/binary_pose_calls.csv) · [Control structures](https://github.com/Molgenesis/molgenesis-hackathon/blob/aabcd56/julius/structural_relaxation/structures/controls.csv)

## Cu(111) transfer test on existing bare controls

We fixed the threshold using the 14 eligible bare sites on Ag(111) and Au(111) only. The screening score was the frozen, image-only union score with no element prior. We used the largest calibration score, **0.9116**, and flagged scores strictly above it. With 14 calibration negatives the earlier 3/139 target rounds down to zero calibration flags. On **125 eligible bare Cu(111) sites**, **7 were flagged (5.6%)**. The site-independence exact interval is 2.3%–11.2%. The flags span six molecules. This is a retrospective substrate-held-out threshold test on previously inspected scans. There are no eligible substituted Cu sites on which to test recall.

The existing conservative pose-stable rule gave **0/125 false alarms, 83 bare calls and 42 abstentions** on Cu. It uses a different score and decision policy from the transfer screen. Ag and Au each contribute one eligible positive molecule and their chemistry differs from the Cu pitch controls. The data cannot isolate a substrate effect from molecule and acquisition effects.

| Molecule | Surface | Eligible bare | Pose-stable false alarms | Pose-stable abstentions | Flags at non-Cu cutoff |
| --- | --- | ---: | ---: | ---: | ---: |
| CPT-TS162 | Cu(111) | 11 | 0 | 4 | 0 |
| CPT-TS202 | Cu(111) | 17 | 0 | 5 | 1 |
| CPT-TS206 | Cu(111) | 20 | 0 | 5 | 1 |
| CPT-TS282 | Cu(111) | 13 | 0 | 2 | 0 |
| CPT-TS306 | Cu(111) | 13 | 0 | 4 | 1 |
| CPT-TS333 | Cu(111) | 14 | 0 | 8 | 1 |
| CPT-TS382 | Cu(111) | 18 | 0 | 11 | 2 |
| CPT-TS509 | Cu(111) | 12 | 0 | 2 | 0 |
| PP-TI033 | Cu(111) | 7 | 0 | 1 | 1 |
| PTCDA | Ag(111) | 8 | 0 | 8 | Calibration |
| TOAT-Cl-2Br | Au(111) | 6 | 0 | 0 | Calibration |

The other five control molecules, H2Pc, TOAT, PP-TI108, PP-TI112 and PP-TI160, have zero eligible sites and supply no false-alarm denominator. [Counts and confidence intervals](../results/control_credibility.json)

## Recorded Z as a quality check

Of 118 control frames, 31 were classified as having a wrong noise-based window relative to the Topo-Z rectangle. Another 31 were classified as having Z changes inside the rectangle. The flags have precedence. The raw overlap statistic is separate: 54 frames had intersection-over-union below 0.90.

Retrospective AUROC with the same saved scores and element prior:

| Detector | All 275 | Pose only, 165 | Pose and nominal-height gates, 149 | Off nominal height, 83 |
| --- | ---: | ---: | ---: | ---: |
| Union | 0.848 | 0.999 | 1.000 | 0.422 |
| Matched | 0.840 | 0.959 | 0.970 | 0.511 |
| Matched, leave one molecule out | 0.897 | 0.985 | 0.988 | 0.541 |

The all-sites and gated columns have different denominators. For a paired check we replayed the frozen image-only model at the same sites and compared pooling all close planes with pooling only planes whose site discs were ≥98% at nominal height. On the 192 sites with an eligible close plane, AUROC was **0.927 before and after**. At the 149 pose-passing sites common to both arms, it was **0.999 before and after**. No common site changed its selected close planes. The height gate identifies unreliable sites and withholds scores there. This ablation does not show improvement from repairing individual images. [Paired replay](../results/paired_height_ablation.csv) · [Frame flags](../results/topo_qc_controls.csv)

## Frozen unknown calls and formula support

The timestamped [prediction lock](../results/unknown_predictions_lock.json) records the detector weights and code hashes, geometry and raw scan hashes, thresholds, and all 14 F10-4 site calls on the best dh-all pose. The stricter rule abstains at **R1, R2 and the drawn COOH position**. It calls one of the other sites bare and one substituted. Five other fields abstained below the pose gate. F10-12 remains unscored. The lock records predictions computed before future independent labels are available. Control model selection and the earlier unknown analyses had already taken place.

| F10-4 site | AFM interval on locked pose | Locked call |
| --- | --- | --- |
| R1 | 0.086–0.210 | Abstain |
| R2 | 0.763–0.920 | Abstain |
| Drawn COOH position | 0.763–0.949 | Abstain |

**Conditional R2 ranking by bulk formula support**, holding the best-fitting dh-all backbone, a bare R1, and the proposed COOH fixed:

| Support tier | R2 option | Neutral formula | Acetone evidence | AFM at R2 |
| --- | --- | --- | --- | --- |
| 1, tied | CH3 | C30H16O2 | Same DBE and one H less or more | Abstain |
| 1, tied | OH | C29H14O3 | Same DBE and one H more | Abstain |
| 2, tied | H | C29H14O2 | No listed match under this comparison | Abstain |
| 2, tied | NH2 | C29H15NO2 | No listed match under this comparison | Abstain |

The Zenodo browser download succeeded earlier, and the file used for the comparison matched the published checksum. There are matches for **26 of 30 neutral formulas** across the 64 candidates. All four R2 options have support under the drawn backbone. The AFM interval is a site-level detection result and is shared across the four chemistry rows. The extract gives weaker support when a formula is absent because ion response and detection are incomplete. Swapping R1 and R2 preserves the formula. [All 30 comparisons](../results/f10_extract_formulas.csv) · [Full extract analysis](BINARY_AND_EXTRACT_FOLLOWUP.md#the-acetone-extract)

## Existing Cu control request

The current BNL share and mapped control manifest show 12 known Cu(111) pitch controls, each with a single listed scan stem. The two labelled methyl controls each have one measured height and still fail the pose gate. We found no labelled Cu(111) matched substituted/bare aromatic height series in the current inventory. Ask the organizers about additional or unindexed reference runs before requesting a measurement. A useful reply would give molecule identities, run names or file IDs, and whether frequency shift, Topo-Z, and nominal heights are available.

    HRAFM_DATA=/path/to/HRAFM-exp-images python code/mask_ablation.py "$J" results results/real_site_patches.npz results/paired_height_ablation.csv
    python code/control_credibility.py results results/paired_height_ablation.csv results/control_credibility.json
