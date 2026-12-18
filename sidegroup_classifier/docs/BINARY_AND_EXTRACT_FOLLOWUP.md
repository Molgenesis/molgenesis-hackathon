# F10-4 formula evidence and binary substitution detection

## The acetone extract

F10-4 is image 4 in Figure 10 of Frye-Jones et al., from the acetone extract of Murchison. I downloaded Table C2 from the authors’ Zenodo file listing via Chrome. The acetone file MD5 was `f403ddcb9f60277fb495819deff2cac4`, as shown by Zenodo. The archived chloroform table also matched the published MD5, `e174804aa8c026a336c3598be802ad2e`. [Paper, Figure 10 and Tables C1–C2](https://www.osti.gov/biblio/3912509) · [Data files, DOI 10.5281/zenodo.18891055](https://zenodo.org/records/18891055)

For each neutral formula from Julius’s 64 structures, the comparison required the same C, N, O and neutral double-bond equivalents (DBE). It reports three separate H counts in the extract: equal, one less, and one more. Reported ion compositions can differ from their neutral formula by one proton. The acetone file contains 19,706 rows. Of those, 19,343 agree with their reported DBE after adding or subtracting one H. The other 363 require a three-H adjustment and are outside this comparison. The chloroform file contains 25,696 rows.

**Acetone matches 26 of 30 neutral formulas, representing 58 of 64 structures.** Twenty-five formulas match a row with one H less, and 22 match a row with one H more. None match the exact neutral H count with the same DBE. The chloroform cross-check yielded 0 of 30 under the same rules. The two tables represent different extracts. [All 30 comparisons, with candidate IDs](../results/f10_extract_formulas.csv)

For the best-fitting fully dehydrogenated core, with R1 held bare and the proposed COOH retained:

| R2 | Neutral formula | Acetone result |
| --- | --- | --- |
| H | C29H14O2 | No listed match |
| CH3 | C30H16O2 | Matches rows with one H less and one H more |
| OH | C29H14O3 | Matches a row with one H more |
| NH2 | C29H15NO2 | No listed match |

All four R2 hypotheses have a formula match on the drawn core. The formulas also coincide when R1 and R2 are swapped. Use the extract as supporting evidence for the conditional shortlist. Ionization and a bulk extract spectrum limit what absence and presence can establish for the single imaged molecule.

## Binary classification on the raw controls

The images illustrate a useful binary target: a bare C–H versus an attached non-H group at a specified peripheral site. The data contain 20 substituted and 255 bare sites. The existing quality gates retain 10 substituted and 139 bare sites. The ten retained positives are carbonyl or halogen sites on PTCDA and TOAT-Cl-2Br. The methyl sites remain outside the pose gate.

I rebuilt the patches from the raw NetCDF scans. The updated binary rule scores the nominal site and four in-plane perturbations of 0.36 Å along the patch axes, using both lateral reflections and frames within 0.31 Å of the closest frame. A substituted call requires every perturbed score to reach 0.8. A bare call requires every score to stay at or below 0.2. The remaining cases abstain. The patch offsets are exploratory choices made using these controls.

| Rule on 149 gated sites | Substituted found | Bare correctly called | False alarms | Total answered |
| --- | ---: | ---: | ---: | ---: |
| Single-pose frozen union with element prior | 10/10 | 105/139 | 5 | 120 |
| Published molecule-holdout ensemble | 8/10 | 108/139 | 0 | 116 |
| **Pose-stable frozen union with element prior** | **10/10** | **89/139** | **0** | **99** |

On the 15 gated bare sites where the reference exocyclic height difference exceeds 0.5 Å in magnitude, the interval rule called four bare and abstained on eleven. The single-pose union rule called seven bare, abstained on seven, and raised one false alarm. The height difference is a retrospective stratification using reference geometries. [Per-site calls](../results/binary_pose_calls.csv) · [Metrics](../results/binary_pose_eval.json)

I repeated the interval test with the patch axis derived from the two projected ring bonds, leaving the published site centers, quality gates and labels fixed. It found all 10 gated positives with zero false alarms and answered 100 of 149 sites. This checks sensitivity to the outward-axis convention. The reference geometries still supply the site centers and poses. [Backbone-axis metrics](../results/binary_pose_core_eval.json)

I also fitted a prior-free binary head to the frozen union and matched encoders. Each fold held out a complete family: both TOAT variants together, both methyl controls together, and each other molecule individually. Only gate-passing training sites contributed labels. Across all 275 sites its AUROC was 0.853 and average precision 0.573, compared with 0.833 and 0.543 for the image-only union and 0.769 and 0.310 for Julius’s original binary model. The published ensemble with an element prior had AUROC 0.867 and average precision 0.645 under its original molecule holdout. The new head is an experimental prior-free option. Its fitted weights use all 149 gated sites, and the reported metrics use only held-out predictions. [Binary head and encoder hashes](../results/binary_readout.json) · [Grouped benchmark](../results/binary_readout_eval.json)

On the best `dh-all` F10-4 pose, the new interval spans 0.086–0.210 for R1, 0.763–0.949 at the drawn COOH position and 0.763–0.920 at R2. All three cross a decision threshold and abstain. The shifts probe in-plane placement sensitivity. Adsorption height, side-group conformers, and probe-induced motion introduce additional uncertainty.

## How to use the surface relaxations

In Julius’s older drawn-core comparison, holding R1 at H, the best larger-group competitor beats H at R2 by 0.006 in gas-phase whole-image held-out correlation (OH), trails H by 0.012 for the MMFF arm (OH), and leads by 0.030 for the surface arm (CH3). The surface CH3 fit and MMFF OH fit hit a search boundary. The corresponding site-local R2 scores for H versus the best larger-group competitor are 0.621 versus 0.563 (gas), 0.671 versus 0.470 (MMFF), and 0.674 versus 0.386 (surface). This older scoring pass used whole-image fit scores to select the pose. Those scores pick different winners as geometry and registration change. [Julius’s score table](https://github.com/Molgenesis/molgenesis-hackathon/blob/aabcd56/julius/structural_relaxation/outputs/scores.csv)

The next fair comparison is per site. For each plausible adsorption conformer, fit the pose and height from valid backbone pixels outside the questioned site. Compare H versus a larger group on the same held-out site pixels and heights, with a matched search budget for each hypothesis. Include protruding bare H as negatives in the same ring context. Put missing-H or radical candidates through a separate structural comparison, since the current binary benchmark supplies no radical class. A dark patch alone leaves height, charge, and flexible-tip contrast confounded. Lieske’s dissertation §3.3 describes how the probe-particle model incorporates CO relaxation and why tip–sample distance affects the force contrast. [Lieske dissertation](https://epub.uni-regensburg.de/77605/1/Dissertation_Lieske.pdf)

The source branch scan used `julius/structural-relaxation` at `aabcd56`. Newly generated relaxations can be evaluated when their coordinates are pushed, using the same real patches, candidate IDs and gates.

## Reproduce

From `sidegroup_classifier/`, with `J` pointing to the Julius checkout’s `julius/` directory and the required Python packages installed:

```bash
python code/compare_extract_formulas.py "$J/structural_relaxation/structures/meteorite.csv" \
  /path/to/Formulas-CnHnNnOn-DBE-Acetone.txt results/f10_extract_formulas.csv \
  --chloroform /path/to/Formulas-CnHnNnOn-DBE-Chloroform.txt
python code/real_patches.py "$J" results
python code/binary_readout.py results/real_site_patches.npz results \
  "$J/side_group_classifier/outputs/binary_sites.csv" results
python code/binary_pose.py results/real_site_patches.npz results results
python code/real_patches.py "$J" results --core-outward
python code/binary_pose.py results/real_site_patches_core.npz results /path/to/core-axis-results
python code/meteorite_sites.py "$J" results figures --parents F10-4 --variant dh-all \
  --max-fits 1 --pose-robust-binary --tag _dh-all_binary
```
