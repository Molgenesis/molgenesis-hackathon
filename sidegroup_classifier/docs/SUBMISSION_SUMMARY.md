# MolGenesis: structure determination from HR-AFM height stacks, with honest confidence

**Challenge 1.4** (Altman, Zahl). Team: Ghazal Besharaty, Samuel Sánchez Molina, Peter Daka, Julius, Amit Shenoy, Gizi.
Code: `github.com/Molgenesis/molgenesis-hackathon` (see `README.md` and `sidegroup_classifier/`).

## Problem

CO-tip atomic force microscopy shows the carbon skeleton of a single molecule. It does not readily show the small, often out-of-plane side groups (CH3, OH, NH2, COOH and others) that decide the structure of the meteorite molecules in this challenge. We were asked for a workflow, candidate structures, attention to side groups, and a statistical confidence.

## Approach

Propose candidates, simulate each with the probe-particle model, fit it to the measurement, and keep what explains the data.

1. **Real data:** loaders for raw and exported scans, background removal, drift registration (eight registered multi-height runs), noise estimate.
2. **Simulation:** 23,800 synthetic stacks. The core is a matched side-group series (22,800 stacks, 26 cores, eight groups) in which one site changes while everything else is fixed.
3. **Matching:** rotation, mirror, shift, gain, offset and tip height are fitted; the residual is the difference map.
4. **Retrieval (ResolveFusion):** 192-candidate library, multi-scan fusion.
5. **Side groups:** a local classifier at each attachment site that reads all tip heights.
6. **Confidence:** calibration, conformal sets, open-set tests, and recalibration on real known molecules.

## Results

| Question | Result |
|---|---|
| Molecule retrieval, simulation | 82.7 % top-1, 100 % top-5 (162 queries); core correct 98.7 % |
| Core on real scans | Known controls 3 of 3 after correcting one buckled 3D model |
| Halogen on real scans | Correct on 30 of 30 frames (TOAT vs TOAT-Cl-2Br) |
| Small groups on real scans, whole-image matching | Fails: C=O vs ether 16 of 30 (chance); true structure beats its decoys in 6 of 10 |
| Surface relaxation (machine-learned potential on a metal slab) | No measurable gain in whole-image match: +0.0001 over 15 real molecules |
| **Side groups, local multi-height classifier, simulation** | **94.9 % on unseen cores, 90.4 % on TOAT/H2Pc/PTCDA cores** (tree baseline 85.6 % and 77.7 %) |
| Abstention | Answering only above 0.9 confidence: 99.2 % right on 89 % of sites |
| Value of the height stack | 80.5 % from the closest plane, 94.9 % from 16 heights |
| Same task with the absolute height and Hz scale unknown, plus blur, tilt and noise | 90.7 % from 16 frames, 86.6 % from 5 frames, 73.5 % from 1 frame |
| **First real-data check of that classifier** (real H2Pc, every site is a bare C-H) | In frames within 0.3 Å of the closest: 91 of 105 sites called H, and 59 of 59 confident calls correct. Higher frames fail (36 of 96) |
| Unknown meteorite fields | None assigned. Field 07: perylene-like core. Field 02: linear acene of four to six rings |

## What we learned

- **Why side groups fail.** A side-group swap changes the whole-image correlation by about 0.01. Two valid 3D models of the same molecule differ by up to 0.02. No ranking method can recover a signal that is below the model noise; the comparison has to be local and per height.
- **Geometry matters more than the ranker.** A 2.5° tilt lowers the match from r = 0.84 to 0.38. A missing conformer took COOH from 24 of 24 to 0 of 24. A learned ranker never beat the plain physical score.
- **A height fingerprint exists.** Relative to a bare site, close frames order the groups by how far they protrude, far frames by their size. Frames must be read together and in order: classifying them one by one and averaging gave 51 %, reading five together gave 87 %.
- **Simulated benchmarks cannot detect a wrong model.** Flattening 61 library models changed the top candidate in 10 of 13 unknown fields while the simulated accuracy stayed the same. Only real controls catch this.
- **Confidence must be measured on real data.** Simulated calibration states 97 % and is right 67 % on real scans. We therefore report "undecided" for every unknown field.

## Limits

The side-group accuracy is simulation only, with the site given, eight classes and one tip model. The real-data check is a negative control on one molecule: it shows that bare sites are not mistaken for side groups in close frames, not that real side groups are identified. The simulation-to-experiment gap grows with tip height. Calibration holds on new cores of the same kind and degrades on the three challenge cores (calibration error 1.2 % vs 8.0 %).

## Next

Validate the site classifier on the twelve known coal-tar-pitch molecules, then apply it to the unresolved R sites of the seven published meteorite backbones, with the mass-spectrometry formula list as a prior and "undecided" as an allowed answer.

## Tools

ppafm, RDKit, MACE-MP-0, PyTorch, scikit-learn. Literature grounding through Valency MCP Bond (36 papers, 39 logged calls, mapped to 13 evaluation changes) and a further verified reading list of about 55 papers.
