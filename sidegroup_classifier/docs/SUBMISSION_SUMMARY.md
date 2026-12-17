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
5. **Side groups:** a local classifier at each attachment site, with the sample's element list (from mass spectrometry) as a prior and two gates that need no knowledge of the answer: the pose must fit, and the tip must have been at its nominal height (read from the raw tip-height channel).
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
| Value of the height stack | 80.5 % from the closest plane, 94.9 % from 16 heights; with height and Hz scale unknown: 90.7 % (16 frames), 86.6 % (5), 73.5 % (1) |
| Real negative control (H2Pc, every site is a bare C-H) | Frames within 0.3 Å of the closest: 91 of 105 sites called H; 59 of 59 confident calls correct. Higher frames fail (36 of 96) |
| **Real positive control: bare or substituted site?** 275 labelled sites on 16 known molecules, two independently trained detectors | All sites: ROC AUC 0.77 and 0.84. **Where the pose fits (r ≥ 0.5) and the tip was at height (149 sites): 0.96, 0.95 and 1.00 (ten-class model); 91 of 91 confident calls right.** Where the tip was not at height: 0.42 to 0.59 (chance) |
| Element list as a prior, real sites | AUC 0.71 → 0.84; bare sites called H 46 % → 70 % |
| **Which** group, real sites | Fails: 1 of 10 named correctly; no methyl site was testable |
| Unknown meteorite fields | None assigned. Field 07: perylene-like core. Field 02: linear acene of four to six rings |

## What we learned

- **Why side groups fail.** A side-group swap changes the whole-image correlation by about 0.01. Two valid 3D models of the same molecule differ by up to 0.02. No ranking method can recover a signal that is below the model noise; the comparison has to be local and per height.
- **Geometry matters more than the ranker.** A 2.5° tilt lowers the match from r = 0.84 to 0.38. A missing conformer took COOH from 24 of 24 to 0 of 24. A learned ranker never beat the plain physical score.
- **Simulated benchmarks cannot detect a wrong model.** Flattening 61 library models changed the top candidate in 10 of 13 unknown fields while the simulated accuracy stayed the same. Only real controls catch this.
- **Confidence must be measured on real data.** Simulated calibration states 97 % and is right 67 % on real scans. We therefore report "undecided" for every unknown field.
- **A frame is not always one height.** Many frames are re-scanned in a smaller rectangle and keep old pixels from other heights outside it. The tip-height channel marks the valid rectangle exactly; our noise-based window was wrong in 31 of 118 control frames and 11 of 41 meteorite frames. On sites outside the valid area every classifier is at chance. This, and poor poses, explain most real-data errors, not the classifier.
- **Out-of-plane hydrogens look like side groups.** Real bare sites are called H in 80 % of cases when the hydrogen lies in the ring plane and in 42 % when it is more than 0.5 Å out of it.

## Limits

The 94.9 % is simulation only, with the site given and one tip model. On real scans we can show **that** a site is substituted, not **which** group it carries: the ten substituted sites that pass the gates are C=O and halogen on two molecules (PTCDA, TOAT-Cl-2Br), and the type is wrong on nine. The seven real methyl sites lie on two molecules whose poses do not fit, so methyl and amino, the groups the meteorite question needs, are untested on real data. The simulation-to-experiment gap grows with tip height. One reference (H2Pc) was drawn as the wrong tautomer; corrected, not yet re-simulated.

## Next

Refit the two methyl-bearing controls on valid pixels only; use the height mask in every score; apply the gated detector to the R sites of the seven published meteorite backbones on the clean frames and report "substituted, bare or undecided"; retrain for the type with non-planar cores, radicals and many more halogen and carbonyl examples.

## Tools

ppafm, RDKit, MACE-MP-0, PyTorch, scikit-learn. Literature grounding through Valency MCP Bond (36 papers, 39 logged calls, mapped to 13 evaluation changes) and a further verified reading list of about 55 papers.
