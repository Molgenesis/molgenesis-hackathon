# MolGenesis: full project summary

**Challenge 1.4, Machine Learning for Microscopy Hackathon (December 2026).** Molecular structure determination by high-resolution scanning probe microscopy. Challenge owners: Eric Altman (Yale) and Percy Zahl (Brookhaven National Laboratory).

This document is the long version: the problem, everything the team built, every difficulty we hit, the numbers, and what remains. It is written so that slides can be made from it section by section. Each number names the file it comes from. Figures are in `figures/`.

Team: Ghazal Besharaty, Samuel Sánchez Molina, Peter Daka, Julius, Amit Shenoy, Gizi. Repository: `github.com/Molgenesis/molgenesis-hackathon` (12 branches, 73 commits between 14 and 17 December).

---

## 1. The problem in one slide

A microscope with a single carbon monoxide molecule on its tip can image one molecule on a metal surface so sharply that its carbon rings are visible. The measured quantity is the frequency shift Δf of the vibrating sensor, recorded as an image at several tip heights.

The challenge: from these images, decide **which atoms are present and how they are connected**, for molecules extracted from a meteorite (Frye-Jones et al., Planetary Science Journal 2026, doi 10.3847/PSJ/ae9a8d). The flat aromatic core is usually easy to see. The **small side groups** attached to it (methyl, ethyl, hydroxyl, amine, carboxyl and others) are not, because they are small and often stick out of the molecular plane. The published structures still contain "unclear R groups". The organisers ask for four things:

1. a workflow from data to structure;
2. candidate structures with atoms and bonds;
3. special attention to the out-of-plane side groups;
4. a statistical confidence for each proposal.

## 2. Our approach in one slide

We do not try to read atoms directly from an image. We **propose candidate molecules, simulate what the microscope would see for each, and keep the candidates that explain the measurement**, with a confidence that is tested on molecules whose answer is known.

| Step | What happens | Built by |
|---|---|---|
| 1 | Load the raw scans, remove background, register frames taken at different heights | Ghazal, Julius, Peter |
| 2 | Simulate candidate molecules with the probe-particle model (ppafm, CO tip) | Samuel |
| 3 | Fit each simulation to the measurement: rotation, mirror, shift, gain, offset, tip height | Peter, Ghazal |
| 4 | Identify the core (which ring system) | Ghazal, Peter, Amit |
| 5 | Identify each side group, locally, at its own site | Samuel (data), Ghazal (models), this session |
| 6 | Apply chemistry: valence, formula, plausible conformers on the surface | Julius, Ghazal |
| 7 | Show the difference map: where the best candidate still fails | Peter |
| 8 | Decide or abstain, with a calibrated confidence | Amit |

The step numbers follow the team's main plan as it is referred to in the team chat.

## 3. What we built

### 3.1 Experimental data pipeline (steps 1 and 7)

- **Raw data.** Brookhaven scans as NetCDF files (Δf, tunnelling current, topography) and as exported pictures. Thirteen unknown meteorite fields (00 to 11 and 02b) plus known molecules: PTCDA, H2Pc, TOAT, TOAT-Cl-2Br and twelve coal-tar-pitch molecules with known structures.
- **V4 registered stacks** (`data/processed/experimental_v4`). Of 89 early meteorite frames, 52 passed screening and 42 were kept in eight registered runs (for example run `01a_611` with 17 frames, `07a_824` with 5). Background plane fitted on the border with robust clipping; frames registered by FFT correlation on band-passed images; every exclusion recorded with its reason.
- **Loaders and alignment** (`src/molgenesis/preprocessing`): picture loader that paints over the red text stamped on exported images, drift correction between heights, per-frame noise estimate from the empty background, and edge-site brightness tracked through the height stack.
- **Compare** (`src/molgenesis/validation/compare.py`): fits a simulated image to a measured one and returns the correlation, the noise-normalised misfit and the **residual image**, which is the difference map of step 7. The tip height is always fitted, never read from the instrument.

### 3.2 Simulation and synthetic data (step 2)

- A generator from SMILES string to adsorbed 3D molecule to simulated Δf stack (RDKit geometry, MMFF94 charges, flexible CO tip in ppafm, 16 heights 0.1 Å apart, 128 × 128 pixels).
- **Designed datasets**, where one thing changes at a time: a 20-stack pilot; batches 001 to 003 (100 stacks each); and the **matched side-group series**, batches 004 to 231: **22,800 stacks, 8,391 molecular graphs, 26 cores, 45.8 GiB**. In each panel one site on a core receives each of eight groups in turn (H, CH3, ethyl, OH, NH2, CHO, COOH, OCH3) while pose, tip and neighbours stay fixed. Extra scans vary tip stiffness, amplitude, rotamer and tilt.
- Later releases add sulfur and fluorine groups (batches 232 to 236) and mixed elements (237 to 241), giving **23,800 stacks over eight elements**.
- A fixed split by core, so that no test molecule shares a ring system with training.

### 3.3 ResolveFusion: which molecule is it? (steps 3 and 4)

- A library of **192 candidate molecules** on 21 cores, each simulated at several heights and amplitudes.
- For each measured scan every candidate is tried at 36 rotations, 25 shifts and 5 heights; the score mixes a broad and a detailed image correlation; scans of the same molecule are fused.
- Seven scoring variants were compared. The simplest physical one ("Independent") won.
- **Result on simulated queries: 134 of 162 top-1 (82.7 %), 162 of 162 top-5** (`fusion_results/benchmark.csv`). Amit's larger benchmark (384 stacks): 86 % top-1; **core correct 98.7 %**, side-group type given the core 86.8 %.

### 3.4 Real-data validation (Peter, `peter/real_validation`)

Thirty real frames of TOAT and TOAT-Cl-2Br plus H2Pc and PTCDA maps, scored against competing candidates:

| Test | Result |
|---|---|
| Halogen: TOAT vs TOAT-Cl-2Br | Correct on **30 of 30** frames; 22 decided with a clear margin, all 22 right |
| Pose: tilted 2.5° vs flat | r 0.66 vs 0.86; on the closest frames **0.38 vs 0.84** |
| Bridge chemistry: C=O vs ether O | 16 of 30, which is chance; r differs by 0.008 |
| Known molecules among 14 candidates | True molecule ranks first whenever anything fits (r 0.72 to 0.82), but a side-group variant ties within 0.05 |

### 3.5 Surface relaxation (Julius, `julius/structural_relaxation`)

- Candidate lists: 16 known controls, 98 decoys (deliberate near-misses), and the meteorite candidates built from seven published backbones with every R-group combination.
- Three geometries per candidate: force field (MMFF), machine-learned potential in the gas phase (MACE-MP-0 with dispersion), and the same potential **on a four-layer metal slab** (Cu, Ag or Au).
- A scorer that fits rotation, shift and height jointly over all heights and also reports a local score at each R site.
- **Added on the last evening (`julius/side_group_classifier`):** a patch classifier trained on the team's 384 AI3D stacks and, as its usable result, a **binary detector "is anything other than H attached here?"**. ROC AUC 0.91 on held-out simulated molecules and **0.77 (95 % interval 0.57 to 0.94) on 275 labelled sites of the 16 real control molecules**. This is the labelled real-site table that section 6.6 builds on.
- **Re-scoring (`rescore.md`):** with the three closest frames only, surface minus gas is +0.006 (interval −0.013 to +0.024, better on 9 of 15); with all frames +0.0001.

### 3.6 Confidence and evaluation (Amit, `amit/confidence-calibration`)

- Accuracy with intervals by difficulty band and under six different train/test splits.
- Probability calibration, conformal candidate sets, tests with the true answer removed from the library.
- A noise floor for our own geometry models, a half-scan reproducibility test, and a stand-in test with 56 molecules outside the library.
- Real-scan recalibration on the known controls.

### 3.7 ResolveSites and the handoff (Ghazal)

- A local classifier for a known attachment site, first trained on the sulfur and fluorine release: 44 of 80 (55 %) top-1 and 70 of 80 top-3 on an unseen core.
- Two diagnostics that turned out to be decisive (section 5.3), a formula audit, and a research handoff with a 29-paper register.

### 3.8 Literature

- Amit's Valency pass: 36 papers through 39 logged calls, mapped to 13 evaluation changes (6 carried out).
- The handoff register: 29 papers.
- This session: about 55 papers by web search on side-group physics, height fingerprints, simulation gap, adsorption geometry, meteorite AFM and confidence (`literature_websearch.md`), each marked with how it was verified. A second Valency pass is scripted but not run (no token on the machine used).

## 4. Headline results

| Question | Answer | Evidence |
|---|---|---|
| Can we shortlist the molecule from a library? | Yes in simulation: 82.7 % top-1, 100 % top-5 | 162 simulated queries |
| Can we identify the core? | Yes: 98.7 % in simulation; controls 3 of 3 on real scans after fixing one model | Amit sections 10 to 12 |
| Can we see a halogen? | Yes on real data: 30 of 30 frames | Peter |
| Can we identify a small side group in simulation? | **Yes, new: 94.9 % on unseen cores, 90.4 % on the challenge cores** | this session, section 6 |
| Does the simulation-trained site classifier behave on real frames? | **Partly:** on real H2Pc, 87 % of bare sites are called H in close frames and 59 of 59 confident calls are right; it fails more than 0.3 Å higher | section 6.5 |
| Can we tell on real scans **whether** a site carries a side group? | **Yes, under two stated conditions, new:** ROC AUC 0.95 to 1.00 on 149 real sites where the pose fits (r ≥ 0.5) and the tip was at its nominal height; 91 of 91 confident calls right. Without the conditions: 0.71 to 0.84. Near chance where the tip was not at height | section 6.6, `figures/fig7_real_controls.png` |
| Can we tell on real scans **which** group it is? | **No.** 1 of 10 substituted sites named correctly by the ten-class model; no methyl site could be tested at all | section 6.6 |
| Does knowing the elements in the sample help? | **Yes on real scans, new:** AUC 0.71 → 0.84; bare sites called H 46 % → 70 % | section 6.7 |
| Can we identify a small side group on real scans with whole-image matching? | **No.** Chance level for C=O vs ether; truth beats decoys in 6 of 10 | Peter; Julius's scores |
| Does surface relaxation improve the match? | Not measurably with a whole-image score: +0.0001 on 15 molecules | Julius's scores, analysed this session |
| Can we give an honest confidence? | For the core yes. For side groups on real scans not yet | Amit section 15 |
| Is any unknown meteorite field solved? | No. Best statements: field 07 "perylene-like core", field 02 "linear acene of four to six rings" | Amit sections 12 and 13 |

## 5. The challenges we faced

This is the part most useful for a presentation: each item is a problem, how we noticed it, and what we did.

### 5.1 The data did not arrive as clean stacks

- **Problem.** Scans came as raw NetCDF files and as exported pictures with a logarithmic colour scale and red text stamped on them. Frames at different heights drift sideways. Pixel sizes differ between sessions (0.100 Å for TOAT, 0.137 Å for the meteorite fields). Many fields have only 1 to 10 usable frames. One current channel is stored in volts, the others in nanoamperes.
- **What we did.** Wrote loaders for both formats, a text-removal step, robust background removal, registration with a recorded quality score, and an audit file listing every excluded frame and why (37 of 89 held back).
- **What it cost.** Two different file layouts and two data-loader classes with different normalisation now exist in different branches. Anyone joining them must check which one they have.

### 5.2 The tip height is not known

- **Problem.** The instrument's height value is not an absolute distance: piezo creep, drift and the unknown adsorption height all enter. Gizi raised this early.
- **What we did.** Height is a fitted parameter per stack everywhere (`compare()`, ResolveFusion, Julius's scorer). On real TOAT-Cl-2Br the fitted height rises steadily through the stack (index 3 to 15 over scans 411 to 434), which is the behaviour expected if the fit is meaningful.
- **Consequence found in this session.** The differences in height between frames are measured even though the absolute height is not. A classifier that reads the frames together, in order, on a relative height grid loses only about 4 points against the ideal case; one that reads a single frame loses about 20 (section 6.4).

### 5.3 Side groups: three separate causes of failure

**Cause A: the score looks at the whole image.** A side group covers a few percent of the pixels. Swapping one side group changes the whole-image correlation by about 0.01. Two models of the *same* molecule built with different force fields differ by 0.006 (median) and up to 0.022. The signal we want is smaller than the noise of our own models.

**Cause B: the reference shape of the side group was missing.** In the first site test, COOH was never recognised (0 of 24), ethyl 9 of 24, NH2 12 of 24. When both ±45° orientations of each group were put in the gallery, the same test gave **142 of 144**, COOH 24 of 24 (`experiments/site_ablation.csv`). The information was in the images; the candidate geometry was wrong.

**Cause C: the first site classifier learned from the wrong data.** The 55 % model was trained on 240 scans of sulfur and fluorine groups. It never saw OH, NH2, ethyl or COOH. The large dataset with the right groups had only been tried with a tree-based baseline (85.6 % on unseen cores).

### 5.4 One wrong 3D model can sink a control

- **Problem.** H2Pc, a known molecule, ranked 9th on real scans.
- **Cause.** The force-field model of H2Pc was buckled by 1.52 Å; the real molecule lies flat on the metal.
- **Fix.** With a flat model H2Pc ranks first on both real data sets, so controls went from 1 of 3 to 3 of 3. But flattening 61 other models changed the top candidate in 10 of 13 unknown fields, while the simulated benchmark did not move (84.9 % vs 85.9 %).
- **Lesson.** A simulated benchmark cannot detect a wrong geometry model. Only real controls can.

### 5.5 Pose errors look like chemistry

- A tilt of 2.5° lowered the match from r = 0.84 to 0.38 on the closest frames. A candidate simulated in a slightly wrong pose loses to a wrong molecule in the right pose.
- In Peter's tests a wrongly posed candidate won with 100 % stated confidence. A margin rule alone is not enough; an absolute floor is needed (correct real matches gave r 0.72 to 0.97, nothing below about 0.4 fits).

### 5.6 Surface relaxation: expensive and, so far, invisible

- **Expectation.** Molecules bend toward the surface and side groups tilt, so a relaxed geometry should match better.
- **Measured (this session, from Julius's 960 committed scores).** Mean r of the true structure: gas 0.712, force field 0.717, surface 0.712. Surface is better on 7 of 15 molecules. See `figures/fig5_relaxation_real_controls.png`.
- **But.** The same scores show the true structure ranks first among its decoys in only 6 of 10 cases (gas), 4 of 10 (surface), with median margins of ±0.005. And 52 % of the fits ended at the edge of the search window.
- **Julius's own re-scoring on the last evening** agrees: +0.0001 with all frames; +0.006 with the three closest frames (interval −0.013 to +0.024).
- **Reading.** The whole-image score cannot see side-group-sized differences, with or without relaxation. Relaxation is not refuted; it has not yet been given a fair test.
- **A hint that geometry does matter, locally (section 6.6):** on real bare sites, the further the hydrogen sits out of the ring plane in the model geometry, the more often it is mistaken for a side group (called H in 80 %, 69 % and 42 % of sites for less than 0.15 Å, 0.15 to 0.5 Å and more than 0.5 Å). This is the challenge owner's point that the method is extremely sensitive to height.

### 5.7 Confidence that survives contact with real data

- **In simulation** the confidence is well behaved: a stated 90 % or more is right 89 times in 90.
- **On real scans** the same scale states 97 % and is right 67 %. Real scores are spread about 7 times wider than simulated ones.
- **Missing answers.** When the true molecule is removed from the library, the score gap barely notices (AUROC 0.65). 89 % of conformal sets are still a single candidate.
- **Reproducible is not correct.** Two halves of the H2Pc repeat scans agreed with each other on a wrong molecule.
- **The library is biased.** Our library leans toward molecules that are convenient for AFM. Pentacene and tetracene have no literature co-mentions with meteorites; pyrene and naphthalene have many. A pentacene "hit" is probably a stand-in for another linear molecule.
- **Result.** We report what can be defended: no unknown field has a structure we can put a number on.

### 5.8 Learned rankers did not beat the physics

- A contrastive image embedding and a trained pairwise ranker were built. On every one of six splits the trained ranker (77 to 79 %) was below the untrained physical score (86 %).
- Direct backbone extraction from images (Julius, second branch) was mostly unsuccessful.
- Lesson: with a shared simulator and a small library, more model capacity at the ranking stage adds nothing. The gain is in what is compared (local, per height) rather than in how scores are combined.

### 5.9 Reference chemistry had to be corrected

- TOAT has carbonyl bridges, not ether bridges; early simulations used the ether form.
- **H2Pc was drawn as the wrong tautomer (found on the last evening, after the challenge owner remarked that our phthalocyanine looked wrong).** The structure in `structures/controls.csv` has the two inner hydrogens on *neighbouring* rings (4 bonds apart); in the stable form they sit on *opposite* rings (8 bonds apart). Same formula, C32H18N8. Corrected SMILES: `c1ccc2c(c1)c1nc2nc2[nH]c(nc3nc(nc4[nH]c(n1)c1ccccc41)c1ccccc31)c1ccccc21`. H2Pc also has the lowest pose fit of the flat controls (r 0.34). The effect on the image is not measured: the simulator does not run on the laptop used.
- The halogen positions of TOAT-Cl-2Br are inferred, not confirmed.
- Some published side-group drawings are placeholders ("H, CH3, OH or NH2"), so they cannot be used as exact labels.

### 5.10 Practical obstacles

- The simulator (ppafm) ran natively only on Linux; the full dataset is 45.8 GiB, so most teammates worked from compact site packs and cached features.
- GPU access (an RTX 5080 at TUM) came late in the week.
- Six people in different time zones worked on separate branches that were never merged; a "who has what" table was written to keep track.
- Literature tools: Valency needs a personal token, so only one teammate could run it.

### 5.11 A frame is not always one height

- **What we assumed.** One frame = one tip height. The noise in the image tells which part of the array was scanned.
- **What the raw files show (found on the last evening, from the tip-height channel that Brookhaven added).** Many frames were re-scanned in a smaller rectangle. The rest of the array keeps old data from earlier scans **at other heights**. The tip-height channel marks the fresh rectangle exactly: there, and only there, Z equals the setpoint.
- **Why it matters.** Our noise-based window includes old pixels in 31 of 118 control frames and in 11 of the 41 meteorite frames in our stacks (scans 651, 654, 684 to 686, 804, 805, 824 to 827). Another 31 control frames show a height change inside the rectangle.
- **Measured consequence.** On real labelled sites whose surroundings were not at the nominal height, every classifier is at chance (AUC 0.42 to 0.59) and only 12 % of bare sites are called H.
- **Fix, done.** `topo_qc.py` lists every frame; `real_zmask.py` gives the per-pixel mask in the geometry of the registered stack; `gated_sites.py` refuses to answer where less than 98 % of a patch was at height. Table: `results/topo_qc_controls.csv`, `results/topo_qc_meteorite.csv`.
- **Clean meteorite frames:** 611 to 627, 648 to 650, 658 to 664, 679, 680, 828.

## 6. New in the final session: side groups solved in simulation

### 6.1 The classifier

- **Data.** 218 of the 228 site packs of release `afm-site-v2` (10 were not downloadable): 21,724 patches of 28 × 28 pixels at 16 heights around a known attachment site, noisy version, eight groups.
- **Split.** By core, as fixed in the release: 13,124 training, 4,200 validation, 4,100 test, 300 challenge.
- **Model.** A six-layer convolutional network with the 16 heights as input channels. Four minutes of training on a laptop.

| Held-out set (base scans) | n | Tree baseline | **CNN, 16 heights** | Top-2 |
|---|---|---|---|---|
| Validation cores (pyrene, fluoranthene) | 3,360 | 91.3 % | 97.8 % | 99.2 % |
| Test cores (pentacene, diazapyrene, quinacridone) | 3,280 | 85.6 % | **94.9 %** | 98.5 % |
| Challenge cores (TOAT, H2Pc, PTCDA) | 240 | 77.7 % | **90.4 %** | 97.1 % |

Figure: `figures/fig1_accuracy.png`. Per group on test cores: H 99 %, COOH 98 %, ethyl 96 %, CH3 95 %, OH 94 %, OCH3 94 %, CHO 93 %, NH2 91 %. Confusion matrix: `figures/fig2_confusion.png`.

Where it still fails:
- **NH2 vs OH.** On the challenge cores NH2 is 60 %, and 12 of the 20 errors are NH2 read as OH. Physically these two differ by 0.53 Hz over the stack, half of any other pair.
- **Recessed sites.** Sites tilted more than 0.8 Å below the core: 89.5 %; others 97.5 to 98.8 %. NH2 on a recessed site: 70 %.

### 6.2 Confidence for the side group

| Check | Test cores | Challenge cores |
|---|---|---|
| Calibration error after temperature scaling | 1.2 % | 8.0 % |
| Answer only when confidence ≥ 0.9 | 89 % answered, 99.2 % right | 85 % answered, 96.6 % right |
| Conformal set, 98 % target | 95.9 % coverage | 90.7 % coverage |
| Coarse class (H, alkyl, OH/NH2/OCH3, CHO/COOH) | 98.6 % | 97.3 % |

Calibrated on new cores of the same kind; over-confident on the three challenge cores; the conformal guarantee does not carry over when the core changes. So calibration must be repeated on the target data.

### 6.3 What the height stack is worth

- With ideal input (height and Hz scale known), the closest plane alone gives 80.5 % and all 16 heights give 94.9 %: **the stack adds about 14 points**.
- Each group has its own Δf(z) curve relative to a bare site (`figures/fig4_height_fingerprint.png`): close to the molecule the repulsion orders the groups by how far they protrude (ethyl +4.0 Hz, COOH +3.1, CH3 +2.9, CHO +2.4, NH2 +2.2, OH +1.2, OCH3 +1.1); farther away the attraction orders them by size.
- The difference between two groups is largest at the closest plane in 86 to 95 % of matched pairs.

### 6.4 A model shaped for real stacks

A real stack differs from the ideal input in four ways: the absolute tip height is unknown, the Hz scale differs from the simulation, there are only a few frames, and the frames are blurred, tilted and noisy.

**First attempt, and why it failed.** A model that classifies one frame at a time, with the frames then averaged, reached 76.9 % from the closest frame but only 50.8 % after averaging all frames: frames far from the molecule gave confident wrong votes. A second attempt that received all frames jointly worked for five frames (82 %) but collapsed to chance for one or sixteen frames, because every training batch had used a single frame layout and the network's normalisation layers only matched that layout.

**What worked.** The frames go in together, in order, on a grid of *relative* height (the differences between frames are measured; only the absolute offset is not), with one normalisation for the whole stack so that the relative brightness between heights is kept. Each training example draws its own number of frames, spacing and height offset, plus blur, a background slope per frame, offset errors and noise.

Figure: `figures/fig3_height_value.png`. Accuracy on simulated test cores (`results/rel2.json`):

| What the model is given | Test cores | Challenge cores | If it answers only above 0.9 confidence (test cores) |
|---|---|---|---|
| 16 frames | 90.7 % | 83.3 % | 62 % answered, 99.7 % right |
| 6 frames, 0.3 Å apart | 88.5 % | 82.1 % | 57 % answered, 99.7 % right |
| 5 frames, 0.2 Å apart, starting 0.3 Å above the closest plane | 86.6 % | 78.8 % | 58 % answered, 99.5 % right |
| 5 frames, starting 0.6 Å above | 83.4 % | 81.2 % | 54 % answered, 99.3 % right |
| 3 frames, 0.2 Å apart | 85.4 % | 81.2 % | 46 % answered, 99.1 % right |
| 1 frame (closest plane) | 73.5 % | 67.9 % | 19 % answered, 97.0 % right |
| 1 frame, 0.8 Å above | 70.5 % | 68.8 % | 14 % answered, 97.5 % right |
| 4 frames, all at least 1.0 Å above the closest plane | 71.6 % | 69.2 % | 32 % answered, 96.1 % right |

- Not knowing the absolute height and scale, with realistic degradations, costs about 4 points on a full stack (94.9 % to 90.7 %).
- Three to five frames already give 83 to 87 %. One frame gives about 70 to 78 %.
- Far frames are weaker but not useless: four frames that all lie 1 Å or more above the closest plane still give 72 %.
- The model knows when it does not know: above 0.9 confidence it is right more than 99 % of the time with three or more frames.

### 6.5 First test on real frames

**Question.** Does a classifier trained only on simulation behave sensibly on real frames? The only real molecules with raw multi-height data on the machine used were H2Pc and PTCDA. Neither has a side group, so this is a **negative control**: every peripheral C-H site must be called "H". A model that hallucinates side groups on real data fails this test.

**Chain.** Flat backbone coordinates, registered to the simulated reference stack; the simulated stack fitted to each real frame (rotation, shift, height, gain, offset); backbone atoms mapped into the real frame; one 28 × 28 patch per C-H site; classifier. Nothing in the chain uses a side-group hypothesis. On the simulated references themselves the chain calls 16 of 16 (H2Pc) and 8 of 8 (PTCDA) sites H. Frames with fit r below 0.5 are not scored; sites whose patch lies less than 90 % inside the image are left out.

**Real H2Pc, height series 110 to 124, one frame at a time** (figure `figures/fig6_real_h2pc_controls.png`, numbers from `results/real_sites.csv`, real-stack model on single frames):

| Height of the frame above the closest frame | Sites called H |
|---|---|
| 0.0 to 0.3 Å (7 frames) | **91 of 105 (87 %)** |
| 0.4 to 0.9 Å (7 frames) | 36 of 96 (38 %) |

| Other real tests | Result |
|---|---|
| Independent H2Pc series, scans 82 to 85, one frame at a time | 38 of 39 called H |
| Confident calls (probability ≥ 0.9), all H2Pc frames | 59 calls, **59 are H** (single-frame model: 66 calls, 65 are H) |
| Real-stack model on the 4 closest frames together (115 to 118) | 15 of 15 called H, 9 of them above 0.9 |
| Real-stack model on the approach frames (110 to 115) | 5 of 5 called H |
| Real-stack model on all 10 retract frames (115 to 124) | 7 of 13 called H: the far frames spoil the stack |
| PTCDA, a single mid-height frame | 6 of 8 called H, one above 0.9 |

**What this shows.**
- In close frames the simulation-trained classifier transfers: it recognises real bare sites at about the rate it does in simulation, and its confident calls are right.
- More than about 0.3 Å above the closest frame it fails on real data, although in simulation it still works there (70 % from a single frame 0.8 Å up). **The simulation-to-experiment gap grows with height.** A likely cause is the long-range background of the metal surface and tip body, which our simulation leaves out. Practical rule: use only the frames within about 0.3 Å of the closest one.
- Example image with fitted backbone, site boxes and calls: `figures/real_sites_controls.png`.

**What this does not show.**
- It is a negative control only. "H" is the easiest class. Sites with a known side group were scored afterwards, on other molecules: section 6.6.
- One molecule in essentially one session; frames of a series are not independent.
- An unresolved disagreement: this fit accepts H2Pc scans 82 to 85 (r 0.67 to 0.79) and rejects 91 and 95 (r 0.34 and 0.40); Peter's fit found the opposite. The two fits use different masks and code and must be reconciled.

**Unknown fields, as leads only.** With pentacene as a stand-in core for field 02 (fit r 0.85 to 0.88 on six close scans), 11 of 14 sites are called H in nearly every close frame. Three sites on the two end rings (sites 1, 2 and 11) are called OH or NH2 in 6 or 7 of 7 close frames. This is exactly what a wrong acene length would also produce, and the multi-frame model disagrees with the single-frame calls there, so we draw no conclusion. Field 07 has only three close frames.


### 6.6 Positive control: 275 labelled sites on 16 real molecules

**What was missing.** Section 6.5 tested only bare sites of one molecule. The missing test was a set of real sites with known labels, including substituted ones.

**How it became possible on the last evening.** Julius pushed a table of 275 real sites with labels: every ring atom with one outside neighbour, on the 16 control molecules, placed with his pose fits. 255 are bare C-H, 20 carry a group (10 C=O, 7 CH3, 3 halogen). Brookhaven published the raw scans with the tip-height channel. We ran our classifiers on exactly his sites (`code/real_controls.py`), so the numbers compare row by row. All models are trained on simulation only. The question scored is the one his detector asks: **bare site or substituted site?** (ROC AUC; 0.5 is chance; intervals resample whole molecules.)

| Real sites | Julius's binary detector | Our eight-class model | + element prior | Ten-class union model + prior |
|---|---|---|---|---|
| All 275 | 0.77 (0.57 to 0.94) | 0.71 (0.56 to 0.82) | 0.84 (0.69 to 0.94) | 0.84 (0.58 to 1.00) |
| Pose fits, r ≥ 0.5 (165) | 0.96 | 0.81 | 0.95 | |
| Pose does not fit, r < 0.5 (110) | 0.54 | 0.56 | 0.65 | |
| Tip at nominal height around the site (192) | 0.87 | 0.78 | 0.92 | |
| Tip **not** at height around the site (83) | 0.46 | 0.59 | 0.54 | 0.42 |
| **Pose fits and tip at height (149 sites, 10 substituted, 11 molecules)** | **0.96** (0.92 to 0.98) | 0.83 | **0.95** (0.92 to 0.98) | **1.00** (0.99 to 1.00) |

Figure: `figures/fig7_real_controls.png`. Numbers: `results/real_controls.json`, `results/real_controls_union.json`, per site in `results/real_controls_sites.csv`.

**What this shows.**
- **Two independent detectors, trained on different simulated data by different people, agree.** Without conditions both are mediocre on real sites (0.71 to 0.77, wide intervals). The difference between them is not significant (−0.06, interval −0.20 to +0.15).
- **The errors are not the classifier's.** They sit where the input is wrong: where the pose fit is poor (the patch is cut at the wrong place) and where the pixels were not recorded at the frame's height (section 5.11). Remove those and both reach 0.95 or better.
- **Confident answers are right.** In the gated set the union model with the element prior answers 91 of 149 sites at confidence 0.9 or more, and all 91 are right about bare versus substituted. Bare sites called H: 131 of 139 (94 %).
- **Both gates use nothing about the answer.** The pose limit (0.5) was fixed in section 6.5 before this test; the height mask comes from the raw file.

**What this does not show.**
- **The type of the group is still wrong on real sites.** Of the 10 substituted sites that pass the gates (7 C=O, 3 halogen), the ten-class model names one correctly. C=O is called OH or OCH3; halogens are called NH2, CH3 or ethyl. Julius's six-class model names the 3 halogens and 5 of 10 C=O.
- **No methyl site could be tested.** All 7 real CH3 sites are on two large molecules (PP-TI108, PP-TI160) whose poses do not fit (r 0.37 and 0.45), and 6 of the 7 were not at height. Methyl and amino are exactly the groups the meteorite question needs.
- Ten substituted sites on two molecules (PTCDA and TOAT-Cl-2Br) pass the gates. The intervals are narrow because the classes separate completely there, not because the sample is large.
- **Out-of-plane hydrogens look like side groups.** Bare sites called H (eight-class model with prior): 80 % when the hydrogen lies within 0.15 Å of the ring plane in the model geometry, 69 % for 0.15 to 0.5 Å, 42 % above 0.5 Å. Our training set contains almost only flat cores.

### 6.7 Three changes taken from the challenge owner's notes

Percy Zahl answered the team's questions on the last day. Three of his points became code and numbers the same evening.

1. **The atom types in each sample are known well from mass spectrometry.** → **Element prior** (`gated_sites.element_prior`): classes that need an element the sample does not contain are removed and the rest renormalised. A pure hydrocarbon sample leaves H, CH3 and ethyl. On the 275 real sites: AUC 0.71 → 0.84, bare sites called H 46 % → 70 %, wrong "oxygen group" calls on hydrocarbons gone. In simulation the gain is small except where it matters: challenge cores with nitrogen but no oxygen, 88.3 % → 95.8 % (the NH2 / OH confusion disappears).
2. **The recorded tip height should be flat; where it is not, the height was changed.** → **Height mask** from the raw tip-height channel (section 5.11).
3. **Our phthalocyanine looked wrong to him.** → wrong tautomer in our reference (section 5.9).

Also taken on board, not yet in code: the main difficulty is the correct surface-relaxed 3D structure, to which the method is extremely sensitive; side groups must be compared with known features in a similar local chemical context, which is what a site classifier does; **radical sites (a missing hydrogen) bend down and appear darker**, a class none of our training sets contains; the probe-particle model is weaker for less aromatic molecules than a full density-based simulation. His amplitude range (50 to 70 pm) matches the training variants A50 and A70.

### 6.8 One model for both training sets

- **Why.** Julius's detector cannot name CH3, NH2 or CHO (absent from the AI3D stacks). Ours cannot name a halogen or a carbonyl (absent from the site release).
- **What.** `code/site_cnn_union.py`: one single-frame model with ten classes, trained on the 21,724 site stacks plus his 4,536 AI3D site patches, using only frames within 0.3 Å of the closest one. Both sets contribute bare and oxygen-bearing sites, so the simulator does not give the class away.
- **Simulation.** Unseen cores of the site release: 83.4 % top-1 from one frame (the earlier single-frame model: 76.9 %), bare versus substituted 97.1 %. Held-out AI3D molecules: halogen 15 of 50, C=O 47 of 100. Full class balancing does not help (20 of 50, 55 of 100): there are only 146 halogen and 177 C=O training sites.
- **Real sites.** Best detector we have where the gates pass (AUC 1.00, 94 % of bare sites called H). Wrong on the type (section 6.6).
- **Use.** `code/gated_sites.py` wraps prior, gates and the decision "answer or abstain, and why".

### 6.9 Limits of the new results

- Simulation only for the headline accuracy: same simulator and tip model for training and test. Real-data evidence: the negative control of section 6.5 and the positive control of section 6.6, which supports *detection* of a side group but not its *type*.
- The site and its outward direction are given; a real pipeline takes them from the fitted backbone.
- The eight-class models cannot name a carbonyl or a halogen. The ten-class union model (section 6.8) can, but has only 146 halogen and 177 carbonyl training sites and names them poorly. No model has a class for a radical site (a missing hydrogen, which bends down and looks darker) or a "none of these" output.
- One training run, one random seed. Validation cores were used for epoch choice, temperature and conformal threshold.

## 7. What the literature adds

- **The experts are just as careful.** The Murchison AFM study (Kaiser et al. 2022, 10.1111/maps.13784) assigns side groups only as "tentatively methyl" and notes that a chlorine on a ring could look like a methyl; chlorine was excluded only by mass spectrometry.
- **Local and per-height scoring is established practice.** Per-pixel minimum of Δf(z) (van der Heijden et al. 2016, 10.1021/acsnano.6b03644); adsorption height differences of 3 pm are measurable (Schuler et al. 2013, 10.1103/PhysRevLett.111.106103).
- **A curve at one site is not a lookup table** (Ellner, Pou, Pérez 2019, 10.1021/acsnano.8b08209): it must be compared with simulated candidates. Our classifier does exactly this.
- **Formula as tie-break.** González-Lastre et al. 2024 (10.1186/s13321-024-00921-1): 95.4 % to 97.6 % top-1 in simulation with a formula re-rank, and still only 2 of 4 experimental molecules identified. Our own audit: all 28 wrong top picks had a different formula from the truth.
- **Conformer ensembles.** Järvi, Rinke, Todorović 2020: one small molecule, eight stable adsorbates.
- **Electrostatics for polar groups.** Peng et al. 2018 (Nat. Commun.); Oinonen et al. 2024 (10.1016/j.cpc.2024.109341).
- **Gaps in the literature that our data addresses:** no systematic CO-tip reference exists for carbonyl vs ether vs hydroxyl vs acid; no published fit of probe-particle tip parameters to small-molecule stacks; no AFM-stack-to-SMILES generative model.

## 8. What we can and cannot claim

**Can claim**
- A complete, tested workflow from raw scans to ranked candidates with a difference map.
- Core identification that holds on real controls (3 of 3) and halogen identification on real frames (30 of 30).
- A measured explanation of why side groups fail with whole-image matching, backed by decoy tests on 15 real molecules.
- A side-group classifier that reaches 94.9 % on unseen cores in simulation, with calibrated abstention, and that passes a first negative control on real H2Pc frames (close frames only).
- **Detection of a substituted site on real scans**, shown on 149 labelled real sites by two independent detectors (AUC 0.95 to 1.00), under two conditions that can be checked without knowing the answer: the pose fits and the tip was at height.
- Three concrete data findings: frames that mix heights, the gain from the element list, and a wrong tautomer in a reference.
- An evaluation that says "undecided" when it should.

**Cannot claim**
- The structure of any unknown meteorite molecule.
- The **type** of a side group on real scans: 1 of 10 right. Methyl and amino, the groups the meteorite question needs, have no usable real test site yet.
- That relaxation helps, or that it does not.

## 9. Next steps

1. **Fix the poses of the two methyl-bearing controls** (PP-TI108, PP-TI160): fit only on at-height pixels. This gives the first real test of CH3.
2. **Use the height mask everywhere:** in the stack builder (replace the noise-based window), in the whole-image score and in every site patch. Re-run relaxation scoring on masked pixels.
3. **Correct H2Pc** to the opposite-ring tautomer and re-simulate.
4. **Apply the gated detector to the R sites of the seven published backbones** on the clean meteorite frames (611 to 627, 648 to 650, 658 to 664). Report "substituted / bare / abstain" per site, with the element list of each sample as prior. Do not report a type.
5. **Make the type work on real data.** Train with many more halogen and carbonyl sites, non-planar cores and out-of-plane hydrogens, radical sites, and a "none of these" class; use surface-relaxed geometries for the training simulations.
6. Add the absolute-fit floor and report candidate sets with "undecided".
7. On the GPU: wider tip settings, real noise, conformer ensembles on the slab, electrostatics or a density-based simulation for the shortlist.

## 10. Where things are

| Item | Location |
|---|---|
| Simulator, datasets, site patches | branch `main`, releases `afm-site-v2`, `afm-sf-232-236`, `afm-mixed-237-241` |
| ResolveFusion | branch `feature/resolvefusion-ai` |
| Experimental V4 stacks | branch `feature/experimental-preprocessing-v4` |
| Real-data validation, compare, edge sites | branch `peter/edge-sites` |
| Relaxation, scoring, labelled real sites, binary detector | branch `julius/structural-relaxation` |
| Confidence and evaluation | branch `amit/confidence-calibration` |
| Valency literature | branch `amit/valency-bond` |
| Research handoff, ResolveSites | branch `research-handoff-v3` |
| Site classifier, figures, this summary | folder `sidegroup_classifier/` on the new branch |
