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
- **Consequence found in this session.** A classifier that is given one frame without its height loses most of its power (section 6.3). Real pipelines must use the frames in order with their known *differences* in height.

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
- **Reading.** The whole-image score cannot see side-group-sized differences, with or without relaxation. Relaxation is not refuted; it has not yet been given a fair test.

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
- The H2Pc tautomer must be checked.
- The halogen positions of TOAT-Cl-2Br are inferred, not confirmed.
- Some published side-group drawings are placeholders ("H, CH3, OH or NH2"), so they cannot be used as exact labels.

### 5.10 Practical obstacles

- The simulator (ppafm) ran natively only on Linux; the full dataset is 45.8 GiB, so most teammates worked from compact site packs and cached features.
- GPU access (an RTX 5080 at TUM) came late in the week.
- Six people in different time zones worked on separate branches that were never merged; a "who has what" table was written to keep track.
- Literature tools: Valency needs a personal token, so only one teammate could run it.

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

Figure: `figures/fig3_height_value.png`.

| Input | Test cores |
|---|---|
| All 16 heights | 94.9 % |
| Closest plane only | 80.5 % |
| One frame, height and Hz scale unknown, closest plane | 76.9 % |
| Same, frame 0.6 Å higher | 50.7 % |
| Same, frame 1.5 Å higher | 31.7 % |
| Same, all frames averaged without knowing their heights | 50.8 % |

- The stack adds about 14 points over the best single frame.
- Frames more than about 0.6 Å above the closest one carry little chemistry, and averaging them in blindly does harm.
- Each group has its own Δf(z) curve relative to a bare site (`figures/fig4_height_fingerprint.png`): close to the molecule the repulsion orders the groups by how far they protrude (ethyl +4.0 Hz, COOH +3.1, CH3 +2.9, CHO +2.4, NH2 +2.2, OH +1.2, OCH3 +1.1); farther away the attraction orders them by size.

### 6.4 A model shaped for real stacks

*In progress at the time of this commit: a model that takes the frames in order with their known relative heights. Results follow in the next commit.*

### 6.5 First test on real frames

*In progress at the time of this commit: the classifier applied to real H2Pc and PTCDA frames, where every peripheral site must be called H. Results follow in the next commit.*

### 6.6 Limits of the new result

- Simulation only for the headline numbers: same simulator and tip model for training and test.
- The site and its outward direction are given; a real pipeline takes them from the fitted backbone.
- Eight classes only. A real site may hold a carbonyl, a halogen or nothing the model knows; there is no "none of these" output yet.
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
- A side-group classifier that reaches 94.9 % on unseen cores in simulation, with calibrated abstention.
- An evaluation that says "undecided" when it should.

**Cannot claim**
- The structure of any unknown meteorite molecule.
- Side-group identification on real scans.
- That relaxation helps, or that it does not.

## 9. Next steps

1. Validate the site classifier on the twelve coal-tar-pitch molecules with known side groups, then apply it to the R sites of the seven published backbones.
2. Repair the fits that end at the search-window edge; judge relaxation with the local score.
3. Add the absolute-fit floor and report candidate sets with "undecided".
4. Use the mass-spectrometry formula list of the meteorite as a prior.
5. On the GPU: retrain with carbonyl, ether, halogen and "none of these"; wider tip settings; real noise; conformer ensembles on the slab; electrostatics for the shortlist.

## 10. Where things are

| Item | Location |
|---|---|
| Simulator, datasets, site patches | branch `main`, releases `afm-site-v2`, `afm-sf-232-236`, `afm-mixed-237-241` |
| ResolveFusion | branch `feature/resolvefusion-ai` |
| Experimental V4 stacks | branch `feature/experimental-preprocessing-v4` |
| Real-data validation, compare, edge sites | branch `peter/edge-sites` |
| Relaxation and scoring | branch `julius/structural-relaxation` |
| Confidence and evaluation | branch `amit/confidence-calibration` |
| Valency literature | branch `amit/valency-bond` |
| Research handoff, ResolveSites | branch `research-handoff-v3` |
| Site classifier, figures, this summary | folder `sidegroup_classifier/` on the new branch |
