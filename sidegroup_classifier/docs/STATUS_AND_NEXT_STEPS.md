# MolGenesis: where we are and what to do next

Written 17 Dec 2026 (evening, Europe) after reading every branch of the repository, the research handoff and the team messages. Everything marked **NEW** was produced in this session on a laptop CPU. **Updated late on 17 Dec** after Julius's push, Percy Zahl's notes and the raw Brookhaven files: items 5 to 8 of the short version, the section "Positive control" and the next steps are new. **Updated again in the night of 18 Dec:** items 9 to 13 of the short version and the section "Night of 18 Dec" are new (simulator running on the laptop, a training set matched to the real-data fits, a few real examples in training, first calls on an unknown molecule, Valency pass). Numbers are copied from files; the file is named next to each number so you can check it.

## 1. The short version

1. **Steps 1 to 4 work** (load, register, simulate, match the core). Nobody disputes this and the real-data evidence is good: halogen 30/30 frames, controls 3 of 3 after flattening H2Pc.
2. **Side groups fail for three separate reasons, and only one of them is the model.** See section 3.
3. **NEW: the side-group classifier is no longer the weak link in simulation.** Trained on Samuel's full matched side-group dataset (21,724 stacks, the eight groups that matter for meteorites), a small CNN gets **94.9 % top-1 on cores it has never seen**. The "55 %" in our summary comes from a different, tiny dataset (240 scans, sulfur and fluorine groups). The tree baseline on the same task gets 85.6 %.
4. **NEW: surface relaxation does not help the whole-image score, and this is now a measured result, not an impression.** On Julius's 15 real control molecules, surface minus gas-phase r is +0.0001 on average. But the same table shows the whole-image score cannot pick the true structure from near-miss decoys either way (6 of 10). The score is the problem, not the relaxation.
5. **NEW: first real-data check passed, in close frames only.** On real H2Pc, where every peripheral site is a bare C-H, the simulation-trained classifier calls 87 % of sites H in frames within 0.3 Å of the closest one, and 59 of 59 confident calls are right. Higher frames fail (38 %).
6. **NEW (late evening): on real scans we can now say WHETHER a site is substituted, under two conditions.** On Julius's 275 labelled real sites (16 known molecules), his binary detector and our models are mediocre overall (AUC 0.77 and 0.71 to 0.84) but reach **0.95 to 1.00 on the 149 sites where the pose fits (r ≥ 0.5) and the tip was at its nominal height**; 91 of 91 confident calls are right. We cannot say WHICH group: 1 of 10 right. No methyl site was testable.
7. **NEW: most real-data errors come from the input, not the classifier.** (a) Many frames keep old pixels from other heights outside a re-scanned rectangle; the raw tip-height channel marks the valid area exactly, and our noise-based window was wrong in 31 of 118 control frames and 11 of 41 meteorite frames. (b) Poor poses. (c) Hydrogens that stick out of the ring plane look like side groups.
8. **NEW: three points from Percy Zahl turned into code.** Element list from mass spectrometry as a prior (real sites: AUC 0.71 → 0.84); the height mask; and H2Pc, which was drawn as the wrong tautomer in our references.
9. **NEW (night): the simulator now runs on the laptop** (ppafm on the Apple GPU, 0.2 s per molecule), and it reproduces Julius's control scores to four digits. This removed the "GPU last" blocker for everything below.
10. **NEW: a training set made exactly like the real-data fits did not fix the TYPE.** 22,955 sites from 3,415 molecules, same simulator call, pixel size, blur, 3D geometries, pose errors, with halogen and C=O in quantity. Simulation: 94 % on unseen cores (91 % with pose error). Real sites: detection as before (AUC 0.97 gated), type 0 to 1 of 10. So the type problem is not a settings mismatch between our training data and the fits; it is the difference between simulated and measured contrast at polar groups.
11. **NEW: a few labelled real sites in training remove most false alarms.** Mixing the gated real control sites into training, tested leave-one-molecule-out: bare C-H sites wrongly flagged drop from 15 to 3 of 139 (gated) and from 50 to 9 of 255 (all sites); AUC on all 275 sites 0.84 → 0.90. Hydrogens that stick out of the plane by more than 0.5 Å: 33 of 38 now called H (was 26). Type is still 1 of 10.
12. **NEW: one decision rule with no error on the controls.** Mean of the union model and the fine-tuned model, "substituted" at ≥ 0.8, "bare" at ≤ 0.2, otherwise abstain: 116 of the 149 gated sites answered, 116 right, 8 of 10 substituted sites found, no false alarm (fine-tuned half scored leave-one-molecule-out). The combined rule was selected after inspecting these controls.
13. **NEW: tentative calls on F10-4 and abstentions on five others.** Of the six pose-passing F10-4 fits, R1 is called bare in five, the drawn COOH position is called substituted in four, and R2 is called substituted in one. The other fits abstain at the respective sites. C2-1, F10-5, F10-13, F10-1 and F10-14 are below the pose gate.
14. **Valency:** connected in this session (plugin, 34 logged calls). Headline: no paper it returned identifies the type of a substituent reliably on experimental CO-tip images, so "detection yes, type no" is the state of the field. Reading list: `VALENCY_READING_LIST.md`.

## 2. State of each step

| Step | Status | Evidence | Owner |
|---|---|---|---|
| 1. Load and register experimental stacks | Done | V4 stacks, 8 registered runs; `spm_loader`, `stack_builder` | Ghazal, Julius, Peter |
| 2. Simulate candidates (ppafm, CO tip) | Done | 23,800 synthetic stacks; batch generator | Samuel |
| 3. Match simulation to experiment (pose, gain, height fitted) | Done | `validation/compare.py`; height is fitted per stack | Peter |
| 4. Identify the core | Works | Simulation: core 98.7 %. Real: controls 3 of 3 with flat models; halogen 30/30 | Ghazal, Peter, Amit |
| 5. Identify side groups | **Real: presence yes under two conditions, type no (NEW). Simulation: solved** | Real: bare vs substituted AUC 0.95 to 1.00 on 149 gated sites; type 1 of 10. Whole-image carbonyl vs ether 16/30. Simulation: 94.9 % on unseen cores | Julius, Ghazal |
| 6. Chemistry and formula constraints | Element prior in use (NEW); formula audit | Real sites: AUC 0.71 → 0.84 with the sample's element list. 28 of 28 wrong top picks had a different formula from the truth | open |
| 7. Difference map | Done | `compare()` returns the residual | Peter |
| 8. Confidence and "undecided" | Measured, honest, not yet usable for side groups | Real score scale is about 7 times wider than simulated; no unknown field has a defensible assignment | Amit |

What each unknown field can honestly be called today (Amit, `docs/confidence.md` sections 12 to 15): field 07 "perylene-like core, side groups undetermined"; field 02 "linear acene of four to six rings"; the other 11 are unassigned.

## 3. Why the side group is not predicted reliably (Gizi's question)

**Reason 1: we score the whole image, and the side group is a few percent of it.**
Whole-image r changes by about 0.01 between side-group variants (Peter, real TOAT frames). Two models of the *same* molecule built with different force fields differ by 0.006 median, 0.022 in one case in ten (Amit, section 13). The side-group signal is below the geometry noise of our own models. No ranker can fix this.

**NEW evidence from Julius's committed scores** (`julius/structural_relaxation/outputs/scores.csv`, 960 rows; `report.md` only shows PTCDA and is out of date):

| Question | Result on real control molecules |
|---|---|
| Does surface relaxation raise r? | Mean r: gas 0.712, MMFF 0.717, surface 0.712. Surface beats gas on 7 of 15 molecules. No effect. |
| Does the true structure beat its decoys? | Rank 1 in 6 of 10 (gas), 6 of 10 (MMFF), 4 of 10 (surface). Median margin +0.005, +0.002, −0.005. |
| Are the fits trustworthy? | 52 % of fits stopped at the edge of the search window. These fits may not be the true optimum. |
| Meteorite field F10-4 | NH2-NH2 0.844, CH3-OH 0.837, NH2-OH 0.834: indistinguishable. Surface arm drops to 0.62, which looks like a fitting problem, not physics. |

So Julius should not conclude "relaxation is useless". The correct reading is: **the whole-image score cannot see the difference, with or without relaxation.** Relaxation has to be judged with a site-local score, after the edge-of-window fits are fixed.

**Reason 2: the reference geometry of the side group is wrong or missing.**
The handoff's Diagnostic A is decisive: with one conformer per candidate the site test gets 87 of 144; with both ±45° torsions present it gets 142 of 144. COOH goes from 0 of 24 to 24 of 24. The failure of ethyl, NH2 and COOH was missing conformers, not missing information.

**Reason 3: the side-group model was trained on the wrong data.**
ResolveSites (55 % top-1) was trained on 240 scans of the sulfur and fluorine release, with classes F, CF3, SH, SCH3 and so on. It contains no OH, NH2, ethyl or COOH at all. Samuel's large release with the relevant groups was only ever given to a tree baseline.

**What is physically hard, even in simulation (NEW, from `matched_pairs.csv` and the patches):**

| Pair | Median difference over the stack | At the closest plane |
|---|---|---|
| NH2 vs OH | 0.53 Hz | 1.17 Hz |
| ethyl vs NH2 | 1.05 Hz | 2.29 Hz |
| COOH vs ethyl | 1.11 Hz | 2.33 Hz |
| COOH vs OH | 1.12 Hz | 2.40 Hz |

The simulated noise is 0.057 Hz, so noise is not the limit in simulation. The difference is largest at the closest plane in 86 to 95 % of pairs: **the close frames carry the chemistry**, as Peter found on real data. NH2 vs OH is the hardest pair, and a site that is tilted away from the tip ("recessed", more than 0.8 Å below the core) is the hardest geometry.

There is a usable height fingerprint. Mean Δf relative to the matched bare-H site, 2.6 Å outward from the attachment carbon:

| Group | Closest plane (repulsion) | Far planes (attraction) |
|---|---|---|
| ethyl | +4.1 Hz | −0.5 Hz |
| COOH | +3.2 Hz | −0.65 Hz |
| CH3 | +2.8 Hz | −0.35 Hz |
| CHO | +2.3 Hz | −0.53 Hz |
| NH2 | +2.1 Hz | −0.40 Hz |
| OCH3 | +1.3 Hz | −0.36 Hz |
| OH | +1.2 Hz | −0.34 Hz |

Close-plane repulsion orders the groups by how far they protrude; far-plane attraction orders them by size. Two numbers per site already separate several groups. Literature warning (Ellner, Pou, Pérez 2019): such curves cannot be turned into a lookup table per element; they must be compared with simulated candidates. That is what the classifier does.

## 4. NEW result: side-group classifier on the full dataset

Data: release `afm-site-v2`, 218 of 228 site packs were downloadable (21,724 patches after the release's own filters), 16 heights, 28 × 28 pixels, noisy version. Split by core exactly as in `catalog.csv`: training cores, validation cores (pyrene, fluoranthene), test cores (pentacene, diazapyrene, quinacridone), challenge cores (TOAT, H2Pc, PTCDA). Model: 6-layer CNN, 24 epochs, 4 minutes on a laptop.

| Held-out set (base scans) | n | Tree baseline (in the release) | **CNN, 16 heights** | Top-2 |
|---|---|---|---|---|
| Validation cores | 3,360 | 91.3 % | 97.8 % | 99.2 % |
| Test cores (never seen) | 3,280 | 85.6 % | **94.9 %** | 98.5 % |
| Challenge cores (TOAT, H2Pc, PTCDA) | 240 | 77.7 % | **90.4 %** | 97.1 % |

Per group on the test cores: H 99 %, COOH 98 %, ethyl 96 %, CH3 95 %, OH 94 %, OCH3 94 %, CHO 93 %, NH2 91 %.
Remaining errors on test cores: OCH3 read as OH (23), CH3 and ethyl swapped (30), CHO read as COOH (18), NH2 read as OH (16) or CH3 (13).
On the challenge cores the only weak class is **NH2 at 60 %** (12 of 20 errors are NH2 read as OH; H2Pc is the weak core at 81 %).

Where it still fails: recessed sites 89.5 %, middle 97.5 %, high 98.8 %. NH2 on a recessed site: 70 %.

**Confidence (the "statistical confidence" the challenge asks for):**

| Check | Test cores | Challenge cores |
|---|---|---|
| Calibration error after temperature scaling on validation cores | 1.2 % | 8.0 % |
| Answer only if confidence ≥ 0.9 | 89 % answered, 99.2 % right | 85 % answered, 96.6 % right |
| Conformal set, 98 % target | 95.9 % actual coverage | 90.7 % actual coverage |
| Coarse class (H / alkyl / OH-NH2-OCH3 / CHO-COOH) | 98.6 % | 97.3 % |

Honest reading: probabilities are well calibrated on new cores of the same kind and over-confident on the three challenge cores. Conformal coverage falls short of its target when the core changes (95.9 % for a 98 % target, 90.7 % on challenge cores). The guarantee does not transfer across cores, so calibration must be repeated on the target domain. On real scans it is untested.

**Limits. Read before quoting the 94.9 %.**
- Simulation only. Query and training data come from the same simulator and the same tip model.
- The site position and outward direction are given. A real pipeline must take them from the fitted backbone.
- Validation cores were used three times (epoch choice, temperature, conformal threshold).
- One training run, one seed. Ten of 228 packs were missing from the release.
- Classes are the eight in the dataset. A real site can hold something else (carbonyl, halogen, nothing), and the model has no "none of these" output.

### A model shaped for real stacks

A real stack has 1 to 16 frames, at heights known only relative to each other, on a Hz scale that differs from ppafm's, and with blur, background slope and noise. Three models measure what that costs (same data and split, base scans):

| Model and input | Test cores | Challenge cores |
|---|---|---|
| Ideal: all 16 heights, height and Hz scale known (`cnn16`) | **94.9 %** | **90.4 %** |
| Ideal: closest plane only (`cnn1`) | 80.5 % | 77.5 % |
| Real-stack model (`rel2`), 16 frames | **90.7 %** | 83.3 % |
| Real-stack model, 5 frames 0.2 Å apart, starting 0.3 Å above the closest plane | **86.6 %** | 78.8 % |
| Real-stack model, 3 frames | 85.4 % | 81.2 % |
| Real-stack model, 1 frame | 73.5 % | 67.9 % |
| Real-stack model, 4 frames all 1.0 Å or more above the closest plane | 71.6 % | 69.2 % |

Conclusions:
- **The height stack is worth about 14 points** with ideal input (80.5 % to 94.9 %) and about 13 to 17 points for the real-stack model (one frame 73.5 %, three to sixteen frames 85 to 91 %). This is the strongest evidence for Gizi's height-fingerprint idea.
- **Not knowing the absolute height costs about 4 points** on a full stack. The frames must go in together, in order, with their relative spacing.
- **The model knows when it does not know.** With three or more frames, answers given above 0.9 confidence are right more than 99 % of the time on test cores (46 to 62 % of sites answered).
- Two earlier attempts failed and are kept as lessons: classifying frames one by one and averaging (50.8 %, far frames give confident wrong votes; `agnostic`), and training with one frame layout per batch (chance level for 1 or 16 frames).

End-to-end check of the bridge code (`site_predict.py`): on the 20 pilot stacks, which were generated separately at 0.16 Å pixels, the site and the outward direction were computed from the backbone coordinates only, a patch was cut from the full image and the single-frame model was applied to the closest frame. **18 of 20 correct.** The two errors are the twisted biphenyl core and the tilted variant. This tests the geometry of the patch extraction, not generalisation: several pilot cores are training cores.

### First test on real frames (negative control)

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
- It is a negative control only. "H" is the easiest class. No real molecule with a known side group was scored, so we still have **no real-data accuracy for side groups**.
- One molecule in essentially one session; frames of a series are not independent.
- An unresolved disagreement: this fit accepts H2Pc scans 82 to 85 (r 0.67 to 0.79) and rejects 91 and 95 (r 0.34 and 0.40); Peter's fit found the opposite. The two fits use different masks and code and must be reconciled.

**Unknown fields, as leads only.** With pentacene as a stand-in core for field 02 (fit r 0.85 to 0.88 on six close scans), 11 of 14 sites are called H in nearly every close frame. Three sites on the two end rings (sites 1, 2 and 11) are called OH or NH2 in 6 or 7 of 7 close frames. This is exactly what a wrong acene length would also produce, and the multi-frame model disagrees with the single-frame calls there, so we draw no conclusion. Field 07 has only three close frames.


### Positive control on 275 real labelled sites (late evening, NEW)

Full account: `PROJECT_SUMMARY.md` sections 5.11 and 6.6 to 6.8. Figure: `figures/fig7_real_controls.png`.

- **Data.** Julius's site table (`julius/side_group_classifier/outputs/binary_sites.csv`): 255 bare C-H sites and 20 substituted ones (10 C=O, 7 CH3, 3 halogen) on the 16 controls, placed with his pose fits. Raw scans from the Brookhaven share. Our models on exactly his sites: `code/real_controls.py`.
- **Score.** Bare or substituted (ROC AUC, 0.5 = chance, intervals resample molecules).

| Real sites | Julius binary | Ours, 8 classes | + element prior | 10-class union + prior |
|---|---|---|---|---|
| All 275 | 0.77 (0.57 to 0.94) | 0.71 | 0.84 (0.69 to 0.94) | 0.84 |
| Pose fits and tip at height (149) | 0.96 | 0.83 | 0.95 | **1.00** |
| Tip not at height (83) | 0.46 | 0.59 | 0.54 | 0.42 |

- **Gates.** Pose fit r ≥ 0.5 (limit fixed before this test). At least 98 % of the 4 Å around the site recorded at the frame's height (`code/real_zmask.py`, from the raw tip-height channel). Neither uses the answer.
- **Confident calls** in the gated set (union model with prior, confidence ≥ 0.9): 91 of 149 answered, 91 right. Bare sites called H: 94 %.
- **Type.** 1 of 10 gated substituted sites named correctly. C=O is called OH or OCH3; halogens are called NH2 or alkyl.
- **Methyl.** All 7 real CH3 sites are on PP-TI108 and PP-TI160 (pose r 0.37 and 0.45; 6 of 7 not at height). Not testable.
- **Out-of-plane hydrogens.** Bare sites called H: 80 % (hydrogen within 0.15 Å of the ring plane), 69 %, 42 % (more than 0.5 Å out).
- **Frames to trust** (`results/topo_qc_meteorite.csv`): scans 611 to 627, 648 to 650, 658 to 664, 679, 680, 828. Frames whose window includes old pixels from other heights: 651, 654, 684 to 686, 804, 805, 824 to 827.
- **H2Pc reference.** Inner hydrogens are on neighbouring rings in `structures/controls.csv`; they belong on opposite rings. Corrected SMILES in `PROJECT_SUMMARY.md` section 5.9.
- **Union model** (`code/site_cnn_union.py`, `results/union.pt`): ten classes from both training sets. Simulation: 83.4 % on unseen cores from one frame; halogen 15 of 50 and C=O 47 of 100 on held-out AI3D molecules (too few training sites).
- **Decision layer** (`code/gated_sites.py`): element prior, both gates, then a class or "abstain" with the reason.

### Night of 18 Dec: simulator on the laptop, matched training set, real examples, first unknown (NEW)

**Simulator.** `code/simlib.py` drives Julius's `score.py` without ase or pandas. ppafm needed three local fixes on macOS (OpenMP flags for the compiled libraries, pyopencl, and inlining the OpenCL includes because Apple's compiler ignores `-I`); all in a private copy, the conda environment is untouched. Check: PTCDA 0.5932, TOAT-Cl-2Br 0.6009, CPT-TS333 0.7188, PP-TI108 0.3733, identical to `scores_hp.csv` including the poses.

**Next steps 1 to 3 of the evening list, done, with these outcomes.**

- *Refit on at-height pixels* (`code/refit_controls.py`, `results/refit_controls.csv`): the mask hardly changes the poses. PP-TI108 0.37 → 0.44, PP-TI160 0.45 → 0.44, PP-TI112 0.37, TOAT 0.46 → 0.53, CPT-TS282 0.53 → 0.60. The two methyl-bearing molecules stay below 0.5, so **there is still no testable real CH3 site**; their problem is the 3D model, not stale pixels.
- *H2Pc tautomer*: simulated both. Closest four frames r 0.569 (as drawn) vs 0.578 (corrected). Small. H2Pc's low score comes from frames 0.4 Å and more above the closest one (per-frame r 0.66, 0.63, 0.53, 0.45, then below 0.25).
- *Exploratory, not in a script yet*: with the pose fixed, the closest real frames match the simulation about 0.4 Å higher than the fitted height, and letting each frame pick its own height raises the mean r (TOAT 0.46 → 0.53, TOAT-Cl-2Br 0.60 → 0.66; its closest frame 0.38 → 0.74). The simulated contrast changes faster near contact than the measured one. A per-frame, monotone height assignment is the obvious next change to `fit_pose`.

**Matched training set** (`code/gen_matched.py`, 16 minutes on the laptop). 57 cores that are not among the controls (flat PAHs, rings with sp3 carbons, heterocycles, quinones, anhydrides, imides), 0 to 3 groups from CH3, OH, NH2, CHO, COOH, OCH3, F, Cl, Br, RDKit 3D geometries, random face, rotation and adsorption height, the same `score.simulate` call and blur as the fits, sites and labels from Julius's `sites.py`, every site cut at its exact position and with a pose error (0.3 Å, 10°), nine heights from 7.1 to 10.3 Å. 22,955 sites, 3,415 molecules.

**Models and how they do on the 275 real sites** (`code/site_cnn_matched.py`, `code/finetune_real.py`, `code/eval_real.py`; frames within 0.3 Å, element prior; files `results/real_eval_*.json`).

| Model | AUC all 275 | AUC gated 149 | Bare called H, gated | Bare called H, all | Type right, gated |
|---|---|---|---|---|---|
| Union (evening) | 0.85 | 1.00 | 131 of 139 | 228 of 255 | 1 of 10 |
| Matched (simulation only) | 0.84 (0.69 to 0.95) | 0.97 (0.94 to 1.00) | 124 of 139 | 205 of 255 | 0 of 10 |
| Matched + BatchNorm statistics from real patches | 0.85 | 0.97 | 121 of 139 | 183 of 255 | 2 of 10 |
| Matched + gated real sites, leave-one-molecule-out | **0.90** (0.74 to 0.99) | 0.99 (0.96 to 1.00) | **136 of 139** | **246 of 255** | 1 of 10 |

- Simulation, unseen cores: 94.4 % (exact position), 90.7 % (with pose error); bare vs substituted 99 % (`results/matched.json`).
- The fine-tuned model is conservative: at its top class it finds 6 of the 10 gated substituted sites (the union model finds all 10 and raises 8 false alarms). Hence the combined rule below.
- BatchNorm adaptation (suggested by the literature pass) made false alarms worse, as the label-shift caveat predicts. Not used.
- Type from real examples: with PTCDA and TOAT-Cl-2Br carbonyls in training, 2 of the 3 carbonyls of TOAT (held out, pose below the gate) are named C=O. With PTCDA held out, its carbonyls are still called CH3. Two molecules are not enough to learn a type.

**Decision rule** (mean of the two P(substituted), ≥ 0.8 / ≤ 0.2 / abstain; `results/real_eval_ensemble.json`). The thresholds were not tuned, but the rule was chosen after both models had been seen on these same controls, and there is no further labelled molecule to test it on. Quote it as "no error on the controls it was built on".

| Rule on the 149 gated sites | Answered | Right | Substituted found | False alarms |
|---|---|---|---|---|
| Union alone | 120 | 115 | 10 of 10 | 5 |
| Fine-tuned alone (leave-one-molecule-out) | 133 | 133 | 5 of 10 | 0 |
| **Mean of both** | **116** | **116** | **8 of 10** | **0** |

Without the gates the same rule answers 194 of 275 with 5 errors, all of them missed side groups at sites that fail a gate.

**Unknown molecules** (`code/meteorite_sites.py`, `results/meteorite_sites.csv`, `results/meteorite_fits.csv`, `figures/meteorite_<id>.png`). For each published backbone the all-H candidate is simulated (Julius's relaxed geometries where they exist, otherwise RDKit), fitted on at-height pixels, and every peripheral site gets "substituted", "bare" or "abstain" with element prior C, H, N, O, S.

| Molecule | Folder | Frames | Pose fit r | Result |
|---|---|---|---|---|
| F10-4 | Meteorite-04 | 9 | 0.51 (mirror pose 0.48) | drawn COOH site: substituted (0.93; 0.82 under the mirror pose). **R1: bare C-H** (P substituted 0.12; 0.06). R2: undecided (0.39; 0.57). Five more C-H sites read bare under the best pose only. |
| F10-14 | Meteorite-10 | 4 | 0.41 | abstain |
| C2-1 | Meteorite-11 | 1 | 0.38 | abstain |
| F10-5 | Meteorite-00 | 6 | 0.35 | abstain |
| F10-13 | Meteorite-01 | 23 | 0.17 | abstain |
| F10-1 | Meteorite-03 | 17 | 0.10 | abstain |

The mirror fit for the drawn backbone falls below the pose gate. Its scores are a sensitivity check.

**F10-4 under the alternative backbones** (the three `dh-*` rows of `meteorite.csv`; `results/meteorite_sites_dh-*.csv`). Eight fits in total: four backbones, each with its best pose and the mirror pose.

| Backbone | Pose fit r (best, mirror) | P(substituted) at R1 | at R2 | at the drawn COOH |
|---|---|---|---|---|
| drawn | 0.51, 0.48 | 0.12, 0.06 | 0.39, 0.57 | 0.93, 0.82 |
| dh-5ring | 0.51, 0.48 | 0.07, 0.27 | 0.66, 0.75 | 0.76, 0.93 |
| dh-bridge | 0.53, 0.51 | 0.07, 0.11 | 0.68, 0.72 | 0.81, 0.84 |
| **dh-all** | **0.60**, 0.55 | 0.08, 0.28 | 0.67, 0.94 | 0.79, 0.88 |

- **R1 favors bare C-H.** Five of the six fits at or above the pose gate call it bare. The sixth abstains.
- **The drawn COOH position favors substitution.** Four of the six pose-passing fits call it substituted. The group identity is unresolved.
- **R2 is unresolved.** Five pose-passing fits abstain and one calls it substituted.

- **The fully dehydrogenated backbone (dh-all) fits best** (0.60 against 0.51 for the drawn one) and clears the gate with margin. This is a ranking by whole-image score, which on the controls separates the true structure from near misses only 6 times in 10, so it is a hint and not a result. F10-12 was not run (its folder, Meteorite-misc, is 144 MB and was not downloaded). For the three largest molecules the geometry is a single RDKit conformer; a relaxed geometry may fit better.

### Four strategy tests: what limits the TYPE of a group (18 Dec, after 01:00)

Question: where should effort go so that the method names the group, not only detects it? Four cheap tests, all on the laptop.

1. **Coarse classes, from the predictions we already had.** Bare, alkyl (CH3, ethyl), polar O/N group (OH, NH2, C=O, CHO, COOH, OCH3), halogen. Union model on the 10 gated substituted real sites: **6 of 10 right** (carbonyl 6 of 7 as "polar", halogen 0 of 3), against 1 of 10 for the exact group. An always-polar baseline gets 7 of 10. These sites are from two molecules, PTCDA and TOAT-Cl-2Br.
2. **Is the simulated tip wrong?** (`code/tip_calib.py`, `results/tip_calib.csv`; 22 tip settings.) The simulated TRUE structure already matches the real patch well at the labelled sites: mean local r 0.87 at carbonyl sites, 0.75 at halogen sites, 0.66 at bare C-H sites with the default tip. Removing the tip quadrupole and stiffening the tip (0.4 N/m) gives 0.92, 0.89, 0.63; calibrated on PTCDA, the gain carries over to TOAT and TOAT-Cl-2Br. Strong or reversed tip charges are clearly worse (0.64 at carbonyls for a reversed double quadrupole). **The tip is not the bottleneck: a better tip is worth a few hundredths of r.**
3. **Can candidates be told apart by simulating them in place?** (`code/swap_test.py`, `results/swap_*.csv`.) At every labelled real site the group was replaced by H, CH3, OH and NH2 inside the true molecule, each simulated in the published pose and correlated with the real patch. The true group wins at 67 of 139 bare sites, 2 of 7 carbonyl sites, 1 of 3 halogen sites (default tip; with the calibrated tip 84 of 139, 0 of 7, 2 of 3). Even when the winner leads by 0.1 in r it is right only 24 of 35 times at bare sites. **Reason: candidates differ by 0.01 to 0.03 in r, while simulation and experiment differ by 0.1 to 0.3 even for the true structure.** Template matching cannot name the group at this fit quality; the trained detectors are better because they learn which pixels matter.
4. **Is there more labelled real data?** (`code/make_more_controls.py`.) The share holds 109 expert-drawn pitch structures but scans for only 13 of them: the 12 already used and PP-TI132, whose pose does not fit (r 0.32). **The other 96 labelled structures have no scan in the share.**

**What follows.**

- The exact group cannot be delivered, and could not be checked even if a model produced it: the labelled real sites contain no OH and no NH2 at all, and the 7 methyl sites sit on molecules whose pose does not fit. This is a limit of the labelled data, not of compute.
- The largest measured gain so far came from real examples (about 140 real sites removed 80 % of the false alarms). **The single most valuable step costs nothing: ask the organisers for the scans that belong to the other 96 drawn pitch structures** (labels such as CPT-TS171, 185, 192 in the ChemDraw files). Pitch molecules carry many methyl groups; that would give the first real methyl test and several hundred labelled sites.
- Report retrospective bare/substituted detection (116 correct among 116 answers, 149 gated sites). Coarse typing scored 6 of 10 against an all-polar baseline of 7 of 10. Exact typing scored 1 of 10.
- For F10-4, report R1 as likely bare, the drawn COOH position as a candidate substituted site, and R2 as unresolved.

## 5. What the literature says (web search; Valency pass added)

Full table with DOIs and how each was verified: `literature_websearch.md` (about 55 papers, 7 topics). The points that change what we do or claim:

- **Experts do not claim more than we can.** Kaiser et al. 2022 (Murchison, 10.1111/maps.13784) assign side groups only as "tentatively methyl" and say a ring chlorine could look like a methyl; they excluded chlorine only because the mass spectrum had no chlorinated formulas. Our halogen 30/30 result should be re-run with CH3 as a competitor before we claim it.
- **Score locally and per height.** van der Heijden et al. 2016 (10.1021/acsnano.6b03644): reduce a stack to the per-pixel minimum of Δf(z) and the height where it occurs. Schuler et al. 2013 (10.1103/PhysRevLett.111.106103): height differences of 3 pm and tilts of 0.2° are measurable.
- **Formula helps as a tie-break.** González-Lastre et al. 2024 (10.1186/s13321-024-00921-1): 95.4 % to 97.6 % top-1 in simulation with a formula re-rank, but only 2 of 4 experimental molecules identified. The challenge paper (10.3847/PSJ/ae9a8d) pairs AFM with FT-ICR mass spectrometry formula lists: use that list as a prior.
- **Conformer ensembles are standard.** Järvi, Rinke, Todorović 2020: camphor has eight stable adsorbates. Matches our Diagnostic A.
- **Polar groups need electrostatics.** Peng et al. 2018 (Nat. Commun.), Oinonen et al. 2024 (10.1016/j.cpc.2024.109341): OH vs NH2 and C=O vs ether differ mainly through electrostatics, which a Lennard-Jones-dominated simulation underestimates.
- **Gaps we could claim:** no systematic CO-tip reference for carbonyl vs ether vs hydroxyl vs acid; no paper fitting probe-particle tip parameters to small-molecule stacks; no AFM-stack-to-SMILES generative model.

Corrections to citations in our own notes: Oinonen's graph-reconstruction paper is MRS Bulletin 2022 (not 2024); Peng et al. is Nature Communications 2018 (not Science); Schuler et al. Chem. Sci. 2017 covers CH2 chains and aliphatic rings and has no methyl signature. Seven entries in the table are marked UNVERIFIED; do not cite those without checking.

## 6. Next steps, in order

**CPU, first (each is a few hours):**

1. ~~Refit PP-TI108 and PP-TI160 on at-height pixels only.~~ **Done, did not help** (0.44 both). What they need is a better 3D model: conformer and adsorbate search for the methyl-bearing controls, then refit. Until then no real CH3 test exists.
2. **Put the height mask into the pipeline:** replace the noise-based window in `stack_builder.valid_rect` by "Z equals the setpoint" and rebuild the V4 stacks for scans 651, 654, 684 to 686, 804, 805, 824 to 827. (The masked pose fit and score exist now: `code/refit_controls.py`, `code/meteorite_sites.py`.)
3. ~~Correct H2Pc.~~ **Done, small effect** (0.569 → 0.578 on close frames). Still correct the SMILES in `structures/controls.csv`.
4. ~~Run the gated detector on the unknown fields.~~ **Done for six backbones; only F10-4 passes the pose gate.** Next: (a) relaxed geometries and conformers for F10-5, F10-13, F10-1, F10-14 instead of one RDKit conformer; (b) F10-12; (c) a local score at the saturated ring of F10-4 to decide between the drawn and the dehydrogenated backbones.
4b. **Per-frame height assignment in `fit_pose`** (monotone, free within about 0.5 Å). Exploratory numbers above say it lifts r by 0.05 to 0.08 and the closest frame much more; it would bring TOAT and probably others above the pose gate.
4c. **More labelled real sites.** The fine-tuning result says real examples are worth far more than simulated ones: about 140 real sites removed 80 % of the false alarms. Every control that gets a good pose adds sites; a real methyl, hydroxyl or amino control would be the first real test of those types.
5. **Fix the fits that stop at the search window edge** (52 % in `scores.csv`), then re-judge relaxation with the local score at the site.
6. **Add an absolute-fit floor to step 8** (Peter's point 4) and report sets with "undecided".

**GPU, last (TUM RTX 5080):**

7. **Make the type work on real data** (section 4)**:** many more halogen and carbonyl sites (the union model has 146 and 177), ether bridge, radical sites (a missing hydrogen: bends down, looks darker), "none of these", non-planar cores and out-of-plane hydrogens from surface-relaxed geometries; widen the simulated tip (amplitude 40 to 140 pm, lateral stiffness 0.25 to 1 N/m), pixel sizes 0.10 to 0.18 Å, real background and noise from our own unknown frames. Train on the full 45 GB stacks so the model also learns to find sites.
8. **Conformer and adsorbate ensembles per candidate** (MACE on the slab), each with its own fitted height, only for the shortlist of each field.
9. **Electrostatics for polar groups** on the shortlist only (Hartree potential or full-density model in ppafm).
10. Optional: style translation between simulated and real frames (Huang et al. 2026), only after checking on matched synthetic edits that it does not erase or invent a small group.

## 7. Valency

Run in the night of 18 Dec through the Valency plugin: 34 logged calls (19 semantic searches, similar-paper and citing-paper expansions, 11 look-ups by identifier). Reading list with titles, identifiers and links only, as the terms require: `VALENCY_READING_LIST.md`. What it changed:

- **Claim.** No returned paper reports the type of a functional group identified reliably on experimental CO-tip images; machine-learning papers report "limited" experimental tests. Our headline is therefore "substituted or not, with abstention", not a type.
- **Tested because of it:** BatchNorm statistics from unlabelled real patches (worse, not used); a few experimental examples in training (works, see above).
- **Already in the pipeline and supported by it:** element constraints from mass spectrometry as a hard filter; a fit-quality gate before any site call.
- **Not done yet:** per-site Δf(z) features as extra channels; a pseudo constant-force image for non-planar molecules; style translation; electrostatics or density-based simulation for polar groups (the literature puts the far-height regime under electrostatics, which matches our gap growing with height).

Amit's earlier pass (10 calls, branch `amit/valency-bond`) and the script `code/valency_sidegroups.py` (token-based client) are unchanged.

## 8. For tonight's submission

Report the real-data core validation, the simulated classifier results, and retrospective detection on 116 answered control sites. Include the majority-class baseline alongside coarse typing. For F10-4, report the gated call counts and treat the group identities as unresolved.
Do not claim: a complete structure for any unknown field; the **type** of a side group on real data; 94.9 % as a real-data number; anything about methyl or amino on real data.
One sentence that is true and strong: "In simulation we identify eight side groups on unseen cores at 95 %; on real scans two independently trained detectors tell a bare site from a substituted one at AUC 0.95 or better wherever the pose fits and the tip was at height, and we show from the raw files why they fail elsewhere."

## 9. Files

See [the README](../README.md) for the file list and reproducible commands.

## 10. Cross-branch verification and next measurements

- **Julius's structural-relaxation branch.** The true structures and atom-mapped F10-4 variants came from [`aabcd56`](https://github.com/Molgenesis/molgenesis-hackathon/tree/aabcd56/julius/structural_relaxation). The Brookhaven NetCDF files for PP-TI108 and PP-TI160 each contain one usable height in the registered series. At the published site positions, six of seven methyl patches fall below the 98% nominal-height gate. One methyl patch on PP-TI108 passes the height gate. The three-candidate CPU refits on the original scans reached r = 0.4362 for PP-TI108 and 0.4410 for PP-TI160. Both remain below the 0.5 pose gate. The single-frame series yield no per-frame height adjustment.
- **Peter's edge-sites branch.** The TOAT versus Cl-2Br pair ranks correctly in 30 of 30 frames. Its bridge test is 16 of 30 with median absolute correlation difference 0.008. The first comparison supplies a specific two-candidate control. The bridge result shows the smaller separation for related chemistries. [Peter's results](https://github.com/Molgenesis/molgenesis-hackathon/blob/7e99704/peter/real_validation/results/summary.txt)
- **Samuel's real-controls branch.** Samuel reproduced the frozen union model and flagged the TOAT ether/carbonyl reference mismatch and the H2Pc tautomer and charge issues. Use the corrected controls when testing generalization. [Samuel's reference review](https://github.com/Molgenesis/molgenesis-hackathon/blob/551fcf5/real_controls_eval/README.md)
- **Amit's calibration branch and the research handoff.** The real calibration controls lack same-core competitors. The handoff formula audit reproduces 28 simulated prediction errors, all with formulas different from the truth. A bulk candidate formula can inform a shortlist while site placement and measured confidence still require independent evidence. [Confidence report](https://github.com/Molgenesis/molgenesis-hackathon/blob/3e4570b/docs/confidence.md) · [Formula audit](https://github.com/Molgenesis/molgenesis-hackathon/blob/ea34144/MolGenesisResearchV3/experiments/formula_audit.txt)

The F10-4 library has 64 candidates and 30 distinct neutral formulas. For the fully dehydrogenated backbone with R1 bare and the drawn COOH retained, the R2 alternatives H, CH3, OH and NH2 have formulas C29H14O2, C30H16O2, C29H14O3 and C29H15NO2, respectively. Check the extract and ion conventions before joining the neutral formulas to the mass-spectrometry data. R1/R2 swaps share a formula. The extract formula files are listed in the [challenge supplement](https://doi.org/10.5281/zenodo.18891055). The file server returned HTTP 403 here, so no mass-spectrometry match is claimed.

### F10-4 height sensitivity on the original Brookhaven scans

All nine frames were registered at 0.1 Å per pixel using Julius's stack code. Two frames had about 84–85% valid pixels after registration. Using each backbone's published best rotation and translation, the Linux CPU replay reproduced the original fit scores within 0.0001. The diagnostic then assigned nondecreasing simulation heights within 0.5 Å of the original slices.

| Backbone | Fixed-pose r, original heights | Fixed-pose r, refined heights |
| --- | ---: | ---: |
| drawn | 0.5071 | 0.5296 |
| dh-bridge | 0.5330 | 0.5484 |
| dh-5ring | 0.5090 | 0.5539 |
| dh-all | 0.5977 | 0.6090 |

The top backbone stays the same and the two intermediate candidates switch order. Several far frames reach the adjustment bound. These are exploratory fits to the same images used to choose the heights. The diagnostic records the refined scores and shifts while the published site calls use the original scores. An end-to-end rerun for the best dh-all pose reproduced all 14 published calls. A next acquisition for exact typing is a matched, multi-height set of reference aromatics bearing methyl, hydroxyl and amino groups.
