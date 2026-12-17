# MolGenesis: where we are and what to do next

Written 17 Dec 2026 (evening, Europe) after reading every branch of the repository, the research handoff and the team messages. Everything marked **NEW** was produced in this session on a laptop CPU. Numbers are copied from files; the file is named next to each number so you can check it.

## 1. The short version

1. **Steps 1 to 4 work** (load, register, simulate, match the core). Nobody disputes this and the real-data evidence is good: halogen 30/30 frames, controls 3 of 3 after flattening H2Pc.
2. **Side groups fail for three separate reasons, and only one of them is the model.** See section 3.
3. **NEW: the side-group classifier is no longer the weak link in simulation.** Trained on Samuel's full matched side-group dataset (21,724 stacks, the eight groups that matter for meteorites), a small CNN gets **94.9 % top-1 on cores it has never seen**. The "55 %" in our summary comes from a different, tiny dataset (240 scans, sulfur and fluorine groups). The tree baseline on the same task gets 85.6 %.
4. **NEW: surface relaxation does not help the whole-image score, and this is now a measured result, not an impression.** On Julius's 15 real control molecules, surface minus gas-phase r is +0.0001 on average. But the same table shows the whole-image score cannot pick the true structure from near-miss decoys either way (6 of 10). The score is the problem, not the relaxation.
5. **NEW: first real-data check passed, in close frames only.** On real H2Pc, where every peripheral site is a bare C-H, the simulation-trained classifier calls 87 % of sites H in frames within 0.3 Å of the closest one, and 59 of 59 confident calls are right. Higher frames fail (38 %). This is a negative control; no real molecule with a known side group has been scored yet. That positive control (the 12 coal-tar-pitch molecules) is the first job for the next session.
6. **Not done: Valency.** There is no Valency token on this machine, so no Valency calls were made. A ready-to-run script covers the topics Amit's 39 calls did not. It needs one command once a token is set (section 7).

## 2. State of each step

| Step | Status | Evidence | Owner |
|---|---|---|---|
| 1. Load and register experimental stacks | Done | V4 stacks, 8 registered runs; `spm_loader`, `stack_builder` | Ghazal, Julius, Peter |
| 2. Simulate candidates (ppafm, CO tip) | Done | 23,800 synthetic stacks; batch generator | Samuel |
| 3. Match simulation to experiment (pose, gain, height fitted) | Done | `validation/compare.py`; height is fitted per stack | Peter |
| 4. Identify the core | Works | Simulation: core 98.7 %. Real: controls 3 of 3 with flat models; halogen 30/30 | Ghazal, Peter, Amit |
| 5. Identify side groups | **Fails on real data; solved in simulation (NEW)** | Real: carbonyl vs ether 16/30 (chance). Simulation: 94.9 % on unseen cores | open |
| 6. Chemistry and formula constraints | Audit only | 28 of 28 wrong top picks had a different formula from the truth | open |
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


## 5. What the literature says (web search; Valency still to run)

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

1. **Run the site classifier on real molecules with known side groups.** Use the 12 CPT/PP control molecules (structures from the CDXML files) with Julius's fitted poses, and TOAT as a further "H everywhere" control. Use only frames within 0.3 Å of the closest one. This gives the first real-data side-group accuracy. Code: `real_sites.py` (full chain) and `site_predict.py` (interface). If it works on controls, apply it to the two R sites of F10-4 and the R sites of the other six backbones in `backbones.py`.
2. **Fix the fits that stop at the search window edge** (52 % in `scores.csv`), then re-judge relaxation with the local score at the site, not whole-image r. Re-fit height per geometry arm (Peter's point 3).
3. **Add an absolute-fit floor to step 8** (Peter's point 4): below r ≈ 0.4 say "nothing fits"; a wrong pose won with 100 % confidence without it.
4. **Report sets, not single answers.** For each site give the coarse class and the conformal set; give "undecided" when the set has more than two groups.
5. **Use the mass-spectrometry formula list as a prior** on the joint structure. It breaks ties that images cannot (same-size groups), and it is how the published groups do it.
6. **Fix references before any test:** TOAT has carbonyl bridges; check the H2Pc tautomer; re-run halogen with CH3 as a competitor.

**GPU, last (TUM RTX 5080):**

7. **Extend the real-stack classifier** (section 4)**:** add classes (carbonyl, ether bridge, halogen, "none of these"), widen the simulated tip (amplitude 40 to 140 pm, lateral stiffness 0.25 to 1 N/m), pixel sizes 0.10 to 0.18 Å, real background and noise from our own unknown frames. Train on the full 45 GB stacks so the model also learns to find sites.
8. **Conformer and adsorbate ensembles per candidate** (MACE on the slab), each with its own fitted height, only for the shortlist of each field.
9. **Electrostatics for polar groups** on the shortlist only (Hartree potential or full-density model in ppafm).
10. Optional: style translation between simulated and real frames (Huang et al. 2026), only after checking on matched synthetic edits that it does not erase or invent a small group.

## 7. Valency

No calls were made: the machine has no `VALENCY_TOKEN`, and the service rejects requests without one. To run the second literature pass (7 topics, about 60 calls, all on side-group physics, height fingerprints, non-planar molecules, simulation gap, complex mixtures, current channel, none of which the first pass searched):

```bash
export VALENCY_TOKEN=...   # Valency Hub > Access tokens
python sidegroup_classifier/code/valency_sidegroups.py docs/literature
```

It writes a reading list, a JSON file and a call log (titles and identifiers only, as the terms require). It reuses the client on `amit/valency-bond`.

## 8. For tonight's submission

Claim: steps 1 to 4 with the real-data validation; the measured reasons why side groups fail (section 3); the new site classifier with its calibration and its limits (section 4); the plan (section 6).
Do not claim: any structure for an unknown field; side-group identification on real data (the H2Pc result is a negative control only); 94.9 % as a real-data number.
One sentence that is true and strong: "In simulation we identify eight side groups on unseen cores at 95 % with calibrated abstention; on real scans we show, with decoys on 15 known molecules, that whole-image matching cannot do this, and we have built the local test that can be validated next."

## 9. Files

Everything from this session is in the folder `sidegroup_classifier/` on branch `ghazal/sidegroup-classifier`. No existing file or branch was changed. See `sidegroup_classifier/README.md` for the file list and the commands to reproduce.
