# MolGenesis: where we are and what to do next

Written 17 Dec 2026 (evening, Europe) after reading every branch of the repository, the research handoff and the team messages. Everything marked **NEW** was produced in this session on a laptop CPU. Numbers are copied from files; the file is named next to each number so you can check it.

## 1. The short version

1. **Steps 1 to 4 work** (load, register, simulate, match the core). Nobody disputes this and the real-data evidence is good: halogen 30/30 frames, controls 3 of 3 after flattening H2Pc.
2. **Side groups fail for three separate reasons, and only one of them is the model.** See section 3.
3. **NEW: the side-group classifier is no longer the weak link in simulation.** Trained on Samuel's full matched side-group dataset (21,724 stacks, the eight groups that matter for meteorites), a small CNN gets **94.9 % top-1 on cores it has never seen**. The "55 %" in our summary comes from a different, tiny dataset (240 scans, sulfur and fluorine groups). The tree baseline on the same task gets 85.6 %.
4. **NEW: surface relaxation does not help the whole-image score, and this is now a measured result, not an impression.** On Julius's 15 real control molecules, surface minus gas-phase r is +0.0001 on average. But the same table shows the whole-image score cannot pick the true structure from near-miss decoys either way (6 of 10). The score is the problem, not the relaxation.
5. **The missing piece is one bridge:** run the site classifier on real frames at the sites given by the fitted backbone. The code for that bridge is written (`site_predict.py`). It has not been run on real data yet. That is the first job for the next session.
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

### The price of not knowing the height (single-frame model)

A real stack has 1 to 16 frames at heights we do not know in absolute terms, on a Hz scale that differs from ppafm's. Two extra models measure what that costs (same data, same split, base scans):

| Model input | Test cores | Challenge cores |
|---|---|---|
| All 16 heights, known order, absolute Hz | **94.9 %** | **90.4 %** |
| Closest plane only, absolute Hz (16 epochs) | 80.5 % | 77.5 % |
| One frame, height unknown, gain and offset removed: closest plane | 76.9 % | 70.8 % |
| Same model, a frame 0.6 Å higher | 50.7 % | 54.2 % |
| Same model, a frame 1.5 Å higher | 31.7 % | 35.4 % |
| Same model, all frames averaged without knowing their height | 50.8 % | 50.0 % |

Three conclusions:
- **The height stack is worth about 14 points** (80.5 % to 94.9 %). This is the strongest evidence we have for Gizi's height-fingerprint idea, and it is the gain that whole-image scoring throws away.
- **Far frames carry almost nothing and actively mislead.** Averaging all frames blindly is worse than using the closest frame alone (51 % vs 77 %); CH3 and ethyl drop to 0 %. Use the closest frames, as Peter found on real data.
- **The right model for real data is in between:** frames in their known order with their known *relative* spacing (the setpoint differences are measured; only the absolute offset is unknown), trained with a random height offset. That model is not trained yet. It is step 7 of section 6 and is small enough for a CPU.

End-to-end check of the bridge code (`site_predict.py`): on the 20 pilot stacks, which were generated separately at 0.16 Å pixels, the site and the outward direction were computed from the backbone coordinates only, a patch was cut from the full image and the single-frame model was applied to the closest frame. **18 of 20 correct.** The two errors are the twisted biphenyl core and the tilted variant. This tests the geometry of the patch extraction, not generalisation: several pilot cores are training cores.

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

1. **Run the site classifier on real frames of known molecules.** Use the 12 CPT/PP control molecules (real side groups, known structures from the CDXML files) with Julius's fitted poses, then TOAT and H2Pc as "H everywhere" controls. This gives the first real-data side-group accuracy. Code: `site_predict.py` (`SiteClassifier.classify(frames, pitch, site, outward)`). If it works on controls, apply it to the two R sites of F10-4 and the R sites of the other six backbones in `backbones.py`.
2. **Fix the fits that stop at the search window edge** (52 % in `scores.csv`), then re-judge relaxation with the local score at the site, not whole-image r. Re-fit height per geometry arm (Peter's point 3).
3. **Add an absolute-fit floor to step 8** (Peter's point 4): below r ≈ 0.4 say "nothing fits"; a wrong pose won with 100 % confidence without it.
4. **Report sets, not single answers.** For each site give the coarse class and the conformal set; give "undecided" when the set has more than two groups.
5. **Use the mass-spectrometry formula list as a prior** on the joint structure. It breaks ties that images cannot (same-size groups), and it is how the published groups do it.
6. **Fix references before any test:** TOAT has carbonyl bridges; check the H2Pc tautomer; re-run halogen with CH3 as a competitor.

**GPU, last (TUM RTX 5080):**

7. **Retrain the site classifier for real data** (ordered frames, known relative spacing, random height offset; see section 4)**:** add classes (carbonyl, ether bridge, halogen, "none of these"), widen the simulated tip (amplitude 40 to 140 pm, lateral stiffness 0.25 to 1 N/m), pixel sizes 0.10 to 0.18 Å, real background and noise from our own unknown frames. Train on the full 45 GB stacks so the model also learns to find sites.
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
Do not claim: any structure for an unknown field; any side-group result on real data; 94.9 % as a real-data number.
One sentence that is true and strong: "In simulation we identify eight side groups on unseen cores at 95 % with calibrated abstention; on real scans we show, with decoys on 15 known molecules, that whole-image matching cannot do this, and we have built the local test that can be validated next."

## 9. Files

Everything from this session is in the folder `sidegroup_classifier/` on branch `ghazal/sidegroup-classifier`. No existing file or branch was changed. See `sidegroup_classifier/README.md` for the file list and the commands to reproduce.
