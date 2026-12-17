# Attempt 3: paper backbones, R-group enumeration and ppafm simulate-and-compare

## Idea

The aromatic cores of the meteorite molecules have already been proposed by the researchers
(Frye-Jones et al., *Planet. Sci. J.* 7:213, 2026, doi:10.3847/PSJ/ae9a8d; Fig. 9, Fig. 10 and
Appendix Fig. C2). What is still open are the side groups, which the paper draws as "R". They are
often slightly out of plane and appear very bright.

Instead of predicting a structure from the image, we:

1. **Take each proposed backbone** and transcribe it with its R sites ([backbones.py](backbones.py)).
2. **Enumerate the R groups.** Each site gets one of {H, CH3, OH, NH2}, the options named in the
   paper's captions (H, CH3, OH, NH2, NH, ...). Further options can be added in `R_OPTIONS`.
3. **Simulate each candidate with ppafm** ([simulate.py](simulate.py)):
   - The geometry comes from RDKit MMFF94 and is not flattened, so out-of-plane groups keep their height.
   - Both adsorption faces are simulated, because the drawn sp3 CH/CH2 hydrogens point up on one face and down on the other.
   - The tip is a CO tip (dz2 quadrupole), with Lennard-Jones forces and MMFF point charges.
   - Pixels are 0.1 Å and height steps are 0.1 Å. The amplitude is 60 pm (1.2 Å peak-to-peak, `DF_STEPS = 12`), following
     Percy Zahl's guidance below.
4. **Compare with the experimental height series** of the matched folder:
   - Rotation, translation and the absolute height offset are fitted jointly over all heights.
   - The score is the mean Pearson correlation over all heights.
5. **Rank the candidates**, report the best one, and estimate confidence. Confidence comes from the
   score gaps and from how much the ranking changes when the nuisance parameters change: amplitude,
   tip stiffness, blur, conformer and face.

**Validation:** the CPT sample has fully drawn structures with explicit CH3 and ethyl groups. The
same pipeline run with deliberately wrong side groups should rank the true structure first.

## Instrument facts from the organizers

Answers from Percy Zahl:
- **Oscillation amplitude:** about 50–70 pm, which is 0.5–0.7 Å, or 1.0–1.4 Å peak-to-peak. The amplitude matters
  little for the simulations. Ignore `AMPLITUDE_FB_SETPOINT = 8` in the .nc metadata: it is in mV after amplification.
- **Tunnel current:** the values in the .nc files are in nA after scaling. The display may show pA.
- **Frequency shift:** brighter means more positive Δf (repulsive) and darker means more negative Δf (attractive).
  This is the paper's convention, and our figures follow it.
- **Height:** a lower `z_setpoint` means the tip is closer. We checked this in Meteorite-04: the maximum Δf over the
  molecule rises from 2.6 Hz at z = 42.8 Å to 14.7 Hz at z = 40.9 Å.

## Dataset: what has which kind of ground truth

| Group | Folders | Molecules | Ground truth |
|---|---|---|---|
| Reference molecules | TOAT_exp, TOAT-Cl-2Br, PTCDA, H2Pc | 4 | Full structures |
| CPT sample | CPTsample | 13 with both scans and drawn structures | Full structures (CDXML). The "???" labels are stray notes, not R groups. |
| Murchison meteorite | Meteorite-00 … -11, Meteorite-misc | About 20 distinct molecules | Proposed backbones with R sites (paper) |

The lowercase folders `meteorite0/1/2` are copies or subsets of Meteorite-00, -01 and -05.

## Folder-to-figure mapping (meteorite)

The paper contains no file names, so the matching was done by us.

**Confirmed:** the z labels in the paper's height-series figures (C3 and C4) equal the z values on
the folder icons.

| Folder | Scans | Paper molecule | R sites |
|---|---|---|---|
| Meteorite-00 (+ meteorite0) | 591–596 | Fig. 10 #5 | 2 |
| Meteorite-01 (+ meteorite1) | 600–629 | Fig. 10 #13 | 3 |
| Meteorite-03 | 690–711 | Fig. 10 #1 | 3 |
| Meteorite-04 | 729–744 | Fig. 10 #4 | 2 |
| Meteorite-05 (+ meteorite2) | 760–796 | Fig. 10 #6 | 0 |
| Meteorite-07 | 823–828 | Fig. C2 #2 (shown in C3 as "2") | 2 |
| Meteorite-02b | 676–686 | Fig. C5 "0a": no structure proposed | – |
| Meteorite-06 | 802–812 | Fig. C5 "0b": no structure proposed | – |

**Likely, by visual match only:**

| Folder | Scans | Paper molecule | R sites |
|---|---|---|---|
| Meteorite-misc | 296, 308, 309 | Fig. 10 #11 (alkyl chain) | 0 drawn |
| Meteorite-misc | 349, 353, 354 | Fig. 10 #12 | 2 |
| Meteorite-misc | 298, 304, 306 | Fig. 10 #2 | 0 |
| Meteorite-10 | 892–921 | Fig. 10 #14 (same scan-line artifact) | 1 |
| Meteorite-11 | 981 (maybe 969) | Fig. C2 #1 | 1 |

**Not located:**
- Fig. 10 #3, #7, #8, #9, #10, and Fig. C2 #3, #4.
  - Guesses: Meteorite-02 might be C2 #4; Meteorite-11 952–958 might be C2 #3 or Fig. 10 #8;
    Meteorite-misc 303–307 might be Fig. 10 #9 or #10.
- Meteorite-08, Meteorite-09 and the small molecule pairs (Meteorite-misc 878/990/991,
  Meteorite-11 982–989) have no structure in the paper.
- No scans of the Fig. 9 chloroform-extract chains were found.

## R groups in the paper (all proposed structures)

There are 28 R sites on 15 structures:
- Fig. 10: #1 (3), #4 (2), #5 (2), #7 (2), #8 (3), #9 (1), #10 (1), #12 (2), #13 (3), #14 (1)
- Fig. C2: #1 (1), #2 (2), #3 (2), #4 (1)
- Fig. 9: #3 (2)

The paper's hints:
- #4: likely CH3 and NH2, judged by size.
- #8: the upper group is possibly ethyl.
- #14: OH or CH3.
- C2 caption: very dark edges are radical sites (missing H).

Groups the paper draws explicitly (COOH, OH, CHO, the ester in #7, the pyridazine in #2) are also
tentative. For now they are kept fixed as part of the backbone.

## Status

- [x] Backbones transcribed for the 7 scan-matched molecules with R sites: F10-1, F10-4, F10-5,
  F10-12, F10-13, F10-14 and C2-1. That gives 184 candidates.
- [x] ppafm installed: pip sdist, with the C++ libraries compiled by MSYS2 g++, running on OpenCL.
- [x] Faster alignment: a full search for the all-H candidate on each face, then a local search for the others
  (±5°, ±1 Å). The simulated range now goes down to 4.5 Å, and the height labels are corrected (lower turning point of
  the oscillation).
- [x] F10-4 v3: backbone variants (36 min, 160 candidates; v2 archived in `results/F10-4/v2_drawn_only/`).
  Variants: `drawn/mmff` (as drawn), `drawn/flat` (heavy atoms on the plane, only the H re-optimized),
  `dh-bridge` (C27/C28 dehydrogenated), `dh-5ring` (C25/C26 dehydrogenated), `dh-all` (fully aromatic C29H14O2).
  See "Backbone variants" below and `results/F10-4/variants{,_skeleton}.png`.
- [x] F10-4 v2: 60 pm amplitude, extended range, fast alignment (±12°, ±1 Å). This takes 6 minutes instead of 70.
  The v1 results are archived in `results/F10-4/v1_zmin5.5/`.
  - **h0 is no longer pinned:** h0 = 5.6–5.8 Å, while the range now starts at 4.6 Å.
  - **Face A:** no candidate's optimum sits on the window edge, and the angles agree at 264–272.5°.
  - **Face B:** 6 candidates still hit the window edge (317°). Face B's pose is poorly constrained, but face B scores
    lower anyway (≤ 0.755, against ≥ 0.744 for every face A candidate), so the ranking is unaffected.
  - **Ranking:** essentially unchanged from v1. OH/OH 0.839, OH/H 0.828, CH3/OH 0.816, H/OH 0.815, and all-H 0.809.
    The ranking on close heights only is also OH/OH first (0.797).
  - **Per-site averages (best face, all heights):**
    - R1: OH 0.813 > H 0.806 > CH3 0.801 > NH2 0.787
    - R2: OH 0.821 > H 0.813 > NH2 0.789 ≈ CH3 0.785
- [x] F10-4 against Meteorite-04 (v1): all 16 candidates × 2 faces. See `results/F10-4/` and "First result" below. One run takes about 70 minutes, almost all of it in the CPU registration search.
- [ ] Sensitivity of the ranking to amplitude, tip stiffness, blur and conformers, which gives the confidence estimate.
- [ ] Validation on the CPT molecules with known side groups.
- [ ] Run the remaining backbones. Add NH, ethyl and radical options where the paper suggests them.

## First result: Fig. 10 #4 vs Meteorite-04

Scans used: 733–741, z = 40.9–42.8 Å. Each candidate's rotation, shift and height offset are
fitted jointly over all heights. See `results/F10-4/rgroup_grid.png` and `height_series.png`.

- **Adsorption face:** face A wins for every R combination, with mean r 0.74–0.83 against
  0.71–0.75 for face B. The fitted rotation for face A is consistent, at 264–273°.
- **Best candidates:** R1 = OH, R2 = OH (r = 0.830). Next are OH/H (0.819), H/OH (0.806) and
  CH3/OH (0.805). The all-H reference scores 0.799. The ranking stays the same when only the 4
  closest heights are scored: 0.784, 0.773, 0.760 and 0.759.
- **Per-site averages (close heights):**
  - R1: OH 0.75 > CH3 0.73 ≈ H 0.73 > NH2 0.69
  - R2: OH 0.77 > H 0.75 > NH2 0.70 ≈ CH3 0.69

  CH3 at R2 and NH2 at either site are disfavoured. The paper suggested CH3 and NH2, based on
  size only.

**Caveats.** The gaps between candidates (about 0.01–0.03) are small compared with the systematic
errors:
- The simulation is dominated by bright spots from the hydrogens on the drawn sp3 CH/CH2 groups
  (cyclopentane and bridge), which stick up about 1.5 Å. The experiment shows no such spots. Either
  the gas-phase geometry is too non-planar for the adsorbed molecule, or those rings are drawn
  wrongly (they may be aromatic or dehydrogenated on Cu).
- The far heights (≥ 42 Å) give r ≈ 0.9 for every candidate. They only test the outline, and they
  inflate all the means.
- That first run used 1.0 Å peak-to-peak, i.e. a 50 pm amplitude (ppafm's `df_steps * dz` is peak-to-peak). That is at
  the low end of the range Percy Zahl gives. There is no Cu surface in the simulation, and the charges are
  MMFF point charges rather than a DFT Hartree potential.
- The fitted height offset h0 = 5.6 Å is close to the lowest simulated tip height (5.5 Å). The
  simulated range should be extended downwards.

**Next:**
1. Try a flattened or adsorbed geometry for the sp3 rings, and test the dehydrogenated backbone
   variants as additional candidates.
2. Weight the close heights more.
3. Scan the amplitude (50–70 pm) and tip stiffness to get a confidence interval on the ranking.

## Backbone variants (F10-4 v3)

Face A wins in every variant. Best (mean r over 9 heights, face A):

| variant | best R1-R2 | best r | mean r (16 cand.) | R2 = CH3 mean | R2 best option |
|---|---|---|---|---|---|
| dh-all/mmff | H-NH2 | 0.848 | 0.826 | 0.795 | OH 0.843 ≈ NH2 0.841 |
| drawn/flat | H-OH | 0.848 | 0.824 | 0.794 | OH 0.841 > NH2 0.833 |
| dh-bridge/mmff | OH-OH | 0.848 | 0.824 | 0.799 | NH2 0.836 ≈ OH 0.832 |
| drawn/mmff | OH-OH | 0.839 | 0.802 | 0.785 | OH 0.821 |
| dh-5ring/mmff | OH-NH2 | 0.838 | 0.803 | 0.757 | NH2 0.831 |

- **Planar beats puckered, but the variants are indistinguishable from each other.** Every planar
  version (flattened, bridge-dehydrogenated, fully aromatic) raises the mean by about 0.02 over the drawn MMFF geometry,
  consistent with the missing sp3-H spots. Flat, dh-bridge and dh-all tie at 0.848, so the data cannot say
  whether the ring is dehydrogenated or just pressed flat.
- **R1 is not resolved:** in the three planar variants all four options are within 0.01 (0.816–0.831).
- **R2:** CH3 is the worst in every variant (0.03–0.05 below the next option in the planar and dh-5ring variants; only 0.004 below NH2 in drawn/mmff). OH and NH2 are consistently
  the best, but they cannot be told apart (≤ 0.01). The v2 preference for OH at R1 disappears once the sp3-H
  artefact is removed.
- **Closest height only:** the top 7 are all `drawn/flat`, led by OH-NH2 (0.891).
- **Face B** often hits the angle window edge (317° / 343.5°), which does not matter because it scores ≤ 0.77.
  Two weak dh-all face-A candidates (CH3-CH3, NH2-CH3) sit at the +12° edge (283.5°): the planar variants
  prefer about 280° against the 272° prior from the drawn molecule. They would not move into the top group.
- **Conclusion so far:** R2 ∈ {OH, NH2} (not CH3, probably not H), and R1 is undetermined. The 0.01-level
  differences need the amplitude/tip sensitivity scan before they mean anything.

## Files

| File | Contents |
|---|---|
| `backbones.py` | Backbone graphs, R sites, `enumerate_candidates`, `substitute` |
| `simulate.py` | Geometry, ppafm simulation, experiment loading, registration and scoring. Run as `python simulate.py F10-4`. |
| `make_figure.py` | `rgroup_grid.png`, `height_series.png` (best variant) and `variants.png` per backbone; `--overlay` adds the skeleton (`*_skeleton.png`), `--dir` points it at an archived run |
| `make_variant_structures.py` | `variant_structures.png`: 2D graph and side view (R = H geometry) of each backbone variant |
| `results/<key>/` | `scores.json` (ranking and fitted pose/height), `sims.npz`, `experiment.npz`, figures |
