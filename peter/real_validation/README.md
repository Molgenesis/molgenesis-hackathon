# Real-data validation of simulate-and-compare (challenge 1.4)

Peter Daka, molgenesis team. This folder tests the team's simulator settings and ranking idea on
real BNL HR-AFM data with known molecules. Each result below is reproduced by the scripts here.

## Question

When a candidate molecule is simulated with the team settings (PPAFM, CO tip, 60 pm amplitude,
`batch_config()`) and matched to a real Δf frame, does the right molecule win, and how fine a
chemical difference can the match resolve?

## Method

- **Real data:**
  - BNL PNG exports of Au(111) COR-TOAT (scans 182–192, 10 frames) and TOAT-Cl-2Br (scans 411–434, 20 frames). The pixel size, 0.1002 Å/px, is read from the `.nc` headers and is not fitted.
  - H2Pc (scans 82–95) and PTCDA (scan 1342) maps from `feature/resolvefusion-ai`, with the pixel size stored in each file.
- **Simulated candidates (`sims/`):** 16 tip heights at 0.10 Å steps, 0.18 Å/px; provenance is in `sims/manifest.csv`.
  - Batch-001 stacks: the team generator.
  - Flat stacks (`simulate_references.py`): the same settings, but tilt 0 and the carbon backbone at z = 0.
- **Match (`score_frames.py`):** `molgenesis.validation.compare` fits rotation, mirror, shift, positive gain and offset. The simulated height is searched over all 16 heights. The candidate with the lowest reduced χ² wins, and Pearson r is reported.
- **No-decision rule:** if the winner's r exceeds the runner-up's by less than 0.05, no decision is reported. This threshold was set after seeing these frames, so it must be checked on new data.

## Results

Figure: `results/real_validation.png`. Per-frame numbers: `results/toat_summary.csv` and `results/known_summary.csv`.

| Test | Result |
|---|---|
| **1. Pose.** Cl-2Br simulated as in batch 001 (2.5° tilt, height set by the Br top) vs flat at TOAT's backbone height, on the 20 real Cl-2Br frames | Median best r 0.66 (tilted) vs 0.86 (flat); flat is better on 20/20 frames. The gap is largest on close frames (r 0.38 vs 0.84 on scans 411–422) and closes at far heights. |
| **2. Halogen.** Carbonyl TOAT vs carbonyl TOAT-Cl-2Br, both flat, on all 30 frames | The correct molecule wins on 30/30 frames. With the 0.05 margin rule, 22 frames are decided (22 correct) and 8 get no decision: the farthest Cl-2Br frames (428–434) and COR-TOAT 192. The fitted height rises steadily through each stack (index 3 → 15 for scans 411 → 434). |
| **3. Bridge chemistry.** Carbonyl (C=O) vs ether (O) bridges for the true molecule | Carbonyl wins on 16/30 frames, no better than chance. The median r difference is 0.008, too small to tell the two apart. |
| **4. Known molecules.** H2Pc and PTCDA among 14 candidates | Where the frame fits at all (H2Pc 91 and 95, PTCDA 1342; r 0.72–0.82), the true molecule ranks 1st. It is never decided, because a side-group variant ties within 0.05 (H2Pc-COOH, PTCDA-OH). H2Pc 82–85 fit nothing (best r < 0.4 at every height) and correctly get no decision. |

## What this means for the team

1. **Pose:** candidates must be simulated in the same pose. A random tilt, or a height rule set by the tallest atom (Br), penalises one candidate and can flip the ranking.
2. **Halogens:** with matched poses, halogen substitution is identified reliably on real data.
3. **Small groups:** a whole-image score barely changes between C=O and O bridges. Side groups (the focus of 1.4) need scoring local to each site, as in `julius/structural_relaxation/score.py`.
4. **Far frames:** these carry little chemical information. Ranking should use the closest frames, or combine frames, and report no decision where the gap is small.

## Limits

- **Sample size:** 30 TOAT-family frames from two molecules, one session each. The frames are not independent.
- **COR-TOAT identity:** it is taken as the carbonyl structure (organisers' reference per Julius's `groundtruth.py`). TOAT-Cl-2Br halogen positions are inferred, not confirmed.
- **Input format:** the PNGs are log-scaled exports, not raw Δf. Raw `.nc` frames need background and outlier handling first.
- **Candidate set:** small (5 TOAT-family candidates; 14 for H2Pc/PTCDA). This is not an open-set test.
- **Margin threshold:** chosen post hoc.

## Rerun

```
pip install -e <repo>            # molgenesis (compare, loading)
python score_frames.py --png "<HRAFM-exp-images>/TOAT*/*.png" --pitch 0.1002 --sims sims ^
    --candidates TOAT_ether TOAT_Cl_2Br_ether_tilt TOAT_Cl_2Br_ether TOAT_co TOAT_Cl_2Br_co ^
    --out results/toat_frames.csv
python score_frames.py --maps "<repo>/ResolveFusion/maps/H2Pc_*.npz" "<repo>/ResolveFusion/maps/PTCDA_*.npz" ^
    --sims sims --candidates H2Pc H2Pc_CH3_i31_NH2_i25 H2Pc_COOH_i4 H2Pc_NH2_i4 PTCDA PTCDA_CH3_i5 ^
    PTCDA_COOH_i18_CH3_i0 PTCDA_OH_i5 TOAT_ether TOAT_CH3_i4 TOAT_OH_i4 TOAT_Cl_2Br_ether TOAT_co TOAT_Cl_2Br_co ^
    --out results/known_maps.csv
python summarize.py
```

Each scoring run takes about 25 minutes on 2 cores. `simulate_references.py` needs ppafm (Linux), and its outputs are already in `sims/`.
