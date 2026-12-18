# Real-controls evaluation and reference review (night of 17 to 18 December)

Branch `samuel/real-controls-eval`. Everything is inside this folder; no existing file of the repository is changed.
This page is updated through the night. **Last update: 18 Dec, 01:15 CET (first push, work in progress).**

## Why this exists

Two questions from Samuel, both about the side-group step on **real** scans:

1. Does adding his new simulated site dataset (branch `samuel/afm-site-controls`, folder `afm_controls/`: 5,060 training views
   with many carbonyl, halogen and methyl sites) improve the models we already have, when they are tested on the 275 labelled
   real sites of the 16 control molecules?
2. Our references for two control molecules, TOAT and H2Pc, are not the same everywhere. Which version is right, and which
   results are affected?

## Status board

| Item | State | Where |
|---|---|---|
| Ghazal's published real-site numbers reproduced on this machine | **Done.** Her frozen `union.pt` gives the same output on all 275 sites (largest difference 0.0000) | `team_eval/eval_ghazal_union/real_eval.py check` |
| Ghazal's ten-class recipe retrained with and without the new data, three seeds | Running, first numbers about 01:40 CET | `team_eval/eval_ghazal_union/` |
| Julius's binary detector retrained with and without the new data | Running | `team_eval/eval_julius_binary/` |
| Samuel's SiteNet retrained with and without the new data | Running | `team_eval/eval_sitenet/` |
| TOAT: which molecule is it | Review running; preliminary answer below | `team_eval/ref_toat/` |
| H2Pc: tautomer and the charge error | Review running; preliminary answer below | `team_eval/ref_h2pc/` |

## Reference issues (preliminary, the full review with evidence follows)

**TOAT.** Two different molecules carry this name in our files.

| Version | Formula | Where it is used |
|---|---|---|
| Ether bridges, no carbonyl: `c1cc2c3c(c1)Oc1cccc4c1N3c1c(cccc1O4)O2` | C18H9NO3 | `data/known_molecules.csv`; all 300 simulated "challenge" TOAT entries of the site release `afm-site-v2` (batches 98, 152, 206) |
| Three carbonyl bridges: `O=c1c2cccc3c(=O)c4cccc5c(=O)c6cccc1c6n(c23)c45` | C21H9NO3 | Julius's `structures/controls.csv`; the 275-site real benchmark (6 of its 10 real C=O sites are on TOAT and TOAT-Cl-2Br); the new `control` and `toat_probe` sets |

The name (tri**oxo**-azatriangulene, "oxo" meaning C=O) and Ghazal's summary (section 5.9) point to the carbonyl version.
Consequence if that holds: every simulated "challenge core TOAT" score in our documents was measured on a molecule that is not
the control molecule. It says nothing about real TOAT.

**H2Pc.** Two separate problems.

- *Tautomer.* `structures/controls.csv` has the two inner hydrogens on neighbouring rings. The stable form has them on opposite
  rings (the simulated archive has the opposite form). Ghazal reported this too.
- *Charges.* In all 300 archived H2Pc simulations the partial charges add up to **−6 e** for a neutral molecule. First finding
  on the cause: the force field (MMFF94) gives each of the six unprotonated ring nitrogens a formal charge of −1. A check of
  every other molecule in the archive for the same error is running.

## How the comparison is done

- The published checkpoint is never changed. It is first reproduced, then the same recipe is retrained here twice: once as
  published and once with the new training views added. Same network, same augmentation, same number of training steps, same
  random seeds, same rule for picking the epoch (simulated validation only).
- Only the `train` and `train_relief` parts of the new dataset enter training. Its `control`, `toat_probe`,
  `h2pc_sensitivity`, `stress_*` and `focus_*` parts are diagnostics and are never used for training or for any choice.
- No setting is chosen on real data. Every run is reported, including the bad ones.
- Real sites, poses and labels are Julius's; patch extraction, gates and the element prior are Ghazal's, unchanged.
- There are only 20 substituted real sites on 5 molecules. Differences are given with intervals that resample molecules.

## What you can do now

- **Julius** (owner of `structures/controls.csv`): the H2Pc entry is the neighbouring-ring tautomer. The opposite-ring form is
  `c1ccc2c(c1)c1nc2nc2[nH]c(nc3nc(nc4[nH]c(n1)c1ccccc41)c1ccccc31)c1ccccc21` (from Ghazal's summary, section 5.9).
- **Anyone who can run the pose fit:** all seven real methyl sites are on PP-TI108 and PP-TI160, whose poses fit poorly
  (r 0.37 and 0.45) and six of the seven are in regions not scanned at the nominal height. Until these two are refitted on
  at-height pixels, no model can be tested on a real methyl, whatever we train.
- **Everyone writing the submission:** please do not quote simulated "challenge core" scores for TOAT or H2Pc as evidence
  about the real controls (see above).

## Not in this folder

Raw experimental scans, crops of them, the training arrays and the organisers' draft article are not pushed. The scripts
rebuild what they need from the team's data locations (`common/paths.py`).
