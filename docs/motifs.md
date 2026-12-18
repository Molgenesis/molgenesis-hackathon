# Identifying side groups at known HR-AFM sites

This is an independent, signal-based Extra Trees benchmark. It leaves ResolveFusion, the simulator presets and the original release files unchanged. It assumes that someone has already placed the scaffold and located the attachment carbon.

## Where to find OH, NH2 and ethyl

Use `site_group` in `site_labels.csv` or `catalog.csv`. The label for ethyl is `CH2CH3`. The broader `group` field includes spectators. Counts cover locally generated data, including probe and rotamer controls. The matched release uploads incrementally.

| Series | OH | NH2 | CH2CH3 |
| --- | ---: | ---: | ---: |
| [Matched 004–231](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-site-v2) | 3,419 | 3,192 | 3,192 |
| [S/F 232–236](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-sf-232-236) | 0 | 0 | 0 |
| [Mixed 237–241](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-mixed-237-241) | 57 | 70 | 5 |

For a small example, download [site pack 004](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-site-v2/MolGenesis_sites_004.zip). The 80 base rows contain ten examples of each of the eight labels. Join `patches.npz` to the CSV by `sample_id`. Filter `variant == "base"` for balanced comparisons.

## Reproduce the full run

Use the repository root in PowerShell, the molgenesis environment with the optional `site` dependencies and an editable installation. The local release folders under `data` are `MolGenesis_site_run`, `MolGenesis_SF` and `MolGenesis_mixed`. For each one, retain `catalog.csv`, `batches.csv`, all listed full ZIPs and the matching extracted site packs under `index/MolGenesis_complex_NNN`. The build reads the full noisy scans and molecular metadata directly from the ZIPs. A site pack alone lacks the distant core pixels required for the fit.

~~~powershell
conda activate molgenesis
python -m pip install -e . --no-build-isolation --no-deps
python scripts/build_core_references.py --fit-tilt
python scripts/build_motifs.py
python scripts/evaluate_motifs.py
python scripts/evaluate_motif_pose.py
python scripts/report_motifs.py
python -m pytest -q
~~~

Each builder uses three workers by default. The first command generates independent references for the recorded tip settings and completes the seven-angle grid for 0.34 N/m and 60 pm. The second verifies site pack hashes, full noisy array hashes, IDs and height sampling. Rerunning skips finished batches if their inputs match. Pass `--rebuild` after changing feature definitions or use a new output directory after changing reference physics. Keep about 4 GB of free space in addition to the local releases.

Open `data/MolGenesis_motifs/index.html` offline. The small `MolGenesis_motif_review.zip` contains that page, result tables and an eight-group example NPZ. The report uses the full local series and panel 004-00. No automatic upload is part of these scripts.

## Query a site

~~~powershell
python scripts/query_motifs.py --sample b004p00_4670742b19 --same-context
python scripts/query_motifs.py --stack data/MolGenesis_site_run/MolGenesis_complex_004/b004p00_4670742b19/df_exp.npy --core pentacene --anchor 35.29055556 82.78777778 --outward 0.1905280085 -0.9816817600 --azimuth 310.8556 --site-index 0 --same-context
~~~

The second example assumes the full 004 ZIP is extracted. Supply calibrated noisy float32 frequency shifts in Hz with shape (16, 128, 128), increasing closest support heights from 6.8 to 8.3 Å, 0.18 Å pixels, a centered scaffold, 0.34 N/m and 60 pm. Use the same probe and coordinate conventions as the [matched generator](site_batch.md). The anchor is a zero-based row and column. The outward vector is a unit vector in x, y. Azimuth rotates the canonical scaffold about +z in degrees. Use the original zero-based core SMILES atom order for `--site-index`.

Nearest neighbors use standardized raw and differential fingerprints from training only, one result per molecular graph. The optional context filter matches a rooted two-bond scaffold fragment. It does not change classifier inputs. The classifier refits on the eight matched groups and reports uncalibrated tree votes. Use `--lookup-only` for retrieval without fitting. A stack containing a different group may still receive a high vote for one of the eight candidates.

## Library and physical conventions

| Artifact under data/MolGenesis_motifs | Contents |
| --- | --- |
| `motifs.sqlite` | `motifs` joins original IDs and pose to local ring sizes, neighbor bond types, fused neighbors, attachment indices, elevation, group height and fit diagnostics. `profiles` contains one row per sample, signal and height. |
| `features.npz` | Join by `sample_id`. `raw_pool` and `delta_pool` each hold 784 pooled pixels. `raw_fp` and `delta_fp` each hold 275 named features. |
| `patches/MolGenesis_complex_NNN.npz` | Signed `delta_hz` in float32, shape (100, 16, 28, 28), aligned to the original noisy patches. |
| `references/*.npz` | Independently embedded, H-terminated core stacks, 46 heights from 6.6 to 11.1 Å. Includes coordinates, charges, seed, tilt and tip parameters. |
| `evaluation/` | Scores, per-group errors, vote gaps and row-level predictions, including the tilt comparison. |

~~~sql
SELECT sample_id, core, site_index, site_group, context, group_rise_A, fit_dz_A
FROM motifs
WHERE split = 'train' AND site_group IN ('OH', 'NH2', 'CH2CH3')
  AND registration_stress = 0 AND variant = 'base'
ORDER BY group_rise_A DESC LIMIT 20;
~~~

The panel H geometry defines a common crop. The H scan itself never serves as the subtracted signal. The fitted reference uses independent PPAFM simulations of the entire bare core. Each simulated image has the same 0.65 pixel Gaussian blur as the noisy input. The core mask samples within 0.9 Å of heavy atoms and at least 2.4 Å from the attachment site. One shared offset minimizes squared core error across 16 heights at fixed unit gain. The tilt experiment uses a common flat-core mask and seven candidate tilts. The classifier stays fixed. The residual includes changes in other groups, relaxation, charge redistribution and registration error.

The patch points outward along columns. Fingerprints measure contrast of columns 9–27 against columns 0–5, extrema, spread, transverse asymmetry, spatial gradients, contrast-weighted centroids and widths, outward bands and z derivatives. The two peak positions use closest support heights. Ground-truth atom heights, identities and pose labels are excluded from the classifier matrix. The ordinary comparison uses the supplied tilt during preprocessing. The separate tilt experiment estimates it from core signal.

## Evaluate and interpret

The main comparison uses a fixed 96-tree classifier, seed 20261216 and balanced class weights. Training includes probe and rotamer controls. Test metrics use base rows unless explicitly labeled. Scaffolds, panels, molecular IDs and canonical SMILES are checked for overlap across splits. Seven stressed training panels are excluded. Rows within a panel or scaffold are related.

| Held-out synthetic base scans | N | Pixels | Combined, recorded tilt | Combined, fitted tilt |
| --- | ---: | ---: | ---: | ---: |
| Validation | 3,360 | 91.34% | 92.35% | 91.70% |
| Test | 3,680 | 85.62% | 89.40% | 89.05% |
| Challenge | 640 | 77.66% | 85.16% | 85.16% |

On the 2,896 tilted test cases, assuming a flat backbone gave 66.75% with the combined classifier. Estimating tilt reached 88.85%. On the full test set, NH2 recall improved from 69.35% to 78.70% with recorded tilt, while ethyl fell from 90.65% to 90.00%. Extended 18-class test accuracy was 87.81% with 63.90% macro recall. Several rare classes have only a handful of test examples. The validation vote-gap threshold is a review heuristic for synthetic cases only.

## Experimental checks

For the seven team maps, place the six H2Pc frames and PTCDA_1342 from `ResolveFusion/maps` at commit `4abec6d` under `data/MolGenesis_motifs/real_input`. Each NPZ needs a 2D `Hz` array and scalar `pitch` in Å per pixel. Optional fields are `valid` and `center_yx`.

~~~powershell
python scripts/differential_afm.py (Get-ChildItem data/MolGenesis_motifs/real_input/*.npz).FullName
python scripts/report_motifs.py
~~~

Each map is fit separately with a known pitch, angle, shift, template height and positive affine contrast. The script infers the core from the filename. For a known candidate site use `--core` and `--exclude-atoms` with zero-based reference indices on a single scaffold. Mask invalid pixels using the output `valid`. The rim correlation measures pixels outside the fit mask. This checks registration and does not establish a side-group assignment. The frame H2Pc_82 fitted a different orientation from nearby frames. PTCDA_1342 had core r = 0.759 and rim r = 0.331. Inspect the residual before trusting either registration.

These simulations lack a substrate, dynamic tip-induced group motion and surface-relaxed geometries. The historical TOAT model has ether bridges. Verify the organizer's carbonyl structure separately before using it as experimental ground truth. Never treat a per-frame fitted template height as calibrated experimental z.
