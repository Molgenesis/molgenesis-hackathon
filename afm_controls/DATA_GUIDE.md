# Data guide

## Layout

Each standard `dataset/<tag>.npz` has an accompanying CSV in the same row order. Load with `allow_pickle=False` and check `sample_id` as in [load_sites.py](load_sites.py). The site arrays are directly usable without running a simulator.

| Tag | Contents |
|---|---|
| `train`, `val`, `test` | Matched series on 19 ring systems, with all eligible surrounding sites |
| `train_relief`, `val_relief`, `test_relief` | Six harder backbones with torsional freedom, grouped into the same splits by the reader |
| `focus_*` | Subset of corresponding files. Never append to the full examples. Includes the selected target and up to one additional carbonyl site per image |
| `control` | New simulations of 15 known molecules using 41 surface-relaxed and 11 gas-phase poses, counting alternate views. Two tip settings per pose |
| `toat_probe` | Four diagnostic panels of the trione, with distinct positions and fixed neighboring halogens in two panels |
| `h2pc_sensitivity` | Paired archived and regenerated noisy views under different partial-charge assumptions |
| `train_shifts` | Four re-extractions per training example, sampled from the parent field |
| `stress_test`, `stress_test_relief`, `stress_control` | Registration and height-mask diagnostics on nominal-tip views |
| `fields.jsonl` | Source of each locally retained full field, shape, geometry, coordinates in Å, charges, settings and file SHA-256. Match `uid` to CSV `stack`, or to `sample_id` for H₂Pc |

**Standard arrays**  `noisy_hz` and `clean_hz` are signed frequency shifts in Hz, float32 with shape (views, 16, 28, 28). `pitch_A` is 0.18 Å. `z_A` runs from 6.8 to 8.3 Å in steps of 0.1 Å. Each geometry sets zero at the carbon-equivalent upper Lennard-Jones envelope. These values cannot be equated to an experimental absolute tip height. For multi-height work, preserve the order and compare physically compatible heights.

**Geometry**  A label requires a ring carbon with two ring-bonded neighbors and one external neighbor. Only the ten supported classes are kept. Other sites are omitted. Columns run outward and rows run left in the registered frame. The patch center lies 1.35 Å beyond the reference anchor, which lands at row 13.5, column 6 using zero-based indices. Bilinear sampling uses only valid in-frame pixels. Projection from the two adjacent ring bonds gives the outward direction without using the true substituent vector. In flat panels the reference is the H case. For twisted and relaxed structures the anchor follows the local backbone. Cropping therefore assumes a known site and good registration. The shift test covers translation only.

**CSV keys**  `core` groups parent structures. `panel` identifies the matched series. `mol_id` is a truncated hash of canonical SMILES in the main packs. `stack` identifies one geometry with two tips. `tip` selects 0 or 1. Atom indices refer to the explicit ordered graph in the source field. Re-parsing canonical SMILES may reorder atoms. `role` tracks target, selected carbonyl or context. Filter by `label` to count **all** carbonyls. `neighbor_z_vs_ring_mean_A` compares the external atom with the mean height of all ring atoms. `delta_z_bond_A` compares it with its own carbon. `neighbor_local_plane_distance_A` is the absolute distance to the plane through that carbon and its two ring neighbors. `clean_sd0_hz` describes contrast at the closest height. It is unavailable on real data.

**Shift data**  `train_shifts.npz` uses the full train order followed by train_relief. Shape is (5060, 4, 3, 28, 28) for two pixels inward, outward, left-negative and left-positive at indices 0, 5 and 10. Offsets are 0.36 Å. Pick a position per view per epoch with `shift_training`. These 20,240 additional crops reuse existing fields and noise. They confer no extra independent sample size.

**Stress data**  Join by ID to the corresponding full split. `inward2_hz` and `outward2_hz` contain three heights. `mixed_hz` is a single frame with a simulated partial rescan. Pixels in `valid` come from height 6.8 Å, the remainder from 7.8 Å. Compare `z_map_A` to `nominal_A` with numerical tolerance. Of 1,664 views, 1,248 have a stale region. The remaining 416 are fully valid. This tests mask logic on artificial rectangular boundaries. Experimental Z units, offsets and tolerances must be checked separately.

**Charge pairs**  `original_noisy_hz` and `noisy_hz` each hold (300, 16, 28, 28). These use historical noise settings. All original noisy scans were exactly reproduced from archived clean fields and noise seeds. Three original clean fields were also re-simulated as checks. A negative `clean_replay_max_abs_hz` means no clean replay was attempted for that row. The same geometry, tip, crop, seed and noise procedure were used for the replacement. Noise magnitude depends on image range. Only the 240 base views enter the headline comparison. Other rows are tip or rotation variants. The replacement does not reoptimize the geometry or change the tautomer.

## Simulation assumptions

- The development and trione panels use one seeded ETKDGv3 conformer per case with converged MMFF94 optimization and MMFF partial charges. Groups can change the conformation. Fixed panel orientation and reference coordinates support comparison, while the other coordinates and the reference height can change. They are vacuum estimates.
- The control input coordinates come from Julius's converged MACE-medium+D3 calculations. Surface runs retain adsorbate geometry and MMFF partial charges. No explicit metal slab, substrate screening, charge transfer or electronic-structure density enters the AFM force calculation. Gas entries are centered and oriented with principal axes. Geometry quality on a real sample requires a separate fit.
- The team's PPAFM engine uses a flexible oxygen probe, nonperiodic Lennard-Jones and point-charge forces, dz2 electrostatics with tip parameter −0.025, radial stiffness 20 N/m, sensor frequency 30,300 Hz and stiffness 1,800 N/m. Tip 0 uses lateral stiffness 0.34 N/m and amplitude 60 pm. Tip 1 changes one setting to 0.25 or 0.50 N/m, or 50 or 70 pm. The panel fixes the alternate setting. The simulator uses peak-to-peak travel in Å.
- Roughness estimates come from the team's 30 selected frames, 611–627, 648–650, 658–664, 679, 680 and 828. After resampling to the site pitch, the script estimates each axis by scaled MAD of second differences divided by √6 and a robust image span. `noise_profile.csv` contains summary statistics only. Each stack draws one profile, Gaussian blur of 0.42–0.85 pixels, pixel noise and row offsets. The profiles may include image structure. This approximate model omits drift, feedback and many tip changes. Those 30 frames have informed the noise model and should be disclosed in subsequent testing.
- Raw local files under `raw/` hold `df_hz` with shape (2, 16, N, N), atom coordinates, charges and JSON metadata. The 300 local `h2pc/` files hold (16, 128, 128) and the paired patches. The portable ZIP contains the site data and a field index. Full fields, experimental scans, original archives and the pretrained classifier are excluded.

## Checks and boundaries

`validate.py` checks unique IDs, all clean patch hashes, finite arrays, label counts, panel registration relative to frame centers, charge sums, focus membership and exact mask provenance. It verifies the overlapping interiors of all four training shifts. There are 5,052 unique clean training crops among 5,060 views. Symmetry of phenazine's H reference gives eight repeated crops within training. No clean patch hashes, exact molecular graphs or designated parents cross the development splits. The diagnostic trione set deliberately shares two graphs with simulated controls. H₂Pc uses legacy cases and is entirely separate.

`audit_sources.py` compared canonical graphs to the site, mixed, SF and train_ai3d catalogs. Only simulated-control PTCDA matched within the main collection. This scan excludes the two additional TOAT and H₂Pc diagnostic studies. It cannot rule out structural analogues or overlap with other branches or workloads. Before pooling other corpora, audit the combined split by core and canonical structure.

`evaluate.py` and `two_stage.py` standardize each selected stack jointly, pool each height to 7 × 7, and use class-balanced Extra Trees with 180 trees and seed 20261218. Two-stage detection uses the validation ROC point maximizing sensitivity minus false-positive rate. Type prediction uses substituted training rows only. Predictions are model scores without real-world probability calibration. The comparisons are descriptive, with few independent parent molecules and class imbalance. No checkpoint, classification threshold or real-data label in the team's checkout has changed.

## Reproduction

Run in this directory. The supplied arrays, loader and validation script are sufficient to start. Local Windows generation used Python 3.11.18 in the molgenesis Conda environment with NumPy 2.4.6, SciPy 1.17.1, RDKit 2026.9.3, PPAFM 0.4.1, scikit-learn 1.9.1, PyTorch 2.14.1+cpu and Matplotlib 3.11.2. Native simulator and numerical-library differences can affect exact outputs.

```text
python validate.py
python load_sites.py
python evaluate.py
python two_stage.py
python preview.py
```

The local team engine was copied from the MolGenesis project and Julius's structural-relaxation worktree. The checkout revisions at audit time were 63c096b and 62ac4a7 respectively. The local geometry helper permits extra depth for twisted molecules and the grid expands for those deeper structures. To regenerate from scratch in a fresh copy, keep the supplied noise summary and `inputs/` geometries. Existing full fields are reused by ID, so use a fresh directory after changing parameters.

```text
python generate.py
python relief.py
python extract.py
python jitter.py
python toat.py
```

The following steps additionally require the original sibling checkouts. `noise_profile.py` reads the processed experimental-preprocessing-v4 inputs. Run it before extraction only when rebuilding the noise profile. `h2pc.py` uses the site catalog and batches 116, 170 and 224. `compare_charges.py` expects the team's frozen eight_raw.pt in `inputs/`. `audit_sources.py` reads the four catalogs and both reference lists. `field_index.py` requires all newly simulated fields locally.

```text
python h2pc.py
python compare_charges.py
python audit_sources.py
python field_index.py
python validate.py
```
