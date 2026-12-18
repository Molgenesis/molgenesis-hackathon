# AFM site experiments

This folder is an independent contribution on the `samuel/afm-site-controls` branch. It leaves the team's model and experimental data unchanged. The aim is to identify a group at a supplied site and understand why the detector misses substitutions.

## Choose a download

Run the following from the root of a clean clone with Git LFS installed. On a working copy already in use by someone else, use a separate clone. For a small initial checkout set `GIT_LFS_SKIP_SMUDGE=1` in your shell before cloning. The first example uses PowerShell.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone --branch samuel/afm-site-controls --single-branch https://github.com/Molgenesis/molgenesis-hackathon.git afm-study
Set-Location afm-study
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
git lfs pull --include="afm_controls/dataset/*.npz"
Set-Location afm_controls
python package_data.py
python validate.py
python load_sites.py
```

The standard 20 array files take about 1.5 GB. They contain signed frequency shifts with clean and degraded versions, known-site crops, registration shifts, mixed-height masks and paired H₂Pc sensitivity cases. The CSV and JSON files can be reviewed without downloading the arrays.

| Goal | Start here |
|---|---|
| Understand the training data and findings | [Site data and first results](README.md) |
| Use the arrays in Python | [NumPy loader](load_sites.py) and [data guide](DATA_GUIDE.md) |
| Inspect reference differences | [Molecular graph audit](dataset/references.json) |
| Compare one model with separate detection and typing | [Detection and typing results](dataset/two_stage.json) and [predictions](dataset/two_stage_predictions.csv) |
| Check whether the image height gave away the answer | [Matched-height study](HEIGHT_STUDY.md) |
| Try height augmentation with the team's ten labels | [Training loader and simulated trade-offs](WINDOW_TRANSFER.md) |
| Recover full simulated images | [Field index](dataset/fields.jsonl) and [archive list](full_fields/bundles.csv) |

## Download the optional full images

The ZIPs contain 880 generated field files and no raw experimental scans. The 580 primary files contain two probe settings each. The 300 H₂Pc files contain one new field each. Store them locally when a new crop, a different registration or a full image is needed. The site loader does not use them. From the repository root, this example retrieves just the 52 simulated control geometries.

```text
git lfs pull --include="afm_controls/full_fields/control_*.zip"
cd afm_controls
python bundle_fields.py --split control --extract-to .
```

Other valid splits are `train`, `val`, `test`, `toat_probe` and `h2pc_sensitivity`. Pull `afm_controls/full_fields/*.zip` and omit `--split` to get all fields. Omit `--extract-to` to check the archive and each contained field without extracting. Files with different hashes are never overwritten. Allow about 1.5 GB for the archives plus 1.63 GB for the extracted arrays and local space for the LFS cache.

## What is safe to combine

- Use the supplied training split and keep every view of each molecule together. Each focus pack is a subset of a full pack. Height variants and offsets are repeated measurements of the same simulated geometry.
- Keep all control, trione and H₂Pc cases outside model fitting and threshold selection. Treat any scores in this folder as exploratory simulation results. Future validation should include independently acquired controls.
- No experimental scans, private credentials, confidential documents or teammate model weights are required for the supplied comparisons. Refitting or replaying the historical H₂Pc network requires separate access to the team's source assets, described in the data guide.
- This is a private team handoff. Review data rights before any public release.
