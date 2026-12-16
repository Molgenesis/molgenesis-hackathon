# Molecular Structure Determination by High-resolution Scanning Probe Microscopy

**Challenge:** Determine the chemical structure of unknown molecules using high-resolution scanning tunneling microscopy (STM/AFM) and tunneling-current images. The goal is to identify which atoms are present and how they are connected, without combining the measured data with background information about the molecules, the rules of chemistry, or related literature.

## Input

- HR-(NC-)AFM frequency-shift (Δf) images and tunneling-current (I) maps
- Background information about the sample and possible chemical elements
- For validation, see simulation tool **PPAFM** in references

## Expected output

- A workflow for determining molecular structures from the provided data
- Candidate molecular structures, including atomic identities and connectivity
- Confidence estimates for often slightly out of plane functional side groups besides the mostly easy to see aromatic carbon core
- Statistical confidence estimates for the proposed structures

## Dataset

### Complex HR-AFM batch 001

[Download batch 001 (216 MB)](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-complex-001/MolGenesis_complex_001.zip) · [Browse the gallery](docs/complex_gallery.md) · [Load the data](docs/complex_batch.md) · [Release and checksum](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-complex-001)

The batch contains 100 distinct molecules across 25 scaffolds. Each stack contains 16 heights at 128 × 128 pixels. Use `df_clean.npy` for raw frequency shifts in Hz. The pixel spacing is 0.18 Å, compared with 0.16 Å in the pilot.

### Planned batch 002

The [matched comparison plan](docs/matched_batch.md) covers 100 scans of 68 molecules across pentacene, pyrene, perylene and tetracene. The [design CSV](configs/MolGenesis_complex_002_plan.csv) specifies positional isomers, paired rotamers, tilts and tip settings. Simulations for that batch are pending.

### CO HR-AFM pilot

[Download the pilot ZIP (20.5 MB)](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-pilot-v1/MolGenesis_HR_AFM_pilot.zip) · [Browse images and loading instructions](docs/afm_pilot.md) · [Release and checksum](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-pilot-v1)

The pilot contains 20 simulated stacks from 18 molecules. Each `df_clean.npy` contains raw Δf in Hz as a `float32` array of shape `(16, 128, 128)` with explicit molecular structures and scan metadata alongside.

### Challenge data

https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr

Specific data of interest (see HR-AFM images/structures, with pending unclear - R groups):

https://iopscience.iop.org/article/10.3847/PSJ/ae9a8d


## Selected References and Background

https://www.bnl.gov/newsroom/news.php?a=123172
https://pubs.acs.org/jpcafh/article/127/29/6116/327876
https://pubs.acs.org/enfuem/article-abstract/31/7/6856/1461129/Heavy-Oil-Based-Mixtures-of-Different-Origins-and?redirectedFrom=fulltext
https://pubs.acs.org/aamick/article/15/18/22692/1245292
https://github.com/Probe-Particle/ppafm


## Contacts

- Eric Altman (eric.altman@yale.edu)
- Percy Zahl (pzahli@bnl.gov)
