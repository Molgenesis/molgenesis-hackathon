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

### Side-group fingerprints and differential AFM

[Run the portable classifiers](docs/site_net.md) on known-site crops with 1, 3, 5 or 16 heights. The guide covers the eight-group and extended 18-group models, position sensitivity and experimental negative controls.

[Build the motif library, query a site and reproduce the comparisons](docs/motifs.md). This independent benchmark estimates tilt from a known scaffold and compares noisy site patches with bare-core residuals. The guide separates synthetic classification from experimental registration checks.

### Matched side groups · batches 004–231

[GitHub Release](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-site-v2) · [Download the index](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-site-v2/MolGenesis_site_index.zip) · [Scan format](docs/site_batch.md) · [Generation and evaluation](docs/site_generation.md)

The series contains 22,800 simulated CO HR-AFM stacks across 26 scaffolds. Each full batch has 100 raw float32 stacks of shape (16, 128, 128), noisy counterparts, molecular structures, labels, atomic targets and previews. Each smaller site pack contains aligned 28 × 28 patches, labels and an overview. The release is being populated incrementally. A missing download may still be queued.

Extract the index into an empty folder and open `index.html`. For a small training example start with [site pack 006](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-site-v2/MolGenesis_sites_006.zip) or [full batch 006](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-site-v2/MolGenesis_complex_006.zip). Extract site packs into the same folder as the index. Use the fixed scaffold split in `catalog.csv` across the entire series. The optional ExtraTrees baseline measures synthetic site classification separately from ResolveFusion.

### Complex HR-AFM batch 001

[Download batch 001 (216 MB)](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-complex-001/MolGenesis_complex_001.zip) · [Browse the gallery](docs/complex_gallery.md) · [Load the data](docs/complex_batch.md) · [Release and checksum](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-complex-001)

The batch contains 100 distinct molecules across 25 scaffolds. Each stack contains 16 heights at 128 × 128 pixels. Use `df_clean.npy` for raw frequency shifts in Hz. The pixel spacing is 0.18 Å, compared with 0.16 Å in the pilot.

### Matched HR-AFM comparisons · Batch 002

[Download batch 002 (214 MB)](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-complex-002/MolGenesis_complex_002.zip) · [Gallery](docs/gallery_002.md) · [Loading guide](docs/matched_batch.md) · [Design CSV](configs/MolGenesis_complex_002_plan.csv)

100 scans of 68 molecules across pentacene, pyrene, perylene and tetracene. Compare the same seven substituents at two inequivalent sites per core, paired rotamers, tilts and tip settings.

### Perylene side groups · Batch 003

[Download batch 003 (216 MB)](https://github.com/Molgenesis/molgenesis-hackathon/releases/download/afm-complex-003/MolGenesis_complex_003.zip) · [Gallery and 7 × 7 matrix](docs/gallery_003.md) · [Loading guide](docs/perylene_batch.md) · [Design CSV](configs/MolGenesis_complex_003_plan.csv)

100 scans on one perylene scaffold. The 68 derivatives include all 49 ordered pairs of seven groups at two fixed sites and 12 triple substitutions. For batches 002 and 003, use `mol_id` to keep scans of the same molecule in one split.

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
