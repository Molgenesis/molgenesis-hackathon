# Team dashboard and summary for 1.4 (start here)

**Team dashboard (pitch first, then every part of the work):** https://mic3-team-7c41e9d2.ashenoy000.workers.dev

**Team leads: Gizi and Sam.** The team's work is credited to the branches listed on the dashboard's "who has what" page.

**In plain words.** We want to know which molecule produced a blurry picture from a microscope that feels atoms with a tiny tip. The method we built scores each candidate molecule by how well its simulated picture matches the measured one, and it gives a confidence for each answer. Its key innovations, all checked in this repo:

1. **Confidence that is calibrated on real scans**, not only on simulation: when it says 90 percent or more, that is only as trustworthy as the real-scan check shows (section 15 of `docs/confidence.md`).
2. **A noise floor for every lead**: a stand-in test with 56 molecules outside the library, and ten same-molecule copies, sets how big a lead must be before we believe it (section 13).
3. **A flattened model of the molecule on the surface**, which turned H2Pc controls from 1 of 3 right to 3 of 3, and changed 10 of 13 unknown tops (sections 12 and 14).
4. **A literature check through Valency**, with side-group leads logged as calls and not yet read (`docs/literature/side_group_valency_pass.md` on branch `amit/valency-bond`).

**Honesty line.** Benchmark numbers come from simulation. Real-scan numbers come from the 21 measured scans in this repo. Side groups (such as OH versus NH2) are **not** determined on real images; the honest answer there is to abstain, and the dashboard says so on every page.

---

# 1.4. Molecular Structure Determination by High-resolution Scanning Probe Microscopy (Eric Altman, Yale; Percy Zahl, BNL)

**Challenge:** Determine the chemical structure of unknown molecules using high-resolution non-contact atomic force microscopy (NC-AFM) and tunneling-current images. The goal is to identify which atoms are present and how they are connected, combining the measured data, background information about the molecules, and the rules of chemistry.

## Input

- HR-(NC-)AFM frequency-shift (Δf) images and tunneling-current (I) maps.
- Background information about the sample and possible chemical elements.
- For validation, see simulation tool "PPAFM" in references.

## Expected output

- A workflow for determining molecular structures from the provided data.
- Candidate molecular structures, including atomic identities and chemical connectivity.
- With particular focus on often slightly out of plane functional side groups besides the mostly easy to see aromatic carbon core configuration.
- Statistical confidence estimates for the proposed structures.

## Dataset

https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr

Specific data of interest (see HR-AFM images/structures, with pending unclear -R groups):
https://iopscience.iop.org/article/10.3847/PSJ/ae9a8d

## Selected References and Background

- https://www.bnl.gov/newsroom/news.php?a=123172
- https://pubs.acs.org/jpcafh/article/127/29/6116/327876
- https://pubs.acs.org/enfuem/article/31/7/6856/1461129/
- https://pubs.acs.org/aamick/article/15/18/22692/1245292
- https://github.com/Probe-Particle/ppafm

## Contacts

- Eric Altman (eric.altman@yale.edu)
- Percy Zahl (pzahl@bnl.gov)
