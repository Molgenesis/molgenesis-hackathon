# Snapshot of Samuel's local SiteNet and motif work

This branch was created on 18 December 2026 (about 01:30 CET), a few hours before the hackathon deadline, so that this
work is on GitHub. Until now it existed only as uncommitted files in Samuel's working copy.

- It is the state of that working copy (branch `gizi/data-exploration`, commit 63c096b) plus the files that were not yet
  committed: the SiteNet classifiers (`docs/site_net.md`, `scripts/train_site_net.py`, `scripts/evaluate_site_net.py`,
  `scripts/check_real_sites.py`, `scripts/check_site_robustness.py`, `scripts/package_site_net.py`,
  `src/molgenesis/motifs/`), the motif library (`docs/motifs.md`, the other `scripts/*motif*` files), their tests, and the
  README section that links to the two guides.
- Two small bundles that the guides refer to are included, so the models can be run from the repository alone:
  `data/MolGenesis_motifs/MolGenesis_site_net.zip` (code, six checkpoints, demo, score tables; 4.3 MB) and
  `data/MolGenesis_motifs/MolGenesis_motif_review.zip` (report page and tables; 1.9 MB).
- Not included: three scratch notebooks (`notebooks/* copy.ipynb`, `notebooks/03_generate_example_ram.ipynb`).
- Nothing was reviewed or changed. The files were last edited on 17 December between 13:00 and 13:51.
- Pushed by Claude Code on Samuel's instruction to submit everything to GitHub before the deadline. Samuel has not looked
  at this snapshot yet and may rename, merge or delete the branch.

Start with `docs/site_net.md`.
