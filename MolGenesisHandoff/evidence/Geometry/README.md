# MolGenesis | Selective GitHub transfer and geometry benchmark

## Transfer only a selected batch

In Terminal on your Mac, in this directory, run the following. Python 3.10+ and GitHub CLI are sufficient. If needed, use `brew install gh` then `gh auth login --hostname github.com --web` with a GitHub account that can read Molgenesis/molgenesis-hackathon. The SSH alias you use is tum-gpu.

    gh auth status --hostname github.com
    ssh tum-gpu 'df -h "$HOME"; python3 --version'
    python3 batches.py --tags
    python3 batches.py --pick --ssh tum-gpu

The default release tag is afm-sf-232-236. For another tag use `python3 batches.py --tag TAG --pick --ssh tum-gpu`. Without --pick or --asset the command only lists files. The picker accepts one ZIP number per invocation. You can press Enter to cancel. No git clone, LFS checkout, PyTorch or remote GitHub installation is required. The script targets release assets. If Sam put the new molecules in a branch or a different archive format, check the tag or path with him. It does not retrieve ordinary repository directories.

Your Mac asks GitHub for a short-lived URL for the selected asset. The URL grants temporary access to that file. Keep it private. The helper sends it to your trusted host over SSH stdin. The node needs outbound HTTPS. GitHub credentials stay on the Mac. Use the SSH alias only on a trusted network and confirm the server host key through TUM. The SSH post-quantum warning is independent of GPU support. Ask the administrator about updating SSH if necessary.

The remote Python process stores the archive in ~/MolGenesis_batches/ with an asset-ID prefix. It refuses files over 1 GiB, verifies byte count and ZIP integrity, checks the GitHub SHA-256 digest when supplied, and reports the number of df_clean.npy files and pilot layout compatibility. It never unpacks or executes archive content. A failed transfer discards its temporary file. Successful downloads remain on the host. Running this for every batch still transfers the full dataset to TUM and consumes remote storage. Monitor your quota and remove selected archives yourself only after preserving the results you need.

    ssh tum-gpu 'du -sh ~/MolGenesis_batches; ls -lh ~/MolGenesis_batches'

Start with one batch to check the layout. Request Sam's small training index with release tag, asset filename, sample ID, canonical SMILES, scaffold, side group, attachment site, conformer and tip settings. Use it to choose matched OH, NH2, ethyl and unsubstituted examples across shared cores, plus sulfur and fluorine. Reserve entire molecular graphs across batches before training. ZIP integrity and the pilot layout do not verify scientific labels or eligibility for a split.

`python3 test_batches.py` runs offline with a mock archive. To use a real pilot add its ZIP path. The private release and TUM connection were unavailable for live testing.

## Geometry benchmark

This separate test runs on cached data. No Sam batches are needed. Run from this directory in the molgenesis environment with NumPy, SciPy and PyTorch.

    python check.py
    python score.py
    python check.py results

The included CPU baseline uses the existing UFF H2Pc geometry and a control setting all z values to their mean while preserving x and y. **This is a nonphysical sensitivity control.** The compressed pair contains neutral LJ probe simulations without a metal slab. The result cannot establish an adsorption geometry or a chemical identity.

| Series | Scans | Original NCC | Flat NCC | Change | Improved |
|---|---:|---:|---:|---:|---:|
| H2Pc primary | 6 | 0.286 | 0.482 | +0.196 | 6 |
| H2Pc repeat | 14 | 0.400 | 0.590 | +0.189 | 14 |

These are mean normalized cross-correlations at 60 pm with shared alignment. At 50 and 70 pm the mean difference is also positive for both series. Two of 28 repeat fits at 60 pm selected an endpoint of the height grid. See baseline/summary.csv for all conditions and baseline/folds.csv for all paired fits. These are repeated measurements of one known species. No independent accuracy or calibrated confidence is implied.

Data come from earlier ResolveMulti experimental frequency-shift crops and scan-validity masks. The files retain Hz, pitch in Å, center and mask. Primary and repeat H2Pc are on Au(111) by BNL folder and file metadata. PTCDA on Ag(111) is supplied for follow-up. Labels follow the experimental records. No frame-by-frame chemical re-identification was performed. These crops have no claim to independent stack registration. A full benchmark still needs the team's locked registered raw stacks, reference labels and other candidate graphs.

Both maps are smoothed at 0.27 Å. On a fixed 0.6 Å grid, the scorer fits the left half and measures masked Pearson correlation on the right, then reverses sides with a 2.4 Å gap between sample points. The radius is 8.4 Å. Inspect coverage for larger molecules. In shared mode mean fit correlation across the pair determines one angle per series and one XY shift and layer per frame. The alternative refit mode estimates them separately per geometry. The pose search covers 36 angles, 25 translations and 11 relative height layers. Layer indices cannot be interpreted as measured absolute heights. Folds share a scan and each series shares an angle. They are dependent. Report each series separately.

## Run on TUM if needed

The small case runs on CPU. GPU use is optional. From the parent folder on your Mac, with a remote working directory of your choice, run

    scp -r Geometry tum-gpu:~/
    ssh tum-gpu 'cd ~/Geometry && bash tum_gpu.sh'

The script creates a private venv under ~/.venvs, installs NumPy, SciPy and PyTorch 2.9.1 CUDA 12.8 on Ubuntu x86-64, runs a CUDA check, scores the pair, and compares against CPU results. Allow several GB of storage for CUDA packages. Use an allocated GPU per TUM rules. If the check reports a discrepancy, inspect folds.csv for near-tied fits before using GPU results. GPU execution has not been tested here. PPAFM remains CPU based.

## Compare actual relaxed geometries

The files references/TOAT_2D.mol and references/TOAT-Cl-2Br_2D.mol transcribe the BNL drawings. They are graph references only. The central N connects three phenyl rings. Three C(=O) bridges join neighboring rings. Halogens occupy the para sites relative to the N linkage. `python references.py` rebuilds the two graphs with RDKit and checks the H2Pc and PTCDA InChIKeys plus opposite H2Pc inner N-H sites. See [BNL](https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr), TOAT_exp, TOAT-Cl-2Br and H2Pc structure PNGs, [PubChem H2Pc](https://pubchem.ncbi.nlm.nih.gov/compound/86280045) and [PubChem PTCDA](https://pubchem.ncbi.nlm.nih.gov/compound/67191).

Use RDKit and ppafm 0.4.1 for regeneration. Supply matched 3D MOL or single-record SDF files with explicit hydrogen atoms, identical atom order, graph, orientation and surface normal +z in Å. Export the molecule alone. Use the same in-plane reference axes and check the reported XY RMS. The code centers both on their carbon centroid, preserving internal height differences and dropping absolute adsorption height. One uniform tip is used for both, O probe with lateral stiffness 0.5 N/m, radial stiffness 20 N/m, 30 kHz and 1800 N/m, 50/60/70 pm peak amplitudes. Keep the substrate, relaxation method, adsorption site and conformer ID in your records.

    python simulate.py references/H2Pc_ref.mol --flat --out reproduction
    python simulate.py gas.mol --relaxed relaxed.mol --surface Au111 --method "method and site" --out pair01
    python score.py --pair pair01/pair.npz --manifest h2pc.csv --out comparison01

For PTCDA use Ag111 and ptcda.csv. Choose the correct scan manifest yourself. A matching substrate alone cannot verify the compound. To test multiple conformers, predefine the selection rule on calibration data. Keep every measurement of each compound together during final evaluation.
