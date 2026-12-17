# ResolveFusion

Start with fusion.html. It works offline. The project root is ResolveMulti for compatibility with the earlier download. The previous reports remain available in this directory.

## Mac or Linux

In VS Code, open the ResolveMulti folder. Run from that directory in Terminal.

    conda activate molgenesis
    python -m pip install -r fusion_requirements.txt
    python fusion.py
    python fusion.py check
    open fusion.html

Only the last command is macOS-specific. The existing environment should already have the dependencies. All new code runs on CPU with NumPy, SciPy and Pillow. No notebook, compiler, PPAFM installation or PyTorch required for the fusion stage. Old simulation generation and CNN training have separate optional dependencies. See README.md, AI_README.md, START.md, MULTI.md and VALIDATION.md for earlier modules. Raw NetCDF archives and Sam's future simulations are separate.

The standard command trains two pairwise rankers from cached features, computes benchmark and experimental outputs, and recomputes the site analysis. The check command verifies family separation, reference score equivalence, training isolation, missing-answer logic, calibration thresholds and report counts. Run the default command first after changing code. To regenerate all fusion features from the included simulation library and experimental maps, use

    python fusion.py rebuild --workers 2

This refreshes generated caches and results. Expect several minutes. Use one worker on a low-memory computer. If using different source data or parameters, regenerate features in a separate project copy. For a new experimental stack use

    python fusion.py predict /path/to/one_compound

Supply one NPZ per scan in that folder, all of the same molecule. See maps/02_648.npz for an example. Keys are Hz (2D frequency shift), valid (same-shaped Boolean mask including Z quality), pitch (positive Å per pixel), center_yx (row, column in pixels). Pre-center to about 1.6 Å. Use zero-padded numeric filenames in acquisition order. The middle scan is the single-image comparison. Other scores are order independent. Outputs fusion_results/external.csv and external.json are overwritten on each custom run. Save these before unblinding. No identification is validated on unknown samples.

## Reproducible benchmark

* fusion_data.py generates three views at different interpolated heights per stack. There are two new seeded distortion regimes per graph. Query amplitudes are 50 or 70 pm, library templates 60 pm. Each stack shares orientation, shear and scaling with per-scan translations, Gaussian and row noise, blur and optional missing stripes. The scenarios share a simulator and coordinates with the search library. These are fresh views of existing graphs and differ from the prior single-image audit.
* The 19 grouped families are split into six training (57 graphs), five calibration (54) and eight test (81). Splits and weights are in fusion_results/model.json. No withheld graph is used in the training pairs. The full library is searchable during test. Two stacks per graph are correlated. The uncertainty interval resamples 81 graph IDs with replacement. This does not account for family dependence or simulator mismatch.
* Single is the prior single-map Δf method using the central view, without the current proxy. Search over 36 rotations, 25 translations and five simulated heights. Normalize the 60:35 broad and detail correlations by their sum. Require 70% disk coverage. Independent averages separately optimized scores while preserving graph identity. Shared optimizes one common angle and separate heights and offsets. Height need not follow scan order because actual clearance is uncertain.
* Local gives 15% weight to contrast within 2.6 Å of projected substituent atoms or peripheral H atoms on bare models. Tiny masks fall back to the full region. This is a heuristic. Different graphs may emphasize different pixels.
* fusion_model.py fits regularized pairwise logistic weights on 17 physical fit and agreement features. For each training case, mine up to six high-scoring wrong graphs plus up to four same-family negatives. Hard uses synthetic stacks. Adapted adds matched stacks with noise colored by high-frequency experimental power spectra from ten unlabeled unknown fields. Phase is discarded. This is unsupervised noise adaptation. It can include molecular texture. Fields used for spectra are not independent validation. No CNN retraining or electronic current simulator is implied.
* Hierarchy pools the three best scores per family (all available if fewer), keeps five families and reranks their variants by the adapted score. Core and individual graph predictions differ. Core + group requires the right family and catalog group label ignoring position, with hydroxy_pyrene marked separately. It is not complete chemical equivalence. See the six-class test below for direct side-group evaluation.
* Select the multiview stage with highest calibration exact recovery, breaking ties in stage order. Each stage has its own strict lead threshold using the higher empirical 95th percentile of calibration gaps after removing the true candidate. Recompute the hierarchical shortlist after removal. Rank 193 means excluded. The false-accept trial removes a single graph only. These flags are sensitivity checks, not per-molecule confidence. Deployment on experimental stacks of other lengths is uncalibrated.
* fusion_shift.py changes stiffness or charge in 12 settings per structure, freezes all fitted parameters and tests five available and three genuinely absent positional variants. All cases still use PPAFM. The missing graphs are Et, NH2 and COOH at internal pentacene site 4. Their canonical graphs are absent even though analogues exist.
* fusion_site.py assumes registered pentacene at site 4 and known orientation. Six groups use original geometry templates at 60 pm with alternate probe conditions and ±45° query conformers. H has two noise replicates. The synthetic fit chooses height on the bare core and determines gain and offset outside the four possible sites. It then scores mean smoothed absolute residual locally. Field 02 reuses the 11-layer pose fits from height_scans.csv, averaging probe settings and geometries equally. This local residual test and the global graph ranking answer different questions. Neither establishes a chemical assignment. The initial site and core were chosen with these images.
* Review fusion_results/benchmark.csv, predictions.csv, probe_shift.csv, site_test.csv, site_field02.csv, fields.csv, ranks.csv and poses.csv. Shared angles and poses are supplementary diagnostics for shared fits only. Independent maximizes the angle per scan. Current and TopoZ repeatability remain available through multi.html. They have no unvalidated chemical weights.
