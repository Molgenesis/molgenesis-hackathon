# Sam pilot extension for ResolveFusion

Install the contents of SamExtension in the existing ResolveMulti directory next to fusion.py. The new files leave catalog.json, fusion.py and fusion_results unchanged. Outputs are local and the supplied cache allows training without the pilot archive or a simulator.

    conda activate molgenesis
    python sam_run.py
    open sam.html

The standard run uses NumPy, SciPy and Pillow. It refits the side-group model, evaluates it, writes the report and runs checks. To run tests alone use python sam_run.py check. To regenerate features from the original pilot supply the unmodified ZIP to python sam_run.py rebuild "/path/to/pilot.zip". This takes several minutes and rewrites pilot.npz and fields.npz in sam_extension. Keep the original ZIP separately. For local prototype regeneration use python sam_local.py "/path/to/pilot.zip" with RDKit installed.

## When the next ZIP arrives

    python -m pip install rdkit
    python sam_run.py next "/path/to/new.zip"

Use an archive following the pilot convention with one manifest.csv, df_clean.npy and metadata.json per sample. Only the single-group schema has been tested. Multi-attachment annotations need additional site handling. Run from ResolveMulti and keep the path quoted. No Python commands embedded in the incoming ZIP are executed. This scores the batch with frozen templates and weights before using SMILES for evaluation. Each run produces batch_<digest>_summary.csv, batch_<digest>_ranks.csv and cached features in sam_extension. The digest identifies the ZIP. A repeated run on the same file replaces its outputs. The default prediction is the physics column. The two_stage column is research only. OUTSIDE means no exact graph in this library. Keep unmatched cases in a separate coverage count. Do not silently convert them to a near match. The next command does not add templates or train on the new batch. Archive the predictions before using new labels for development.

## Approach

The base catalog has 192 canonical structures. Three absent structures were added using graph connectivity only. sam_generate.py generates these three pilot templates using the original neutral PPAFM model and independently embedded UFF geometry. It is an optional Linux rebuild with the native simulator, specifically for this pilot. Precomputed overlays in sam_extension/library include MOL, XYZ, PNG and simulated arrays. The pilot data use different tip and force models. This mismatch can change the ranking. The combined library is exposed to sam_run.py only.

Each query uses 16 raw frequency-shift planes in Hz, preserving physical pitch, axis directions and the scan origin. The 195-candidate physics score averages independently optimized correlations. Experimental fields are evaluated separately. For training, a pairwise logistic ranker compares the correct graph with up to six high-scoring alternatives on the same core. Scores use 19 image-fit features including local contrast, cross-height stability and changes between first and last thirds of the stack. Each graph gets equal total weight across poses. Stack order must be consistent. The learned score is meaningful only within one family. Physics and learned values are not probabilities.

The five reserved graphs are pentacene H, perylene H, pyrene H, pyrene OH and pyrene COOH. Their images and graphs are excluded from learning pairs, but their independently generated templates remain searchable. The pilot had been viewed before splitting, so these checks are exploratory. Each of the 15 development stacks is evaluated with all poses of its graph excluded from that fit, even as negatives. The released model uses all 13 development graphs. The test verifies fold isolation by perturbing excluded data. The known-core columns use the truth family. The two-stage prediction uses the global physics winner's family. No experimental assignment or confidence calibration is implied.

Local diagnostic only. The supplied attachment carbon and its two neighboring core carbons define a local outward direction. A fixed patch spans -0.8 to 3 Å along that direction and ±2 Å laterally. Each layer is centered and normalized. Average across layers and take the better mirror orientation against each of eight index-1 naphthalene references. Query substituent atom coordinates are excluded. This retrospective test assumes known pose and site. It has only two substituted test examples. No experimental molecules are identified this way.

The experimental.csv table contains one row per field and candidate. Filter on assumed_core, then compare conditional_physics_rank and conditional_rank. The experimental height sequence may not follow the synthetic order. Use physics for all conclusions. The original ResolveFusion dashboard and the new diagnostic report are separate.
