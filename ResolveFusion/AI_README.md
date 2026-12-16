# ResolveAI | experimental benchmark
Open index.html in your browser. The rankings are exploratory and all unknowns remain unresolved. The original Resolve and V2 folders are unchanged. Use VS Code and Terminal in this extracted directory.

    conda activate molgenesis
    python -m pip install -r requirements.txt
    python evaluate.py
    open index.html

To recompute scores from the supplied data run the following in order. The first loads encoder.pt. To retrain, replace python learn.py with python learn.py --train. Make a separate copy before retraining since it replaces local weights.

    python learn.py
    python physics.py
    python evaluate.py

No local PPAFM installation needed for these steps. Optional expand.py uses RDKit and ppafm 0.4.1 on Linux and requires the original simulation files supplied here. It reuses simulations by name. If changing a structure, generate the changed structures under new names. No simulation from an external teammate was used.

## Data and interpretation
maps/ holds 75 selected frames from Resolve and repeat_maps/ holds 14 more H2Pc frames from the same compound. These are experimental BNL data from https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr . No compound labels are available for the 13 Meteorite fields. Z is used for validity masking, current as a contrast proxy only. Fields do not correspond to article figure numbers. See original Resolve for calibration and selection. No absolute calibration of tip clearance or inference of bond order from pixels is assumed.

catalog.json is authoritative. Each entry includes explicit atoms, bond graph, canonical SMILES, UFF geometry and formula. Library caches may include redundant precursor files. The 78 additions comprise 48 distinct single substitutions and 30 double substitutions. Sites are zero-based RDKit core indices, not IUPAC locants. MeOH in an identifier means separate methyl and hydroxyl groups, not methanol. The site enumeration is bounded and deterministic, and samples only a fraction of chemical space. Simulations use the same simplified relaxed neutral O probe as Resolve, with no explicit substrate. Positions near the edge of the 9 Å radius may have little impact on scores.

## Methods
Physics is V2 on all 192 candidates, with common orientation per field, a scan-specific translation and simulation height. It combines masked frequency contrast (60%), fine detail (35%) and current proxy (5%). benchmark.py supplies functions used by physics.py. Run physics.py as the entry point.

CNN is a 64-dimensional contrastive embedding learned only from simulated frequency maps of 157 structures. Two independent augmented views per graph vary height, amplitude, rotation, shift, noise and line offsets. Symmetric cross-entropy over 32 graph pairs, temperature 0.10, AdamW, 600 updates, seed 2026. Images are 32 square samples at 0.6 Å, masked, standardized and clipped. Retrieval averages the best cosine similarity over five simulated levels per scan using 60 pm gallery templates. The experimental images were never used in gradient updates. Controls are present in the search gallery as required for retrieval. The simulation test uses four perturbed queries from each of 35 withheld graphs (pentacene, pyrene including hydroxypyrene, H2Pc and PTCDA). Their gallery templates can share the same underlying simulation. This tests matching under perturbation, not independent physics or experimental identification. synthetic.csv stores zero-based catalog indices and one-based ranks.

Hybrid uses 80% physics rank and 20% CNN rank, with lower weighted rank preferred. Stored hybrid scores are negated so higher is better. Ties in the ranking table use catalog order. Frame resampling reselects the orientation and recomputes all rankings 500 times with replacement, splitting ties. Win fractions are sensitivity diagnostics, not calibrated identity probabilities. Correlated frames do not increase the number of independent compounds. Leave the physics baseline in place pending validation on new labeled molecules.

## Files
comparison.csv summarizes field leaders and reference ranks. rankings.csv contains all 3072 candidate-by-field rows. training.json records train/exclusion IDs and losses. physics.npz stores per-frame orientation scores and ai.npz stores per-frame CNN scores. The experimental controls were previously examined in development. The mixed benchmark cannot establish general superiority.
