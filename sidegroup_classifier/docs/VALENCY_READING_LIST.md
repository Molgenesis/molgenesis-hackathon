# Valency reading list: side groups from CO-tip HR-AFM

Literature pass of 18 Dec 2026 through the Valency plugin (34 calls, log at the end). Titles, identifiers and links only, as the Valency terms require; the last column is our own note on what we use the paper for. Titles are as returned by the service; a few long ones are shortened with "…". Rows marked (T) were judged from the title alone.

**What the pass says about our result.** Nothing it returned shows the *type* of a substituent identified reliably on experimental CO-tip images. The machine-learning papers report "limited" or few-example experimental tests, and the charge-density paper (row 13) states that local force-distance curves cannot identify individual atoms chemically. "Detection works, type does not" is the published state of the field, not a defect peculiar to our pipeline.

| # | Title (year) | Identifier | What we take from it |
|---|---|---|---|
| 1 | Improving AFM structure discovery via style-translation (2025) | [2509.02240](https://arxiv.org/abs/2509.02240) | Translate simulated images toward experimental style without labelled experimental data. Not done yet. |
| 2 | A Deep Learning Approach for Molecular Classification Based on AFM Images (2021) | [PMID 34202532](https://pubmed.ncbi.nlm.nih.gov/34202532/) | Features from very few experimental images added to training. Our version: gated real sites mixed into training, tested leave-one-molecule-out. Works for false alarms. |
| 3 | Improving robustness against common corruptions by covariate shift adaptation (2020) | [2006.16971](https://arxiv.org/abs/2006.16971) | BatchNorm statistics from unlabelled target images. Tested: more false alarms on our data. Not used. |
| 4 | Evaluating Prediction-Time Batch Normalization for Robustness under Covariate Shift (2020) (T) | [2006.10963](https://arxiv.org/abs/2006.10963) | Same idea. |
| 5 | Channel-Selective Normalization for Label-Shift Robust Test-Time Adaptation (T) | [2402.04958](https://arxiv.org/abs/2402.04958) | Why row 3 failed here: our real sites are 93 % bare C-H, training is not. |
| 6 | Uncertainty aware ML for bridging simulation and experiment (2026) | [PMID 42091981](https://pubmed.ncbi.nlm.nih.gov/42091981/) | Adversarial domain adaptation plus distance-aware uncertainty. Not done yet. |
| 7 | Conformal Prediction Under Covariate Shift (2019) (T) | [1904.06019](https://arxiv.org/abs/1904.06019) | Needs more labelled real sites than we have. |
| 8 | Weight Clipping for Robust Conformal Inference under Unbounded Covariate Shifts (2026) (T) | [2605.02072](https://arxiv.org/abs/2605.02072) | As row 7. |
| 9 | QUAM-AFM database (2022) | [PMID 35234034](https://pubmed.ncbi.nlm.nih.gov/35234034/) | Large simulated set with varied operating parameters; a source of tip-parameter diversity. |
| 10 | Molecular identification via molecular fingerprint extraction from AFM images (2024) | [PMID 39587659](https://pubmed.ncbi.nlm.nih.gov/39587659/) | A predicted formula lifts simulated accuracy; experiment only a limited test. Supports our element prior. |
| 11 | Automated Structure Discovery in AFM (2019) | [1905.10204](https://arxiv.org/abs/1905.10204) | Image to structure descriptor for non-planar molecules. |
| 12 | Molecular Identification with AFM and Conditional GANs (2022) | [2205.00447](https://arxiv.org/abs/2205.00447) | Few experimental examples. |
| 13 | Molecular Identification… Charge Density Based Method (2019) | [PMID 30605593](https://pubmed.ncbi.nlm.nih.gov/30605593/) | Single-site force curves do not identify atoms; density-based simulation for polar groups. |
| 14 | Direct imaging of carbohydrate stereochemistry (2024) | [2410.20897](https://arxiv.org/abs/2410.20897) | Structure search for flexible non-planar molecules validated against experiment: the route for the unknowns whose single conformer does not fit. |
| 15 | The Electric Field of CO Tips (2016) | [PMID 26840626](https://pubmed.ncbi.nlm.nih.gov/26840626/) | Electrostatics matter in the far regime; matches our gap growing with height. |
| 16 | Submolecular Resolution Imaging: Influence of the Electrostatic Force (2016) | [PMID 26991186](https://pubmed.ncbi.nlm.nih.gov/26991186/) | Contrast over polar groups depends on tip charge. |
| 17 | Characteristic Contrast in Δf_min Maps (2016) | [PMID 27508403](https://pubmed.ncbi.nlm.nih.gov/27508403/) | Per-pixel minimum of Δf(z) as a feature. Not done yet. |
| 18 | Electrostatic Discovery AFM (2021) | [2108.04333](https://arxiv.org/abs/2108.04333) | Electrostatic maps from AFM images by machine learning. |
| 19 | Atomic Fingerprinting of Heteroatoms Using nc-AFM (2021) | [PMID 34596948](https://pubmed.ncbi.nlm.nih.gov/34596948/) | Which heteroatoms a CO tip separates from carbon and which not. |
| 20 | How To Make Good AFM Tip Terminations? (2026) | [2612.13363](https://arxiv.org/abs/2612.13363) | Imaging height switches between structural and chemical contrast. |
| 21 | Characterizing aliphatic moieties in hydrocarbons with AFM (2016) | [PMID 28451335](https://pubmed.ncbi.nlm.nih.gov/28451335/) | Fingerprints of alkyl and cycloaliphatic motifs: the out-of-plane hydrogens that our detectors mistook for side groups. |
| 22 | Bond-Level Imaging of 3D Conformation with Simultaneous Tunneling Feedback (2019) | [PMID 31144947](https://pubmed.ncbi.nlm.nih.gov/31144947/) | Constant height is a poor mode for 3D objects. |
| 23 | Force-Isosurface Simulations… Three-Dimensional Molecules (2026) | [2607.07363](https://arxiv.org/abs/2607.07363) | Constant-force images from the 3D force field. Idea for a pseudo constant-force image from our stacks. |
| 24 | Sample corrugation affects apparent bond lengths (2014) | [PMID 24559211](https://pubmed.ncbi.nlm.nih.gov/24559211/) | Apparent positions shift with corrugation and height: a reason for training with pose errors. |
| 25 | Image distortions of a partially fluorinated hydrocarbon (2014) | [PMID 25247477](https://pubmed.ncbi.nlm.nih.gov/25247477/) | CO tilt changes apparent size. |
| 26 | Rigid-body fitting to AFM images (2021) | [PMID 34283829](https://pubmed.ncbi.nlm.nih.gov/34283829/) | Exhaustive pose search; similarity measure matters. Supports gating on fit quality. |
| 27 | Visualization and identification of single meteoritic organic molecules (2022) | [PMID 35912284](https://pubmed.ncbi.nlm.nih.gov/35912284/) | Murchison extracts, AFM with mass spectrometry: the direct predecessor of the challenge. |
| 28 | Effects of Sample Preparation on… Petroleum Imaged with nc-AFM (2018) | [chemrxiv.7241036](https://doi.org/10.26434/chemrxiv.7241036.v1) | FT-ICR MS of the bulk against AFM-identified molecules. |
| 29 | Unraveling the Molecular Structures of Asphaltenes (2015) | [PMID 26170086](https://pubmed.ncbi.nlm.nih.gov/26170086/) | AFM plus orbital imaging on mixture molecules. |
| 30 | Portraits of Soot Molecules (2023) | [PMID 37436943](https://pubmed.ncbi.nlm.nih.gov/37436943/) | Radical sites assigned with AFM plus STM. |
| 31 | On-surface generation and imaging of arynes (2015) | [PMID 26201737](https://pubmed.ncbi.nlm.nih.gov/26201737/) | Dehydrogenated sites resolved by CO-tip AFM. |
| 32 | meta-aryne on Cu and NaCl (2017, title shortened) | [PMID 29028295](https://pubmed.ncbi.nlm.nih.gov/29028295/) | As row 31. |

## Limits of the pass

- Registration of small molecules in HR-AFM: nothing specific came back; row 26 is biomolecular AFM.
- Abstention: only conformal-prediction papers came back.
- Radical sites: no returned abstract states that a σ-radical site looks darker or bends toward the surface, so that point from the organisers' notes is not confirmed by this pass.
- No returned paper gives a rule for telling methyl from CH2 from OH, and none gives an experimental accuracy for functional-group type.
- Two titles from a citing list were not in the corpus (no identifier): "Direct Molecular-scale Insight into Soluble Organic Matter from the Murchison and Aguas Zarcas Meteorites Enabled by 21T FT-ICR MS and Single-molecule HR-AFM Imaging" (2026) and "Computational Workflows to Predict Ensemble Property Distributions… Steam-Cracked Tar, Coal-Derived Asphaltene, and Petroleum Pitch" (2024).

## Call log (34 calls)

Semantic searches (19): simulation-to-experiment gap and style transfer; functional groups and heteroatoms with a CO tip; non-planar and sp3 molecules at constant height; structure discovery validated on experiment; asphaltene, pitch and meteorite AFM with mass spectrometry; radicals and dehydrogenated sites; Δf(z) spectroscopy and 3D force maps; graph networks for atoms and bonds from AFM; registration and template matching in scanning probe images; electrostatic potential from AFM by machine learning; methyl versus CH2 versus aromatic CH; generative structure elucidation from AFM; test-time BatchNorm adaptation; conformal prediction under covariate shift; Kelvin probe and intramolecular charge; appearance of σ-radicals and arynes; pitch and coal tar with FT-ICR MS; appearance of carbonyl, hydroxyl and nitrogen; simulated AFM datasets.

Other tools: similar papers to 2509.02240; papers citing 1905.10204 (40 of 147, newest first); papers citing PMID 28451335 (30 of 121); one title search (no strong match); 11 look-ups by identifier.
