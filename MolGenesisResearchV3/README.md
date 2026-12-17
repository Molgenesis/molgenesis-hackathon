# MolGenesis | Technical research handoff

**High-resolution non-contact AFM · ResolveFusion and ResolveSites · Research snapshot through the frozen batch 235 evaluation**

The scientific goal is to infer the molecular graph, atomic identities and locations of substituents from frequency-shift images acquired over a surface. An answer must explain several tip heights, satisfy chemistry and survive comparison with plausible alternatives. The strongest existing result is a short list of candidate graphs on a synthetic benchmark. **All 13 unknown experimental fields remain unresolved.** The most informative next experiment is a blinded comparison of gas-phase and surface-relaxed geometries on verified compounds, with the same acquisition model and scoring code.

[New formula audit](#review-update-and-formula-audit) · [Literature and debugging guide](#literature-and-debugging-guide) · [Paper register](#paper-register) · [Start here](#start-here) · [Artifact map](#artifact-map) · [Measurement model](#measurement-model) · [Preprocessing](#preprocessing) · [ResolveFusion](#resolvefusion) · [Experimental evidence](#experimental-evidence) · [ResolveSites](#resolvesites) · [Reproduction and GPU](#reproduction-and-gpu) · [Geometry experiment](#geometry-experiment) · [Research plan](#research-plan) · [Sources](#sources)

## Start here

| Question | Existing method | Best-supported answer | Boundary |
|---|---|---|---|
| Can we shortlist a molecule in a fixed library? | ResolveFusion, Independent | 134/162 top 1 and 162/162 top 5 | Synthetic queries, true graph in gallery, shared simulator |
| Can we infer a substituent at a supplied site on an unseen core? | ResolveSites, 16-plane CNN | 44/80 top 1 and 70/80 top 3 on pentacene | Simulated local crops, nine labels, one test scaffold |
| Does vertical structure affect measured agreement? | Paired H₂Pc image fits | Mean held-out correlation increased by 0.196 and 0.189 in two series after artificial flattening | One compound, deliberately artificial control |
| Can the system recognize a missing candidate? | Score-gap rejection | 8/162 false accepts in the synthetic removal test, 14/36 in one focused stress test | No validated experimental threshold |
| Can it assign an unknown structure with calibrated confidence? | Still open | Report ranked hypotheses and abstain | Need independently labeled experiments and realistic alternatives |

**There are two distinct predictors.** ResolveFusion searches simulated full molecules. Its selected score is a physical image matcher. ResolveSites classifies a supplied local patch using trained weights. The latter has no automatic site finder and has yet to be validated as a reranker of the former. Their accuracy figures have different denominators. A hypothetical sequence is registered measurements → candidate cores and poses → candidate sites → local comparison → chemically valid joint graphs → calibrated decision. Several interfaces in that sequence still require implementation.

### First 15 minutes

1. Unpack `MolGenesisResearchV3.zip`. Open the directory `MolGenesisHandoff` in VS Code. This Markdown file can also be read on its own. Run the offline check below with Python 3.10+.
2. Inspect `evidence/ResolveMulti/fusion_results/fields.csv`, `benchmark.csv` in that directory, then `run1/groups.csv`, `matrix.csv` and `ranked.csv`. Start with field `02` and the `SCH3` errors. Numerical tables take precedence over old screenshots.
3. To reproduce the saved neural predictions, fetch just the S/F index and `sites_235`. For full physics retrieval use the separate Fusion bundle. Neither route requires downloading the entire synthetic collection.

```bash
cd ~/Downloads/MolGenesisHandoff
python3 verify_snapshot.py
# Optional when VS Code's shell command is installed
code .
```

The verifier checks file digests and selected counts from saved predictions. It runs offline without loading model weights. A passing check establishes internal consistency. Independent scientific replication needs the inputs and code described below.

## Review update and formula audit

**Edition 3.** This update reconciles the second, 18-item literature review with the original 29-entry register. It adds a test of chemical formula as a retrieval constraint. All original results, frozen weights and the two earlier diagnostics are preserved. No new classifier has been trained.

### Recommended first experiment

Can a predicted elemental composition help distinguish the right graph from nearby alternatives without eliminating valid candidates? Start with [the 192-graph catalog](evidence/ResolveMulti/catalog.json), [the saved test predictions](evidence/ResolveMulti/fusion_results/predictions.csv) and [the new audit](experiments/formula_audit.py). Run from the unpacked handoff root with standard Python.

```bash
python3 verify_snapshot.py
python3 experiments/formula_audit.py
```

**What the saved results show.** The 192 graph IDs have 98 distinct formulas. Only 48 graphs have a formula unique in this library. The other 144 belong to 50 shared-formula groups. On the 162 simulated Independent test queries, all 28 wrong first choices differ in formula from the true graph. An exact formula would have excluded those particular wrong choices. The saved first choices cannot establish what would win after exclusion. This analysis uses known answers after evaluation and provides no new accuracy estimate. See [the recorded output](experiments/formula_audit.txt).

**Field 02 illustrates the limit.** The top and fourth choices are positional variants of methylpentacene with formula C₂₃H₁₆. Candidates two and five are dimethylpentacene and ethylpentacene with formula C₂₄H₁₈. Each formula occurs three times in the gallery. Even a perfect formula measurement leaves a question of connectivity and position. The meteorite mass spectrum represents a mixture. Do not assign a mixture peak to an individual imaged molecule without a justified correspondence [S1, S2].

**Published precedent.** The QUAM-AFM paper [R22] describes 685,513 molecules. González Lastre et al. [R23, Fig. 3 and discussion before §3.3] report 95.43% top 1 and 97.92% top 5 on simulated images of 279,905 molecules using ECFP4-based retrieval. Reranking shortlisted structures by the discrepancy between predicted and candidate atom counts raised top 1 to 97.59%. These percentages describe their synthetic experiment. The candidate pool, images and task differ from ResolveFusion. Tanimoto similarity is a ranking statistic. Its value has no direct interpretation as experimental confidence.

**Implementation plan for the next researcher**

1. In ResolveMulti/fusion.py and fusion_model.py, export all candidate scores per query before the final ranking. Preserve the candidate order in catalog.json. Add the true graph only to the evaluator. Save graph and scaffold IDs for split audits.
2. Fit an auxiliary predictor of element counts from the full AFM stack using development graphs only. A 28 × 28 local site crop may omit most of the molecule. Keep images of the same graph together across all releases. Generate out-of-fold predictions for the combiner. Test a carbon-only baseline to detect simple size shortcuts.
3. Compare unchanged Independent, an image-derived fingerprint shortlist, and soft reranking of the same shortlist by predicted formula. One proposed score is the baseline minus λ times the sum of squared atom-count errors divided by the per-element development error variance with a positive floor. Fit λ and the floor on calibration compounds. Keep a λ = 0 control. Ground-truth formula filtering is an oracle diagnostic only.
4. Report retained true candidates at each stage, top 1, top 5, errors newly introduced, same-formula swaps, and absent-answer false accepts. Test calibration again after changing the score. A different score invalidates the historical gap threshold. For the two S/F swaps with 0/2 pairs correct, use site-resolved evidence because formula cannot distinguish the pair.
5. Freeze the protocol on fresh scaffolds and independently labeled experiments. The 28 errors above informed the proposal. Their reuse is suitable for regression checks only.

### Citation reconciliation

All 18 records from the second review already correspond to entries in the [paper register](#paper-register). I checked 17 article titles through Crossref and the remaining preprint through DataCite. Registry checks establish bibliographic identity. The paper register states which scientific passages were available in full text and which were available only as abstracts.

| Second review | Register | Resolved citation | Implication for MolGenesis |
|---|---|---|---|
| 3, missing journal DOI | R17 | [Oinonen et al.](https://doi.org/10.1016/j.cpc.2024.109341) | Compare force models using the same geometry. Distinguish the GPU implementation in the paper from our CPU simulation path. |
| 7, unverified | R27 | [Huang et al.](https://doi.org/10.1038/s41524-026-02243-2) | Water on Au(111) is the example. Test that translated images preserve small functional groups before training on them. |
| 8, unverified | R12 | [Dunn, Young and Jarvis](https://doi.org/10.1088/1361-648X/aeadfe) | Force isosurfaces need force information. Our sampled Δf minimum is a different observable. |
| 9, unverified | R13 | [Krenz et al.](https://doi.org/10.1021/acsnano.6c07202) | The abstract describes tunnelling feedback in the forward model. Use this branch only for compatible acquisition protocols. |
| 16, unverified | R08 | [Manikandan, Nicolini and Hapala](https://doi.org/10.48550/arXiv.2612.13363) | Preprint on alternative probes. A probe change would require new calibration and controls. |

Remaining crosswalk, in second-review order, is 1→R01, 2→R10, 4→R02, 5→R23, 6→R22, 10→R11, 11→R03, 12→R04, 13→R05, 14→R06, 15→R07, 17→R09 and 18→R14.

**Acquisition cautions.** Moll et al. [R07] report apparent enlargement up to 50% in a particular fluorinated system. A universal 50% geometric correction would be unjustified. Check pose against the core, then measure local displacement by height. The polar contrast inversion in R05 and the tip field in R06 motivate a charge and height sensitivity analysis. The density-based study R04 and the probe-relaxation study R18 explain why a line between two features cannot alone establish connectivity. Keep graph valence and site alternatives explicit. In R14 current feedback determines tip trajectory. Recording current simultaneously in a nominal constant-height scan does not reproduce that mode.


## Literature and debugging guide

**Edition 2 diagnostics • Read this before changing the model.** The previous checkpoint is preserved. Two new reproducible diagnostics below use existing synthetic data. They isolate sources of failure and do not estimate accuracy on new chemistry. Citation numbers R01–R29 correspond to the detailed review order. S1 and S2 cover the challenge paper and a separate draft. The review's summary counted 28 entries but the numbered list contains 29 including a TERS paper.

### Finding the implementation and evidence

Use this directory map with the artifact map below. A path under the companion is portable. A path starting with ResolveMulti or Geometry requires the corresponding separate archive. Report names belong to different project iterations. Do not mix their denominators.

| Task | Start with the documentation | Implementation, trained artifact and evidence |
|---|---|---|
| Recover registered inputs | [V4 handoff](evidence/V4/HANDOFF.md) | [Stack builder](evidence/V4/stacks.py), [input builder](evidence/V4/inputs.py), [audit](evidence/V4/phase2/audit.csv), [run IDs](evidence/V4/stacks/runs.csv). The example encoder has no trained decoder. |
| Trace early whole-image AI | [ResolveAI notes](evidence/ResolveMulti/AI_README.md) and [core hierarchy](evidence/ResolveMulti/CORE_README.md) | ResolveMulti/learn.py, evaluate.py, physics.py and hierarchy.py. Historical Git branch feature/resolvefusion-ai lists ResolveFusion/encoder.pt. [Earlier comparison](evidence/ResolveMulti/comparison.csv). This embedding has different inputs and outputs from the local classifier. |
| Trace experimental interpretation | [3D](evidence/ResolveMulti/README.md), [height](evidence/ResolveMulti/START.md), [current](evidence/ResolveMulti/MULTI.md) | ResolveMulti/resolve3d.py, height.py, multi.py. Inspect field02.html, height.html, multi.html and [repeatability](evidence/ResolveMulti/repeatability.csv). |
| Reproduce physical retrieval | [Fusion](evidence/ResolveMulti/FUSION.md) and [older audit](evidence/ResolveMulti/VALIDATION.md) | ResolveMulti/fusion.py and fusion_check.py. [Weights and splits](evidence/ResolveMulti/fusion_results/model.json), [benchmark](evidence/ResolveMulti/fusion_results/benchmark.csv), [per-query predictions](evidence/ResolveMulti/fusion_results/predictions.csv), [all graph ranks](evidence/ResolveMulti/fusion_results/ranks.csv). Independent uses image matching. It needs no neural checkpoint. |
| Revisit pilot chemistry | [Sam extension](evidence/ResolveMulti/SAM_EXTENSION.md) | ResolveMulti/sam_run.py and sam_train.py after installing the extension. [Ranker](evidence/ResolveMulti/sam_extension/ranker.json) and [evaluation](evidence/ResolveMulti/sam_extension/evaluation.csv). |
| Reproduce ResolveSites | [Site documentation](ResolveSites/README.md), [frozen run guide](run1/README.md), [training and inference](ResolveSites/local_model.py) | [Closest](run1/closest.pt), [stack](run1/stack.pt), [selected for replay](run1/selected.pt), [run metadata](run1/run.json), [validation closest](run1/validation_closest.json), [validation stack](run1/validation_stack.json), [test](run1/test.json), [ranks](run1/ranked.csv), [confusion matrix](run1/matrix.csv), [pairs](run1/pairs.csv), [controls](run1/controls.csv). |
| Reconstruct the earlier perylene pilot | [Pilot group counts](ResolveSites/pilot_groups.csv) | ResolveSites/pilot232.py, ridge.py, pilot_cpu* and ridge_cpu. The [perylene-only checkpoint](ResolveSites/perylene/perylene.pt) used all 80 base examples. Its 16/20 stable controls included only 7/20 correct predictions. Keep it separate from run1. |
| Evaluate adsorption | [Geometry guide](evidence/Geometry/README.md), [simulator](evidence/Geometry/simulate.py), [scorer](evidence/Geometry/score.py), [paired results](evidence/Geometry/baseline/summary.csv) | User's remote branch listing includes julius/structural-relaxation. Request the exact commit, converged paired structures and atom mapping. |
| Integrate team work | Git branches peter/edge-sites, peter/stack-analysis, amit/valency-bond, amit/confidence-calibration and gizi/data-exploration | These names were observed in the supplied Git listing. Inspect code, tests and commit IDs before relying on them. Request coordinate conventions and measured transforms from the stack and edge branches, rejection reasons from the chemistry branch, and training/calibration IDs from the confidence branch. No merge or remote handoff push is assumed. |

### Diagnostic A — Why ethyl, amine and carboxyl fail

**The first question is whether the correct three-dimensional shape is represented.** In [the original six-class table](evidence/ResolveMulti/fusion_results/site_test.csv), all 24 COOH queries split evenly between OH and Et. Of 24 Et queries, 12 became NH₂, two H and one COOH. Half the NH₂ queries became OH. For these three groups, every single-plane failure remained a failure after combining heights. Increasing layer count alone did not rescue those cases.

I replayed ResolveMulti/fusion_site.py with identical seed 426120, noise, height indices 2/4/6, probe conditions 3–14, masks, bare-core alignment and loss. All 144 baseline predictions matched row by row. The [diagnostic script](experiments/site_ablation.py) changes the gallery while holding those queries fixed. Each column counts correct classifications out of 24 per group. See [all 144 outputs](experiments/site_ablation.csv).

| Group | Original | Exact probe | Opposite torsion | Original + opposite | All poses | All poses + exact probe |
|---|---:|---:|---:|---:|---:|---:|
| H | 24 | 24 | 24 | 24 | 24 | 24 |
| Me | 24 | 24 | 23 | 24 | 24 | 24 |
| OH | 18 | 20 | 4 | 16 | 23 | 24 |
| NH₂ | 12 | 15 | 0 | 1 | 23 | 24 |
| Et | 9 | 11 | 7 | 9 | 24 | 24 |
| COOH | 0 | 3 | 0 | 0 | 24 | 24 |
| **Total /144** | **87** | **97** | **58** | **74** | **142** | **144** |

- Original uses one geometry per graph at neutral 0.5 N/m, 60 pm. Exact probe supplies the query's simulated stiffness, charge and amplitude. It is an oracle comparison. In practice those settings must be inferred independently.
- Opposite uses the other ±45° torsion for each substituted graph. Original + opposite takes the better of these two stack-level fits. Both use the simulation replicate index to define the excluded torsion. H always retains the same bare geometry. These are controlled stress tests, unsuitable as inference rules.
- All poses adds both ±45° rotations to the starting conformer and takes the best mean score over the three heights for each graph. The exact query conformer is now present. With the exact probe the gallery can recover the noiseless source. **142/144 and 144/144 are positive controls. Neither is a generalization result.** Some forced torsions have high energy. Their presence does not imply physical plausibility.

**Decision.** Leave the deployed baseline unchanged. Adding a second mismatched geometry reduced 87 to 74, including an NH₂ collapse from 12 to 1. This suggests checking how additional decoys outcompete the right label. Record the winning torsion and score gap per group in the next run. Vary gallery coverage, pose count and probe separately. Use independently relaxed geometries with distinct hashes and compare energy-weighted averaging with a fixed-budget maximum. Avoid treating a raw UFF energy difference across chemical species as a probability. R03, R10, R11, R15, R17 and R21 motivate these tests.

### Diagnostic B — Can we measure a frequency-shift minimum?

R01 motivates extracting the minimum of the Δf curve. A finite stack may stop before that minimum. On the 80 base scans of batch 232, the [boundary check](experiments/minima_check.py) compared all 62,720 valid pixel curves in clean and noisy patches. The closest plane was the sampled minimum at 17,468 clean pixels (27.85%) and 14,580 noisy pixels (23.25%). No curve selected the far endpoint. Noise shifted the minimizing index by more than one plane at 2.85% of pixels. See [raw counts](experiments/minima232.txt). Pixels are spatially correlated and include background. These are descriptive proportions for one scaffold. The lower noisy boundary rate need not mean better physical coverage.

Retain the 16 raw planes. Add sampled minimum Δf, an interior-minimum mask, the minimizing height when bracketed, and slopes using actual height differences. For ties or boundary minima withhold a fitted height. Require positive curvature and a vertex inside adjacent samples before quadratic interpolation. Where experimental clearance is unknown, store an ordered index and quality flag. Never substitute the V4 controller value for calibrated height. A sampled Δf minimum is distinct from a constant-force isosurface [R12].

Run in an extracted Fusion copy with a working NumPy/SciPy/Pillow environment. Replace both path variables. The first command writes site_ablation.csv in the current directory. The second requires only NumPy and one compact ZIP.

```bash
HANDOFF="$HOME/Downloads/MolGenesisHandoff"
SITES232="/absolute/path/to/MolGenesis_sites_232.zip"
cd "$HOME/Downloads/ResolveMulti"
python "$HANDOFF/experiments/site_ablation.py"
diff -u "$HANDOFF/experiments/site_ablation.csv" site_ablation.csv
python "$HANDOFF/experiments/minima_check.py" "$SITES232"
```

### From papers to code changes

1. **Start with the experimental labels [S1, S2].** Frye-Jones et al. explicitly treat Figures 9–10 as possible structures. Appendix C3 covers Figure 10 examples 1, 2 and 4, C4 covers 5, 6 and 13, and C5 contains difficult additional examples. Ask the BNL team for a crosswalk to raw scan IDs. Never equate field 02 to panel 2 by number. The separate petroleum and coal-tar draft explicitly uses some methyl drawings as placeholders for unresolved peripheral groups. Keep site presence, group family and exact identity as distinct annotation fields. Exclude placeholders from exact-class training.
2. **Resolve Et versus NH₂ [R03, R10, R11].** Schuler's Fig. 3 resolves alkyl chains and pyrene units at different heights. The protruding hydrogens affect the apparent rim. That experiment does not establish a terminal ethyl signature. Alldritt's supplement S3 tests tilt and methyl rotation on camphor. Järvi uses an adsorption-energy search before comparing simulated images with experiment. In simulate3d.py and Geometry/simulate.py replace arbitrary torsions with matched plausible conformers on the actual substrate. Measure per-height rim contrast, lateral width and centroid relative to the registered core. Report results against tilt and local Z.
3. **Resolve COOH versus OH and Et [R04–R06, R17, R18].** First check acid versus carboxylate labels, attachment atoms, oxygen coverage and reference Z. Oinonen Fig. 2 shows that formic-acid-dimer oxygen contrast varies with model and height. This is a reason to compare neutral LJ, LJ with electrostatics and a density-based subset at matched geometry. A dimer is not a direct template for an isolated side group. Match the tip independently on known controls. Include alternative probe responses in simulation. Sharp connecting features can result from relaxation, as in Hapala Fig. 5. Require a chemically valid graph.
4. **Separate local chemistry from the surrounding scaffold [R02, R04, R07, R23].** Fan and Chelikowsky examine specific environments such as dibenzothiophene. Their sulfur result cannot distinguish SH from SCH₃ automatically. Extend patch_data.py with a second image crop using the full complex release and the same inferred transform. Compare patch only, patch plus larger image and patch plus predicted core. Hold out scaffolds and test with deliberately shifted anchors. Measure SCH₃→SH, CHF₂→CF₃ and SO₂CH₃→SO₃H errors separately. A fingerprint shortlist can help search but must preserve attachment isomers and allow missing candidates.
5. **Test height representation [R01, R10, R12, R22].** In local_model.py compare the existing closest and channel-stack CNNs with a masked height encoder, then add the derived features from Diagnostic B. Match capacity, seeds and data. Include reversed order, missing slices and boundary-only baselines. QUAM-AFM samples ten distances across multiple acquisition settings. Verify axes, amplitude, signal normalization, molecular overlap and scaffold exclusions before pretraining. The compact S/F release has no examples of the original Et and COOH classes.
6. **Test transfer without changing chemical evidence [R13, R14, R16, R26–R28].** Begin with blur, noise, drift and tip perturbations estimated on development sessions. Huang's unpaired translation demonstration concerned water on Au(111). Check whether translation invents or erases a small substituent using matched synthetic edits before any experimental use. Compare Δf alone, current alone and both on identical valid support. Match bias and feedback mode, include a missing-channel path and keep constant-current simulations separate from nominal constant-height measurements.
7. **Choose a decision rule [R11, R23].** Optimize adsorption configurations independently of the final identity score. Fingerprint similarity, Bayesian search and scan-resampling stability answer different questions. Do not multiply a local posterior by a global score from the same pixels. Compare cross-fitted fusion with Independent using untouched compounds and true-library-absence trials. Report candidate coverage, attachment accuracy, graph rank, per-class precision/recall, macro-F1, error among accepted cases and errors when truth is missing. Require improvements on fresh scaffolds and independently acquired controls before deployment.

**Suggested division of work.** The incoming scientist can own the matched-geometry ablation and uncertainty protocol. Samuel can generate matched panels with withheld torsions and new cores. The relaxation lead can supply atom-mapped minima and substrate metadata. Ghazal can connect the site and full-image transforms and maintain the frozen baseline. The calibration and valency collaborators should receive out-of-fold predictions, site alternatives and candidate provenance. The first joint deliverable should be a per-compound table showing how much error comes from site localization, gallery coverage, probe mismatch and final ranking.


## Artifact map

**Package version.** The previous Mac upload instructions were pinned to the original ZIP and manifest. They will reject this edition. Preserve both snapshots and publish this one under a distinct path.

**Source control.** The team repository is [Molgenesis/molgenesis-hackathon](https://github.com/Molgenesis/molgenesis-hackathon). The recorded push of `feature/experimental-preprocessing-v4` at `15ad61c` added 49 files including processed NPZs, PNGs, tables, documentation and loader code. It establishes a historical branch push. Present access, merge status and remote completeness could not be verified from this workspace. The raw experimental archive was outside that commit.

| Location | Contents and role |
|---|---|
| `data/processed/experimental_v4/stacks/` on the V4 branch | Per-run registered arrays, previews, `metadata.csv`, `pairs.csv` and `runs.csv` |
| `data/processed/experimental_v4/inputs/` | Window NPZs, `batch.npz`, indices, folds and QC metrics |
| `scripts/experimental_v4/` and `docs/experimental_v4/HANDOFF.md` | V4 input builder, checks, example encoder, simulation helper and format notes |
| `~/Downloads/ResolveMulti/` on the original Mac | Working root for Fusion. Look for `fusion.py`, `fusion_model.py`, `fusion_site.py`, `catalog.json`, `library/`, `maps/`, `repeat_maps/`, `fusion_cache/`, `fusion_results/` and `fusion.html` |
| `~/Downloads/MolGenesis-Push/ResolveFusion/` | Later local Git staging copy. Verify branch contents before treating it as runnable |
| `~/Downloads/ResolveSites/` and `~/ResolveSites_*/run1/` on TUM | Original local code and default timestamped remote runs if the automation completed. Discover actual paths with `find`. The saved weights are also in this companion |
| `~/MolGenesis_batches/` on TUM | User-scoped release ZIPs, sometimes prefixed by GitHub asset ID. The SSH alias and home paths are local conventions |
| `~/Downloads/MolGenesis-Full/Resolve/`, `ResolveAI/` and `ResolveCore/` | Earlier independent working directories. `learn.py` and `evaluate.py` belonged to ResolveAI. For current results start with ResolveMulti or ResolveSites |

The first attempt to push `feature/resolvefusion-ai` ran outside a Git working tree. A later staging record lists ignored maps and binary arrays, including simulation templates, `fusion_cache/`, `ai.npz`, `physics.npz` and `aligned.npz`. A Git clone may therefore contain code and tables but lack runnable inputs. The branch listing includes julius/structural-relaxation. Its exact commit, completed structures and convergence records are outstanding.

```bash
# With your own authorized GitHub account
repo=Molgenesis/molgenesis-hackathon
gh auth status
gh release list -R "$repo" --limit 100
gh api --paginate "repos/$repo/branches?per_page=100" --jq '.[].name'
# From an existing checkout
git remote -v
git fetch origin
git branch -r
git show --stat 15ad61c
git ls-tree -r --name-only origin/feature/experimental-preprocessing-v4 | grep experimental_v4
# Substitute a verified branch for REF before checking binary dependencies
# git ls-tree -r --name-only REF | grep -E 'fusion.py|fusion_cache|maps/|\.pt$|\.npz$'
```

### What is in the companion

All paths below are relative to the unpacked `MolGenesisHandoff/`. Archive names in the next table refer to **separate** bundles held by the project owner. Preserve each original archive and unpack into a fresh directory. The companion contains the core results, site model and selected evidence. Raw data and large template caches are separate.

| Path | Read or run |
|---|---|
| `ResolveSites/` | Site loader, checks, training, frozen replay, CPU pilots, TUM setup and Mac launcher. Start with `local_model.py` and `patch_data.py` |
| `run1/` | `closest.pt`, `stack.pt`, `selected.pt`, validation files, frozen logits, predictions, confusion matrix, paired diagnostics and `run.json` |
| `batches.py` | Selective GitHub release transfer from Mac to TUM |
| `evidence/V4/` | Builder scripts and provenance tables. Large inputs and arrays require V4 Complete |
| `evidence/ResolveMulti/` | Method notes, graph catalog, earlier benchmarks, Fusion result tables and pilot ranker. Full executable and caches are in Fusion |
| `evidence/Geometry/` | Scoring and simulation code, molecular references, manifests and baseline tables. Use Geometry bundle for image and simulation arrays |
| `SHA256SUMS`, `verify_snapshot.py` | Internal integrity manifest and saved-result checks. Obtain archives via a trusted project channel |

| Separate archive | Extracted root | Purpose |
|---|---|---|
| `MolGenesis-Fusion.zip` | `ResolveMulti/` | Cached full-molecule benchmark, simulations, crops and dashboard |
| `MolGenesis-V4-Complete.zip` | `MolGenesis/` | Standalone early meteorite Δf files, preprocessing, registered inputs and checks |
| `SamExtension.zip` | `SamExtension/` | Copy its contents beside `fusion.py` in a scratch Fusion copy for the earlier 195-graph pilot |
| `Geometry.zip` | `Geometry/` | Paired simulations and 21 measured crops for the geometry test |

```text
SHA-256 of separate archives in the project snapshot
7203d26617444c666f1d05993b46911664024f79f7940a285dbfd8bf3f88ceb4  MolGenesis-Fusion.zip
5928d55c6c114ed340f238ab2c5257712c95fab1fde4b338284584f360ac4335  MolGenesis-V4-Complete.zip
01c0392926ae003142038e423cdb007f26ab4c10c41084995915b55d2ff43abb  SamExtension.zip
85720c27dcf0d1549a43bfb3de24af6194d88ec3df1215fc48586b63313b8424  Geometry.zip
```

Check with `shasum -a 256 FILE.zip` on macOS or `sha256sum FILE.zip` on Linux. For a durable shared release record the Git SHA, data digests, environment, seeds, graph order, split assignment, command line and result hashes together. Confirm redistribution permissions for BNL data and the team's generated artifacts before sharing.

## Measurement model

The observable is the resonance shift Δf in Hz of an oscillating sensor near 30 kHz. A flexible CO tip samples a short-range force field. At small separations Pauli repulsion, lateral CO deflection, electrostatics and local height all affect contrast. A bright line can arise from probe relaxation between atoms. It is unsafe to convert intensity ridges directly into covalent bonds.

For a fixed lateral coordinate, a useful convention for peak amplitude A and center height z is

```text
Δf(z) = −f₀/(π k A) ∫₀^π Fz(z + A cos θ) cos θ dθ
A = 50–70 pm = 0.50–0.70 Å peak
PPAFM peak-to-peak travel = 2A = 1.0, 1.2 or 1.4 Å
```

Keep the cantilever spring constant k separate from lateral probe stiffness. The amplified amplitude feedback setpoint in mV cannot be used as displacement. The actual Z channel can reveal manual height changes and safety lifts. Piezo creep, drift and unknown adsorption height prevent absolute gap calibration from the controller alone. A darker side group may be recessed, bent down by a charge or radical, mobile, or changed by the probe. Conformers and tip settings are nuisance variables in the inverse problem.

Preserve Δf, current I and TopoZ with native unit metadata, calibration scales, timestamps, scan direction, acquisition order, sample, substrate and tip session. The acquisition guidance gives scaled current in nA. Verify every header before converting to pA. One PTCDA channel reports V. A gain calibration is required for that channel. JPEGs and color bars are display products.

## Preprocessing

### V4 registered stacks

The standalone V4 bundle follows `preprocess.py → phase2.py → stacks.py → inputs.py → check_inputs.py`. Its 89 early meteorite Δf files and the 89 Fusion maps have **different membership**. Do not join the two by row number. Match acquisition ID, field, raw file and geometry.

1. **Decode.** Read the Gxsm NetCDF signed `FloatField[0,0] × dz`, verify the channel unit and retain pixel spacing in Å. Audit finite values, stripes, zero rows, clipping, timestamps and metadata. The FFT/inverse FFT round-trip is a numerical check. A magnitude-only Fourier image discards phase and cannot reconstruct the original.
2. **Screen.** Use manual half-open field ROIs and line diagnostics, including a peak-to-median ratio above 4 for adjacent-row differences. Retain the reason for every exclusion in `phase2/audit.csv`. Of 89 inputs, 52 were candidates and 37 were held back. This is a curated sample.
3. **Correct background.** Fit a plane on the outer 10% border with five iterations of robust clipping at 4.5 median absolute deviations. Require both held-out block residual dispersion ratios below 0.95 using 14-pixel blocks. Fall back to the border median otherwise. Retain row correction as a diagnostic so horizontal molecular features survive.
4. **Register.** Check acquisition sequences, pitch and offsets. Estimate adjacent translations on a difference of Gaussians (σ 1.5 and 7 pixels) via FFT correlation within ±9 pixels. Require an interior peak, score ≥0.5 and broad-image correlation (σ 3) ≥0.65 with deterioration ≤0.01. Keep zero shift if there is no gain. Break failed links and crop to the common intersection. These operations cannot correct arbitrary shear or intraline drift.
5. **Window.** The 42 retained frames form eight provisional runs. Other candidates include repeated or duration-related cases, isolated scans and short cases. Split runs into balanced consecutive chunks of at most five frames without reuse. Preserve acquisition order. No interpolation along Z.

| Run | Scan IDs | Frames |
|---|---|---:|
| `01a_611` | 611–627 | 17 |
| `02a_648` | 648–651 | 4 |
| `02_mid_654` | 654, 656 | 2 |
| `02c_658` | 658–664 | 7 |
| `02b_first_679` | 679–680 | 2 |
| `02b_late_684` | 684–686 | 3 |
| `06a_804` | 804, 806 | 2 |
| `07a_824` | 824–828 | 5 |

`inputs/batch.npz` contains `X` as float32 [12, 5, 256, 256] in Hz divided by 20 without clipping. Centered bilinear resampling uses 0.137 Å per pixel and spans 34.935 Å between extreme centers. Support covers roughly 38–89% of the canvas. `relative_z` is relative to the first controller value of the full run. `transform` records quarter turns and row/column translations. A padded scan ID is −1. Zero Hz is physically valid.

```python
# Run in the extracted V4 root
import numpy as np
with np.load("inputs/batch.npz", allow_pickle=False) as d:
    hz = d["X"] * 20.0
    valid = d["height_mask"][:, :, None, None] & d["spatial_mask"][:, None, :, :]
    assert hz.shape == valid.shape == (12, 5, 256, 256)
    print(valid.any(axis=(-2, -1)).sum())  # 42
```

`inputs.AFM` can rotate by multiples of 90°, translate by up to five pixels and drop a layer during training. Transform targets and masks jointly. Disable augmentation for evaluation. `encoder.py` is an untrained example. The V4 folds approximate field groupings. Confirm molecular identity before claiming group independence. Padding, crop size and background can all leak sample identity.

### Fusion map interface

`prepare.py` uses approximately 22 Å manually centered crops from co-gridded Δf, current and TopoZ. Validity includes finite data and Z quality around a mode rounded to 0.01 Å with ±0.06 Å tolerance. Inspect the mask for zero-fill and safety lifts. A custom input directory contains **one molecule**, with one zero-padded NPZ filename per scan in acquisition order. See `maps/02_648.npz`. Supply 2D `Hz`, same-shaped Boolean `valid`, positive scalar `pitch` in Å/pixel and `center_yx` in pixel row/column order. Pre-center within about 1.6 Å. Preserve anisotropic native pitch in provenance and resample to isotropic coordinates before using a scalar pitch.

Do not feed `batch.npz` directly to Fusion or ResolveSites. A V4 adapter must restore Hz, omit padding, recover molecular centers, carry the physical transform and rebuild scan-level Z validity from source channels. Create a test that recovers a known scan in physical coordinates before comparing methods.

## ResolveFusion

### Forward model and search

The task is closed-library retrieval. `catalog.json` gives the authoritative 192 graphs and their order. Match structures using chemical connectivity, canonical SMILES and explicit site mappings. Legacy library directories can contain additional files. Suffixes are model site indices. In this catalog `MeOH` denotes separate methyl and hydroxyl substitutions. H indicates an unsubstituted position.

The baseline uses RDKit geometries with UFF and a neutral oxygen probe in PPAFM with Lennard-Jones forces and no explicit substrate. The force grid is 144 × 144 × 60 over 30 × 30 × 12 Å. The probe scan samples 0.4 Å laterally and 0.1 Å vertically with lateral stiffness 0.5 N/m and radial stiffness 20 N/m. The standard gallery has five heights spaced by 0.4 Å and peak amplitude 60 pm. Keep native generator settings separate from Sam's charged simulations below.

For each query scan and graph, evaluate a disk of radius 9 Å on a 0.6 Å grid, requiring ≥70% coverage. Search 36 rotations, 25 translations and five layers. NCC is normalized cross-correlation over valid pixels. Broad and detail refer to two spatial scales. With graph g and scan i,

```text
s(i,g,pose) = (0.60 NCC_broad + 0.35 NCC_detail) / 0.95
Independent(g) = mean_i max_(angle,xy,height) s(i,g,pose)
Shared(g)      = max_angle mean_i max_(xy,height) s(i,g,pose)
margin         = best graph score − second-best graph score
```

Independent preserves graph identity but can change pose per scan. Shared enforces one angle. Neither enforces a measured absolute gap. Both can exploit nuisance flexibility, especially for similar structures.

- **Single** uses the middle image alone. **Local** gives 15% weight to contrast within 2.6 Å of projected substituents or peripheral H. Candidate-dependent pixel masks can bias this comparison.
- **Hard** learns a regularized pairwise logistic ranker on 17 features, mining up to six high-scoring wrong candidates and four same-family negatives. **Adapted** adds noise colored by spectra from ten unlabeled experimental fields. Those fields are contaminated for subsequent validation of this adaptation. Field 02 was excluded from that spectral source.
- **Hierarchy** averages up to the three best scores per family, keeps five families and reranks with Adapted. A pooled family can differ from the family of the top individual graph. A joint core/group label can ignore the attachment position.

### Benchmark and model selection

`fusion_data.py` makes two three-height stacks per graph, mild and strong. Query amplitudes are 50 or 70 pm. Orientation, shear and scaling are shared within a stack. Translations, blur, row noise, detector noise and missing stripes perturb observations. The same geometry and simulator feed gallery and query. The 19 families split into 6 training (57 graphs), 5 calibration (54) and 8 test (81). The 498 cache entries include 114 extra adaptation cases. Test graphs remain searchable and are excluded from learning pairs. This measures retrieval with held-out training families, not de novo structure generation.

| Stage | Calibration top 1 /108 | Test top 1 /162 | Top 5 | Family | Correct / accepted | Accepted after truth removal /162 |
|---|---:|---:|---:|---:|---:|---:|
| Single | 75 | 112 | 155 | 140 | 26/27 | 9 |
| **Independent** | **95** | **134** | **162** | **150** | **30/30** | **8** |
| Shared | 95 | 135 | 162 | 152 | 25/25 | 8 |
| Local | 82 | 125 | 159 | 151 | 35/35 | 11 |
| Hard | 82 | 119 | 159 | 155 | 40/40 | 11 |
| Adapted | 83 | 121 | 160 | 155 | 37/37 | 8 |
| Hierarchy | 83 | 121 | 160 | 155 | 33/33 | 7 |

Independent won by predefined stage order after tying Shared on calibration. Its exact recovery rose from the Single baseline of 69.1% to 82.7%, a gain of 22 cases. Mild and strong results were 69/81 and 65/81. Selecting Shared after seeing the one-case test advantage would compromise the comparison. Learned rankers improved some family counts while losing exact graph accuracy.

Each stage uses a strict margin threshold from the higher empirical 95th percentile of calibration gaps **after removing the true graph**. Independent requires a lead greater than 0.0284075737. It accepted only 18.5% of in-library cases. Among removed-answer cases 4.9% were accepted incorrectly. In `probe_shift.csv`, a focused perturbation test recovered 57/60 available cases at rank one, yet accepted 14/36 genuinely absent cases involving pentacene site-4 Et, NH₂ and COOH. The gate is sensitive to which alternatives are missing. A gap or resampling frequency cannot be presented as a posterior probability.

The earlier `audit_summary.csv` experiment used single distorted maps, a different partition and threshold 0.063582. It obtained 115/202 top 1, 178/202 top 5, 16 correct among 17 accepted and 3/202 accepted after removal. Keep this historical baseline separate. For paired uncertainty on Fusion, resample graph IDs together across methods, preserving both distortions. With only eight test families, also report sensitivity to removing one family at a time.

### What the earlier AI experiments taught us

The ResolveAI image encoder used 64-dimensional embeddings and 157 training graphs, reserving 35 for synthetic evaluation. The historical hybrid of 80% physics rank and 20% CNN rank did not consistently transfer. `comparison.csv` gives physics, CNN and hybrid exact ranks of 1/37/5 for PTCDA, 4/15/3 for primary H₂Pc and 2/9/1 for its repeat. The repeat is the same compound. These are earlier scores under a different procedure.

The Sam pilot extension added three missing graphs for a separate 195-graph library. A 19-feature pairwise ranker learned within-family comparisons from 13 development graphs. On 15 cross-fitted development stacks the known-core physics score recovered 7 and reranking recovered 3. Both recovered 3/5 on the reserved stacks. The pilot had been viewed before splitting. Use `sam_extension/evaluation.csv` for exploratory errors. `python sam_run.py check` tests this extension. Its `next` command assumes the pilot single-site raw layout and cannot ingest compact S/F patches unchanged.

### Direct functional-group test

`fusion_site.py` assumes a registered pentacene core, known orientation and site 4. It estimates height on the bare core and gain/offset away from four possible sites, then scores local residuals. Alternative tip parameters and ±45° query conformers perturb the comparison. Each row has 24 simulated cases.

| Group | Single correct | Multi-height correct | Change |
|---|---:|---:|---:|
| H | 21 | 24 | +3 |
| Methyl | 24 | 24 | 0 |
| OH | 13 | 18 | +5 |
| NH₂ | 12 | 12 | 0 |
| Ethyl | 9 | 9 | 0 |
| COOH | 0 | 0 | 0 |
| **Total** | **79/144** | **87/144** | **+8** |

Extra heights helped H and OH. Ethyl stayed at 37.5% and COOH failed completely in this protocol. Flexible dihedrals, geometry, reference height and local patch coverage are testable explanations. The counts do not isolate a cause. Check atom mapping, residual sign, mask coverage and simulated poses before attributing errors to insufficient data.

## Experimental evidence

The Fusion snapshot has 68 maps across 13 unknown fields plus 1 PTCDA, 6 H₂Pc and 14 repeat H₂Pc maps. Thus 89 maps represent only **two named control compounds** plus unknowns. The current Independent exact ranks are PTCDA 1, H₂Pc 9 and H₂Pc repeat 2. Earlier family-level successes and the team's reported 30/30 halogen frames (22 clear margins) address different tasks. The halogen claim needs its raw manifest, per-frame predictions, decision rule and number of independent molecules before reconciliation.

| Unknown field | Scans | First graph under Independent | Gap |
|---|---:|---|---:|
| 00 | 4 | `pentacene_Me_2` | 0.00140 |
| 01 | 7 | `terphenyl_COOH` | 0.00406 |
| 02 | 10 | `pentacene_Me_4` | 0.00815 |
| 02b | 5 | `pentacene_diMe_0-1` | 0.00218 |
| 03 | 5 | `pentacene_COOH` | 0.01062 |
| 04 | 6 | `perylene_diMe_0-1` | 0.00667 |
| 05 | 6 | `pentacene_Me_4` | 0.01356 |
| 06 | 6 | `branched_Et` | 0.01072 |
| 07 | 6 | `perylene_MeOH_0-1` | 0.01815 |
| 08 | 1 | `alkyl_OH` | 0.01450 |
| 09 | 5 | `terphenyl_OH_1` | 0.00002 |
| 10 | 2 | `tetracene_COOH` | 0.00763 |
| 11 | 5 | `fluorene_biphenyl_Me` | 0.00551 |

All leads fall below the synthetic threshold. Field 08 has only one scan. Use `fusion_results/ranks.csv` for SMILES, formula and all seven scores, `poses.csv` for fitted coordinates, and `fields.csv` for one summary per field. Repeated pentacene winners could reflect library coverage or shape bias. The table is a queue for discrimination experiments.

### Field 02 as a worked case

- The ten scans are 648–651, 654, 656 and 658–661. The two leading scores are 0.742117 for `pentacene_Me_4` and 0.733962 for `pentacene_diMe_0-1`. The difference is only 0.008154. A bootstrap that repeatedly selects the same winner measures conditional stability against scan resampling.
- The separate 3D sensitivity analysis fixed 22 core carbons for torsion perturbations. Four reflected positions represent the uncertain core orientation. In 150 fitted scan/setting combinations the number of endpoint height choices fell from 131 to 19 after increasing the grid from five to eleven layers. This identifies truncation as a numerical problem. The expanded relative heights still have no absolute calibration. Probe setting 14 (0.5 N/m, +0.05 e, 70 pm) was selected using the controls and is exploratory.
- `multi.py` uses the Z mask plus a stricter 0.02 Å check, converts verified nA to pA, smooths at 0.45 Å and samples at 0.6 Å. Outside four candidate disks it regresses standardized current on 1, Δf, Δf², r² and r⁴, optionally adding x and y. In the first-five versus last-five scan comparison, residual correlations at sites 0–3 were −0.180, −0.095, 0.877 and 0.946. The last two merit follow-up under bias-matched controls. Correlated residuals alone cannot identify an element.
- The later local loss at site 0 was 0.5140 for H, 0.5149 for NH₂ and 0.5192 for OH, lower being better. These scores condition on a pentacene model and differ from the global score. The tiny differences and pose ambiguity support abstention.

## ResolveSites

### Dataset and physical assumptions

Sam reported an early collection of 22,800 stacks on 8,391 distinct molecules and 26 cores, about 48 GB. A later team inventory reported 23,800 stacks over eight elements. These are dataset snapshots, not the number used to fit this CNN. The audited S/F release has 500 scans on 302 unique graph strings. The compact model uses only **240 training base scans**.

| Batch | Core | Role | Unique graphs | Base + controls |
|---|---|---|---:|---:|
| 232 | Perylene | Training | 61 | 80 + 20 |
| 233 | Dibenzothiophene | Training | 61 | 80 + 20 |
| 236 | Thiophene | Training | 57 | 80 + 20 |
| 234 | Benzothiophene | Validation and selection | 62 | 80 + 20 |
| 235 | Pentacene | Frozen test, now opened | 61 | 80 + 20 |

The [S/F release](https://github.com/Molgenesis/molgenesis-hackathon/releases/tag/afm-sf-232-236) index includes `batches.csv`, `catalog.csv`, `matched_pairs.csv`, `depth_pairs.csv`, `swap_pairs.csv` and per-batch manifests, site labels, signals and pairs. Historical tags also include `afm-site-v2`, `afm-mixed-237-241`, `afm-pilot-v1` and `afm-complex-001` through `003`. Inspect their schemas and overlap before use.

Each batch has ten matched panels of eight base scans. Seven classes occur in all ten panels. CHF₂ and SO₃H each occur in five. The target is the **first attachment site**. A sulfur atom in the scaffold is not the label. H is the bare control and SO₃H is neutral. Panel controls vary tilt, spectator groups, placement and crowding. Additional scans comprise 16 stiffness/amplitude variants and four relaxed rotamers. A single molecular graph can be queried at more than one site. Group by canonical graph across releases before augmentation. Use `sample_id` only for joins, `base_id` for repeated controls and `h_control` for the matched H reference.

**Full complex ZIP.** The release describes RDKit ETKDGv3 with explicit H, MMFF94 optimization, aligned core planes and no forced flattening. Flexible CO PPAFM uses LJ, MMFF94 point charges, dz² (−0.025), 30,300 Hz, 1,800 N/m and radial stiffness 20 N/m, without substrate screening. Baseline lateral stiffness is 0.34 N/m and peak amplitude 60 pm. The raw grid starts at 128² with 0.18 Å pitch, increasing extent for larger molecules. Sixteen planes are closest first, along (+z,+y,+x), with support heights 6.8–8.3 Å in 0.1 Å steps relative to the specified LJ envelope. Oscillation centers lie one peak amplitude higher. Read each `metadata.json` for coordinates, conditions and height reference. `df_clean.npy` and `df_exp.npy` are both simulated. The latter adds blur, row flicker and detector noise. SDF and XYZ retain explicit H and consistent ordering.

**Compact sites ZIP.** `index/MolGenesis_complex_NNN/patches.npz` has `sample_id[100]`, float32 `clean_hz` and `noisy_hz` [100,16,28,28] and Boolean `valid` [100,28,28]. The loader verifies hash scope, IDs, finite nonconstant planes and full validity. A downloader message `raw_stacks: 0` is expected for these archives. The index hash for `patches.npz` covers the inner member. Verify the outer release digest separately. Patch coordinates derive from a supplied anchor and outward direction. Before using experimental crops, verify the patch extraction transform, pitch, orientation and interpolation against Sam's code. Raw-grid pitch alone does not establish compact patch spacing.

**Leakage controls.** Use only the signal as network input. Exclude filenames, row indices, graph labels, atomic disks, true substituent coordinates, relaxation displacement and differences made using the true matched H control. For real data the backbone must be estimated from the observation. S/F labels exclude Et, OH, NH₂ and COOH. An S/F prediction cannot resolve those groups.

### Architecture, training and frozen results

`ResolveSites/local_model.py` treats heights as input channels. Compare the closest plane against all 16. Compute one scalar mean and standard deviation from training pixels for each representation. The selected noisy stack model uses mean −0.7967748642 Hz and standard deviation 1.2599517107 Hz.

```text
C × 28 × 28 → Conv3×3(C,24) → ReLU → MaxPool2
            → Conv3×3(24,32) → ReLU → MaxPool2
            → Conv3×3(32,32) → ReLU → AdaptiveAvgPool(3,3)
            → Flatten(288) → Dropout(0.2) → Linear(288,9)
Logit order  H F CF3 SH SCH3 OCF3 SO2CH3 CHF2 SO3H
```

Training uses seed 2026, 40 epochs, shuffled mini-batches of 24, 50% chance of flipping the row dimension per batch, inverse-frequency weighted cross-entropy and AdamW (learning rate 0.002, weight decay 0.002). Choose the epoch and representation by validation base macro recall, the unweighted mean of nine class recalls. Keep the earliest epoch on a tie, then the closest model on a representation tie. The selected checkpoint was the stack at epoch 29.

| Evaluation | Top 1 | Top 3 | Macro recall |
|---|---:|---:|---:|
| 234 closest validation | 55/80 | 70/80 | 66.7% |
| 234 stack validation | 59/80 | 74/80 | 72.2% |
| 235 frozen stack test | 44/80 | 70/80 | 54.4% |
| 235 excluding four prior-pilot overlaps | 41/76 | 67/76 | 53.3% |

Only the chosen architecture was evaluated on 235. The validation gain is evidence for model selection. There is no paired closest-versus-stack comparison on the final scaffold. Test top 1 is 55.0% and top 3 is 87.5%. The validation-to-test gap warrants more held-out cores.

| Target | n per split | 234 stack top 1 | 235 top 1 | 235 top 3 |
|---|---:|---:|---:|---:|
| H | 10 | 9 | 6 | 9 |
| F | 10 | 9 | 7 | 9 |
| CF₃ | 10 | 7 | 6 | 7 |
| SH | 10 | 8 | 6 | 9 |
| SCH₃ | 10 | 4 | 3 | 9 |
| OCF₃ | 10 | 9 | 8 | 9 |
| SO₂CH₃ | 10 | 7 | 3 | 9 |
| CHF₂ | 5 | 2 | 1 | 5 |
| SO₃H | 5 | 4 | 4 | 4 |

In `run1/matrix.csv`, rows are truth and columns predictions. Five SCH₃ became SH, four CHF₂ became CF₃ and three SO₂CH₃ became SO₃H. The 20 controls had 16 correct calls and 15 identical to the base prediction. They reference only eight base samples. Both members were correct for 2/8 depth pairs, 0/2 position swaps and 19/40 matched pairs. These comparisons overlap. The two swaps provide a warning with very little precision. The data support generating matched counterfactual panels on additional cores.

`run1/logits.npy` follows `test.csv` row order. `run.json` records the classes, normalization, hash and CPU environment. `ranked.csv` gives the true rank and first three choices per sample. Do not equate softmax output with probability of a chemical assignment. Batch 235 is now a regression fixture. Any model designed after viewing it requires fresh evaluation.

## Reproduction and GPU

Use Terminal from VS Code or a shell. No Jupyter notebook or Apple compiler is required for cached inference. Commands assume Python 3.12 and ordinary shell utilities. Use an isolated environment. The original Mac used `conda activate molgenesis`. If starting fresh, create an environment before installing dependencies. Check archives and weights against trusted digests. The replay uses `torch.load(..., weights_only=True)`.

### CPU replay with about 10.4 MiB of data

Use your own authorized GitHub CLI login (`gh auth login --web` if needed). The following uses fresh directories and leaves the historical run untouched. There must be exactly one matching ZIP per asset in the data directory. Existing asset-ID prefixes are accepted by the Python loader.

```bash
# From the unpacked MolGenesisHandoff directory
ROOT="$PWD"
DATA="$(mktemp -d)"
REPLAY="$(mktemp -d)"
python3 -m venv "$REPLAY/venv"
source "$REPLAY/venv/bin/activate"
python -m pip install numpy torch
gh release download afm-sf-232-236 -R Molgenesis/molgenesis-hackathon \
  -D "$DATA" -p MolGenesis_SF_index.zip -p MolGenesis_sites_235.zip
python "$ROOT/ResolveSites/audit.py" "$DATA"
python "$ROOT/ResolveSites/inspect_sites.py" "$DATA" 235
(
  set -e
  cd "$REPLAY"
  ln -s "$DATA"/*.zip .
  cp "$ROOT/run1/selected.pt" "$ROOT/run1/validation_stack.json" .
  python "$ROOT/ResolveSites/frozen_test.py"
  python "$ROOT/ResolveSites/analyze.py"
  diff -u "$ROOT/run1/groups.csv" groups.csv
  diff -u "$ROOT/run1/ranked.csv" ranked.csv
)
```

The frozen replay verifies the checkpoint, ZIP and index. In the reference CPU environment (Python 3.12, PyTorch 2.15.0+cpu, NumPy 2.3.5), replay produced byte-identical logits, predictions, ranks, controls, group counts and confusion matrix from the original index and batch 235. Different builds can introduce floating-point differences. Compare sample IDs, ranks and numerical tolerances before asserting equivalence. If an archive digest changes, reconcile the release version first. Do not remove the hash checks.

```text
b4c9855b5a76077c724caaa37d057fb5ed23e2361d4e4d00d4f917f2c2c25c57  MolGenesis_SF_index.zip
491bbfd413cb91d891fd0d4dfd6415ff21b7396068122d2175110fdf852a6b19  MolGenesis_sites_235.zip
24cf1841f7265a453c17772b254518d0caf2daf22bd9556d6bebfec19226b7cf  run1/selected.pt
```

### TUM compute and selective transfer

The project owner has used `ssh tum-gpu` from macOS to reach an Ubuntu 24.04 host. A hardware query showed an NVIDIA GeForce RTX 5080, driver 620.73.04 and 7,183 MiB **free at that moment**. Free memory changes with other workloads. System Python initially lacked PyTorch. The saved inference record proves CPU evaluation. It does not record the training hardware. No current allocation or remote GPU execution was independently verified for this handoff.

Each researcher needs their own TUM access and SSH configuration. The alias is local to the originating Mac. Ask TUM which scheduler or reservation applies before running jobs. An SSH login alone does not grant exclusive use. Confirm the host key and keep private keys, signed URLs and GitHub tokens out of logs. The reported post-quantum SSH warning concerns transport negotiation and is unrelated to CUDA.

```bash
# From the Mac, in MolGenesisHandoff
ssh tum-gpu 'hostname; python3 --version; command -v srun || true; df -h "$HOME"; nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv'
ssh tum-gpu 'find "$HOME" -maxdepth 3 -name selected.pt -print; ls -lh ~/MolGenesis_batches/'
gh auth status
# If Python on macOS cannot locate CA certificates
python3 -m pip install --upgrade certifi
export SSL_CERT_FILE="$(python3 -m certifi)"
python3 batches.py --tags
python3 batches.py --tag afm-sf-232-236
# Run only for assets missing on TUM
python3 batches.py --tag afm-sf-232-236 --asset MolGenesis_SF_index.zip --ssh tum-gpu
python3 batches.py --tag afm-sf-232-236 --asset MolGenesis_sites_232.zip --ssh tum-gpu
```

`batches.py` sends a short-lived URL through SSH stdin. The node downloads the chosen asset directly over HTTPS. The helper checks size, ZIP integrity and the GitHub digest when available. It saves `~/MolGenesis_batches/<asset-id>-<filename>`. A compact ZIP is about 10 MiB versus about 205 MiB for one corresponding full complex ZIP. The five compact batches plus index need roughly 51 MiB. Keep TLS verification enabled.

**Reproduce training only after a GPU has been allocated.** The following launcher assumes the SSH destination itself is an authorized compute host. For a scheduled cluster move the training command into the allocated job instead.

```bash
# Mac, unpacked companion root, index and 232 already on TUM
BATCH_HELPER="$PWD/batches.py" bash ResolveSites/mac_train.sh
```

This requests missing 233, 236 and 234 compact ZIPs, creates `~/ResolveSites_TIMESTAMP/`, copies the scripts, and runs `setup.sh`. Its default private venv is `~/.venvs/molgenesis-geometry`. The script installs NumPy, SciPy and PyTorch 2.9.1+cu128 and checks a CUDA matrix operation. Budget several GB for dependencies. The Mac launcher expects the default venv and copies `run1` back into a timestamped subdirectory of `ResolveSites/`. The trainer excludes 235. Archive the resulting stdout, GPU model, `pip freeze` and hashes with any new run.

```bash
# Manual alternative on TUM, from the uploaded directory containing local_model.py
# Run setup.sh once if a suitable environment is absent
bash setup.sh
source ~/.venvs/molgenesis-geometry/bin/activate
DATA="$HOME/MolGenesis_batches"
python audit.py "$DATA"
python inspect_sites.py "$DATA" 232
python local_model.py train --root "$DATA" --out "train_$(date +%Y%m%d_%H%M%S)" --device cuda
```

CPU training is supported with `--device cpu` in a NumPy/PyTorch environment. There is no need to run the NVIDIA setup on a Mac. For additional index chemistry checks, install RDKit and run `python chemistry.py "$DATA"`. The GPU is particularly useful for batched scoring, future large patch models and pose searches. The existing native PPAFM path here runs on CPU. The earlier macOS build failed at `math.h` and missing `GridUtils_lib.so`. Use the caches or a tested Linux build for simulation regeneration.

### Reproduce the larger pipelines

Run from fresh copies of the separate bundles. Paths below assume the archives have been extracted in Downloads. The standard Fusion workflow uses NumPy, SciPy and Pillow. A complete V4 check also needs the appropriate Python environment for its optional loader tests.

```bash
# Mac or Linux with the project conda environment available
conda activate molgenesis
cd ~/Downloads/MolGenesis
python -m pip install -r requirements.txt
python check_inputs.py
# python check_inputs.py --torch  # Optional mask invariance and gradient checks
# Only in a scratch copy to regenerate the intermediate files
# python preprocess.py && python phase2.py && python stacks.py && python inputs.py && python check_inputs.py

cd ~/Downloads/ResolveMulti
python -m pip install -r fusion_requirements.txt
python fusion.py check
# Regenerates the result tables and report from cached features
python fusion.py && python fusion.py check
# One preprocessed compound, with the interface described above
# python fusion.py predict /absolute/path/to/one_compound
# Full feature refresh in a disposable copy only
# python fusion.py rebuild --workers 1
```

Open `fusion.html` locally. The check covers family isolation, cached stacks, baseline agreement, training isolation, missing-answer logic, thresholds and site/field counts. `predict` overwrites `fusion_results/external.csv` and `external.json`. Copy and hash them before opening any labels. Rebuilding cached features does not regenerate the entire physical library from raw chemistry.

## Geometry experiment

**Question.** Does changing molecular Z at fixed connectivity alter the match to real images? The supplied control compares an H₂Pc UFF conformer spanning approximately 1.96 Å in Z with a copy whose Z coordinates are replaced by their mean. XY is preserved. Neither geometry models an explicit slab. A physical surface relaxation remains outstanding.

In `Geometry/score.py`, smooth at 0.27 Å, sample a disk of radius 8.4 Å at 0.6 Å, fit on one side and score masked Pearson correlation on the other. Reverse the sides with a 2.4 Å separation. In shared mode choose one orientation per series and a shift and layer per frame by mean fit score across both geometries. Search 36 angles, 25 translations and 11 layers. Separate refits are a sensitivity check. Check the disk for truncation and the selected layer for boundary hits.

| 60 pm shared fit on Au(111) | Scans | UFF mean NCC | Flat mean NCC | Paired change | Improved |
|---|---:|---:|---:|---:|---:|
| H₂Pc primary | 6 | 0.285746 | 0.481782 | +0.196036 | 6/6 |
| H₂Pc repeat | 14 | 0.400459 | 0.589926 | +0.189467 | 14/14 |

The sign persisted at 50 and 70 pm. At 60 pm two of 28 repeat half-fits reached a height endpoint. Folds share a scan, scans share poses and both series contain H₂Pc. The result shows sensitivity to geometry. It cannot establish that H₂Pc is flat or that a relaxed conformer will improve identification.

```bash
# Extract Geometry.zip. Cached scoring uses NumPy, SciPy and PyTorch.
cd ~/Downloads/Geometry
python check.py
python score.py
python check.py results
# Optional regeneration on a prepared system with RDKit and ppafm 0.4.1
# python references.py
# python simulate.py references/H2Pc_ref.mol --flat --out reproduction
# python simulate.py gas.mol --relaxed relaxed.mol --surface Au111 --method "method and site" --out pair01
# python score.py --pair pair01/pair.npz --manifest h2pc.csv --out comparison01
```

**Contract with the relaxation team.** Request molecule-only 3D MOL or single-record SDF pairs with explicit H, identical graph and atom order, coordinates in Å, surface normal +z and matching in-plane axes. Preserve the full slab structure separately. Supply substrate, cell, site, azimuth, conformer ID, protonation, charge, spin, method, dispersion treatment, constraints, convergence thresholds, final forces and energy units. Validate symmetry-aware atom mapping and XY RMS before scoring. The current generator centers on the carbon centroid and loses absolute adsorption height. Preserve that offset separately. Comparing gas and adsorbed shapes using an isolated-molecule simulator tests geometry alone. Explicit substrate forces, screening and charge redistribution require their own ablations.

**Reference chemistry.** Check the BNL drawings against `references/`. TOAT has a central N bound to three phenyl rings with three C(=O) bridges. For TOAT-Cl-2Br check the para substitutions relative to N. The MOL drawings are 2D graph references. Check H₂Pc inner N–H sites are opposite and verify H₂Pc and PTCDA InChIKeys with `references.py`. Use `h2pc.csv` for H₂Pc/Au(111) and `ptcda.csv` for PTCDA/Ag(111). Confirm each scan's label and substrate independently. A matching folder acronym alone is insufficient for a blind benchmark.

## Research plan

### Recommended responsibilities

These are proposed roles for the collaboration. The first deliverable should be an auditable benchmark and one paired relaxation result. A larger network can wait until the measurement and evaluation contracts are stable.

| Lead | Contribution | Deliverable |
|---|---|---|
| Incoming computational scientist | Treat the task as inverse imaging with correlated noise and uncertain forward models. Use bioinformatics experience for graph deduplication and scaffold splits | Versioned manifest, paired scoring protocol, uncertainty analysis and independent review of failure cases |
| Ghazal / preprocessing and Resolve lead | Trace raw channels, register scans, freeze current baselines and implement a common inference interface | Reproducible V4-to-map adapter, QC overlays, immutable result folders and model cards |
| Samuel / synthetic data | Supply generator commit, site transform, release hashes and held-out matched panels | New unseen cores, difficult side-group pairs, conformers and adverse probe conditions with explicit provenance |
| Surface-relaxation teammate | Supply gas and adsorbed structures and numerical convergence evidence | Atom-mapped pairs for known compounds first, then matched alternatives and unknowns |
| Experimental experts including Percy Zahl and Eric Altman, subject to availability | Confirm labels, units, sample history, tip changes, substrate and allowed chemistry | Adjudicated controls and a label custodian for blind scoring |

### 1. Freeze a common experimental benchmark

Create one manifest row per scan and a separate protected label table. Suggested minimum fields follow. Use immutable IDs and hash the raw files. Include an exclusion reason for every rejected frame.

```text
scan_id, stack_id, specimen_id, field_id, session_id, tip_id, timestamp,
substrate, raw_df, raw_current, raw_topoz, sha256_df, sha256_current, sha256_z,
dx_A, dy_A, xy_origin_A, axis_order, scan_direction, df_unit, current_unit,
bias_V, amplitude_peak_pm, z_setpoint, z_unit, z_reference, valid_mask,
registration_transform, center_yx, qc_reason, split, preprocessing_commit

Protected labels
specimen_id, compound_id, canonical_smiles, inchikey, atom_map, scaffold_id,
site_id, group, formula_constraint, label_source, reviewer, certainty
```

Keep all scans, repeated sessions, poses, conformers and variants of one compound in the same split. Use connected components of shared compound identity or canonical graph to avoid cross-release leakage. For novelty tests hold out entire scaffolds. Reserve new labeled compounds for final evaluation. The existing controls and all data used in adaptation belong to development. Freeze candidate lists, settings, model hash and abstention rule before unblinding. Report inventory counts by independent compound, scaffold, tip and session in addition to frames.

**Pass condition.** A second analyst can regenerate the baseline from raw files and a manifest alone, reproduce a reference crop in Å with masks, explain every excluded scan and verify there is no compound overlap across partitions.

### 2. Run the decisive paired experiment

Compare existing UFF, artificial flat, gas-phase optimized and surface-relaxed geometries of the same graph. Apply the same geometry treatment to decoys where possible. If only the true graph is relaxed, a ranking gain may reflect asymmetric effort. Fix the simulation backend, charge convention, stiffness, peak amplitude, pixel support, pose budget, masks and nuisance priors. Fit acquisition settings only on the calibration controls. Compare shared poses first and independent refits second.

Predeclare two endpoints. The physical endpoint is the within-compound change in held-out NCC and residual structure. The identification endpoint is the change in true-graph rank and its lead over the strongest plausible alternative. Track layer-edge hits, area retained, fitted shifts, charge sensitivity and individual failures. Improvement in correlation alone can occur for every graph. Keep the simpler baseline until correct graphs separate more reliably on new compounds.

### 3. Treat side-group identification as a local inverse problem

Use the computational astronomy workflow of fitting a dominant source and testing residuals, while accounting for nonlinear probe relaxation.

1. Estimate core pose, height uncertainty and gain/offset on a mask excluding all plausible attachment regions. Apply the same transforms and support to every competing group.
2. Simulate a bare-core hypothesis B and each full substituted graph G at matched settings. Form `Robs = Δfobs − (a B + b)` and `Rmodel = a (G − B)`. Fit a and b outside the test region. Simulate G in full because the CO response is nonlinear. The difference is a counterfactual contrast, not an isolated force contribution.
3. Derive per-height signed contrast, integrated intensity, edge width, centroid displacement and height derivatives with masks. Use physical distances only where spacing is known. Compare closest-only, ordered stack, shuffled stack and mask-only controls. Perturb center, azimuth, tip, relative Z and missing layers.
4. Prioritize Et versus Me, OH versus NH₂, COOH versus bare H, SCH₃ versus SH, CHF₂ versus CF₃ and SO₂CH₃ versus SO₃H. Cross them with recessed/protruding poses, spectator groups, same-formula swaps and matched negative examples. Reserve fresh cores and keep the query anchor independent of the true substituent.
5. Average over plausible rotamers, adsorption sites and tip settings with prespecified normalized weights. A maximum over more conformers gives flexible candidates extra chances. Report sensitivity to the weights and flag inconsistent scans that suggest dynamics or probe changes.
6. Only after these controls, compare a Siamese local encoder against the physical residual baseline. Train on matched pairs with hard same-core negatives. Test both oracle sites and sites inferred from images. Report the loss caused by localization separately.

### 4. Integrate chemistry and confidence

Generate graph candidates from plausible aromatic cores, attachment sites, valence, aromaticity, known elements and any defensible sample-specific mass or formula constraints. Preserve ambiguity in protonation, missing H, radicals and conformers. Remove symmetry-equivalent duplicates with atom mapping. A population-level elemental inventory is a prior for a single molecule unless there is compound-specific evidence. Record any excluded candidate and the rule that removed it.

For a proposed statistical model, let θ contain pose, height, tip, conformer and background. Estimate spatial covariance from masked backgrounds and repeated controls, including scan-line structure and inter-height dependence. A computationally tractable first approximation is a regularized noise power spectrum with a variance floor. Check whitened residual autocorrelation on held-out pixels. Compare an explicit likelihood marginalized over θ against NCC. Do not exponentiate arbitrary NCC or CNN scores and call the result a posterior. Current and Δf are correlated, so a separate current channel needs independently calibrated incremental value.

For each release report graph top 1/top 5 and reciprocal rank, scaffold recovery, site localization error in Å, group macro recall and confusion matrix, same-formula pair success and results by height and tip. Include candidate coverage before filtering. Evaluate removal of the exact graph, a whole scaffold and genuinely absent chemistry. Report coverage (accepted/all), selective error (wrong/accepted), missing-answer acceptance and risk–coverage curves. Calibrate probabilities on independent experimental compounds only when sample size permits. Use reliability plots, Brier score and log loss. Resample independent compounds with paired method comparisons, preserving repeated scans within a compound. With two control species report individual outcomes.

### 5. Deliver a reproducible inference record

A usable prediction should contain ranked SDF or MOL structures, canonical SMILES, explicit atomic identities and bonds, mapped alternatives at each site, measured/simulated/residual images on common axes, per-scan transforms and nuisances, quality flags, coverage, uncertainty method and a decision with an abstention reason. Persist a versioned prediction table before labels are released. For each new component, compare it with the same locked baseline on the same inputs and publish failures alongside gains.

**Immediate milestones**

- **First session** — verify the snapshot, reproduce batch 235, inventory releases and locate the relaxation commit. Resolve missing data permissions with the project owner.
- **First benchmark** — reconcile BNL controls, register one complete known stack, reproduce H₂Pc sensitivity and run a matched real relaxation pair with decoys.
- **Next model iteration** — freeze fresh scaffold and experimental splits, evaluate localized counterfactuals and compare uncertainty under missing candidates.
- **Before claiming identification** — obtain independently labeled blind experimental results with an explicit false-accept analysis. Until then, retain field 02 and the other unknowns as ranked hypotheses.

## Paper register

The numbered review supplied by the team was a reading list. The findings and code recommendations above distinguish the original studies from the new MolGenesis tests. Full text means relevant passages were checked in an article, manuscript or preprint, sometimes in a different version from the DOI record. Abstract means the indexed abstract and publication metadata were checked. Those entries are reading leads with limited evidence. Years follow the indexed record. The experiment counts in this document come from MolGenesis files, not from these publications.

**S1** Joseph W. Frye-Jones, Martha L. Aguilera, Percy Zahl, Alan G. Marshall and Ryan P. Rodgers (2026). [Direct Molecular-scale Insight into Soluble Organic Matter from the Murchison and Aguas Zarcas Meteorites Enabled by 21T FT-ICR MS and Single-molecule HR-AFM Imaging](https://doi.org/10.3847/PSJ/ae9a8d). *The Planetary Science Journal* 7, 213. Full text, Figs. 9–10 and Appendix C.

**S2** Percy Zahl, Steven Arias and Yunlong Zhang. *From Molecular Formula to Molecular Structure: Correlative High-Resolution AFM and FT-ICR Mass Spectrometry of Petroleum and Coal Tar Pitch Fractions*. Team-provided draft, p. 4, assignment and atom-counting discussion. See the [BNL CPT sample folder](https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr). No publication status inferred.

| ID | Citation and DOI record | Evidence checked | Relevance |
|---|---|---|---|
| R01 | van der Heijden et al. (2016). [Characteristic Contrast in Δfmin Maps of Organic Molecules Using Atomic Force Microscopy](https://doi.org/10.1021/acsnano.6b03644) | Abstract | Sampled minima and adsorption geometry. Diagnostic B tests boundary effects. |
| R02 | Fan and Chelikowsky (2021). [Atomic Fingerprinting of Heteroatoms Using Noncontact Atomic Force Microscopy](https://doi.org/10.1002/smll.202102977) | [Full text](https://www.osti.gov/servlets/purl/1976402) | Sulfur, iodine and nitrogen in specific environments. See section 4. |
| R03 | Schuler et al. (2017). [Characterizing aliphatic moieties in hydrocarbons with atomic force microscopy](https://doi.org/10.1039/c6sc04698c) | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5363392/) | Aliphatic model compounds. Start with Figs. 3–5. |
| R04 | Ellner, Pou and Pérez (2019). [Molecular Identification, Bond Order Discrimination, and Apparent Intermolecular Features in Atomic Force Microscopy Studied with a Charge Density Based Method](https://doi.org/10.1021/acsnano.8b08209) | Abstract | Charge density, bonding environment and limits of atom recognition. |
| R05 | van der Lit et al. (2016). [Submolecular Resolution Imaging of Molecules by Atomic Force Microscopy: The Influence of the Electrostatic Force](https://doi.org/10.1103/physrevlett.116.096102) | Abstract | Polar-group contrast inversion under changed tip charge. |
| R06 | Ellner et al. (2016). [The Electric Field of CO Tips and Its Relevance for Atomic Force Microscopy](https://doi.org/10.1021/acs.nanolett.5b05251) | Abstract | Distance-dependent field of the CO termination. |
| R07 | Moll et al. (2014). [Image Distortions of a Partially Fluorinated Hydrocarbon Molecule in Atomic Force Microscopy with Carbon Monoxide Terminated Tips](https://doi.org/10.1021/nl502113z) | Abstract | Apparent geometry of partially fluorinated molecules. |
| R08 | Manikandan, Nicolini and Hapala (2026). [How To Make Good AFM Tip Terminations?](https://doi.org/10.48550/arxiv.2612.13363) | [Full text](https://arxiv.org/pdf/2612.13363) | Alternative terminations, preprint. Future instrumentation. |
| R09 | Xin et al. (2016). [Exploring Molecules beyond CO as Tip Functionalizations in High-Resolution Noncontact Atomic Force Microscopy: A First Principles Approach](https://doi.org/10.1021/acsomega.6b00168) | Abstract | Probe design beyond CO. Optional measurement study. |
| R10 | Alldritt et al. (2020). [Automated structure discovery in atomic force microscopy](https://doi.org/10.1126/sciadv.aay6913) | [Full text](https://arxiv.org/pdf/1905.10204) | Camphor tilt and methyl rotations, supplement S3. Height processing in the network methods. |
| R11 | Järvi et al. (2021). [Integrating Bayesian Inference with Scanning Probe Experiments for Robust Identification of Surface Adsorbate Configurations](https://doi.org/10.1002/adfm.202010853) | [Full text](https://arxiv.org/pdf/2104.05302) | Adsorption-energy search and comparison on Cu(111). See conclusion. |
| R12 | Dunn, Young and Jarvis (2026). [Force-isosurface simulations probe the limits of high-resolution AFM on three-dimensional molecules](https://doi.org/10.1088/1361-648x/aeadfe) | [Full text](https://arxiv.org/pdf/2607.07363) | Constant-force simulations. Keep force contours distinct from sampled Δf minima. |
| R13 | Krenz et al. (2026). [Density-Based Simulation of Constant-Current Atomic Force Microscopy Enables Quantitative Non-Planar Molecular Imaging](https://doi.org/10.1021/acsnano.6c07202) | Abstract | Coupled constant-current imaging. Check the feedback mode. |
| R14 | Martin-Jimenez et al. (2019). [Bond-Level Imaging of the 3D Conformation of Adsorbed Organic Molecules Using Atomic Force Microscopy with Simultaneous Tunneling Feedback](https://doi.org/10.1103/physrevlett.122.196101) | Abstract | Experimental simultaneous tunnelling feedback. |
| R15 | Albrecht et al. (2016). [Direct Identification and Determination of Conformational Response in Adsorbed Individual Nonplanar Molecular Species Using Noncontact Atomic Force Microscopy](https://doi.org/10.1021/acs.nanolett.6b03769) | Abstract | Nonplanar conformations on Cu(111). |
| R16 | Moreno et al. (2015). [Imaging Three-Dimensional Surface Objects with Submolecular Resolution by Atomic Force Microscopy](https://doi.org/10.1021/nl504182w) | Abstract | Additional acquisition strategies for 3D objects. |
| R17 | Oinonen et al. (2024). [Advancing scanning probe microscopy simulations: A decade of development in probe-particle models](https://doi.org/10.1016/j.cpc.2024.109341) | [Full text](https://arxiv.org/abs/2401.14564) | Simulation fidelity. Read Fig. 2 and the formic acid and fluorinated examples. |
| R18 | Hapala et al. (2014). [Mechanism of high-resolution STM/AFM imaging with functionalized tips](https://doi.org/10.1103/physrevb.90.085421) | [Full text](https://arxiv.org/abs/1406.3562) | Probe relaxation. Read Fig. 5 and the conclusions. |
| R19 | Gross et al. (2009). [The Chemical Structure of a Molecule Resolved by Atomic Force Microscopy](https://doi.org/10.1126/science.1176210) | Abstract | Foundational pentacene resolution experiment. |
| R20 | Gross et al. (2012). [Bond-Order Discrimination by Atomic Force Microscopy](https://doi.org/10.1126/science.1225621) | Abstract | Bond-order contrast and CO bending. |
| R21 | Carracedo-Cosme and Pérez (2024). [Atomic force microscopy simulations for CO-functionalized tips with deep learning](https://doi.org/10.1088/2632-2153/ad3ee6) | [Full text](https://arxiv.org/pdf/2212.13809) | 2D surrogate limitations for corrugated geometries. See conclusions. |
| R22 | Carracedo-Cosme et al. (2022). [QUAM-AFM: A Free Database for Molecular Identification by Atomic Force Microscopy](https://doi.org/10.1021/acs.jcim.1c01323) | [Full text](https://idus.us.es/bitstream/11441/157667/1/JCIM_romero-mu%c3%b1iz_2022_quam.pdf) | External simulation source. Check parameter grid and chemical overlap. |
| R23 | González Lastre et al. (2024). [Molecular identification via molecular fingerprint extraction from atomic force microscopy images](https://doi.org/10.1186/s13321-024-00921-1) | [Full text](https://arxiv.org/pdf/2405.04321) | Fingerprint search and formula reranking. Inspect the experimental examples and supplement S8. |
| R24 | Carracedo-Cosme and Pérez (2024). [Molecular identification with atomic force microscopy and conditional generative adversarial networks](https://doi.org/10.1038/s41524-023-01179-1) | [Full text](https://arxiv.org/pdf/2205.00447) | Generative structure depiction. Exploratory alternative only. |
| R25 | Carracedo-Cosme et al. (2023). [Molecular Identification from AFM Images Using the IUPAC Nomenclature and Attribute Multimodal Recurrent Neural Networks](https://doi.org/10.1021/acsami.3c01550) | [Full text](https://arxiv.org/pdf/2205.00449) | Attribute and name prediction. Secondary representation. |
| R26 | Carracedo-Cosme, Romero-Muñiz and Pérez (2021). [A Deep Learning Approach for Molecular Classification Based on AFM Images](https://doi.org/10.3390/nano11071658) | [Full text](https://www.mdpi.com/2079-4991/11/7/1658/pdf?version=1624531468) | Classification, overfitting and adaptation baseline. |
| R27 | Huang et al. (2026). [Improving atomic force microscopy structure discovery via style-translation](https://doi.org/10.1038/s41524-026-02243-2) | [Full text](https://arxiv.org/pdf/2509.02240) | Unpaired style transfer. Read the Au(111) water example and conclusions. |
| R28 | Kurki, Oinonen and Foster (2024). [Automated Structure Discovery for Scanning Tunneling Microscopy](https://doi.org/10.1021/acsnano.3c12654) | [Full text](https://arxiv.org/pdf/2312.08854) | STM-specific synthesis and inversion. Separate modality. |
| R29 | Cui et al. (2026). [TERS-ABNet: deep learning for single-molecule reconstruction with atomic precision from TERS mapping](https://doi.org/10.1093/nsr/nwag660) | [Full text](https://arxiv.org/pdf/2603.21579) | TERS graph reconstruction. Different measurement, outside the AFM baseline. |

## Sources

These are project and further-reading links. The dissertation and background links below are not evidence for the numerical conclusions.

- [Team GitHub repository](https://github.com/Molgenesis/molgenesis-hackathon) and [release inventory](https://github.com/Molgenesis/molgenesis-hackathon/releases). Access depends on team permissions.
- [BNL challenge share](https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr) and [earlier experimental share](https://bnlbox.sdcc.bnl.gov/index.php/s/65E5Nb2piPP695Q). Record retrieval date and hashes because folder contents can change.
- [Frye-Jones et al., The Planetary Science Journal 7, 213 (2026)](https://doi.org/10.3847/PSJ/ae9a8d). Treat proposed motifs and unresolved R groups in Figures 9–10 as hypotheses. Experimental guidance about amplitude, Z, CO motion and surface geometry comes from the team's correspondence with Percy Zahl.
- [PPAFM code and references](https://github.com/Probe-Particle/ppafm), [Gxsm4 acquisition software](https://github.com/pyzahl/Gxsm4), [Lieske dissertation](https://epub.uni-regensburg.de/77605/1/Dissertation_Lieske.pdf).
- [H₂Pc reference](https://pubchem.ncbi.nlm.nih.gov/compound/86280045) and [PTCDA reference](https://pubchem.ncbi.nlm.nih.gov/compound/67191). Verify surface state independently of the molecular graph.
- [BNL background](https://www.bnl.gov/newsroom/news.php?a=123172) and challenge reading in [J. Phys. Chem. A](https://pubs.acs.org/jpcafh/article/127/29/6116/327876), [Energy & Fuels](https://pubs.acs.org/enfuem/article/31/7/6856/1461129/) and [ACS Applied Materials & Interfaces](https://pubs.acs.org/aamick/article/15/18/22692/1245292).

**Evidence boundary.** Numerical results above come from archived tables, scripts and the frozen replay unless marked team-reported. The broader dataset totals, halogen result, live GitHub branch state, present GPU access and progress of physical surface relaxations require confirmation by the relevant team members. The roadmap is proposed research.

