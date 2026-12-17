# Resolve3D / field 02
Open field02.html offline. Recompute from the supplied simulations with python resolve3d.py in this directory (numpy scipy pillow). See CORE_README.md and AI_README.md for earlier stages. Raw NetCDF files are separate.

Optional native rebuild on Linux with packages in probes/versions.txt. In a separate copy with a fresh probes directory, run python simulate3d.py then python resolve3d.py. Existing .npy files are reused.

The starting models are RDKit UFF candidates from ResolveCore. Site 4 denotes a zero-based core index. H means unsubstituted. For each of five other groups rotate the bond from the ring to its first atom by ±45 degrees from the starting geometry and constrain the torsion within one degree during UFF minimization with 22 core carbons fixed. Check energies in probes/manifest.json in kcal/mol within each species. These are geometry stress tests, including high-energy poses, with no Boltzmann interpretation.

PPAFM uses an oxygen probe, LJ relaxation, radial stiffness 20 N/m and three neutral lateral stiffnesses. At 0.5 N/m also test ±0.05 e monopoles against Gasteiger charges. No substrate, screening, CO multipoles or DFT. Arrays are indexed by setting (see resolve3d.py), amplitude 50/60/70 pm, height index 0–4 at 0.4 Å increments, y, x. Absolute clearance is unknown.

Project core coordinates by orthogonal least squares. Fit bare H outside four 2.6 Å disks, one shared angle modulo 180 degrees per setting, then translation and height per scan. Positions 0–3 correspond to original, x, y and both reflections. Each tests one substitution independently. All models share the fit. Use local Pearson correlation of smoothed Δf on valid pixels only. Smoothing mixes adjacent regions. Scores are equally averaged over geometries, scans and settings. Paired resampling keeps fits fixed. This is exploratory, without independent structural labels. Check grid boundaries and use known substituted controls before chemical assignment.
