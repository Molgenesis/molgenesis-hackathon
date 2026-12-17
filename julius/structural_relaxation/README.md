# Structural relaxation → ppafm → score

Goal: find 3D molecular structures whose ppafm simulations best match the experimental HR-AFM Δf
stacks (highest Pearson r), and test whether **surface-relaxed** geometries (MACE-MP-0 + D3 on the
metal slab) match better than **gas-phase** geometries. The controls (PTCDA, H2Pc, TOAT, TOAT-Cl-2Br,
and 12 CPT/PP molecules with known structures) are tested against chemically plausible decoys. The
same machinery then ranks the meteorite R-group candidates and gives calibrated confidences.

```
candidates.py  ->  structures/{controls,decoys,meteorite}.csv      (SMILES, substrate, scans; committed)
relax.py       ->  outputs/relaxed/{mmff,gas,surface}/*.extxyz     (molecule-only geometries; committed)
score.py       ->  outputs/scores.csv                              (one line per scored geometry/view; committed)
score.py report -> outputs/report.md, outputs/ranking.csv
```

## Geometry arms

| arm | geometry | purpose |
|---|---|---|
| `mmff` | RDKit ETKDG + MMFF94 (UFF for radicals), gas phase | what all earlier attempts used |
| `gas` | MACE-MP-0 + D3(BJ), gas phase | isolates "better force field" from "surface" |
| `surface` | MACE-MP-0 + D3(BJ) on a relaxed 4-layer fcc(111) slab (bottom 2 fixed), Cu / Ag / Au from the scan | bending toward the surface, side-group tilts, adsorption height |

Every structure gets up to `--max-conf` (default 2) distinct conformers. Non-planar molecules are
also adsorbed on both faces (`fA`, `fB`). The surface arm records E_ads and the adsorption height,
and flags broken or formed bonds, chemisorption contacts (< 2.3 Å) and desorption.

## Structure sets (`candidates.py`)

* **controls**: the known structures (organisers' folder-index, TOAT with carbonyl bridges) on their substrate.
* **decoys** (≤ 6 per control): substituent swaps, C=O → ring O / CH2, extra CH3/OH/NH2, one radical,
  and the old all-ether TOAT. They are used to measure whether the scoring can tell the right
  structure from near misses, and to calibrate the softmax temperature.
* **meteorite**: every paper backbone × variant × R-group combination (`--extended-r` adds COOH/CHO).
  Atom-map numbers in the SMILES mark the R sites; `score.py` reports a local r around each one.

`priority` orders the queue: 0 controls, 1 F10-4 drawn, 2 decoys, 3 F10-4 variants, 4 other fields, 5 rest.

## Running (GPU laptop)

```bash
conda env create -f environment.yml && conda activate hrafm-relax
# RTX 50xx (Blackwell) needs a CUDA 12.8 build of PyTorch >= 2.7:
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"

export HRAFM_DATA=/path/to/HRAFM-exp-images     # only needed by score.py (default: ../2026-SPM-Hackaton/... next to the repo)

python candidates.py                     # already done; re-run only after changing structure lists
python relax.py --benchmark 3            # times 3 structures, prints the estimate for the whole queue
python relax.py --sets control decoy     # controls + decoys first (the gas-vs-surface test)
python relax.py --sets meteorite         # then the R-group candidates (resumable; Ctrl-C safe)
python score.py                          # simulate + score everything relaxed so far (resumable)
python score.py report
```

Overnight queue in one go (it resumes after a crash or a reboot):

```bash
nohup sh -c "python relax.py --sets control decoy && python relax.py --sets meteorite" > relax.out 2>&1 &
```

### Windows (PowerShell)

```powershell
conda env create -f environment.yml; conda activate hrafm-relax
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"

$env:HRAFM_DATA = "D:\path\to\HRAFM-exp-images"   # only needed by score.py

# keep the laptop awake on mains power (undo afterwards with e.g. 30 instead of 0)
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

python relax.py --benchmark 3
# overnight queue in a separate window; progress goes to relax.out (Get-Content relax.out -Wait -Tail 20)
Start-Process powershell -ArgumentList '-NoExit', '-Command', `
  'conda activate hrafm-relax; python relax.py --arms gas *> relax_gas.out; python relax.py --sets control decoy *> relax.out; python relax.py --sets meteorite *>> relax.out'
```

Keep the lid open, or set "When I close the lid" to "Do nothing" while plugged in, otherwise the
laptop sleeps and the run pauses. The queue skips finished files, so after a reboot, just run the
same command again.

### Recommended order

1. `python relax.py --ids PTCDA --benchmark 1`: lattice fit, slab and D3 check. PTCDA/Ag(111) should
   adsorb near the measured ≈ 2.86 Å, converge, and show no broken bonds or chemisorption contacts.
2. `python relax.py --benchmark 3` for a time estimate.
3. `python relax.py --arms gas` runs the cheap gas arm for everything. Surface runs then start from
   these geometries and always get E_ads.
4. `python relax.py --sets control decoy`, then `score.py` and `score.py report`. Check whether the
   surface arm beats gas on the controls before running the meteorite set on the surface.
5. `python relax.py --sets meteorite --max-conf 1`, then run `--max-conf 2` for the top candidates.

Useful flags:
- `relax.py --ids PTCDA TOAT` limits the run to rows whose id contains these strings.
- `--model medium-mpa-0` selects another MACE foundation model.
- `--arms surface` skips the gas arm.
- `--calc emt --device cpu` is a no-GPU smoke test. EMT only covers C/H/N/O/Cu/Ag/Au and gives unphysical organics.
- `score.py --save-sims` writes the matched simulation slices for figures.
- `--ppa 20` gives a finer ppafm force-field grid. It was noisy on the Intel iGPU but should be fine on NVIDIA.

## Scoring details (`score.py`)

- **ppafm:** OpenCL AFMulator with a CO tip, LJ plus MMFF point charges, and 0.1 Å pixels. The 54 tip heights are spaced 0.1 Å, with anchors 7.0–13.5 Å above the top metal layer. Peak-to-peak is 1.2 Å (amplitude 60 pm). The metal is not simulated.
- **Gas-phase placement:** gas geometries are placed at their surface counterpart's adsorption height (3.0 Å if there is none).
- **Experiment:** the row's scans are grouped by frame, and the largest group is used. The stack is drift-registered, resampled to 0.1 Å, plane-levelled and cropped around the molecule. Single-scan experiments (PTCDA, CPT) give one height and no CV.
- **Fit:** rotation, translation and absolute height offset `h0` are fitted jointly over all heights. A global search runs once per (experiment, parent molecule, arm, view); every other candidate uses a local search around it. `edge = True` means the optimum hit the search window.
- **Score columns:**
  - `score`: mean r over heights.
  - `cv`: 2-fold height cross-validated r.
  - `local`: r inside 3 Å disks around the mapped sites.
  - `h0`: tip-anchor height above the surface at the closest experimental frame.
- **Views:** for planar molecules the mirror image (view `Am`, the other adsorption face) is scored too. The candidate score is the best over conformers and views.
- **Report:**
  - truth rank among decoys per arm;
  - gas vs mmff vs surface r of the true structures;
  - softmax temperature fitted (NLL) on the control groups;
  - per meteorite field: top 10 with probabilities and per-R-site marginals.

## Data-size policy

Only code, structure lists, molecule-only relaxed geometries (a few kB each), `lattice.json`,
`scores.csv` and the report are committed. Full slab systems, optimizer logs, relaxed slabs,
experiment caches and simulations stay local (see `.gitignore`). Everything ignored can be
regenerated.

`lib/` contains copies of attempt2/attempt3 helpers (`spm_loader`, `stack_builder`, `groundtruth`,
`backbones`) so this folder is self-contained.
