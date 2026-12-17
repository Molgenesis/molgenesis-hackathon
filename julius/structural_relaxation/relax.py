"""Relax every structure in structures/*.csv in three geometry arms (resumable queue).

Arms (same starting conformer and orientation for all three):
  mmff      RDKit ETKDG + MMFF94, gas phase (the geometry used so far; no ML potential)
  gas       MACE-MP-0 + D3(BJ) dispersion, gas phase
  surface   MACE-MP-0 + D3(BJ) on a relaxed fcc(111) slab of the field's substrate

    python relax.py --benchmark 3                    # time a few structures, estimate the full queue
    python relax.py                                  # full queue, ordered by 'priority'
    python relax.py --sets control decoy --max-conf 2
    python relax.py --calc emt --device cpu --limit 1   # smoke test without MACE (EMT: C,H,N,O,Cu,Ag,Au only)
    python relax.py summarize                        # rebuild outputs/relaxed/summary.csv from the files

Output (one file per relaxation, written as soon as it finishes; existing files are skipped):
  outputs/relaxed/<arm>/<struct>__c<k>[__f<face>].extxyz   molecule only, z = height above the top
        metal layer (gas arms: aromatic plane placed at the surface arm's adsorption height if known,
        else Z_PLANE). Per-atom arrays: q_mmff (MMFF partial charges, for ppafm), site (atom-map number
        of sites of interest, 0 = none). info: energies, adsorption height, checks.
  outputs/full/<struct>__c<k>__f<face>.extxyz   molecule + slab (git-ignored)
  outputs/slabs/, outputs/lattice.json          relaxed clean slabs and fitted lattice constants
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RDLogger.DisableLog("rdApp.*")

METAL = {"Cu111": "Cu", "Ag111": "Ag", "Au111": "Au"}
A_EXP = {"Cu": 3.615, "Ag": 4.086, "Au": 4.078}        # starting guesses; refitted with the calculator
Z_PLANE = 3.0          # initial height of the molecular plane above the top metal layer (A)
Z_MIN_ATOM = 2.0       # no atom starts closer than this to the top layer
MARGIN = 5.0           # A of metal around the molecule's footprint (>= 10 A between periodic images)
LAYERS = 4             # slab layers, bottom FIXED_LAYERS fixed
FIXED_LAYERS = 2


# ------------------------------------------------------------------ calculator

def make_calc(kind: str, device: str, model: str, dtype: str, dispersion: bool):
    if kind == "emt":
        from ase.calculators.emt import EMT
        return EMT()
    from mace.calculators import mace_mp
    return mace_mp(model=model, device=device, default_dtype=dtype, dispersion=dispersion, damping="bj",
                   dispersion_xc="pbe")


# ------------------------------------------------------------------ structures

def read_rows(sets, ids=None):
    rows = []
    for name in ("controls.csv", "decoys.csv", "meteorite.csv"):
        p = HERE / "structures" / name
        if p.exists():
            rows += list(csv.DictReader(open(p, encoding="utf-8")))
    rows = [r for r in rows if r["set"] in sets and (not ids or any(i in r["id"] for i in ids))]
    # unique structures, keep the most urgent priority
    by = {}
    for r in rows:
        k = r["struct"]
        if k not in by or int(r["priority"]) < int(by[k]["priority"]):
            by[k] = r
    return sorted(by.values(), key=lambda r: (int(r["priority"]), r["struct"]))


def mol_from_smiles(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"bad SMILES {smi}")
    site = {a.GetIdx(): a.GetAtomMapNum() for a in m.GetAtoms() if a.GetAtomMapNum()}
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    mh = Chem.AddHs(m)
    sites = np.zeros(mh.GetNumAtoms(), int)
    for i, k in site.items():
        sites[i] = k                       # AddHs keeps heavy-atom indices
    return mh, sites


def conformers(mh, k_max: int, seed: int = 7, rms_cut: float = 0.3):
    """Up to k_max distinct low-energy conformers: [(conf_id, energy kcal/mol)], lowest first."""
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    cids = list(AllChem.EmbedMultipleConfs(mh, max(8, 4 * k_max), ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, max(8, 4 * k_max), ps))
    if AllChem.MMFFHasAllMoleculeParams(mh):
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
        ff = "mmff"
    else:                                   # radicals / exotic atoms: UFF
        res = AllChem.UFFOptimizeMoleculeConfs(mh, maxIters=2000)
        ff = "uff"
    order = sorted(range(len(cids)), key=lambda i: res[i][1])
    heavy = Chem.RemoveHs(mh)
    keep = []
    for i in order:
        cid = cids[i]
        ok = True
        for cj, _ in keep:
            try:
                rms = rdMolAlign.GetBestRMS(heavy, heavy, cj, cid, maxMatches=200)
            except Exception:
                rms = rdMolAlign.AlignMol(heavy, heavy, cid, cj)
            if rms < rms_cut:
                ok = False
                break
        if ok:
            keep.append((cid, float(res[i][1])))
        if len(keep) >= k_max:
            break
    return keep, ff


def charges(mh):
    if AllChem.MMFFHasAllMoleculeParams(mh):
        props = AllChem.MMFFGetMoleculeProperties(mh)
        return np.array([props.GetMMFFPartialCharge(i) for i in range(mh.GetNumAtoms())])
    AllChem.ComputeGasteigerCharges(mh)
    q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in mh.GetAtoms()])
    return np.nan_to_num(q)


def orient(xyz, Z, mh):
    """Molecular plane (aromatic atoms, else heavy atoms) -> z = 0, long axis -> x, centred in xy."""
    arom = [a.GetIdx() for a in mh.GetAtoms() if a.GetIsAromatic()]
    sel = arom if len(arom) >= 6 else [i for i in range(len(Z)) if Z[i] > 1]
    c = xyz[sel].mean(0)
    _, _, vt = np.linalg.svd(xyz[sel] - c)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    out = (xyz - c) @ vt.T
    out[:, :2] -= out[:, :2].mean(0)
    return out


def faces(xyz, Z, planar_tol=0.35):
    """'A' (as oriented) and 'B' (flipped: rotated 180 deg about x) unless the molecule is planar."""
    planar = bool(np.abs(xyz[:, 2]).max() < planar_tol)
    flipped = xyz.copy()
    flipped[:, 1:] *= -1
    return planar, ([("A", xyz)] if planar else [("A", xyz), ("B", flipped)])


# ------------------------------------------------------------------ slab

def fit_lattice(metal, calc):
    """Equilibrium fcc lattice constant for this calculator (parabola fit), cached in outputs/lattice.json."""
    from ase.build import bulk
    cache = OUT / "lattice.json"
    data = json.loads(cache.read_text()) if cache.exists() else {}
    key = f"{metal}|{calc_tag(calc)}"
    if key in data:
        return data[key]
    a0 = A_EXP[metal]
    xs = a0 * np.linspace(0.97, 1.03, 7)
    es = []
    for a in xs:
        at = bulk(metal, "fcc", a=a, cubic=True)
        at.calc = calc
        es.append(at.get_potential_energy())
    p = np.polyfit(xs, es, 2)
    a = float(-p[1] / (2 * p[0])) if p[0] > 0 else a0
    data[key] = a
    OUT.mkdir(exist_ok=True)
    cache.write_text(json.dumps(data, indent=1))
    print(f"  lattice {metal}: a = {a:.4f} A (exp {a0})", flush=True)
    return a


def calc_tag(calc):
    return getattr(calc, "_tag", type(calc).__name__)


def slab_for(metal, a, extent_xy, calc, fmax, steps):
    """Relaxed clean fcc(111) slab that leaves MARGIN around the molecule footprint (cached)."""
    from ase.build import fcc111
    from ase.constraints import FixAtoms
    from ase.io import read, write
    d = a / math.sqrt(2)                                   # nearest-neighbour distance
    nx = int(math.ceil((extent_xy[0] + 2 * MARGIN) / d))
    ny = int(math.ceil((extent_xy[1] + 2 * MARGIN) / (d * math.sqrt(3) / 2)))
    ny += ny % 2                                           # orthogonal cell needs even ny
    path = OUT / "slabs" / f"{metal}_{nx}x{ny}x{LAYERS}_{calc_tag(calc)}.extxyz"
    if path.exists():
        s = read(path)
        e = float(s.info["e_slab"])
    else:
        s = fcc111(metal, size=(nx, ny, LAYERS), a=a, vacuum=10.0, orthogonal=True)
        s.set_pbc((True, True, False))
        tags = s.get_tags()                               # 1 = top layer ... LAYERS = bottom
        s.set_constraint(FixAtoms(mask=tags > LAYERS - FIXED_LAYERS))
        s.calc = calc
        converged = optimize(s, fmax, steps)
        e = float(s.get_potential_energy())
        s.info.update(e_slab=e, slab_converged=converged)
        s.calc = None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        write(tmp, s, format="extxyz")
        tmp.replace(path)
    s.set_constraint()
    from ase.constraints import FixAtoms as _F
    s.set_constraint(_F(mask=s.get_tags() > LAYERS - FIXED_LAYERS))
    return s, e


def optimize(atoms, fmax, steps, logfile=None):
    from ase.optimize import FIRE, LBFGS
    try:
        opt = LBFGS(atoms, logfile=logfile, maxstep=0.1)
        ok = opt.run(fmax=fmax, steps=steps)
        if not ok:
            opt = FIRE(atoms, logfile=logfile)
            ok = opt.run(fmax=fmax, steps=steps // 2)
    except Exception:
        opt = FIRE(atoms, logfile=logfile)
        ok = opt.run(fmax=fmax, steps=steps)
    return bool(ok)


# ------------------------------------------------------------------ checks

COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 16: 1.05, 17: 1.02, 35: 1.20, 29: 1.32, 47: 1.45, 79: 1.36}


def bond_changes(mh, xyz):
    """(broken, formed) covalent bonds relative to the RDKit graph (distance criterion 1.25 x radii)."""
    Z = [a.GetAtomicNum() for a in mh.GetAtoms()]
    ref = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mh.GetBonds()}
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    now = set()
    n = len(Z)
    for i in range(n):
        for j in range(i + 1, n):
            if d[i, j] < 1.25 * (COV.get(Z[i], 0.8) + COV.get(Z[j], 0.8)):
                now.add((i, j))
    return len(ref - now), len(now - ref)


def surface_checks(mol_xyz, Z, metal_xyz, z_top):
    heavy = Z > 1
    dmin = np.linalg.norm(mol_xyz[:, None] - metal_xyz[None], axis=-1).min(1)
    return dict(
        ads_height=float(np.mean(mol_xyz[heavy, 2]) - z_top),
        min_heavy_metal=float(dmin[heavy].min()),
        n_chem_contacts=int(np.sum(dmin[heavy] < 2.3)),
        desorbed=bool(dmin[heavy].min() > 4.5),
    )


# ------------------------------------------------------------------ main relaxation

def out_path(arm, name):
    return OUT / "relaxed" / arm / f"{name}.extxyz"


def save_mol(arm, name, xyz, Z, q, sites, info):
    from ase import Atoms
    from ase.io import write
    at = Atoms(numbers=Z, positions=xyz)
    at.set_array("q_mmff", np.asarray(q, float))
    at.set_array("site", np.asarray(sites, int))
    at.info.update({k: v for k, v in info.items() if v is not None})
    p = out_path(arm, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    write(tmp, at, format="extxyz")
    tmp.replace(p)                                   # atomic: no half-written files after a crash


def relax_structure(row, calc, args, e_gas_cache):
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.io import write
    mh, sites = mol_from_smiles(row["smiles"])
    Z = np.array([a.GetAtomicNum() for a in mh.GetAtoms()])
    q = charges(mh)
    confs, ff = conformers(mh, args.max_conf)
    metal = METAL[row["substrate"]]
    base = dict(struct=row["struct"], smiles=row["smiles"], substrate=row["substrate"], set=row["set"],
                calc=args.calc if args.calc == "emt" else f"mace-{args.model}{'+d3' if not args.no_d3 else ''}")
    done = 0
    for k, (cid, e_ff) in enumerate(confs):
        xyz0 = orient(np.array(mh.GetConformer(cid).GetPositions()), Z, mh)
        planar, face_list = faces(xyz0, Z)
        cname = f"{row['struct']}__c{k}"
        info0 = {**base, "conf": k, "e_ff_kcal": e_ff, "ff": ff, "planar": planar}

        # --- arm 1: force-field geometry (as embedded)
        if not out_path("mmff", cname).exists():
            save_mol("mmff", cname, xyz0 + [0, 0, Z_PLANE], Z, q, sites, {**info0, "arm": "mmff"})

        # --- arm 2: MACE gas phase
        e_gas = None
        if "gas" in args.arms:
            p = out_path("gas", cname)
            if p.exists():
                from ase.io import read
                e_gas = float(read(p).info.get("e_total", np.nan))
            else:
                t0 = time.perf_counter()
                at = Atoms(numbers=Z, positions=xyz0)
                at.calc = calc
                conv = optimize(at, args.fmax_gas, args.steps)
                e_gas = float(at.get_potential_energy())
                xyz = orient(at.get_positions(), Z, mh)
                br, fo = bond_changes(mh, xyz)
                save_mol("gas", cname, xyz + [0, 0, Z_PLANE], Z, q, sites,
                         {**info0, "arm": "gas", "e_total": e_gas, "converged": conv, "bonds_broken": br,
                          "bonds_formed": fo, "seconds": round(time.perf_counter() - t0, 1)})
                done += 1
            e_gas_cache[cname] = e_gas

        # --- arm 3: on the surface, each adsorption face
        if "surface" not in args.arms:
            continue
        for face, xyzf in face_list:
            name = f"{cname}__f{face}"
            if out_path("surface", name).exists():
                continue
            t0 = time.perf_counter()
            extent = np.ptp(xyzf[:, :2], axis=0)
            a = fit_lattice(metal, calc)
            slab, e_slab = slab_for(metal, a, extent, calc, args.fmax, args.steps)
            z_top = float(slab.positions[slab.get_tags() == 1, 2].mean())
            cell_c = slab.cell[:2, :2].sum(0) / 2              # centre of the (orthogonal) cell in xy
            pos = xyzf.copy()
            pos[:, :2] += cell_c
            pos[:, 2] += z_top + Z_PLANE
            lift = (z_top + Z_MIN_ATOM) - pos[:, 2].min()
            if lift > 0:
                pos[:, 2] += lift
            mol = Atoms(numbers=Z, positions=pos)
            system = slab.copy() + mol
            system.set_pbc((True, True, False))
            system.cell[2, 2] = pos[:, 2].max() + 15.0
            n_slab = len(slab)
            system.set_constraint(FixAtoms(mask=np.r_[slab.get_tags() > LAYERS - FIXED_LAYERS, np.zeros(len(Z), bool)]))
            system.calc = calc
            traj = OUT / "traj" / f"{name}.log"
            traj.parent.mkdir(parents=True, exist_ok=True)
            conv = optimize(system, args.fmax, args.steps, logfile=str(traj))
            e_tot = float(system.get_potential_energy())
            mol_xyz = system.positions[n_slab:]
            metal_xyz = system.positions[:n_slab]
            z_top_now = float(metal_xyz[slab.get_tags() == 1, 2].mean())
            chk = surface_checks(mol_xyz, Z, metal_xyz, z_top_now)
            br, fo = bond_changes(mh, mol_xyz)
            e_ads = e_tot - e_slab - e_gas if e_gas is not None and np.isfinite(e_gas) else None
            rel = mol_xyz - [*cell_c, z_top_now]
            info = {**info0, "arm": "surface", "face": face, "e_total": e_tot, "e_slab": e_slab, "e_ads": e_ads,
                    "converged": conv, "bonds_broken": br, "bonds_formed": fo, "lattice": a,
                    "slab": f"{metal}{len(slab)}", "seconds": round(time.perf_counter() - t0, 1), **chk}
            save_mol("surface", name, rel, Z, q, sites, info)
            full = OUT / "full" / f"{name}.extxyz"
            full.parent.mkdir(parents=True, exist_ok=True)
            system.calc = None
            write(full, system, format="extxyz")
            done += 1
            print(f"    {name}: ads {chk['ads_height']:.2f} A, E_ads "
                  f"{'n/a' if e_ads is None else f'{e_ads:.2f} eV'}, {'conv' if conv else 'NOT CONVERGED'}, "
                  f"broken {br} formed {fo}{' DESORBED' if chk['desorbed'] else ''}, {info['seconds']} s", flush=True)
    return done


def summarize():
    from ase.io import read
    rows = []
    for arm in ("mmff", "gas", "surface"):
        for p in sorted((OUT / "relaxed" / arm).glob("*.extxyz")):
            at = read(p)
            rows.append({"file": f"{arm}/{p.name}", **{k: v for k, v in at.info.items()}})
    if not rows:
        print("nothing relaxed yet")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "relaxed" / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'relaxed' / 'summary.csv'} ({len(rows)} relaxations)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "summarize"])
    ap.add_argument("--sets", nargs="+", default=["control", "decoy", "meteorite"])
    ap.add_argument("--ids", nargs="*", help="only rows whose id contains one of these strings")
    ap.add_argument("--arms", nargs="+", default=["gas", "surface"], choices=["gas", "surface"],
                    help="ML arms to run (the mmff arm is always written)")
    ap.add_argument("--max-conf", type=int, default=2, help="conformers per structure")
    ap.add_argument("--calc", default="mace", choices=["mace", "emt"])
    ap.add_argument("--model", default="medium", help="mace_mp model name (e.g. medium, medium-mpa-0)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--no-d3", action="store_true", help="disable D3 dispersion (not recommended)")
    ap.add_argument("--fmax", type=float, default=0.05, help="eV/A, surface relaxations")
    ap.add_argument("--fmax-gas", type=float, default=0.03, help="eV/A, gas-phase relaxations")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many structures")
    ap.add_argument("--benchmark", type=int, default=None, metavar="N",
                    help="relax N structures, then estimate the time for the whole queue")
    args = ap.parse_args()
    if args.command == "summarize":
        summarize()
        return

    rows = read_rows(args.sets, args.ids)
    calc = make_calc(args.calc, args.device, args.model, args.dtype, not args.no_d3)
    calc._tag = "emt" if args.calc == "emt" else f"mace-{args.model}-{'d3' if not args.no_d3 else 'nod3'}"
    n = args.benchmark or args.limit or len(rows)
    print(f"{len(rows)} unique structures queued; running {min(n, len(rows))}", flush=True)
    t_all, n_done, e_gas = time.perf_counter(), 0, {}
    log = OUT / "relax_failures.txt"
    for i, row in enumerate(rows[:n]):
        t0 = time.perf_counter()
        print(f"[{i + 1}/{len(rows)}] {row['struct']} ({row['set']}, {row['substrate']}, prio {row['priority']})", flush=True)
        try:
            n_done += relax_structure(row, calc, args, e_gas)
        except Exception as e:                 # never let one structure kill the overnight queue
            OUT.mkdir(exist_ok=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"{row['struct']}\t{type(e).__name__}: {e}\n{traceback.format_exc()}\n")
            print(f"    FAILED: {type(e).__name__}: {e} (see {log.name})", flush=True)
        print(f"    {time.perf_counter() - t0:.0f} s", flush=True)
    dt = time.perf_counter() - t_all
    if args.benchmark:
        per = dt / max(1, min(n, len(rows)))
        print(f"\nbenchmark: {per:.0f} s per structure (all conformers/faces/arms) -> "
              f"~{per * len(rows) / 3600:.1f} h for all {len(rows)} structures "
              f"(first structures include one-off lattice/slab relaxations)")
    summarize()


if __name__ == "__main__":
    main()
