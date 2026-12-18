"""Shared helpers: Julius's simulation and scoring code driven without ase/pandas, on this laptop (ppafm on Apple OpenCL).

    import simlib as L            # after sys.argv = [prog, JULIUS_DIR, ...]
    e = L.entry("gas/PTCDA__6014f017__c0.extxyz"); sim = L.simulate_entry(e, view, win)
"""
import csv, os, shlex, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pyfirst"))                             # private ppafm copy with compiled libraries
sys.path.append(str(HERE.parent / "pydeps"))                                # pyopencl, scikit-image
def setup(julius):
    global JUL, SR, S
    JUL = Path(julius).resolve(); SR = JUL / "structural_relaxation"
    sys.path[:0] = [str(JUL / "side_group_classifier"), str(SR), str(SR / "lib")]
    os.environ.setdefault("PYOPENCL_CTX", "0"); os.environ.setdefault("PYOPENCL_NO_CACHE", "1")
    import score as S_; S = S_; return S
def read_extxyz(p):
    from rdkit import Chem
    L = open(p, encoding="utf-8").read().splitlines(); n = int(L[0]); info = {}
    for tok in shlex.split(L[1]):
        if "=" in tok:
            k, v = tok.split("=", 1); info[k] = True if v == "T" else False if v == "F" else v
            try: info[k] = float(v)
            except ValueError: pass
    rows = [l.split() for l in L[2:2 + n]]; pt = Chem.GetPeriodicTable()
    props = info.get("Properties", ""); cols = props.split(":"); names = cols[0::3]; widths = [int(w) for w in cols[2::3]]; off = {}; c = 0
    for nm, w in zip(names, widths): off[nm] = (c, w); c += w
    get = lambda nm, default: np.array([[float(v) for v in r[off[nm][0]:off[nm][0] + off[nm][1]]] for r in rows]).squeeze() if nm in off else default
    Z = np.array([pt.GetAtomicNumber(r[0]) for r in rows])
    return info, Z, get("pos", None), get("q_mmff", np.zeros(n)), get("site", np.zeros(n)).astype(int)
def entry(file):
    p = SR / "outputs" / "relaxed" / file; info, Z, xyz, q, site = read_extxyz(p); parts = p.stem.split("__"); arm = file.split("/")[0]
    face = parts[3][1:] if len(parts) > 3 else "A"; ads = None
    if arm != "surface":
        for f in (face, "A"):
            qf = SR / "outputs" / "relaxed" / "surface" / f"{'__'.join(parts[:3])}__f{f}.extxyz"
            if qf.exists(): ads = read_extxyz(qf)[0].get("ads_height"); break
    return dict(arm=arm, file=file, face=face, conf=int(parts[2][1:]), info=info, Z=Z, xyz=xyz, q=q, site=site, ads_ref=ads)
def structure_rows():
    out = {}
    for name in ("controls.csv", "decoys.csv", "meteorite.csv", "resolvefusion.csv"):
        f = SR / "structures" / name
        if f.exists(): out.update({r["id"]: r for r in csv.DictReader(open(f, encoding="utf-8"))})
    return out
_sims = {}
def simulate(xyz, Z, q, win, ppa=10, cache=None):
    """Blurred simulated stack (z closest first, y, x) on the win x win window at 0.1 A, as score.py uses it."""
    if cache and os.path.exists(cache): return np.load(cache)["sim"].astype(np.float32)
    raw = S.simulate(xyz, Z, q, win, ppa); sim = np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in raw])
    if cache: os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez_compressed(cache, sim=sim.astype(np.float16))
    return sim

# ----------------------------------------------------------------- candidate groups built in place (swap_test.py, meteorite_swap.py)
_T = np.deg2rad
def _ch3(phi0): return [(6, (1.51, 0, 0), 0.14)] + [(1, (1.51 + 1.09 * np.cos(_T(70.5)), 1.09 * np.sin(_T(70.5)) * np.cos(_T(p)), 1.09 * np.sin(_T(70.5)) * np.sin(_T(p))), 0.0) for p in (phi0, phi0 + 120, phi0 + 240)]
def _oh(sg): return [(8, (1.36, 0, 0), -0.53), (1, (1.36 + 0.96 * np.cos(_T(71)), sg * 0.96 * np.sin(_T(71)), 0), 0.45)]
GROUPS = {  # variants of each group as (element, (along outward, in-plane sideways, out of plane) in A, charge); MMFF94-like charges
    "H": [[(1, (1.09, 0, 0), 0.15)]],
    "CH3": [_ch3(90), _ch3(270)],                                           # one hydrogen up, or one down
    "OH": [_oh(1), _oh(-1)],
    "NH2": [[(7, (1.38, 0, 0), -0.90), (1, (1.38 + 1.01 * 0.5, 1.01 * 0.866, 0), 0.40), (1, (1.38 + 1.01 * 0.5, -1.01 * 0.866, 0), 0.40)]],
}
def swap_group(mol, xyz, Z, q, i, j, name):
    """Geometries with the exocyclic group at ring atom i (first atom j) replaced by `name`: list of (xyz, Z, q), one per variant.
    The new group lies in the local plane of the ring atom, along the old bond direction; all other atoms stay where they are.
    The ring atom's charge absorbs the difference so that the total charge is unchanged."""
    sub, todo = set(), [j]
    while todo:
        k = todo.pop()
        for nb in mol.GetAtomWithIdx(k).GetNeighbors():
            if nb.GetIdx() not in sub and nb.GetIdx() not in (i, j): sub.add(nb.GetIdx()); todo.append(nb.GetIdx())
    gone = sub | {j}; keep = [k for k in range(len(Z)) if k not in gone]; pi = xyz[i]; u = xyz[j] - pi; u = u / np.linalg.norm(u)
    ring = [nb.GetIdx() for nb in mol.GetAtomWithIdx(i).GetNeighbors() if nb.GetIdx() != j][:2]; n = np.cross(xyz[ring[0]] - pi, xyz[ring[1]] - pi); n = n / np.linalg.norm(n)
    if n[2] < 0: n = -n
    w = np.cross(n, u); w = w / np.linalg.norm(w); n = np.cross(u, w); out = []
    for var in GROUPS[name]:
        gx = np.array([pi + a * u + b * w + c * n for _, (a, b, c), _ in var]); gz = np.array([z for z, _, _ in var]); gq = np.array([c for _, _, c in var])
        q2 = q[keep].copy(); q2[keep.index(i)] += q[list(gone)].sum() - gq.sum()
        out.append((np.vstack([xyz[keep], gx]), np.r_[Z[keep], gz], np.r_[q2, gq]))
    return out
