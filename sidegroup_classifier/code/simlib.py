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
