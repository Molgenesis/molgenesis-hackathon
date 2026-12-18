"""Quick randomised simulations for side-group training (30-minute sprint version).

Differences from the team's existing site dataset: tip stiffness, tip charge and oscillation amplitude are
drawn at random per molecule; tilt and azimuth are random; 1-3 random side groups per molecule including
Cl and Br; backbones with ring carbonyls are included; EVERY edge site of every molecule is cropped and
labelled (H sites too), 16 heights, in a 36x36 window so that crops can be shifted during training.
Not done here (no time): surface-aware geometry, clutter, tilted tips.
"""
import sys, pathlib, os
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "5")
from common import envfix  # noqa: F401
from common.paths import USER_SRC, DATA
sys.path.insert(0, str(USER_SRC))
import argparse, random, time, traceback
from dataclasses import replace
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from molgenesis.simulation.site_series import SiteCase, SCAFFOLD
from molgenesis.simulation.complex_batch import prepare, scan_config
from molgenesis.simulation.afm_engine import run_ppafm_scans
from common.patches import site_grid, sample
from common.quick_sim import quiet

EXTRA = {
    "anthraquinone": "O=C1c2ccccc2C(=O)c2ccccc12", "pentacenedione": "O=C1c2cc3ccccc3cc2C(=O)c2cc3ccccc3cc12",
    "tetracenedione": "O=C1c2ccccc2C(=O)c2cc3ccccc3cc12", "fluorenone": "O=C1c2ccccc2-c2ccccc12",
    "acridone": "O=C1c2ccccc2Nc2ccccc12", "xanthone": "O=C1c2ccccc2Oc2ccccc12",
    "benzanthrone": "O=C1c2ccccc2-c2cccc3cccc1c23", "anthracene": "c1ccc2cc3ccccc3cc2c1",
    "chrysene": "c1ccc2c(c1)ccc1c3ccccc3ccc21", "triphenylene": "c1ccc2c(c1)c1ccccc1c1ccccc21",
    "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c1c2c3c4c5c61", "carbazole": "c1ccc2c(c1)[nH]c1ccccc12",
}
EXCLUDE = {"TOAT", "H2Pc", "PTCDA", "biphenyl"}            # real test backbones are never simulated
GROUPS = ["CH3", "CH2CH3", "OH", "NH2", "COOH", "OCH3", "CHO", "Cl", "Br"]
POOL = {k: v for k, v in {**SCAFFOLD, **EXTRA}.items() if k not in EXCLUDE}
W, STEP, COUT = 36, 0.18, 1.35


def one(rng, index):
    core = rng.choice(sorted(POOL))
    smiles = POOL[core]
    base = Chem.MolFromSmiles(smiles)
    free = [a.GetIdx() for a in base.GetAtoms() if a.GetSymbol() == "C" and a.GetIsAromatic() and a.GetTotalNumHs() == 1]
    if len(free) < 2:
        return None
    n_sub = rng.choice([0, 1, 1, 2, 2, 3])
    chosen = rng.sample(free, min(n_sub, len(free)))
    subs = {s: rng.choice(GROUPS) for s in chosen}
    groups = tuple(subs.items()) or ((free[0], "H"),)
    klat = float(np.exp(rng.uniform(np.log(0.20), np.log(0.60))))
    amp = rng.uniform(30, 100)
    q = rng.uniform(-0.15, 0.05)
    case = SiteCase("site", core, smiles, groups, rng.randrange(1, 2**31), round(rng.uniform(0, 360), 3),
                    rng.choice((-6., -4., -2., 0., 0., 2., 4., 6.)), klat=klat, amplitude_pm=amp, panel_id=f"L{index}")
    mol, ads, meta = prepare(case)
    cfg = replace(scan_config(case), tip_charge=q)
    with quiet():
        df = run_ppafm_scans(ads, [cfg], f"lite{index}")[0]
    xyz = np.asarray(meta["coords_A"])
    origin = np.array(cfg.scan_min[:2]); pitch = cfg.scan_step[0]
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C" or not a.IsInRing():
            continue
        exo = [n for n in a.GetNeighbors() if not mol.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).IsInRing()]
        if len(exo) != 1:
            continue
        nb = exo[0]
        if nb.GetAtomicNum() == 1:
            label = "H"
        elif a.GetIdx() in subs:
            label = subs[a.GetIdx()]
        elif nb.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx()).GetBondTypeAsDouble() == 2.0:
            label = "C=O"
        else:
            continue
        ring = [n.GetIdx() for n in a.GetNeighbors() if mol.GetBondBetweenAtoms(a.GetIdx(), n.GetIdx()).IsInRing()]
        v = xyz[a.GetIdx(), :2] - xyz[ring, :2].mean(0)
        if np.linalg.norm(v) < 0.3:
            continue
        x, y = site_grid(xyz[a.GetIdx(), :2], v, width=W, step_A=STEP, center_out_A=COUT)
        stack, inside = zip(*(sample(df[k], pitch, origin, x, y) for k in range(df.shape[0])))
        if inside[0].mean() < 0.9:
            continue
        out.append((np.stack(stack).astype(np.float16), label, a.GetIdx()))
    return core, out, dict(klat=klat, amp=amp, q=q, tilt=case.tilt, n_sub=len(subs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--max", type=int, default=10**9)
    a = ap.parse_args()
    rng = random.Random(1000 + a.seed)
    P, L, M, S, C, K, A, Q = [], [], [], [], [], [], [], []
    t0, n_mol, n_fail = time.time(), 0, 0
    dest = DATA / "sprint" / f"lite_part{a.seed}.npz"

    def save():
        np.savez_compressed(dest, patch=np.stack(P), label=np.array(L), mol=np.array(M), site=np.array(S),
                            core=np.array(C), klat=np.array(K, np.float32), amp=np.array(A, np.float32), q=np.array(Q, np.float32))
    while time.time() - t0 < a.minutes * 60 and n_mol < a.max:
        try:
            res = one(rng, a.seed * 100000 + n_mol + n_fail)
        except Exception:
            n_fail += 1
            if n_fail <= 3:
                traceback.print_exc()
            continue
        if not res or not res[1]:
            n_fail += 1
            continue
        core, sites, par = res
        for patch, label, site in sites:
            P.append(patch); L.append(label); M.append(a.seed * 100000 + n_mol); S.append(site); C.append(core)
            K.append(par["klat"]); A.append(par["amp"]); Q.append(par["q"])
        n_mol += 1
        if n_mol % 60 == 0:
            save(); print(f"part {a.seed}: {n_mol} molecules, {len(L)} sites, {n_fail} failed, {time.time()-t0:.0f} s", flush=True)
    save()
    print(f"DONE part {a.seed}: {n_mol} molecules, {len(L)} sites, {n_fail} failed, {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
