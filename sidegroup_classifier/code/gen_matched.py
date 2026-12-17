"""Training set matched to the REAL-data pipeline: same simulator call, same resolution, same patch code, 3D geometries.

    python gen_matched.py JULIUS_DIR OUT.npz [--per-core 40]

Why a new set. Our site release and the AI3D stacks were simulated with other settings (pixel size, amplitude, heights,
flat idealised cores) than the simulations that are fitted to the experiment in julius/structural_relaxation/score.py.
The real-site test (docs, section 6.6) showed three gaps: few halogen / C=O examples, out-of-plane hydrogens that look
like side groups, and site positions that are only as good as the pose fit. This generator closes those three:
  * molecules: ~57 cores (planar PAHs, partly hydrogenated rings with sp3 CH/CH2, heterocycles, quinones, anhydrides,
    imides) with 0-3 random groups from CH3, OH, NH2, CHO, COOH, OCH3, F, Cl, Br; RDKit ETKDG + MMFF94 3D geometry
    (non-planar where the molecule is non-planar), MMFF charges
  * simulation: score.simulate (ppafm AFMulator, 0.1 A pixels, 60 pm amplitude, CO tip), blurred as in score.py
  * sites and labels: julius/side_group_classifier/sites.py (H, CH3, OH, NH2, halogen, C=O, COOH, CHO, OCH3)
  * each site is cut twice: at its true position, and with a pose error (0.3 A shift, 10 deg rotation)
  * 9 tip heights, 7.1 to 10.3 A anchor height (the range the real fits land in)
None of the 16 control molecules is in the set. Cores are split into train and validation.
"""
import argparse, sys, time
import numpy as np
from scipy import ndimage as ndi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import simlib as L
ap = argparse.ArgumentParser(); ap.add_argument("julius"); ap.add_argument("out"); ap.add_argument("--per-core", type=int, default=40); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
S = L.setup(a.julius); RDLogger.DisableLog("rdApp.*")
from sites import CLASSES, find_sites, sample_patch  # noqa: E402
rng = np.random.default_rng(a.seed); WIN, KS = 24.0, list(range(0, 34, 4))
CORES = dict(benzene="c1ccccc1", naphthalene="c1ccc2ccccc2c1", anthracene="c1ccc2cc3ccccc3cc2c1", phenanthrene="c1ccc2c(c1)ccc1ccccc12", pyrene="c1cc2ccc3cccc4ccc(c1)c2c34",
    tetracene="c1ccc2cc3cc4ccccc4cc3cc2c1", chrysene="c1ccc2c(c1)ccc1c2ccc2ccccc12", triphenylene="c1ccc2c(c1)c1ccccc1c1ccccc21", perylene="c1cc2cccc3c4cccc5cccc(c(c1)c23)c54",
    benzoapyrene="c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", fluoranthene="c1ccc2c(c1)-c1cccc3cccc-2c13", fluorene="c1ccc2c(c1)Cc1ccccc1-2", acenaphthene="C1Cc2cccc3cccc1c23",
    acenaphthylene="C1=Cc2cccc3cccc1c23", dihydroanthracene="C1c2ccccc2Cc2ccccc21", dihydrophenanthrene="C1Cc2ccccc2-c2ccccc21", biphenyl="c1ccc(-c2ccccc2)cc1",
    benzaanthracene="c1ccc2cc3c(ccc4ccccc43)cc2c1", pentacene="c1ccc2cc3cc4cc5ccccc5cc4cc3cc2c1", picene="c1ccc2c(c1)ccc1c2ccc2c1ccc1ccccc12",
    benzoghiperylene="c1cc2ccc3ccc4ccc5cccc6c(c1)c2c3c4c56", coronene="c1cc2ccc3ccc4ccc5ccc6ccc1c1c2c3c4c5c61", dibenzofuran="c1ccc2c(c1)oc1ccccc12",
    carbazole="c1ccc2c(c1)[nH]c1ccccc12", dibenzothiophene="c1ccc2c(c1)sc1ccccc12", acridine="c1ccc2nc3ccccc3cc2c1", phenazine="c1ccc2nc3ccccc3nc2c1", quinoline="c1ccc2ncccc2c1",
    phenanthroline="c1cnc2c(c1)ccc1cccnc12", xanthene="c1ccc2c(c1)Cc1ccccc1O2", tetralin="c1ccc2c(c1)CCCC2", indane="c1ccc2c(c1)CCC2", tetrahydroanthracene="c1ccc2cc3c(cc2c1)CCCC3",
    cyclopentaphenanthrene="C1c2cccc3ccc4cccc1c4c23", phenalene="C1C=Cc2cccc3cccc1c23", anthraquinone="O=C1c2ccccc2C(=O)c2ccccc21", fluorenone="O=C1c2ccccc2-c2ccccc21",
    xanthone="O=c1c2ccccc2oc2ccccc12", acridone="O=c1c2ccccc2[nH]c2ccccc12", naphthoquinone="O=C1C=CC(=O)c2ccccc21", phenanthrenequinone="O=C1C(=O)c2ccccc2-c2ccccc21",
    benzanthrone="O=C1c2ccccc2-c2cccc3cccc1c23", phenalenone="O=C1C=Cc2cccc3cccc1c23", naphthalic_anhydride="O=C1OC(=O)c2cccc3cccc1c23", naphthalimide="O=C1NC(=O)c2cccc3cccc1c23",
    anthrone="O=C1c2ccccc2Cc2ccccc21", tetralone="O=C1CCCc2ccccc21", indanone="O=C1CCc2ccccc21", coumarin="O=c1ccc2ccccc2o1", chromone="O=c1ccoc2ccccc12",
    acenaphthenequinone="O=C1C(=O)c2cccc3cccc1c23", pyrenedione="O=C1C(=O)c2cccc3ccc4cccc1c4c23", pentacenequinone="O=C1c2cc3ccccc3cc2C(=O)c2cc3ccccc3cc21",
    phthalic_anhydride="O=C1OC(=O)c2ccccc21", phthalimide="O=C1NC(=O)c2ccccc21", thioxanthone="O=c1c2ccccc2sc2ccccc12", ntcda="O=C1OC(=O)c2ccc3C(=O)OC(=O)c4ccc1c2c34")
VAL = {"chrysene", "fluoranthene", "dibenzofuran", "benzanthrone", "acenaphthene", "phenazine", "naphthalimide", "anthrone"}
GROUPS = ["CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "F", "Cl", "Br"]
B1, B2 = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
def attach(rw, i, g):
    add = lambda z: rw.AddAtom(Chem.Atom(z))
    if g == "CH3": rw.AddBond(i, add(6), B1)
    elif g == "OH": rw.AddBond(i, add(8), B1)
    elif g == "NH2": rw.AddBond(i, add(7), B1)
    elif g in ("F", "Cl", "Br"): rw.AddBond(i, add({"F": 9, "Cl": 17, "Br": 35}[g]), B1)
    elif g == "CHO": c = add(6); rw.AddBond(i, c, B1); rw.AddBond(c, add(8), B2)
    elif g == "COOH": c = add(6); rw.AddBond(i, c, B1); rw.AddBond(c, add(8), B2); rw.AddBond(c, add(8), B1)
    elif g == "OCH3": o = add(8); rw.AddBond(i, o, B1); rw.AddBond(o, add(6), B1)
def variant(smi):
    m = Chem.MolFromSmiles(smi); free = [x.GetIdx() for x in m.GetAtoms() if x.GetIsAromatic() and x.GetSymbol() == "C" and x.GetTotalNumHs() == 1]
    k = min(len(free), int(rng.choice([0, 1, 1, 2, 2, 3]))); rw = Chem.RWMol(m)
    for i in rng.choice(free, k, replace=False) if k else []: attach(rw, int(i), str(rng.choice(GROUPS)))
    m = rw.GetMol(); Chem.SanitizeMol(m); return m
def geometry(m):
    mh = Chem.AddHs(m); ps = AllChem.ETKDGv3(); ps.randomSeed = int(rng.integers(1, 10 ** 6))
    if AllChem.EmbedMolecule(mh, ps) != 0 or not AllChem.MMFFHasAllMoleculeParams(mh): return None
    AllChem.MMFFOptimizeMolecule(mh, maxIters=1000); props = AllChem.MMFFGetMoleculeProperties(mh)
    xyz = mh.GetConformer().GetPositions(); Z = np.array([x.GetAtomicNum() for x in mh.GetAtoms()]); q = np.array([props.GetMMFFPartialCharge(i) for i in range(len(Z))])
    h = Z > 1; c = xyz - xyz[h].mean(0); V = np.linalg.svd(c[h], full_matrices=False)[2]
    if np.linalg.det(V) < 0: V[2] *= -1                                     # proper rotation: molecular plane -> xy
    c = c @ V.T
    if rng.random() < 0.5: c[:, 1:] *= -1                                   # other face up (rotation about x)
    t = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]); c = c @ R.T
    c[:, :2] -= (c[:, :2].min(0) + c[:, :2].max(0)) / 2; c[:, 2] += rng.uniform(2.6, 3.3) - c[h, 2].mean()
    return mh, c, Z, q
n = int(round(WIN / S.PIX)); step = WIN / (n - 1); ORIGIN = (-WIN / 2, -WIN / 2)
X, Y, MOL, CORE, SPLIT, SP3, DZ = [], [], [], [], [], [], []; t0 = time.time(); nm = 0; names = list(CORES)
for it in range(a.per_core):
    for name in names:
        try:
            g = geometry(variant(CORES[name]))
            if g is None: continue
            mh, xyz, Z, q = g
            if np.ptp(xyz[:, :2], axis=0).max() > WIN - 8.0: continue
            sites = find_sites(mh, xyz)
            if not sites: continue
            raw = S.simulate(xyz, Z, q, WIN, 10); sim = [ndi.gaussian_filter(raw[k], S.BLUR_PX) for k in KS]
        except Exception as ex:
            print("skip", name, type(ex).__name__, str(ex)[:80], flush=True); continue
        hs = [s for s in sites if s[1] == "H"]; sub = [s for s in sites if s[1] != "H"]
        sp3 = lambda i: mh.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP3
        keep = sub + [s for s in hs if sp3(s[0])]; rest = [s for s in hs if not sp3(s[0])]
        keep += [rest[i] for i in rng.permutation(len(rest))[:5]]
        for idx, lab, o in keep:
            exo = [nb for nb in mh.GetAtomWithIdx(idx).GetNeighbors() if not mh.GetBondBetweenAtoms(idx, nb.GetIdx()).IsInRing()][0]
            pair = []
            for jit in (0, 1):
                p, oo = xyz[idx, :2].copy(), np.array(o, float)
                if jit:
                    p += rng.normal(0, 0.3, 2); th = np.deg2rad(rng.normal(0, 10)); oo = np.array([oo[0] * np.cos(th) - oo[1] * np.sin(th), oo[0] * np.sin(th) + oo[1] * np.cos(th)])
                pair.append(np.stack([sample_patch(f, ORIGIN, step, p, oo)[0] for f in sim]))
            X.append(np.stack(pair).astype(np.float16)); Y.append(CLASSES.index(lab)); MOL.append(nm); CORE.append(name); SPLIT.append("val" if name in VAL else "train")
            SP3.append(int(sp3(idx))); DZ.append(float(xyz[exo.GetIdx(), 2] - xyz[idx, 2]))
        nm += 1
    print(f"round {it + 1}/{a.per_core}: {nm} molecules, {len(Y)} sites, {time.time() - t0:.0f}s", flush=True)
    if it % 5 == 4 or it == a.per_core - 1:
        np.savez_compressed(a.out, X=np.stack(X), y=np.array(Y), mol=np.array(MOL), core=np.array(CORE), split=np.array(SPLIT), sp3=np.array(SP3), exo_dz=np.array(DZ), classes=np.array(CLASSES), heights=S.sim_heights()[KS])
y = np.array(Y); print("classes:", {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}, "val sites", int((np.array(SPLIT) == "val").sum()))
