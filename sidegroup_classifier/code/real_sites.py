"""First real-data test of the side-group site classifier.

Negative controls: every peripheral aromatic C-H site of real H2Pc and PTCDA scans must be called "H".
Chain (nothing in it uses a side-group hypothesis):
  flat backbone coordinates (RDKit, code/flat_coords.py)  ->  registered to the simulated reference stack
  -> simulated stack fitted to each real frame (rotation, shift, simulated height, gain/offset; masked Pearson r)
  -> backbone atoms mapped into the real frame -> 28x28 patch at 0.18 A per C-H site -> classifier.
Models: results/agnostic.pt (one frame, height unknown) and results/rel2.pt (ordered frames, relative heights).

    python3 -I real_sites.py            # paths are the constants below: edit WORK, MAPS (branch feature/resolvefusion-ai),
                                        # SIMS (branch peter/edge-sites) and PILOT (release afm-pilot-v1) for your machine
Writes results/real_sites.csv, results/real_sites.json, results/real_sites_controls.png
"""
import os, sys, json, glob, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage

HOME = os.path.expanduser("~"); WORK = f"{HOME}/molgenesis-work"
MAPS = f"{WORK}/wt/feature_resolvefusion-ai/ResolveFusion"
SIMS = f"{WORK}/wt/peter_edge-sites/peter/real_validation/sims"          # 16 x 128 x 128, 0.18 A, x,y from -11.43 A
PILOT = f"{HOME}/Downloads/MolGenesis_HR_AFM_pilot"                       # 16 x 128 x 128, 0.16 A, coords in metadata
COORDS = f"{WORK}/real"; OUT = f"{WORK}/results"
STEP = 0.18; R_MIN_FIT = 0.5                                              # below this the frame "fits nothing": not scored
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
W, CENTER_A = 28, 1.35

# ----------------------------------------------------------------- models
class Net(nn.Module):
    def __init__(s, c=1, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def load(path, c):
    if not os.path.exists(path): return None
    ck = torch.load(path, map_location="cpu"); m = Net(c); m.load_state_dict(ck["state"]); m.eval(); return m
AGN, REL = load(f"{OUT}/agnostic.pt", 1), load(f"{OUT}/rel.pt", 32)
# rel.pt was trained with ONE frame configuration per mini-batch, so its stored batch-norm statistics are a mixture that fits
# no configuration (16 frames: 18 % in eval mode, 90 % with batch statistics; measured on unseen simulated cores).
# Work-around without retraining: normalise with the statistics of a fixed batch of SIMULATED training patches packed in the
# same frame configuration as the query. The proper fix is to retrain with a random configuration per sample (or GroupNorm).
PACKS, INDEX = f"{WORK}/sites/packs", f"{WORK}/sites/index"
def _reference(n=192):
    import pandas as pd
    cat = pd.read_csv(f"{INDEX}/catalog.csv"); cat = cat[(cat.split == "train") & (cat.variant == "base") & (cat.registration_stress == 0)]
    X = []
    for b in sorted(cat.batch.unique())[::9][:8]:
        if os.path.exists(f"{PACKS}/{b:03d}.npz"):
            d = np.load(f"{PACKS}/{b:03d}.npz"); ok = set(cat.sample_id[cat.batch == b]); X += [x for s, x in zip(d["sample_id"], d["noisy"]) if s in ok]
    X = np.array(X, np.float32); return torch.tensor(X[np.random.default_rng(0).permutation(len(X))[:n]])
REL2 = load(f"{OUT}/rel2.pt", 32)                                         # retrained with a random frame layout per sample: plain eval mode works
REL_FIXED = REL2 is not None
if REL_FIXED: REL = REL2
REF = _reference() if REL is not None and not REL_FIXED else None
if REL is not None and not REL_FIXED:
    for _m in REL.modules():
        if isinstance(_m, nn.BatchNorm2d): _m.train(True); _m.momentum = 0.0          # batch statistics, running statistics untouched

def p_agnostic(patches):                                                  # [n,28,28] -> [n,8], one frame each
    x = torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None]
    x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
    with torch.no_grad(): return (0.5 * (F.softmax(AGN(x), 1) + F.softmax(AGN(x.flip(2)), 1))).numpy()
def p_rel(patches, rel_A):                                                # one ordered stack -> [8]; rel_A = height above the closest frame
    ch = np.round(np.asarray(rel_A) / 0.1).astype(int); keep = [i for i, c in enumerate(ch) if 0 <= c <= 15]; chs = [int(ch[k]) for k in keep]
    sel = np.asarray(patches, np.float32)[keep]; sel = (sel - sel.mean()) / (sel.std() + 1e-6)
    x = torch.zeros(2, 32, W, W)
    for i, c in enumerate(chs): x[0, c] = torch.tensor(sel[i]); x[0, 16 + c] = 1.0
    x[1] = x[0].flip(1)                                                    # other adsorption face
    if REL_FIXED:
        with torch.no_grad(): return F.softmax(REL(x), 1).mean(0).numpy()
    refs = []
    for o in (0, 2, 4):                                                    # the query's absolute height is unknown: reference at three offsets
        pl = [o + c for c in chs if o + c <= 15]; r = REF[o // 2::3][:, pl]; r = (r - r.mean((1, 2, 3), keepdim=True)) / (r.std((1, 2, 3), keepdim=True) + 1e-6)
        z = torch.zeros(len(r), 32, W, W); z[:, [c for c in chs if o + c <= 15]] = r; z[:, [16 + c for c in chs if o + c <= 15]] = 1.0; refs.append(z)
    with torch.no_grad(): return F.softmax(REL(torch.cat([x] + refs)), 1)[:2].mean(0).numpy()

# ----------------------------------------------------------------- geometry (points are (x, y) = (col, row) in pixels)
def rot(deg):
    a = np.deg2rad(deg); return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
MIR = np.diag([-1.0, 1.0])
def warp(img, B, c_in, c_out, shape):
    """Output pixel p shows input pixel c_in + B^-1 (p - c_out); i.e. an input point q lands at c_out + B (q - c_in)."""
    Bi = np.linalg.inv(B); P = np.array([[0, 1.0], [1.0, 0]]); A = P @ Bi @ P                      # (row, col) ordering
    off = (np.asarray(c_in) - Bi @ np.asarray(c_out))[::-1]
    return ndimage.affine_transform(img, A, offset=off, output_shape=shape, order=1, mode="nearest")
def xcorr_shift(E, Wm, mask, maxshift=None):
    """Integer shift s (x, y) with E(p) ~ W(p - s), and the masked Pearson r at that shift."""
    e = np.where(mask, E - E[mask].mean(), 0.0); w = Wm - Wm.mean()
    c = np.fft.irfft2(np.fft.rfft2(e) * np.conj(np.fft.rfft2(w)), s=e.shape)
    if maxshift:
        yy, xx = np.meshgrid(np.fft.fftfreq(e.shape[0]) * e.shape[0], np.fft.fftfreq(e.shape[1]) * e.shape[1], indexing="ij")
        c = np.where((abs(yy) <= maxshift) & (abs(xx) <= maxshift), c, -np.inf)
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    dy = dy - e.shape[0] if dy > e.shape[0] // 2 else dy; dx = dx - e.shape[1] if dx > e.shape[1] // 2 else dx
    Ws = ndimage.shift(Wm, (dy, dx), order=0, mode="constant", cval=np.nan); m = mask & np.isfinite(Ws)
    r = np.corrcoef(E[m], Ws[m])[0, 1] if m.sum() > 100 else -1.0
    return np.array([dx, dy], float), float(r)

def bond_template(pts_px, bonds, shape, sigma_px):
    t = np.zeros(shape)
    for i, j in bonds:
        for f in np.linspace(0, 1, 6):
            x, y = pts_px[i] * (1 - f) + pts_px[j] * f
            if 0 <= round(y) < shape[0] and 0 <= round(x) < shape[1]: t[int(round(y)), int(round(x))] += 1
    return ndimage.gaussian_filter(t, sigma_px)
def register_coords_to_sim(xy_A, sym, bonds, sim_plane, c0):
    """Rotation phi and shift d so that atom i sits at c0 + R(phi) xy_i/STEP + d in the simulated image."""
    heavy = [(i, j) for i, j in bonds if sym[i] != "H" and sym[j] != "H"]; best = (-2,)
    for phi in np.arange(0, 360, 1.0):
        pts = c0 + (xy_A / STEP) @ rot(phi).T
        T = bond_template(pts, heavy, sim_plane.shape, 0.45 / STEP)
        d, r = xcorr_shift(sim_plane, T, np.ones(sim_plane.shape, bool), maxshift=12)
        if r > best[0]: best = (r, phi, d)
    r, phi0, d = best
    for phi in np.arange(phi0 - 1, phi0 + 1.01, 0.25):
        pts = c0 + (xy_A / STEP) @ rot(phi).T; T = bond_template(pts, heavy, sim_plane.shape, 0.45 / STEP)
        d2, r2 = xcorr_shift(sim_plane, T, np.ones(sim_plane.shape, bool), maxshift=12)
        if r2 > best[0]: best = (r2, phi, d2)
    r, phi, d = best
    return c0 + (xy_A / STEP) @ rot(phi).T + d, float(r), float(phi)

def fit_pose(sim, E, mask, angles=np.arange(0, 360, 2.0), mirror=(False,), heights=range(16), fixed=None):
    """Best (r, angle, mirror, height index, shift) of the simulated stack on one real frame (both at STEP)."""
    c_in = (np.array(sim.shape[1:])[::-1] - 1) / 2; c_out = (np.array(E.shape)[::-1] - 1) / 2; best = (-2,)
    def score(h, ang, mi, maxshift=None):
        B = rot(ang) @ (MIR if mi else np.eye(2)); Wm = warp(sim[h], B, c_in, c_out, E.shape)
        s, r = xcorr_shift(E, Wm, mask, maxshift); return (r, ang, mi, h, s, B)
    if fixed is None:
        for h in (2, 7, 12):
            for mi in mirror:
                for ang in angles:
                    b = score(h, ang, mi)
                    if b[0] > best[0]: best = b
        _, a0, m0, _, _, _ = best; cand = [(a, m0) for a in np.arange(a0 - 2, a0 + 2.01, 0.5)]
    else: cand = [(a, fixed[1]) for a in np.arange(fixed[0] - 1.5, fixed[0] + 1.51, 0.5)]
    for h in heights:
        for ang, mi in cand:
            b = score(h, ang, mi)
            if b[0] > best[0]: best = b
    r, ang, mi, h, s, B = best
    to_exp = lambda q: c_out + (np.asarray(q) - c_in) @ B.T + s          # simulated pixel -> real (resampled) pixel
    return dict(r=float(r), angle=float(ang), mirror=bool(mi), height_index=int(h), shift=s.tolist()), to_exp

def outward(xy_A, site, sym):
    d = np.linalg.norm(xy_A - xy_A[site], axis=1); nb = [i for i in np.where((d > 0.5) & (d < 1.75))[0] if sym[i] != "H"]
    v = -sum((xy_A[i] - xy_A[site]) / d[i] for i in nb); return v / np.linalg.norm(v)
def patch(img, site_xy, out_xy, valid=None):
    f = np.arange(W) - (W - 1) / 2; left = f[:, None]; fwd = f[None, :] + CENTER_A / STEP; ux, uy = out_xy
    rows = site_xy[1] + fwd * uy + left * ux; cols = site_xy[0] + fwd * ux - left * uy
    P = ndimage.map_coordinates(img, [rows, cols], order=1, mode="nearest")
    inb = (rows >= 0) & (rows <= img.shape[0] - 1) & (cols >= 0) & (cols <= img.shape[1] - 1)
    v = inb if valid is None else inb & (ndimage.map_coordinates(valid.astype(float), [rows, cols], order=0, mode="constant") > 0.5)
    return P, float(v.mean()), np.stack([cols[[0, 0, -1, -1, 0], [0, -1, -1, 0, 0]], rows[[0, 0, -1, -1, 0], [0, -1, -1, 0, 0]]])

def load_map(f):
    d = np.load(f); p = float(d["pitch"]); v = d["valid"].astype(bool); H = np.where(v, d["Hz"], np.median(d["Hz"][v])).astype(float)
    z = p / STEP; E = ndimage.zoom(ndimage.gaussian_filter(H, 0.5 * max(0, 1 / z - 1)), z, order=1); M = ndimage.zoom(v.astype(float), z, order=1) > 0.99
    M = ndimage.binary_erosion(M, iterations=2) if not M.all() else M
    return E, M, float(d["Z_A"][v].mean()), p

def load_reference(name):
    """Simulated stack at STEP (closest plane first) and atoms in its pixel frame."""
    if os.path.exists(f"{COORDS}/coords_{name}.json"):
        c = json.load(open(f"{COORDS}/coords_{name}.json")); sim = np.load(f"{SIMS}/{name}.npz")["df"].astype(float)
        xy = np.array(c["xy_A"]); sym = c["symbols"]
        pts, r, phi = register_coords_to_sim(xy, sym, c["bonds"], sim[0], (np.array(sim.shape[1:])[::-1] - 1) / 2)
        return sim, pts, sym, [s[0] for s in c["ch_sites"]], dict(source="peter sims + RDKit flat coords", template_r=r, template_phi=phi), c["bonds"]
    import ast
    m = json.load(open(f"{PILOT}/{name}/metadata.json")); lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
    xyz = np.array(lit(m["coords_A"])); sc = lit(m["scan"]); sym = m["symbols"]; o, st = sc["origin_xyz_A"], sc["step_xyz_A"]
    sim0 = np.load(f"{PILOT}/{name}/df_clean.npy").astype(float); z = st[0] / STEP
    sim = np.stack([ndimage.zoom(s, z, order=1) for s in sim0]); pts = np.stack([(xyz[:, 0] - o[0]) / st[0], (xyz[:, 1] - o[1]) / st[1]], 1) * z
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    bonds = [(i, j) for i in range(len(sym)) for j in range(i) if d[i, j] < (1.25 if "H" in (sym[i], sym[j]) else 1.75)]
    sites = sorted({(i if sym[i] == "C" else j) for i, j in bonds if (sym[i] == "H") != (sym[j] == "H")})
    return sim, pts, sym, sites, dict(source="pilot stack with stored coordinates, resampled 0.16 -> 0.18 A"), bonds

def classify_reference_itself(name, ref):
    """Sanity check: sites of the SIMULATED stack must be called H (rules out a geometry bug)."""
    sim, pts, sym, sites, info, _ = ref; out = {}
    P = np.array([[patch(sim[h], pts[s], outward(pts * STEP, s, sym))[0] for h in range(16)] for s in sites])     # [site,16,28,28]
    if AGN: out["agnostic_closest_plane"] = [CLASSES[i] for i in p_agnostic(P[:, 0]).argmax(1)]
    if REL:
        for lab, pl in (("rel_16_frames", list(range(16))), ("rel_10_frames_from_closest", list(range(10))), ("rel_5_frames_start+0.3A", [3, 5, 7, 9, 11]), ("rel_1_frame_closest", [0])):
            out[lab] = [CLASSES[int(p_rel(P[i, pl], [0.1 * (q - pl[0]) for q in pl]).argmax())] for i in range(len(sites))]
    return {k: dict(n=len(v), called_H=int(sum(x == "H" for x in v)), calls=v) for k, v in out.items()}

def run(molecule, ref, files, rows, stacks=(), mirror=(False,)):
    sim, pts, sym, sites, info, bonds = ref; frames = []; shared_by = {}
    order = sorted(files, key=lambda f: -np.load(f)["Hz"][np.load(f)["valid"].astype(bool)].std())                  # fit the sharpest frame first
    for f in order:
        E, M, z, pitch = load_map(f); scan = os.path.basename(f)[:-4]
        d0 = np.load(f); series = (round(pitch, 4), tuple(int(v) for v in d0["origin_yx"]), d0["Hz"].shape)       # same crop = same acquisition series
        shared = shared_by.get(series)
        fit, to_exp = fit_pose(sim, E, M, mirror=mirror, fixed=shared)
        if shared is None and fit["r"] >= R_MIN_FIT: shared_by[series] = (fit["angle"], fit["mirror"])
        Pexp = to_exp(pts); fr = dict(scan=scan, file=f, z=z, pitch=pitch, fit=fit, E=E, M=M, pts=Pexp, patches=[], valid=[], boxes=[], scored=fit["r"] >= R_MIN_FIT)
        for s in sites:
            p_, v_, box = patch(E, Pexp[s], outward(Pexp * STEP, s, sym), M); fr["patches"].append(p_); fr["valid"].append(v_); fr["boxes"].append(box)
        if AGN: fr["p_agn"] = p_agnostic(fr["patches"])
        if REL: fr["p_rel1"] = np.array([p_rel([q], [0.0]) for q in fr["patches"]])
        frames.append(fr)
        for k, s in enumerate(sites):
            for model, key in (("agnostic_1frame", "p_agn"), ("rel_1frame", "p_rel1")):
                if key in fr:
                    p = fr[key][k]; rows.append(dict(molecule=molecule, scan=scan, mode=model, site=int(s), z_A=round(z, 3), fit_r=round(fit["r"], 3), fit_height_index=fit["height_index"], scored=fr["scored"],
                                                     patch_valid=round(fr["valid"][k], 2), pred=CLASSES[int(p.argmax())], conf=round(float(p.max()), 3), **{"p_" + c: round(float(x), 4) for c, x in zip(CLASSES, p)}))
    by = {fr["scan"]: fr for fr in frames}; stack_out = []
    for name, scans in stacks:                                                                                      # ordered height series -> rel model
        fs = [by[s] for s in scans if s in by and by[s]["scored"]]
        if not REL or len(fs) < 2: continue
        zmin = min(fr["z"] for fr in fs)                                                                            # more negative Z = closer
        for k, s in enumerate(sites):
            if min(fr["valid"][k] for fr in fs) < 0.95: continue
            p = p_rel([fr["patches"][k] for fr in fs], [fr["z"] - zmin for fr in fs])
            rows.append(dict(molecule=molecule, scan=name, mode=f"rel_stack_{len(fs)}frames", site=int(s), z_A=round(zmin, 3), fit_r=round(float(np.mean([fr["fit"]["r"] for fr in fs])), 3), fit_height_index=-1, scored=True,
                             patch_valid=1.0, pred=CLASSES[int(p.argmax())], conf=round(float(p.max()), 3), **{"p_" + c: round(float(x), 4) for c, x in zip(CLASSES, p)}))
        stack_out.append((name, [fr["scan"] for fr in fs]))
    return frames, stack_out

def per_scan(rows, molecule, mode):
    out = {}
    for x in rows:
        if x["molecule"] == molecule and x["mode"] == mode and x["scored"] and x["patch_valid"] >= 0.95: out.setdefault(x["scan"], []).append(x)
    return {k: dict(z_A=v[0]["z_A"], fit_r=v[0]["fit_r"], n=len(v), called_H=sum(x["pred"] == "H" for x in v), mean_p_H=round(float(np.mean([x["p_H"] for x in v])), 2),
                    conf_ge_0p9=sum(x["conf"] >= 0.9 for x in v), confident_not_H=sum(x["conf"] >= 0.9 and x["pred"] != "H" for x in v)) for k, v in sorted(out.items())}

def per_stack(rows, molecule):
    out = {}
    for x in rows:
        if x["molecule"] == molecule and x["mode"].startswith("rel_stack"): out.setdefault(x["scan"] + " / " + x["mode"], []).append(x)
    return {k: dict(n=len(v), called_H=sum(x["pred"] == "H" for x in v), mean_p_H=round(float(np.mean([x["p_H"] for x in v])), 2), conf_ge_0p9=sum(x["conf"] >= 0.9 for x in v),
                    confident_not_H=sum(x["conf"] >= 0.9 and x["pred"] != "H" for x in v), calls={c: sum(x["pred"] == c for x in v) for c in CLASSES if any(x["pred"] == c for x in v)}) for k, v in out.items()}

def summarise(rows, molecule, mode, truth="H"):
    r = [x for x in rows if x["molecule"] == molecule and x["mode"].startswith(mode) and x["scored"] and x["patch_valid"] >= 0.95]
    if not r: return None
    conf = [x for x in r if x["conf"] >= 0.9]; calls = {}
    for x in r: calls[x["pred"]] = calls.get(x["pred"], 0) + 1
    return dict(n_sites=len(r), called_H=sum(x["pred"] == truth for x in r), fraction_H=round(np.mean([x["pred"] == truth for x in r]), 3), calls=calls,
                mean_conf=round(float(np.mean([x["conf"] for x in r])), 3), mean_p_H=round(float(np.mean([x["p_H"] for x in r])), 3),
                n_conf_ge_0p9=len(conf), called_H_conf_ge_0p9=sum(x["pred"] == truth for x in conf))

if __name__ == "__main__":
    rows, res = [], dict(models=dict(agnostic=AGN is not None, rel=("rel2.pt (eval mode)" if REL_FIXED else "rel.pt with simulated-reference batch statistics") if REL is not None else None), r_min_fit=R_MIN_FIT, controls={}, fields={})
    what = sys.argv[1:] or ["controls", "fields"]
    if "controls" in what:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        keep = {}
        for mol, pat, stacks in (("H2Pc", [f"{MAPS}/maps/H2Pc_*.npz", f"{MAPS}/repeat_maps/H2Pc_*.npz"],
                                  [("H2Pc_retract_115-124", [f"H2Pc_{i}" for i in range(115, 125)]), ("H2Pc_approach_110-115", [f"H2Pc_{i}" for i in (115, 114, 113, 112, 110)]),
                                   ("H2Pc_retract_close_115-118", [f"H2Pc_{i}" for i in range(115, 119)]), ("H2Pc_far_series_82-85", [f"H2Pc_{i}" for i in (85, 84, 83, 82)])]),
                                 ("PTCDA", [f"{MAPS}/maps/PTCDA_*.npz"], [])):
            ref = load_reference(mol); files = sorted(sum((glob.glob(p) for p in pat), []))
            sanity = classify_reference_itself(mol, ref); frames, st = run(mol, ref, files, rows, stacks)
            res["controls"][mol] = dict(reference=ref[4], n_ch_sites=len(ref[3]), simulated_reference_sanity=sanity,
                                        frames=[dict(scan=f["scan"], z_A=round(f["z"], 3), pitch_A=round(f["pitch"], 4), scored=f["scored"], **f["fit"]) for f in sorted(frames, key=lambda f: f["scan"])],
                                        stacks=st, per_stack_rel=per_stack(rows, mol), per_scan_agnostic=per_scan(rows, mol, "agnostic_1frame"), per_scan_rel=per_scan(rows, mol, "rel_1frame"),
                                        stack_rows=[{k: x[k] for k in ("scan", "site", "pred", "conf", "p_H")} for x in rows if x["molecule"] == mol and x["mode"].startswith("rel_stack")],
                                        single_frame_agnostic=summarise(rows, mol, "agnostic"), single_frame_rel=summarise(rows, mol, "rel_1frame"), stack_rel=summarise(rows, mol, "rel_stack"))
            ps = {}
            for x in rows:
                if x["molecule"] == mol and x["mode"] == "agnostic_1frame" and x["scored"] and x["patch_valid"] >= 0.95 and x["fit_height_index"] <= 8: ps.setdefault(x["site"], []).append(x["pred"] != "H")
            res["controls"][mol]["close_frames_per_site_agnostic"] = dict(n_sites=len(ps), n_site_frames=int(sum(len(v) for v in ps.values())), called_H=int(sum(len(v) - sum(v) for v in ps.values())),
                sites_not_H_in_all_frames=int(sum(all(v) for v in ps.values() if len(v) >= 3)), sites_not_H_in_most_frames=int(sum(np.mean(v) > 0.5 for v in ps.values() if len(v) >= 3)),
                sites_with_3plus_frames=int(sum(len(v) >= 3 for v in ps.values())), per_site_frac_not_H={int(k): [round(float(np.mean(v)), 2), len(v)] for k, v in sorted(ps.items())})
            keep[mol] = (ref, frames)
            print(mol, "done"); print([(f["scan"], round(f["fit"]["r"], 2), f["fit"]["height_index"]) for f in frames], flush=True)
        # figure: best-fitting real frame per control, backbone, patch boxes, call per site
        fig, axs = plt.subplots(1, 2, figsize=(13, 6.6), facecolor="white")
        for ax, mol in zip(axs, ("H2Pc", "PTCDA")):
            ref, frames = keep[mol]; sim, pts, sym, sites, info, bonds = ref; fr = min([f for f in frames if f["scored"]], key=lambda f: f["z"]); key = "p_agn"
            ax.imshow(fr["E"], cmap="gray", origin="lower"); P = fr["pts"]
            for i, j in bonds:
                if sym[i] != "H" and sym[j] != "H": ax.plot(P[[i, j], 0], P[[i, j], 1], color="#2a78d6", lw=1.3, alpha=0.9)
            for k, s in enumerate(sites):
                p = fr[key][k]; lab = CLASSES[int(p.argmax())]; ok = lab == "H"; col = "#1a9850" if ok else "#d73027"
                ax.plot(fr["boxes"][k][0], fr["boxes"][k][1], color=col, lw=0.9, alpha=0.8)
                c = fr["boxes"][k][:, :4].mean(1); o = outward(P * STEP, s, sym); t = c + o * 13
                ax.text(t[0], t[1], f"{lab}\n{p.max():.2f}", color=col, fontsize=10, ha="center", va="center", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
            n_ok = sum(CLASSES[int(p.argmax())] == "H" for p in fr[key])
            ax.set_title(f"Real {mol}, scan {fr['scan'].split('_')[1]} (fit r = {fr['fit']['r']:.2f})\n{n_ok} of {len(sites)} C-H sites called H (single-frame model, closest frame)", fontsize=13)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(P[:, 0].min() - 30, P[:, 0].max() + 30); ax.set_ylim(P[:, 1].min() - 30, P[:, 1].max() + 30)
        fig.text(0.5, 0.02, "Blue: fitted backbone. Boxes: 5 x 5 A site patches (green = called H, correct; red = called a side group, wrong). Number = model probability.", ha="center", fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/real_sites_controls.png", dpi=150); plt.close(fig)
    if "fields" in what:
        for field, core in (("02", "pentacene_H_base"), ("07", "perylene_H_base")):
            ref = load_reference(core); files = sorted(glob.glob(f"{MAPS}/maps/{field}_*.npz")); mol = f"field{field}_as_{core.split('_')[0]}"
            scans = [os.path.basename(f)[:-4] for f in files]
            zs = {s: float(np.load(f"{MAPS}/maps/{s}.npz")["Z_A"].mean()) for s in scans}; order = sorted(scans, key=zs.get)       # smaller Z = closer (checked on fit height)
            frames, st = run(mol, ref, files, rows, [(f"field{field}_all", order), (f"field{field}_close", [s for s in order if zs[s] - zs[order[0]] <= 0.75])], mirror=(False, True))
            per_site = {}
            for x in rows:
                if x["molecule"] == mol and x["scored"] and x["patch_valid"] >= 0.95 and x["mode"] == "agnostic_1frame" and x["fit_height_index"] <= 8:   # close frames only (controls: far frames mislead)
                    per_site.setdefault(x["site"], []).append(x)
            res["fields"][mol] = dict(reference=ref[4], sanity=classify_reference_itself(core, ref),
                                      frames=[dict(scan=f["scan"], z_A=round(f["z"], 3), scored=f["scored"], **f["fit"]) for f in sorted(frames, key=lambda f: f["scan"])], stacks=st,
                                      per_site_single_frame={int(s): dict(n_frames=len(v), frac_not_H=round(np.mean([x["pred"] != "H" for x in v]), 2), mean_p_H=round(float(np.mean([x["p_H"] for x in v])), 3),
                                                                           confident_not_H=sum(x["conf"] >= 0.9 and x["pred"] != "H" for x in v), confident_H=sum(x["conf"] >= 0.9 and x["pred"] == "H" for x in v),
                                                                           calls={c: sum(x["pred"] == c for x in v) for c in CLASSES if any(x["pred"] == c for x in v)}) for s, v in sorted(per_site.items())},
                                      per_site_stack_all={int(x["site"]): dict(pred=x["pred"], conf=x["conf"], p_H=x["p_H"]) for x in rows if x["molecule"] == mol and x["scan"].endswith("_all")},
                                      per_site_stack_close={int(x["site"]): dict(mode=x["mode"], pred=x["pred"], conf=x["conf"], p_H=x["p_H"]) for x in rows if x["molecule"] == mol and x["scan"].endswith("_close")})
            print(mol, "done", flush=True)
    prev = json.load(open(f"{OUT}/real_sites.json")) if os.path.exists(f"{OUT}/real_sites.json") and len(what) < 2 else {}
    prev.update({k: v for k, v in res.items() if v or k not in prev}); json.dump(prev, open(f"{OUT}/real_sites.json", "w"), indent=1)
    mode = "a" if os.path.exists(f"{OUT}/real_sites.csv") and len(what) < 2 and "fields" in what else "w"
    with open(f"{OUT}/real_sites.csv", mode, newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); (w.writeheader() if mode == "w" else None); w.writerows(rows)
    print("rows", len(rows))
