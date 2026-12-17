"""Bridge from ANY image stack (simulated or experimental) to a side-group posterior at a chosen site.

    from site_predict import SiteClassifier
    clf = SiteClassifier("results/agnostic.pt")
    post = clf.classify(frames, pitch_A, site_rc_px=(row, col), outward_xy=(ux, uy))
    # frames: [n, H, W] or list of 2D arrays (any units, any number of heights, heights need not be known)
    # post["p"]: dict class -> probability (frames fused by mean log-probability), post["per_frame"]: [n, 8]

The site (attachment carbon) and the outward direction come from the fitted BACKBONE pose only
(e.g. molgenesis.validation.compare -> angle/shift applied to the backbone xyz), never from the candidate side group.
Patch convention is identical to molgenesis.site_patches (28x28, 0.18 A, columns outward, centre 1.35 A outward).

Run as a script for an end-to-end check on the pilot stacks (independent generator settings, 0.16 A pixels):
    python site_predict.py results/agnostic.pt ~/Downloads/MolGenesis_HR_AFM_pilot
"""
import sys, os, json, ast, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import map_coordinates
WIDTH, STEP_A, CENTER_A = 28, 0.18, 1.35

class Net(nn.Module):
    def __init__(s, c=1, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))

def extract_site_patch(frame, pitch_A, site_rc_px, outward_xy):
    """28x28 patch at 0.18 A from a 2D frame with pixel size pitch_A. Returns (patch, valid_fraction)."""
    ux, uy = np.asarray(outward_xy, float) / np.hypot(*outward_xy)
    s = STEP_A / float(pitch_A)                                      # patch step in units of this image's pixels
    f = (np.arange(WIDTH) - (WIDTH - 1) / 2); left = f[:, None] * s; fwd = (f[None, :] + CENTER_A / STEP_A) * s
    rows = site_rc_px[0] + fwd * uy + left * ux; cols = site_rc_px[1] + fwd * ux - left * uy
    valid = (rows >= 0) & (rows <= frame.shape[0] - 1) & (cols >= 0) & (cols <= frame.shape[1] - 1)
    return map_coordinates(np.asarray(frame, float), np.stack([rows, cols]), order=1, mode="nearest"), float(valid.mean())

class SiteClassifier:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu"); self.classes = ck["classes"]; self.net = Net(); self.net.load_state_dict(ck["state"]); self.net.eval()
    def classify(self, frames, pitch_A, site_rc_px, outward_xy, both_mirrors=True):
        P = [extract_site_patch(f, pitch_A, site_rc_px, outward_xy) for f in frames]
        x = torch.tensor(np.stack([p for p, _ in P]), dtype=torch.float32)[:, None]
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
        with torch.no_grad():
            lp = F.log_softmax(self.net(x), 1)
            if both_mirrors: lp = torch.logaddexp(lp, F.log_softmax(self.net(x.flip(2)), 1)) - np.log(2)   # adsorption face unknown
        fused = F.softmax(lp.mean(0), 0).numpy()
        return dict(p=dict(zip(self.classes, fused.round(4).tolist())), top=self.classes[int(fused.argmax())],
                    per_frame=lp.exp().numpy(), valid=min(v for _, v in P))

def backbone_outward(xy, site, exclude=()):
    """Outward unit vector at an sp2 attachment carbon from its in-ring neighbours (backbone information only)."""
    d = np.linalg.norm(xy - xy[site], axis=1)
    nb = [i for i in np.where((d > 0.5) & (d < 1.75))[0] if i not in exclude]
    v = -sum((xy[i] - xy[site]) / d[i] for i in nb); return v / np.linalg.norm(v)

if __name__ == "__main__":
    clf = SiteClassifier(sys.argv[1]); root = os.path.expanduser(sys.argv[2]); ok = n = 0
    print(f"{'pilot sample':32s} truth   pred    p(truth)  top-3")
    for r in csv.DictReader(open(os.path.join(root, "manifest.csv"))):
        m = json.load(open(os.path.join(root, r["sample_id"], "metadata.json")))
        lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v
        xyz = np.array(lit(m["coords_A"])); scan = lit(m["scan"]); sym = m["symbols"]
        heavy_core = [i for i, s in enumerate(sym) if s != "H" and i not in m.get("group_indices", [])]
        site = m["attachment_index"]; grp = set(m.get("group_indices", [])) | {i for i, s in enumerate(sym) if s == "H"}
        out = backbone_outward(xyz[:, :2], site, exclude=grp)
        o, st = scan["origin_xyz_A"], scan["step_xyz_A"]
        rc = ((xyz[site, 1] - o[1]) / st[1], (xyz[site, 0] - o[0]) / st[0])
        stack = np.load(os.path.join(root, r["sample_id"], "df_clean.npy"))
        truth = {"CH2CH3": "CH2CH3"}.get(r["group"], r["group"])
        post = clf.classify(stack[[0]], st[0], rc, out)                     # closest frame only (far frames mislead, see STATUS)
        top3 = sorted(post["p"].items(), key=lambda kv: -kv[1])[:3]; n += 1; ok += post["top"] == truth
        print(f"{r['sample_id']:32s} {truth:7s} {post['top']:7s} {post['p'].get(truth, float('nan')):.2f}      {top3}")
    print(f"pilot end-to-end: {ok}/{n} correct (pilot was generated separately: 0.16 A pixels, clean, mixed cores)")
