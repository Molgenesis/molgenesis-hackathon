"""Train a small single-frame side-group classifier on simulations and score it ONCE on real labelled sites.

Treatment of the data (identical for simulated and real patches):
  - one frame at a time, height unknown to the model (a random plane of the simulated stack per draw);
  - each patch standardised on its own (no absolute Hz, no gain, no offset);
  - training-time degradations: random shift of the crop (up to 0.54 A in both directions), mirror,
    random blur, tilted background, noise;
  - optional in-image reference (--ref): the model also sees the median patch of the other edge sites of
    the SAME molecule in the SAME frame, and the difference to it.
Nothing is tuned on real data: the detection threshold comes from simulated validation backbones.
"""
import sys, pathlib, os, glob, csv, time, json, argparse, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "8")
from common import envfix  # noqa: F401
from common.paths import DATA, USER_REPO, JULIUS, RESULTS
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "COOH", "OCH3", "CHO", "Cl", "Br", "C=O"]
VAL = {"pyrene", "fluoranthene", "benzothiophene", "tetracenedione"}
TEST = {"pentacene", "diazapyrene", "quinacridone", "acridone"}
ap = argparse.ArgumentParser()
ap.add_argument("--ref", action="store_true"); ap.add_argument("--epochs", type=int, default=14)
ap.add_argument("--old", type=int, default=2, help="use every n-th batch of the existing dataset (0 = none)")
ap.add_argument("--tag", default="plain"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(8)
t0 = time.time()

# ---------------- data
P, L, M, C, SRC = [], [], [], [], []
for f in sorted(glob.glob(str(DATA / "sprint" / "lite_part*.npz"))):
    z = np.load(f)
    P.append(z["patch"]); L += z["label"].tolist(); M += [f"n{m}" for m in z["mol"].tolist()]; C += z["core"].tolist(); SRC += ["new"] * len(z["label"])
n_new = len(L)
if a.old and not a.ref:
    idx = USER_REPO / "data" / "MolGenesis_site_run" / "index"
    for d in sorted(p for p in idx.iterdir() if (p / "patches.npz").exists() and (p / "site_labels.csv").exists())[::a.old]:
        rows = {r["sample_id"]: r for r in csv.DictReader(open(d / "site_labels.csv", encoding="utf-8"))}
        z = np.load(d / "patches.npz")
        ids = [str(s) for s in z["sample_id"]]
        keep = [i for i, s in enumerate(ids) if s in rows and rows[s]["site_group"] in CLASSES]
        if not keep:
            continue
        hz = np.pad(z["clean_hz"][keep].astype(np.float16), ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
        P.append(hz); L += [rows[ids[i]]["site_group"] for i in keep]; M += [f"o{ids[i]}" for i in keep]
        C += [rows[ids[i]]["core"] for i in keep]; SRC += ["old"] * len(keep)
P = np.concatenate(P); L = np.array(L); M = np.array(M); C = np.array(C); SRC = np.array(SRC)
y = np.array([CLASSES.index(l) for l in L])
split = np.array(["val" if c in VAL else "test" if c in TEST else "train" for c in C])
print(f"loaded {len(L)} simulated site stacks ({n_new} new randomised, {len(L)-n_new} existing) in {time.time()-t0:.0f} s; new molecules {len(set(M[:n_new]))}")
print("  per class:", dict(collections.Counter(L.tolist())))
print("  per split:", dict(collections.Counter(split.tolist())))

REF = None
if a.ref:                                  # in-image reference: median over the sites of the same molecule
    REF = np.zeros_like(P)
    order = np.argsort(M, kind="stable"); bounds = np.flatnonzero(np.r_[True, M[order][1:] != M[order][:-1], True])
    for s, e in zip(bounds[:-1], bounds[1:]):
        ids = order[s:e]
        REF[ids] = np.median(P[ids].astype(np.float32), axis=0).astype(np.float16)

real = np.load(DATA / "sprint" / "real_patches.npz")
RP, RL, RM, RK, RS = real["patch"].astype(np.float32), real["label"], real["mol"], real["k"], real["site"]
RREF = np.zeros_like(RP)
for m in set(RM.tolist()):
    for k in set(RK[RM == m].tolist()):
        ids = np.flatnonzero((RM == m) & (RK == k))
        RREF[ids] = np.median(RP[ids], axis=0)


def gauss_blur(x, sigma):
    if sigma <= 0:
        return x
    r = 3; t = torch.arange(-r, r + 1, dtype=torch.float32); k = torch.exp(-t**2 / (2 * sigma**2)); k /= k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])


def std1(x):
    return (x - x.mean((-2, -1), keepdim=True)) / (x.std((-2, -1), keepdim=True) + 1e-6)


def prepare(x, ref, train, dx=0, dy=0):
    """x, ref: (B, 36, 36). Returns model input (B, C, 28, 28)."""
    B = x.shape[0]
    chans = [x] if ref is None else [x, ref]
    z = torch.stack(chans, 1)
    if train:
        z = gauss_blur(z, float(np.random.choice([0.0, 0.0, 0.6, 1.0, 1.4])))
        ox = torch.randint(1, 8, (B,)); oy = torch.randint(1, 8, (B,))
        z = torch.stack([z[i, :, oy[i]:oy[i] + 28, ox[i]:ox[i] + 28] for i in range(B)])
        flip = torch.rand(B) < 0.5
        z[flip] = z[flip].flip(2)
    else:
        z = z[:, :, 4 + dy:32 + dy, 4 + dx:32 + dx]
    s = std1(z[:, :1])
    if train:
        g = torch.linspace(-1, 1, 28)
        s = s + (torch.rand(B, 1, 1, 1) - .5) * 0.8 * g.view(1, 1, 1, -1) + (torch.rand(B, 1, 1, 1) - .5) * 0.8 * g.view(1, 1, -1, 1)
        s = s + torch.randn_like(s) * torch.rand(B, 1, 1, 1) * 0.25
        s = std1(s)
    if ref is None:
        return s
    r = z[:, 1:2]
    rs = std1(r)
    diff = (z[:, :1] - z[:, :1].mean((-2, -1), keepdim=True) - (r - r.mean((-2, -1), keepdim=True))) / (r.std((-2, -1), keepdim=True) + 1e-6)
    return torch.cat([s, rs, diff.clamp(-6, 6)], 1)


class Net(nn.Module):
    def __init__(self, cin, n):
        super().__init__()
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.b1, self.b2, self.b3 = block(cin, 24), block(24, 48), block(48, 96)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(192, n))
    def forward(self, x):
        x = F.max_pool2d(self.b1(x), 2); x = F.max_pool2d(self.b2(x), 2); x = self.b3(x)
        return self.head(torch.cat([x.mean((-2, -1)), x.amax((-2, -1))], 1))


net = Net(3 if a.ref else 1, len(CLASSES))
print("parameters:", sum(p.numel() for p in net.parameters()))
tr = np.flatnonzero(split == "train")
w = 1.0 / np.bincount(y[tr], minlength=len(CLASSES))[y[tr]]
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
steps = a.epochs * 150
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)


def batch(ids, train, dx=0, dy=0, planes=None):
    k = np.random.randint(0, 16, len(ids)) if planes is None else planes
    x = torch.from_numpy(P[ids, k].astype(np.float32))
    r = torch.from_numpy(REF[ids, k].astype(np.float32)) if a.ref else None
    return prepare(x, r, train, dx, dy)


def predict_sim(ids, plane):
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(ids), 1024):
            j = ids[s:s + 1024]
            out.append(torch.softmax(net(batch(j, False, planes=np.full(len(j), plane))), 1).numpy())
    return np.concatenate(out)


net.train()
for step in range(steps):
    ids = np.random.choice(tr, 256, p=w / w.sum())
    loss = F.cross_entropy(net(batch(ids, True)), torch.from_numpy(y[ids]), label_smoothing=0.05)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if (step + 1) % 300 == 0:
        print(f"  step {step+1}/{steps} loss {loss.item():.3f} ({time.time()-t0:.0f} s)", flush=True)
        net.train()

# ---------------- simulated held-out backbones
res = {"tag": a.tag, "ref": a.ref, "n_train": int(len(tr)), "n_new": int(n_new), "n_old": int(len(L) - n_new)}
for name in ("val", "test"):
    ids = np.flatnonzero(split == name)
    if not len(ids):
        continue
    pr = np.mean([predict_sim(ids, k) for k in (0, 4, 8, 12)], 0) if False else np.concatenate([predict_sim(ids, k) for k in (0, 5, 10, 15)])
    yy = np.tile(y[ids], 4)
    acc = float((pr.argmax(1) == yy).mean()); auc = float(roc_auc_score(yy != 0, 1 - pr[:, 0]))
    per = {c: f"{int(((pr.argmax(1) == i) & (yy == i)).sum())}/{int((yy == i).sum())}" for i, c in enumerate(CLASSES) if (yy == i).any()}
    res[f"sim_{name}"] = dict(n=int(len(yy)), accuracy=acc, auc_H_vs_not=auc, per_class=per)
    print(f"SIM {name}: single-frame accuracy {acc:.3f} over {len(yy)} (4 heights), AUC H-vs-not {auc:.3f}", per)
    if name == "val":
        thr = float(np.quantile(1 - pr[yy == 0, 0], 0.90))            # 10 % false alarms on simulated H sites
        res["threshold_from_sim_val"] = thr

# ---------------- real sites, scored once
def predict_real(ids):
    net.eval(); out = []
    with torch.no_grad():
        for dx in (-2, 0, 2):
            for dy in (-2, 0, 2):
                x = torch.from_numpy(RP[ids]); r = torch.from_numpy(RREF[ids]) if a.ref else None
                out.append(torch.softmax(net(prepare(x, r, False, dx, dy)), 1).numpy())
    return np.mean(out, 0)

pr_all = predict_real(np.arange(len(RL)))
keys = sorted(set(zip(RM.tolist(), RS.tolist())))
rows = []
for m, s in keys:
    ids = np.flatnonzero((RM == m) & (RS == s))
    first = ids[RK[ids] == 0]
    rows.append(dict(mol=m, site=int(s), label=str(RL[ids[0]]), n_frames=int(len(ids)),
                     p_first=pr_all[first[0]] if len(first) else pr_all[ids[0]], p_mean=pr_all[ids].mean(0)))
lab = np.array([r["label"] for r in rows]); mol = np.array([r["mol"] for r in rows]); pos = lab != "H"
def report(key, title):
    Pm = np.stack([r[key] for r in rows]); score = 1 - Pm[:, 0]; pred = np.array([CLASSES[i] for i in Pm.argmax(1)])
    auc = float(roc_auc_score(pos, score))
    rng = np.random.default_rng(0); mols = sorted(set(mol.tolist())); boots = []
    for _ in range(2000):
        pick = rng.choice(mols, len(mols)); ids = np.concatenate([np.flatnonzero(mol == m) for m in pick])
        if pos[ids].any() and (~pos[ids]).any():
            boots.append(roc_auc_score(pos[ids], score[ids]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    flag = score > thr
    out = dict(sites=int(len(lab)), auc=auc, ci95=[float(lo), float(hi)], threshold=thr,
               found=f"{int((flag & pos).sum())}/{int(pos.sum())}", false_alarms_on_H=f"{int((flag & ~pos).sum())}/{int((~pos).sum())}")
    for c in ("CH3", "halogen", "C=O"):
        m_ = lab == c
        right = (pred[m_] == c) if c != "halogen" else np.isin(pred[m_], ["Cl", "Br"])
        out[c] = dict(flagged=f"{int(flag[m_].sum())}/{int(m_.sum())}", named_right=f"{int(right.sum())}/{int(m_.sum())}",
                      named_as=dict(collections.Counter(pred[m_].tolist())))
    out["H_named_H"] = f"{int((pred[~pos] == 'H').sum())}/{int((~pos).sum())}"
    out["per_molecule"] = {m: dict(H_false_alarms=f"{int((flag & ~pos & (mol == m)).sum())}/{int((~pos & (mol == m)).sum())}",
                                    nonH_found=f"{int((flag & pos & (mol == m)).sum())}/{int((pos & (mol == m)).sum())}") for m in mols}
    print(f"REAL {title}: AUC H-vs-not {auc:.3f} [{lo:.2f}-{hi:.2f}] | found {out['found']} | false alarms on H {out['false_alarms_on_H']} | H named H {out['H_named_H']}")
    for c in ("CH3", "halogen", "C=O"):
        print(f"     {c}: flagged {out[c]['flagged']}, named right {out[c]['named_right']}, named as {out[c]['named_as']}")
    return out, score, pred
res["real_closest_frame"], score, pred = report("p_first", "closest frame per molecule")
res["real_all_frames_averaged"], score2, pred2 = report("p_mean", "all frames averaged")
(RESULTS / "sprint").mkdir(parents=True, exist_ok=True)
json.dump(res, open(RESULTS / "sprint" / f"result_{a.tag}.json", "w"), indent=1)
with open(RESULTS / "sprint" / f"real_sites_{a.tag}.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["mol", "site", "label", "n_frames", "score_not_H_closest", "predicted_closest", "score_not_H_all_frames", "predicted_all_frames"])
    for r, s1, p1, s2, p2 in zip(rows, score, pred, score2, pred2):
        wr.writerow([r["mol"], r["site"], r["label"], r["n_frames"], f"{s1:.4f}", p1, f"{s2:.4f}", p2])
torch.save(dict(state=net.state_dict(), classes=CLASSES, ref=a.ref), RESULTS / "sprint" / f"model_{a.tag}.pt")
print(f"total {time.time()-t0:.0f} s")
