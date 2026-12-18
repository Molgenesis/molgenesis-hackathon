"""Ghazal's ten-class union recipe (sidegroup_classifier/code/site_cnn_union.py), with optional EXTRA training views.

    python union_plus.py OUT_DIR --tag base  --seed 0
    python union_plus.py OUT_DIR --tag new   --seed 0 --new
    python union_plus.py OUT_DIR --tag shift --seed 0 --new --shifts
    python union_plus.py OUT_DIR --tag lite  --seed 0 --lite
    python union_plus.py OUT_DIR --tag both  --seed 0 --new --lite

Everything that defines the recipe is copied from her script unchanged: network, normalisation, augmentation, optimiser,
learning-rate schedule, class-balanced sampling (sqrt), label smoothing, 24 epochs, and the rule that picks the epoch
(mean of the accuracy on HER two simulated validation sets). What is added:

  --new      Samuel's new simulated site views (MolGenesis_AFM_Controls: train + train_relief only, noisy, planes 0-3)
  --shifts   for those new views, the closest plane is drawn at random from its five positions (original + the four
             shifted crops of train_shifts.npz); the other planes have no shifted crops in that file
  --lite     randomised-tip simulations made on 18 Dec (realsim/sprint/gen_lite.py), planes 0-3, centre crop 28 x 28;
             backbones that are validation or test backbones anywhere are left out

The optimiser budget is the same in every arm: the number of steps per epoch is fixed to the value her rule gives for
the baseline pool (legacy release + AI3D), so added data changes what is sampled, not how long the model trains.
Diagnostic sets (control, toat_probe, h2pc_sensitivity, stress_*, focus_*) are never read for training or selection;
the new dataset's val split and its simulated 'control' set are scored at the end for reporting only.
"""
import sys, pathlib; sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common import envfix, paths  # noqa
import os, json, argparse, time, csv, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "halogen", "C=O"]
LITE_HELD = {"pyrene", "fluoranthene", "pentacene", "diazapyrene", "quinacridone", "acridone", "carbazole", "benzothiophene",
             "tetracenedione", "TOAT", "H2Pc", "PTCDA"}
p = argparse.ArgumentParser(); p.add_argument("out")
p.add_argument("--epochs", type=int, default=24); p.add_argument("--seed", type=int, default=0)
p.add_argument("--balance", default="sqrt", choices=["sqrt", "full"]); p.add_argument("--tag", default="union")
p.add_argument("--new", action="store_true"); p.add_argument("--shifts", action="store_true"); p.add_argument("--lite", action="store_true")
p.add_argument("--threads", type=int, default=4); a = p.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cpu"
PACKS, INDEX, AI3D = paths.DATA / "team" / "packs", paths.SITE_RUN, paths.DATA / "team" / "ai3d_patches.npz"

# ---------------------------------------------------------------- her two training sets, exactly as in her script
cat = pd.read_csv(INDEX / "catalog.csv"); cat = cat[(cat.registration_stress == 0) & cat.duplicate_of.isna()].reset_index(drop=True)
X = np.zeros((len(cat), 4, 28, 28), np.float32); have = np.zeros(len(cat), bool); pos = {s: i for i, s in enumerate(cat.sample_id)}
for b in sorted(cat.batch.unique()):
    f = PACKS / f"{b:03d}.npz"
    if f.exists():
        d = np.load(f)
        for s, x in zip(d["sample_id"], d["noisy"]):
            if s in pos: X[pos[s]] = x[:4]; have[pos[s]] = True
cat = cat[have].reset_index(drop=True); X1 = X[have]; y1 = cat.site_group.map({c: i for i, c in enumerate(CLASSES)}).values; s1 = cat.split.values
d = np.load(AI3D); jc = [str(c) for c in d["classes"]]; X2 = d["X"][:, :3].astype(np.float32); X2 = np.concatenate([X2, X2[:, 2:3]], 1)
y2 = np.array([CLASSES.index(jc[i]) for i in d["y"]]); s2 = np.where(d["split"] == "val", "val2", "train")
Xs, ys, ss, srcs = [X1, X2], [y1, y2], [s1, s2], [np.zeros(len(y1), int), np.ones(len(y2), int)]
base_train = int((s1 == "train").sum() + (s2 == "train").sum())

# ---------------------------------------------------------------- optional extra views
def read_new(tag, key="noisy_hz"):
    D = paths.AFM_CONTROLS / "dataset"
    rows = list(csv.DictReader(open(D / f"{tag}.csv", encoding="utf-8")))
    with np.load(D / f"{tag}.npz", allow_pickle=False) as z:
        assert z["sample_id"].tolist() == [r["sample_id"] for r in rows], tag
        x = z[key][:, :4].astype(np.float32)
    return x, np.array([CLASSES.index(r["label"]) for r in rows]), rows
SH = None; new_row = None
if a.new:
    xa, ya, ra = read_new("train"); xb, yb, rb = read_new("train_relief")
    X3, y3 = np.concatenate([xa, xb]), np.concatenate([ya, yb])
    Xs.append(X3); ys.append(y3); ss.append(np.array(["train"] * len(y3))); srcs.append(np.full(len(y3), 2))
    if a.shifts:
        with np.load(paths.AFM_CONTROLS / "dataset" / "train_shifts.npz", allow_pickle=False) as z:
            assert z["sample_id"].tolist() == [r["sample_id"] for r in ra + rb]
            SH = torch.from_numpy(z["noisy_hz"][:, :, 0].astype(np.float32))          # [5060, 4 positions, 28, 28], closest plane
if a.lite:
    P, L = [], []
    for f in sorted(glob.glob(str(paths.DATA / "sprint" / "lite_part*.npz"))):
        with np.load(f, allow_pickle=False) as z:
            keep = ~np.isin(z["core"], list(LITE_HELD))
            P.append(z["patch"][keep][:, :4, 4:32, 4:32].astype(np.float32)); L.append(z["label"][keep])
    X4 = np.concatenate(P); lab = np.concatenate(L); lab = np.where(np.isin(lab, ["Cl", "Br", "F"]), "halogen", lab)
    y4 = np.array([CLASSES.index(c) for c in lab])
    Xs.append(X4); ys.append(y4); ss.append(np.array(["train"] * len(y4))); srcs.append(np.full(len(y4), 3))
Xall = torch.from_numpy(np.concatenate(Xs)); y = torch.from_numpy(np.concatenate(ys)); split = np.concatenate(ss); src = np.concatenate(srcs)
if SH is not None:
    new_row = np.full(len(y), -1); new_row[src == 2] = np.arange(int((src == 2).sum()))
isbase = np.r_[cat.variant.values == "base", np.zeros(len(y) - len(cat), bool)]
print(f"legacy {len(y1)}  ai3d {len(y2)}  new {int((src == 2).sum())}  lite {int((src == 3).sum())}  | classes in training: " +
      ", ".join(f"{c} {int(((y.numpy() == i) & (split == 'train')).sum())}" for i, c in enumerate(CLASSES)), flush=True)

class Net(nn.Module):
    def __init__(s, c=1, n=10, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def norm(x): return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
G = torch.arange(-3, 4, dtype=torch.float32)
def blur(x, sig):
    k = torch.exp(-G ** 2 / (2 * sig ** 2)); k = (k / k.sum()).to(x.device)
    return F.conv2d(F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), k[None, None, None, :]), k[None, None, :, None], padding=(3, 0))
def batch(idx, k, train=False):
    idx = np.asarray(idx); k = np.asarray(k)
    x = Xall[torch.as_tensor(idx), torch.as_tensor(k)][:, None].to(dev)
    if train and SH is not None:                                             # shifted crops of the new views (closest plane only)
        pick = np.random.randint(0, 5, len(idx)); use = (new_row[idx] >= 0) & (k == 0) & (pick > 0)
        if use.any(): x[torch.as_tensor(np.where(use)[0]), 0] = SH[torch.as_tensor(new_row[idx][use]), torch.as_tensor(pick[use] - 1)]
    if train:
        x = norm(x)
        if torch.rand(1).item() < 0.5: x = x.flip(2)
        dy, dx = np.random.randint(-2, 3, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        if torch.rand(1).item() < 0.7: x = blur(x, float(np.random.uniform(0.4, 1.4)))
        t = torch.linspace(-1, 1, 28, device=dev); x = x + 0.15 * (torch.randn(len(x), 1, 1, 1, device=dev) * t[None, None, :, None] + torch.randn(len(x), 1, 1, 1, device=dev) * t[None, None, None, :])
        x = x + float(np.random.uniform(0.02, 0.25)) * torch.randn_like(x)
    return norm(x)
model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where(split == "train")[0]; cnt = np.bincount(y[itr].numpy(), minlength=len(CLASSES)); wts = 1.0 / (np.sqrt(cnt[y[itr].numpy()]) if a.balance == "sqrt" else cnt[y[itr].numpy()]); wts /= wts.sum()
steps = base_train // 128                                                    # her rule on the BASELINE pool: identical budget in every arm
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * steps)
def logp(idx, k=0):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): b = idx[i:i + 512]; out.append(F.log_softmax(model(batch(b, np.full(len(b), k))), 1).cpu())
    return torch.cat(out)
def acc(idx, k=0): return float((logp(idx, k).argmax(1) == y[idx]).float().mean()) if len(idx) else float("nan")
iv1, iv2 = np.where((split == "val") & isbase)[0], np.where(split == "val2")[0]
best, t0, curve = (0, None), time.time(), []
print(f"train rows {len(itr)} (baseline pool {base_train}), steps/epoch {steps}, epochs {a.epochs}, seed {a.seed}", flush=True)
for ep in range(a.epochs):
    model.train()
    for _ in range(steps):
        b = np.random.choice(itr, 128, p=wts); k = np.random.randint(0, 4, len(b))
        loss = F.cross_entropy(model(batch(b, k, True)), y[b].to(dev), label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 3 == 2 or ep == a.epochs - 1:
        a1, a2 = acc(iv1), acc(iv2); sc = 0.5 * (a1 + a2); curve.append(dict(epoch=ep, val_legacy=a1, val_ai3d=a2))
        if sc > best[0]: best = (sc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        print(f"epoch {ep:2d} loss {loss.item():.3f} val legacy {a1:.4f} val ai3d {a2:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1]); os.makedirs(a.out, exist_ok=True)
torch.save(dict(state=best[1], classes=CLASSES, args=vars(a)), os.path.join(a.out, a.tag + f"_s{a.seed}.pt"))
res = dict(args=vars(a), picked_epoch=int(best[2]), val_score=float(best[0]), curve=curve, train_seconds=round(time.time() - t0),
           train_counts={c: int(((y.numpy() == i) & (split == "train")).sum()) for i, c in enumerate(CLASSES)})
for name, idx in [("legacy_val_cores", iv1), ("legacy_test_cores", np.where((split == "test") & isbase)[0]),
                  ("legacy_challenge_cores", np.where((split == "challenge") & isbase)[0]), ("ai3d_val_molecules", iv2)]:
    LP = logp(idx); pr = LP.argmax(1); yy = y[idx]
    rec = [float(((pr == i) & (yy == i)).sum() / (yy == i).sum()) for i in range(len(CLASSES)) if (yy == i).sum()]
    res[name] = dict(n=int(len(idx)), top1=float((pr == yy).float().mean()), balanced_acc=float(np.mean(rec)), h_vs_substituent=float(((pr == 0) == (yy == 0)).float().mean()),
                     per_class={c: [int(((pr == i) & (yy == i)).sum()), int((yy == i).sum())] for i, c in enumerate(CLASSES) if (yy == i).sum()})

# ---------------------------------------------------------------- reporting only: the new dataset's simulated val and 'control' sets
def auc(yb, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1, n0 = yb.sum(), (~yb).sum(); return float((r[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def score_new(tags):
    xs, yy = [], []
    for t in tags:
        x, yl, _ = read_new(t); xs.append(x[:, 0]); yy.append(yl)
    x = torch.from_numpy(np.concatenate(xs))[:, None]; yy = np.concatenate(yy); out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), 512): out.append(F.softmax(model(norm(x[i:i + 512])), 1))
    P = torch.cat(out).numpy(); pr = P.argmax(1)
    rec = [float(((pr == i) & (yy == i)).sum() / (yy == i).sum()) for i in range(len(CLASSES)) if (yy == i).sum()]
    return dict(n=int(len(yy)), detection_auc=auc(yy != 0, 1 - P[:, 0]), top1=float((pr == yy).mean()), balanced_acc=float(np.mean(rec)),
                per_class={c: [int(((pr == i) & (yy == i)).sum()), int((yy == i).sum())] for i, c in enumerate(CLASSES) if (yy == i).sum()})
res["new_val_plane0"] = score_new(["val", "val_relief"])
res["new_test_plane0"] = score_new(["test", "test_relief"])
res["new_simulated_control_plane0_DIAGNOSTIC"] = score_new(["control"])
json.dump(res, open(os.path.join(a.out, a.tag + f"_s{a.seed}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("curve", "args")}, indent=1)[:3000])
