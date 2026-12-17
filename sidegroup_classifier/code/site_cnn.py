"""Side-group classifier on the full matched side-group release (afm-site-v2, batches 004-231).

Eight classes that matter for C/H/N/O meteorite organics: H, CH3, CH2CH3, OH, NH2, CHO, COOH, OCH3.
Fixed scaffold split from catalog.csv (train / val / test / challenge cores never overlap).
Trains a small CNN on noisy 16-height 28x28 site patches, then:
  * compares with the ExtraTrees baseline already in the release index (same held-out base scans),
  * temperature-scales on the validation cores and reports calibration (ECE) on unseen cores,
  * builds split-conformal prediction sets (calibrated on val cores) and checks coverage on test / challenge cores,
  * ablates the number of heights (closest plane, 3 planes, all 16) and a "height-shape only" input.

Usage: python site_cnn.py PACKS_DIR INDEX_DIR OUT_DIR [--epochs 30] [--heights all|one|three] [--tag NAME]
"""
import sys, os, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
p = argparse.ArgumentParser()
p.add_argument("packs"); p.add_argument("index"); p.add_argument("out")
p.add_argument("--epochs", type=int, default=30); p.add_argument("--heights", default="all")
p.add_argument("--tag", default="cnn16"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--hdrop", action="store_true", help="random height-offset + gain/offset augmentation (sim-to-real robustness)")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

# ---------- data ----------
cat = pd.read_csv(os.path.join(a.index, "catalog.csv"))
cat = cat[(cat.registration_stress == 0) & cat.duplicate_of.isna()].reset_index(drop=True)
X = np.zeros((len(cat), 16, 28, 28), np.float16); have = np.zeros(len(cat), bool)
pos = {s: i for i, s in enumerate(cat.sample_id)}
for b in sorted(cat.batch.unique()):
    f = os.path.join(a.packs, f"{b:03d}.npz")
    if not os.path.exists(f): continue
    d = np.load(f)
    for s, x in zip(d["sample_id"], d["noisy"]):
        if s in pos: X[pos[s]] = x; have[pos[s]] = True
cat = cat[have].reset_index(drop=True); X = X[have]
y = cat.site_group.map({c: i for i, c in enumerate(CLASSES)}).values
print("loaded", X.shape, "batches", cat.batch.nunique(), "| split counts", cat.split.value_counts().to_dict(), flush=True)

hsel = {"all": list(range(16)), "three": [0, 5, 10], "one": [0]}[a.heights]
tr = (cat.split == "train").values
mu, sd = float(X[tr][:, hsel].astype(np.float32).mean()), float(X[tr][:, hsel].astype(np.float32).std())
Xt = torch.from_numpy(X.astype(np.float32)); yt = torch.from_numpy(y)

class Net(nn.Module):
    def __init__(s, c, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w)
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * w * 2, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2))
        return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))

def prep(x, train):
    x = x[:, hsel]
    if train:
        if torch.rand(1).item() < 0.5: x = x.flip(2)                      # mirror about the outward axis
        dy, dx = np.random.randint(-2, 3, 2)                               # +-0.36 A site-localisation error
        x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        if a.hdrop:
            g = 1 + 0.25 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) * 2 - 1)   # unknown gain (amplitude, tip)
            o = 0.5 * torch.randn(x.shape[0], 1, 1, 1, device=x.device)                 # unknown offset (background)
            x = x * g + o
        x = x + 0.15 * sd * torch.randn_like(x)
    return (x - mu) / sd

def logits_of(model, idx):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            out.append(model(prep(Xt[idx[i:i + 512]].to(dev), False)).cpu())
    return torch.cat(out)

model = Net(len(hsel)).to(dev)
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where(tr)[0]; iva = np.where((cat.split == "val").values)[0]
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * (len(itr) // 128 + 1))
cw = torch.tensor(len(itr) / (8 * np.bincount(y[itr], minlength=8)), dtype=torch.float32).to(dev)
best, t0 = (0, None), time.time()
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(itr)
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128]
        loss = F.cross_entropy(model(prep(Xt[b].to(dev), True)), yt[b].to(dev), weight=cw, label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    acc = (logits_of(model, iva).argmax(1) == yt[iva]).float().mean().item()
    if acc > best[0]: best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    print(f"epoch {ep:2d} loss {loss.item():.3f} val {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1])
torch.save(dict(state=best[1], classes=CLASSES, heights=hsel, mu=mu, sd=sd), os.path.join(a.out, a.tag + ".pt"))

# ---------- evaluation ----------
L = logits_of(model, np.arange(len(cat)))
# temperature on validation cores only
T = torch.ones(1, requires_grad=True); o2 = torch.optim.LBFGS([T], lr=0.1, max_iter=100)
def clo():
    o2.zero_grad(); l = F.cross_entropy(L[iva] / T, yt[iva]); l.backward(); return l
o2.step(clo); T = float(T.detach())
P = F.softmax(L / T, 1).numpy(); pred = P.argmax(1)
cat["pred"] = [CLASSES[i] for i in pred]; cat["conf"] = P.max(1); cat["correct"] = pred == y
for i, c in enumerate(CLASSES): cat["p_" + c] = P[:, i]

def ece(conf, ok, nb=10):
    e = 0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)

# split-conformal (APS-free, simple LAC score 1 - p_true), calibrated on val cores
def qhat(alpha):
    s = 1 - P[iva, y[iva]]; n = len(s)
    return float(np.quantile(s, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
res = dict(tag=a.tag, heights=a.heights, n_total=int(len(cat)), temperature=T, val_best=best[0], splits={})
for sp in ["val", "test", "challenge"]:
    for sub in ["base", "all"]:
        m = (cat.split == sp).values & ((cat.variant == "base").values if sub == "base" else True)
        if not m.any(): continue
        r = dict(n=int(m.sum()), top1=float(cat.correct[m].mean()), ece=ece(cat.conf[m].values, cat.correct[m].values),
                 top2=float((np.argsort(-P[m], 1)[:, :2] == y[m][:, None]).any(1).mean()),
                 per_class={c: float(cat.correct[m & (y == i)].mean()) for i, c in enumerate(CLASSES) if (m & (y == i)).any()},
                 per_core={c: [int((m & (cat.core == c).values).sum()), float(cat.correct[m & (cat.core == c).values].mean())] for c in sorted(cat.core[m].unique())})
        for al in (0.10, 0.05):
            S = (1 - P[m]) <= qhat(al)
            r[f"conformal_{int(100 * (1 - al))}"] = dict(coverage=float(S[np.arange(m.sum()), y[m]].mean()), mean_size=float(S.sum(1).mean()),
                                                           singletons=float((S.sum(1) == 1).mean()), empty=float((S.sum(1) == 0).mean()))
        # selective accuracy: what we get if we only answer when confident
        for th in (0.8, 0.9, 0.95):
            k = m & (cat.conf.values >= th); r[f"answer_if_conf>={th}"] = dict(answered=float(k.sum() / m.sum()), accuracy=float(cat.correct[k].mean()) if k.any() else None)
        res["splits"][f"{sp}_{sub}"] = r
        cm = pd.crosstab(pd.Categorical(cat.site_group[m], CLASSES), pd.Categorical(cat.pred[m], CLASSES), dropna=False)
        cm.to_csv(os.path.join(a.out, f"{a.tag}_confusion_{sp}_{sub}.csv"))
# accuracy vs how deep the attachment carbon sits (the "recessed" failure mode) on held-out cores
m = cat.split.isin(["test", "challenge"]).values
bins = pd.cut(cat.site_z_A[m], [-9, -0.8, -0.35, 9], labels=["recessed(<-0.8A)", "middle", "high(>=-0.35A)"])
res["heldout_by_site_depth"] = {str(k): [int(v.sum()), float(v.mean())] for k, v in cat.correct[m].groupby(bins, observed=True)}
res["heldout_by_variant"] = {str(k): [int(v.sum()), float(v.mean())] for k, v in cat.correct[m].groupby(cat.variant[m])}
res["heldout_abs_tilt"] = {str(k): [int(len(v)), float(v.mean())] for k, v in cat.correct[m].groupby(cat.tilt_deg[m].abs().round(0))}
json.dump(res, open(os.path.join(a.out, a.tag + ".json"), "w"), indent=1)
cat[["sample_id", "batch", "split", "core", "variant", "site_group", "pred", "conf", "correct", "site_z_A", "tilt_deg"] + ["p_" + c for c in CLASSES]].to_csv(os.path.join(a.out, a.tag + "_predictions.csv"), index=False)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "top1", "top2", "ece", "conformal_90", "per_class")} for k, v in res["splits"].items()}, indent=1))
print("depth", res["heldout_by_site_depth"]); print("T", T)
