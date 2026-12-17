"""One single-frame site model for the UNION of the two training sets: 10 classes.

    python site_cnn_union.py PACKS_DIR INDEX_DIR AI3D_PATCHES.npz OUT_DIR [--epochs 24]

  our site release (afm-site-v2)      H, CH3, CH2CH3, OH, NH2, CHO, COOH, OCH3      21.7k stacks, 26 cores
  team AI3D stacks (Julius's patches) H, OH, OCH3, COOH + halogen and C=O           4.5k sites, 77 molecules
Julius's detector cannot name CH3 / NH2 / CHO (absent from AI3D); ours cannot name halogen / C=O. This model can name all.
Only frames within 0.3 A of the closest are used (planes 0-3 of ours at 0.1 A, frames 0-2 of AI3D at 0.15 A): that is the
range in which the simulation-trained models transfer to real frames (docs, section 6.5). Input is one 28x28 patch,
standardised by its own mean and std. Both sets contribute H and oxygen classes, so "which simulator" does not give the
class away; sampling is class-balanced.
"""
import os, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3", "halogen", "C=O"]
p = argparse.ArgumentParser(); p.add_argument("packs"); p.add_argument("index"); p.add_argument("ai3d"); p.add_argument("out")
p.add_argument("--epochs", type=int, default=24); p.add_argument("--seed", type=int, default=0)
p.add_argument("--balance", default="sqrt", choices=["sqrt", "full"]); p.add_argument("--tag", default="union"); a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "mps" if torch.backends.mps.is_available() else "cpu"
cat = pd.read_csv(os.path.join(a.index, "catalog.csv")); cat = cat[(cat.registration_stress == 0) & cat.duplicate_of.isna()].reset_index(drop=True)
X = np.zeros((len(cat), 4, 28, 28), np.float32); have = np.zeros(len(cat), bool); pos = {s: i for i, s in enumerate(cat.sample_id)}
for b in sorted(cat.batch.unique()):
    f = os.path.join(a.packs, f"{b:03d}.npz")
    if os.path.exists(f):
        d = np.load(f)
        for s, x in zip(d["sample_id"], d["noisy"]):
            if s in pos: X[pos[s]] = x[:4]; have[pos[s]] = True
cat = cat[have].reset_index(drop=True); X1 = X[have]; y1 = cat.site_group.map({c: i for i, c in enumerate(CLASSES)}).values; s1 = cat.split.values
d = np.load(a.ai3d); jc = [str(c) for c in d["classes"]]; X2 = d["X"][:, :3].astype(np.float32); X2 = np.concatenate([X2, X2[:, 2:3]], 1)   # 4 slots; slot 3 repeats frame 2
y2 = np.array([CLASSES.index(jc[i]) for i in d["y"]]); s2 = np.where(d["split"] == "val", "val2", "train")
Xall = torch.from_numpy(np.concatenate([X1, X2])); y = torch.from_numpy(np.concatenate([y1, y2])); split = np.concatenate([s1, s2]); src = np.r_[np.zeros(len(y1), int), np.ones(len(y2), int)]
print(f"ours {len(y1)}  ai3d {len(y2)}  classes in training: " + ", ".join(f"{c} {int(((y.numpy() == i) & (split == 'train')).sum())}" for i, c in enumerate(CLASSES)), flush=True)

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
    x = Xall[torch.as_tensor(idx), torch.as_tensor(k)][:, None].to(dev)
    if train:
        x = norm(x)
        if torch.rand(1).item() < 0.5: x = x.flip(2)
        dy, dx = np.random.randint(-2, 3, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        if torch.rand(1).item() < 0.7: x = blur(x, float(np.random.uniform(0.4, 1.4)))          # both simulators blurred to a common, random resolution
        t = torch.linspace(-1, 1, 28, device=dev); x = x + 0.15 * (torch.randn(len(x), 1, 1, 1, device=dev) * t[None, None, :, None] + torch.randn(len(x), 1, 1, 1, device=dev) * t[None, None, None, :])
        x = x + float(np.random.uniform(0.02, 0.25)) * torch.randn_like(x)
    return norm(x)
model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where(split == "train")[0]; cnt = np.bincount(y[itr].numpy(), minlength=len(CLASSES)); wts = 1.0 / (np.sqrt(cnt[y[itr].numpy()]) if a.balance == "sqrt" else cnt[y[itr].numpy()]); wts /= wts.sum()   # sqrt: soft class balance; full: every class equally often
steps = len(itr) // 128; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * steps)
def logp(idx, k=0):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): b = idx[i:i + 512]; out.append(F.log_softmax(model(batch(b, np.full(len(b), k))), 1).cpu())
    return torch.cat(out)
def acc(idx, k=0): return float((logp(idx, k).argmax(1) == y[idx]).float().mean()) if len(idx) else float("nan")
iv1, iv2 = np.where((split == "val") & (np.r_[cat.variant.values == "base", np.zeros(len(y2), bool)]))[0], np.where(split == "val2")[0]
best, t0 = (0, None), time.time()
for ep in range(a.epochs):
    model.train()
    for _ in range(steps):
        b = np.random.choice(itr, 128, p=wts); k = np.random.randint(0, 4, len(b))
        loss = F.cross_entropy(model(batch(b, k, True)), y[b].to(dev), label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 3 == 2 or ep == a.epochs - 1:
        a1, a2 = acc(iv1), acc(iv2); sc = 0.5 * (a1 + a2)
        if sc > best[0]: best = (sc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"epoch {ep:2d} loss {loss.item():.3f} val ours {a1:.4f} val ai3d {a2:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1]); os.makedirs(a.out, exist_ok=True); torch.save(dict(state=best[1], classes=CLASSES), os.path.join(a.out, a.tag + ".pt"))
res = {}
for name, idx in [("ours_val_cores", iv1), ("ours_test_cores", np.where((split == "test") & np.r_[cat.variant.values == "base", np.zeros(len(y2), bool)])[0]),
                  ("ours_challenge_cores", np.where((split == "challenge") & np.r_[cat.variant.values == "base", np.zeros(len(y2), bool)])[0]), ("ai3d_val_molecules", iv2)]:
    LP = logp(idx); pr = LP.argmax(1); yy = y[idx]
    rec = [float(((pr == i) & (yy == i)).sum() / (yy == i).sum()) for i in range(len(CLASSES)) if (yy == i).sum()]
    res[name] = dict(n=int(len(idx)), top1=float((pr == yy).float().mean()), balanced_acc=float(np.mean(rec)), h_vs_substituent=float(((pr == 0) == (yy == 0)).float().mean()),
                     per_class={c: [int(((pr == i) & (yy == i)).sum()), int((yy == i).sum())] for i, c in enumerate(CLASSES) if (yy == i).sum()},
                     top1_plane3=acc(idx, 3) if "ours" in name else acc(idx, 2))
json.dump(res, open(os.path.join(a.out, a.tag + ".json"), "w"), indent=1); print(json.dumps(res, indent=1))
