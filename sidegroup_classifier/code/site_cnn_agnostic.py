""""Real-ready" side-group classifier: one frame at a time, no knowledge of absolute tip height, gain or offset.

Why: an experimental stack has 1-16 frames at UNKNOWN absolute heights, and its Hz scale differs from ppafm's.
The 16-channel model (site_cnn.py) cannot be applied to it. This one can:
  input  = ONE 28x28 site patch (any height), standardised by its own mean and std (gain/offset invariant)
  output = 8-way log-probabilities; frames of a stack are fused by averaging log-probabilities.
Reported on unseen cores: accuracy from a single frame at each height, and from fusing k frames.
This measures the price of not knowing the height - the number that matters before touching real scans.

Usage: python site_cnn_agnostic.py PACKS_DIR INDEX_DIR OUT_DIR [--epochs 25]
"""
import os, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
p = argparse.ArgumentParser(); p.add_argument("packs"); p.add_argument("index"); p.add_argument("out")
p.add_argument("--epochs", type=int, default=25); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
cat = pd.read_csv(os.path.join(a.index, "catalog.csv"))
cat = cat[(cat.registration_stress == 0) & cat.duplicate_of.isna()].reset_index(drop=True)
X = np.zeros((len(cat), 16, 28, 28), np.float16); have = np.zeros(len(cat), bool); pos = {s: i for i, s in enumerate(cat.sample_id)}
for b in sorted(cat.batch.unique()):
    f = os.path.join(a.packs, f"{b:03d}.npz")
    if os.path.exists(f):
        d = np.load(f)
        for s, x in zip(d["sample_id"], d["noisy"]):
            if s in pos: X[pos[s]] = x; have[pos[s]] = True
cat = cat[have].reset_index(drop=True); X = torch.from_numpy(X[have].astype(np.float32))
y = torch.from_numpy(cat.site_group.map({c: i for i, c in enumerate(CLASSES)}).values)

class Net(nn.Module):
    def __init__(s, c=1, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def norm(x):                                                         # x [B,1,28,28] -> per-patch standardisation
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
def plane(idx, k, train=False):
    x = X[idx, k][:, None].to(dev) if np.isscalar(k) else X[idx, torch.as_tensor(k)][:, None].to(dev)
    if train:
        if torch.rand(1).item() < 0.5: x = x.flip(2)
        dy, dx = np.random.randint(-2, 3, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        x = x + 0.1 * x.std() * torch.randn_like(x)
    return norm(x)
model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where((cat.split == "train").values)[0]; iva = np.where((cat.split == "val").values)[0]
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * (len(itr) // 128 + 1))
def all_logp(idx):                                                   # [N,16,8] log-probabilities, one per height
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]; out.append(torch.stack([F.log_softmax(model(plane(b, k)), 1).cpu() for k in range(16)], 1))
    return torch.cat(out)
best, t0 = (0, None), time.time()
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(itr)
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128]; k = np.random.randint(0, 16, len(b))
        loss = F.cross_entropy(model(plane(b, k, True)), y[b].to(dev), label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 3 == 2 or ep == a.epochs - 1:
        sub = iva[::3]; acc = (all_logp(sub).mean(1).argmax(1) == y[sub]).float().mean().item()
        if acc > best[0]: best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"epoch {ep:2d} loss {loss.item():.3f} val(fused16) {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1]); torch.save(dict(state=best[1], classes=CLASSES), os.path.join(a.out, "agnostic.pt"))
res = {}
rng = np.random.default_rng(0)
for sp in ["val", "test", "challenge"]:
    idx = np.where(((cat.split == sp) & (cat.variant == "base")).values)[0]; LP = all_logp(idx); yy = y[idx]
    r = dict(n=int(len(idx)), single_frame={f"plane{k}": float((LP[:, k].argmax(1) == yy).float().mean()) for k in (0, 3, 6, 9, 12, 15)})
    r["single_frame_mean"] = float(np.mean([(LP[:, k].argmax(1) == yy).float().mean().item() for k in range(16)]))
    for nk in (2, 3, 5, 8, 16):                                         # fuse nk frames at random unknown heights
        accs = []
        for _ in range(5):
            ks = np.stack([rng.choice(16, nk, replace=False) for _ in range(len(idx))])
            accs.append((torch.gather(LP, 1, torch.as_tensor(ks)[:, :, None].expand(-1, -1, 8)).mean(1).argmax(1) == yy).float().mean().item())
        r[f"fused_{nk}_frames"] = float(np.mean(accs))
    pr = LP.mean(1).argmax(1)
    r["per_class_fused16"] = {c: float((pr[yy == i] == i).float().mean()) for i, c in enumerate(CLASSES)}
    res[sp] = r
json.dump(res, open(os.path.join(a.out, "agnostic.json"), "w"), indent=1); print(json.dumps(res, indent=1))
