"""Single-frame site model trained on the matched set (gen_matched.py): the simulator, pixel size, blur, patch code and
site labels are exactly those of the real-data pipeline; geometries are 3D (out-of-plane H and sp3 carbons included).

    python site_cnn_matched.py MATCHED.npz OUT_DIR [--epochs 30] [--tag matched] [--frames 1|2]

Classes are Julius's nine: H, CH3, OH, NH2, halogen, C=O, COOH, CHO, OCH3.
Each training sample is one site at ONE random tip height (of nine between 7.1 and 10.3 A) and at random either its exact
position or the position with a pose error (0.3 A, 10 deg), so the model has to work at whatever height and with whatever
registration error the pose fit gives. --frames 2 adds the frame 0.4 A higher as a second channel.
Validation and model selection are on held-out CORES of the simulated set only; real sites are never used here.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("out"); p.add_argument("--epochs", type=int, default=30); p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="matched"); p.add_argument("--frames", type=int, default=1); a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "mps" if torch.backends.mps.is_available() else "cpu"
d = np.load(a.data); X = d["X"]; y = torch.from_numpy(d["y"].astype(np.int64)); CLASSES = [str(c) for c in d["classes"]]; split = d["split"]; sp3 = d["sp3"].astype(bool); core = d["core"]
NH = X.shape[2]; KMAX = NH - (1 if a.frames == 2 else 0)
print(f"{len(y)} sites, {len(set(d['mol']))} molecules, heights {np.round(d['heights'], 1).tolist()}; train classes: " + ", ".join(f"{c} {int(((y.numpy() == i) & (split == 'train')).sum())}" for i, c in enumerate(CLASSES)), flush=True)

class Net(nn.Module):
    def __init__(s, c=1, n=9, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
def norm(x): return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
G = torch.arange(-3, 4, dtype=torch.float32)
def blur(x, sig):
    k = torch.exp(-G ** 2 / (2 * sig ** 2)); k = (k / k.sum()).to(x.device); c = x.shape[1]
    x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), k[None, None, None, :].repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), k[None, None, :, None].repeat(c, 1, 1, 1), groups=c)
def batch(idx, k, jit, train=False):
    idx, k, jit = np.asarray(idx), np.asarray(k), np.asarray(jit)
    x = X[idx, jit, k][:, None] if a.frames == 1 else np.stack([X[idx, jit, k], X[idx, jit, k + 1]], 1)
    x = torch.from_numpy(x.astype(np.float32)).to(dev)
    if train:
        x = norm(x)
        if torch.rand(1).item() < 0.5: x = x.flip(2)                                         # the other adsorption face (mirror across the outward axis)
        dy, dx = np.random.randint(-2, 3, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))
        if torch.rand(1).item() < 0.6: x = blur(x, float(np.random.uniform(0.4, 1.6)))       # tip sharpness differs from the simulation
        t = torch.linspace(-1, 1, 28, device=dev); n = len(x)
        x = x + 0.25 * (torch.randn(n, 1, 1, 1, device=dev) * t[None, None, :, None] + torch.randn(n, 1, 1, 1, device=dev) * t[None, None, None, :])   # background slope (frames are not high-passed)
        x = x * (1 + 0.3 * torch.randn(n, 1, 1, 1, device=dev) * t[None, None, None, :].abs())                                                         # contrast change along the outward axis
        x = x + float(np.random.uniform(0.02, 0.3)) * torch.randn_like(x)
    return norm(x)
model = Net(a.frames, len(CLASSES)).to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where(split == "train")[0]; iva = np.where(split == "val")[0]; cnt = np.bincount(y[itr].numpy(), minlength=len(CLASSES)); wts = 1.0 / np.sqrt(cnt[y[itr].numpy()]); wts /= wts.sum()
steps = len(itr) // 128; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * steps)
def logp(idx, k, jit=0):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): b = idx[i:i + 512]; out.append(F.log_softmax(model(batch(b, np.full(len(b), k), np.full(len(b), jit))), 1).cpu())
    return torch.cat(out)
def val_acc(jit=1): return float(np.mean([(logp(iva, k, jit).argmax(1) == y[iva]).float().mean().item() for k in (0, 2, 4, 6)]))
best, t0 = (0, None), time.time()
for ep in range(a.epochs):
    model.train()
    for _ in range(steps):
        b = np.random.choice(itr, 128, p=wts)
        loss = F.cross_entropy(model(batch(b, np.random.randint(0, KMAX, len(b)), np.random.randint(0, 2, len(b)), True)), y[b].to(dev), label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep % 3 == 2 or ep == a.epochs - 1:
        sc = val_acc()
        if sc > best[0]: best = (sc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(f"epoch {ep:2d} loss {loss.item():.3f} val (held-out cores, with pose error) {sc:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1]); os.makedirs(a.out, exist_ok=True)
torch.save(dict(state=best[1], classes=CLASSES, frames=a.frames, heights=[float(h) for h in d["heights"]]), os.path.join(a.out, a.tag + ".pt"))
res = dict(n_train=int(len(itr)), n_val=int(len(iva)), val_cores=sorted(set(core[iva])), classes=CLASSES)
yy = y[iva]
for jit, name in ((0, "exact_position"), (1, "with_pose_error")):
    per_h = {}; allp = []
    for k in range(KMAX):
        pr = logp(iva, k, jit).argmax(1); per_h[f"{float(d['heights'][k]):.1f}"] = round(float((pr == yy).float().mean()), 4); allp.append(pr)
    pr = allp[2]
    rec = [float(((pr == i) & (yy == i)).sum() / (yy == i).sum()) for i in range(len(CLASSES)) if (yy == i).sum()]
    res[name] = dict(top1_by_height=per_h, top1_mean=round(float(np.mean(list(per_h.values()))), 4), balanced_acc_h2=round(float(np.mean(rec)), 4),
                     h_vs_substituent_h2=round(float(((pr == 0) == (yy == 0)).float().mean()), 4),
                     per_class_h2={c: [int(((pr == i) & (yy == i)).sum()), int((yy == i).sum())] for i, c in enumerate(CLASSES) if (yy == i).sum()},
                     sp3_H_called_H_h2=[int(((pr == 0) & (yy == 0) & torch.from_numpy(sp3[iva])).sum()), int(((yy == 0) & torch.from_numpy(sp3[iva])).sum())],
                     aromatic_H_called_H_h2=[int(((pr == 0) & (yy == 0) & ~torch.from_numpy(sp3[iva])).sum()), int(((yy == 0) & ~torch.from_numpy(sp3[iva])).sum())])
json.dump(res, open(os.path.join(a.out, a.tag + ".json"), "w"), indent=1); print(json.dumps(res, indent=1))
