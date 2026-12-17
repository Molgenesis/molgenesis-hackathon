"""Side-group classifier for REAL stacks: ordered frames, known RELATIVE spacing, unknown absolute height and Hz scale.

An experiment gives n frames (1-16) whose height differences are known from the setpoints, but not the absolute
tip-sample distance, and with a gain/offset that differs from ppafm. So the input here is
    16 data channels on a 0.1 A relative grid, channel 0 = the CLOSEST frame that was measured,
    16 mask channels (1 where a frame exists),
    standardised with ONE mean/std for the whole stack (keeps the relative brightness between heights = the fingerprint).
Training draws a random absolute offset (the stack starts 0-0.8 A higher than the simulated closest plane),
a random frame spacing (0.1-0.3 A) and a random number of frames, plus blur, background tilt, noise and site shift.

Usage: python site_cnn_rel.py PACKS_DIR INDEX_DIR OUT_DIR [--epochs 30]
"""
import os, json, argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
CLASSES = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]
p = argparse.ArgumentParser(); p.add_argument("packs"); p.add_argument("index"); p.add_argument("out")
p.add_argument("--epochs", type=int, default=30); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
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
cat = cat[have].reset_index(drop=True); X = torch.from_numpy(np.array(X[have], np.float32))
y = torch.from_numpy(cat.site_group.map({c: i for i, c in enumerate(CLASSES)}).values)

class Net(nn.Module):
    def __init__(s, c=32, n=8, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))

def pack(x, planes):
    """x [B,16,28,28] simulated stack. planes = list of simulated plane indices that 'were measured' (same for all samples)
    or a bool tensor [B,16] (a different layout per sample). Returns [B,32,28,28]: data on the relative grid
    (channel = plane - first measured plane) + mask channels, standardised with one mean/std per stack."""
    B = x.shape[0]
    if not torch.is_tensor(planes):
        sel = torch.zeros(B, 16, dtype=torch.bool, device=x.device); sel[:, planes] = True
    else: sel = planes.to(x.device)
    first = sel.float().argmax(1)                                              # closest measured plane per sample
    idx = first[:, None] + torch.arange(16, device=x.device)[None]; ok = idx < 16; idc = idx.clamp(max=15)
    m = sel.gather(1, idc) & ok                                                # [B,16] frame present on the relative grid
    d = x.gather(1, idc[:, :, None, None].expand(-1, -1, 28, 28)); mf = m[:, :, None, None].float()
    n = mf.sum((1, 2, 3), keepdim=True) * 784; mu = (d * mf).sum((1, 2, 3), keepdim=True) / n
    sd = (((d - mu) ** 2 * mf).sum((1, 2, 3), keepdim=True) / n).sqrt() + 1e-6
    return torch.cat([(d - mu) / sd * mf, mf.expand(-1, -1, 28, 28)], 1)
gy, gx = torch.meshgrid(torch.linspace(-1, 1, 28), torch.linspace(-1, 1, 28), indexing="ij")
def augment(x):
    B = x.shape[0]
    if torch.rand(1).item() < 0.5: x = x.flip(2)
    dy, dx = np.random.randint(-3, 4, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))           # site error up to 0.54 A
    if torch.rand(1).item() < 0.7:                                                                 # finite resolution / filtering
        s = np.random.uniform(0.4, 1.4); k = torch.exp(-torch.arange(-3, 4, dtype=torch.float32) ** 2 / (2 * s * s)); k = (k / k.sum()).to(x.device)
        x = F.conv2d(x.reshape(-1, 1, 28, 28), k.view(1, 1, 7, 1), padding=(3, 0)); x = F.conv2d(x, k.view(1, 1, 1, 7), padding=(0, 3)).reshape(B, 16, 28, 28)
    sd = x.std((1, 2, 3), keepdim=True)
    tilt = (torch.randn(B, 16, 1, 1, device=x.device) * gy.to(x.device) + torch.randn(B, 16, 1, 1, device=x.device) * gx.to(x.device)) * 0.10 * sd   # per-frame background slope
    off = torch.randn(B, 16, 1, 1, device=x.device) * 0.10 * sd                                    # per-frame offset error
    return x + tilt + off + np.random.uniform(0.02, 0.25) * sd * torch.randn_like(x)               # detector noise
def random_planes(B):
    sel = torch.zeros(B, 16, dtype=torch.bool)
    for b in range(B):
        o = np.random.randint(0, 9); st = np.random.choice([1, 1, 2, 2, 3]); pl = list(range(o, 16, st))
        n = np.random.randint(1, len(pl) + 1) if np.random.rand() < 0.6 else len(pl); sel[b, pl[:n]] = True
    return sel

model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
itr = np.where((cat.split == "train").values)[0]
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * (len(itr) // 128 + 1))
def predict(idx, planes):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): out.append(F.log_softmax(model(pack(X[idx[i:i + 512]].to(dev), planes)), 1).cpu())
    return torch.cat(out)
iva = np.where(((cat.split == "val")).values)[0]; t0 = time.time(); best = (0, None)
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(itr)
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128]
        loss = F.cross_entropy(model(pack(augment(X[b].to(dev)), random_planes(len(b)))), y[b].to(dev), label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    acc = np.mean([(predict(iva[::2], pl).argmax(1) == y[iva[::2]]).float().mean().item() for pl in ([0, 3, 6, 9, 12], [3, 5, 7, 9, 11], [6, 8, 10, 12, 14], [0], [2, 4, 6], list(range(16)))])
    if acc >= best[0]: best = (acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    print(f"epoch {ep:2d} loss {loss.item():.3f} val(mean of 6 layouts) {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
model.load_state_dict(best[1]); torch.save(dict(state=best[1], classes=CLASSES, kind="relative-grid-32ch"), os.path.join(a.out, "rel2.pt"))
COND = {"16 frames, start at closest plane": list(range(16)), "6 frames every 0.3 A, start at closest": [0, 3, 6, 9, 12, 15],
        "5 frames every 0.2 A, start +0.3 A": [3, 5, 7, 9, 11], "5 frames every 0.2 A, start +0.6 A": [6, 8, 10, 12, 14],
        "3 frames every 0.2 A, start at closest": [0, 2, 4], "3 frames every 0.2 A, start +0.4 A": [4, 6, 8],
        "1 frame, closest plane": [0], "1 frame, +0.4 A": [4], "1 frame, +0.8 A": [8], "4 frames every 0.1 A, start +1.0 A": [10, 11, 12, 13]}
res = {}
for sp in ["val", "test", "challenge"]:
    idx = np.where(((cat.split == sp) & (cat.variant == "base")).values)[0]; res[sp] = dict(n=int(len(idx)))
    for name, pl in COND.items():
        lp = predict(idx, pl); pr = lp.argmax(1); conf = lp.exp().max(1).values; ok = (pr == y[idx])
        res[sp][name] = dict(top1=float(ok.float().mean()), top2=float((lp.topk(2, 1).indices == y[idx][:, None]).any(1).float().mean()),
                             H_recall=float(ok[y[idx] == 0].float().mean()), mean_conf=float(conf.mean()),
                             answered_at_0p9=float((conf >= 0.9).float().mean()), acc_at_0p9=float(ok[conf >= 0.9].float().mean()) if (conf >= 0.9).any() else None,
                             per_class={c: float(ok[y[idx] == i].float().mean()) for i, c in enumerate(CLASSES)})
json.dump(res, open(os.path.join(a.out, "rel2.json"), "w"), indent=1)
for sp in res:
    print(sp, res[sp]["n"])
    for k, v in res[sp].items():
        if k != "n": print(f"   {k:42s} top1 {v['top1']:.3f} top2 {v['top2']:.3f} | conf>=0.9: {v['answered_at_0p9']:.2f} answered, {v['acc_at_0p9'] if v['acc_at_0p9'] is None else round(v['acc_at_0p9'], 3)} right")
