"""Few real examples on top of the simulation: fine-tune the matched site model with labelled REAL control sites,
tested leave-one-molecule-out (the held-out molecule's sites never enter training).

    python finetune_real.py MATCHED.npz RESULTS_DIR [--steps 250] [--real-frac 0.25]

Real training sites are only those that pass both gates (pose fit r >= 0.5, tip at setpoint height), because a site of a
badly fitted molecule has an unreliable position and therefore an unreliable label. Frames within 0.3 A of the closest
are used. Every batch is 3/4 simulated (as in site_cnn_matched.py) and 1/4 real, the real quarter drawn half from H
sites and half from substituted sites. Output:
  RESULTS_DIR/lomo/<molecule>.pt   16 models, each trained without that molecule  -> eval_real.py --lomo
  RESULTS_DIR/matched_real.pt      trained with all gated real sites              -> for the unknown molecules
"""
import argparse, csv, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("res"); p.add_argument("--steps", type=int, default=250); p.add_argument("--real-frac", type=float, default=0.25)
p.add_argument("--base", default="matched.pt"); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
d = np.load(a.data); X = d["X"]; ys = d["y"].astype(np.int64); itr = np.where(d["split"] == "train")[0]; cnt = np.bincount(ys[itr]); wts = 1.0 / np.sqrt(cnt[ys[itr]]); wts /= wts.sum(); NH = X.shape[2]
ck = torch.load(os.path.join(a.res, a.base), map_location="cpu"); CL = list(ck["classes"])
r = np.load(os.path.join(a.res, "real_site_patches.npz")); P, DZ = r["P"], r["dz"]; rmol = r["mol"]; ry = np.array([CL.index(t) for t in r["true"]])
tab = list(csv.DictReader(open(os.path.join(a.res, "real_controls_sites.csv")))); gate = np.array([float(t["fit_r"]) >= 0.5 and float(t["zok0"]) >= 0.98 for t in tab])
print(f"real sites {len(ry)}, gated {int(gate.sum())} on {len(set(rmol[gate]))} molecules; gated substituted: " + ", ".join(f"{CL[c]} {int((gate & (ry == c)).sum())}" for c in range(1, len(CL)) if (gate & (ry == c)).sum()), flush=True)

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
    k = torch.exp(-G ** 2 / (2 * sig ** 2)); k = (k / k.sum()).to(x.device)
    x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), k[None, None, None, :]); return F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), k[None, None, :, None])
def sim_batch(n, rng):
    b = rng.choice(itr, n, p=wts); x = norm(torch.from_numpy(X[b, rng.integers(0, 2, n), rng.integers(0, NH, n)][:, None].astype(np.float32)).to(dev))
    if rng.random() < 0.6: x = blur(x, float(rng.uniform(0.4, 1.6)))
    t = torch.linspace(-1, 1, 28, device=dev)
    x = x + 0.25 * (torch.randn(n, 1, 1, 1, device=dev) * t[None, None, :, None] + torch.randn(n, 1, 1, 1, device=dev) * t[None, None, None, :])
    x = x * (1 + 0.3 * torch.randn(n, 1, 1, 1, device=dev) * t[None, None, None, :].abs()); x = x + float(rng.uniform(0.02, 0.3)) * torch.randn_like(x)
    return x, torch.from_numpy(ys[b])
def real_batch(n, pool, rng):
    h, s = pool[ry[pool] == 0], pool[ry[pool] != 0]
    idx = np.r_[rng.choice(h, n - n // 2), rng.choice(s, n // 2)] if len(s) else rng.choice(h, n)
    fr = [int(rng.choice(np.where(DZ[i] <= 0.31)[0])) for i in idx]
    x = norm(torch.from_numpy(P[idx, fr][:, None]).to(dev)); x = x + 0.1 * torch.randn_like(x)
    return x, torch.from_numpy(ry[idx])
def train(pool, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); m = Net(1, len(CL)); m.load_state_dict(ck["state"]); m.to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-2); nr = int(round(128 * a.real_frac))
    for _ in range(a.steps):
        xs, yy = sim_batch(128 - nr, rng); xr, yr = real_batch(nr, pool, rng); x = torch.cat([xs, xr]); y = torch.cat([yy, yr]).to(dev)
        if rng.random() < 0.5: x = x.flip(2)
        dy, dx = rng.integers(-2, 3, 2); x = norm(torch.roll(x, (int(dy), int(dx)), (2, 3)))
        loss = F.cross_entropy(m(x), y, label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().cpu() for k, v in m.state_dict().items()}, float(loss.detach())
os.makedirs(os.path.join(a.res, "lomo"), exist_ok=True); t0 = time.time()
for mol in sorted(set(rmol)):
    if os.path.exists(os.path.join(a.res, "lomo", f"{mol}.pt")): continue                # resumable
    pool = np.where(gate & (rmol != mol))[0]; st, l = train(pool, a.seed)
    torch.save(dict(state=st, classes=CL, held_out=str(mol)), os.path.join(a.res, "lomo", f"{mol}.pt"))
    print(f"{mol:12s} trained without it on {len(pool)} real sites ({int((ry[pool] != 0).sum())} substituted) loss {l:.3f} {time.time() - t0:.0f}s", flush=True)
st, l = train(np.where(gate)[0], a.seed); torch.save(dict(state=st, classes=CL, heights=ck.get("heights")), os.path.join(a.res, "matched_real.pt")); print("all gated real sites -> matched_real.pt", flush=True)
