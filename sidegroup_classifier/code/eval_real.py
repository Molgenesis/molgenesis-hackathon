"""Score any single-frame site model on the cached 275 labelled real sites (real_patches.py) and report every number we
quote: bare-vs-substituted AUC (all sites / gated sites), hydrogens called H, and the TYPE of the substituted sites.

    python eval_real.py RESULTS_DIR MODEL.pt [--bn-adapt] [--lomo RESULTS_DIR/lomo] [--tag NAME]

Per site: closest frame (`0`) and frames within 0.3 A of the closest fused by mean log-probability (`03`), both faces.
`_el` = with the element prior of the sample. Gates (code/gated_sites.py): pose fit r >= 0.5 and >= 98 % of the 4 A disc
around the site recorded at the frame's setpoint height. Confidence intervals: bootstrap over molecules.
--bn-adapt re-estimates the BatchNorm statistics on the (unlabelled) real patches before predicting.
"""
import argparse, csv, json, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import rankdata
p = argparse.ArgumentParser(); p.add_argument("res"); p.add_argument("model"); p.add_argument("--bn-adapt", action="store_true"); p.add_argument("--tag", default=None); p.add_argument("--lomo", default=None, help="folder of per-molecule models from finetune_real.py; each site is scored by the model trained without its molecule"); a = p.parse_args()
NEED = {"OH": {"O"}, "CHO": {"O"}, "COOH": {"O"}, "OCH3": {"O"}, "C=O": {"O"}, "NH2": {"N"}, "halogen": {"F", "Cl", "Br", "I"}}
class Net(nn.Module):
    def __init__(s, c=1, n=9, w=48):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.b1, s.b2, s.b3 = blk(c, w), blk(w, 2 * w), blk(2 * w, 3 * w); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6 * w, n))
    def forward(s, x):
        x = s.b1(x); x = s.b2(F.max_pool2d(x, 2)); x = s.b3(F.max_pool2d(x, 2)); return s.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))
ck = torch.load(a.model, map_location="cpu"); CL = list(ck["classes"]); NET = Net(1, len(CL)); NET.load_state_dict(ck["state"]); NET.eval()
d = np.load(os.path.join(a.res, "real_site_patches.npz")); P, DZ = d["P"], d["dz"]; n = len(P)
tab = list(csv.DictReader(open(os.path.join(a.res, "real_controls_sites.csv")))); assert len(tab) == n and all(t["mol"] == m for t, m in zip(tab, d["mol"]))
def norm(x): return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
if a.bn_adapt:                                                              # statistics of the real near-contact patches replace the simulated ones
    xs = torch.tensor(np.concatenate([P[i][(DZ[i] <= 0.31)] for i in range(n)]))[:, None]; xs = torch.cat([norm(xs), norm(xs).flip(2)])
    for m in NET.modules():
        if isinstance(m, nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
    NET.train()
    for m in NET.modules():
        if isinstance(m, nn.Dropout): m.eval()
    with torch.no_grad(): NET(xs)
    NET.eval()
def logp(patches):
    x = norm(torch.tensor(np.asarray(patches), dtype=torch.float32)[:, None])
    with torch.no_grad(): return torch.log(0.5 * (F.softmax(NET(x), 1) + F.softmax(NET(x.flip(2)), 1))).numpy()
def prior(pv, el):
    w = np.array([c not in NEED or bool(NEED[c] & el) for c in CL], float); q = pv * w; return q / q.sum()
def elements(s):
    out, i = set(), 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j].islower(): j += 1
        out.add(s[i:j]); i = j
    return out
rows = []
for i in range(n):
    if a.lomo: NET = Net(1, len(CL)); NET.load_state_dict(torch.load(os.path.join(a.lomo, f"{d['mol'][i]}.pt"), map_location="cpu")["state"]); NET.eval()
    ok = np.isfinite(DZ[i]); lp = logp(P[i][ok]); near = DZ[i][ok] <= 0.31; el = elements(str(d["elements"][i])); t = tab[i]
    r = dict(mol=str(d["mol"][i]), true=str(d["true"][i]), x=float(d["x"][i]), y=float(d["y"][i]), fit_r=float(t["fit_r"]), zok0=float(t["zok0"]), sp3=t["sp3"], exo_dz=t["exo_dz"])
    for name, pv in (("0", np.exp(lp[0])), ("03", np.exp(lp[near].mean(0)) / np.exp(lp[near].mean(0)).sum())):
        q = prior(pv, el)
        r[f"top{name}"], r[f"ptop{name}"], r[f"s{name}"] = CL[int(pv.argmax())], round(float(pv.max()), 3), round(float(1 - pv[0]), 4)
        r[f"top{name}_el"], r[f"ptop{name}_el"], r[f"s{name}_el"] = CL[int(q.argmax())], round(float(q.max()), 3), round(float(1 - q[0]), 4)
        qs = q.copy(); qs[0] = 0; r[f"type{name}_el"] = CL[int(qs.argmax())]                 # best substituent class, given that the site is substituted
    rows.append(r)
tag = a.tag or (os.path.splitext(os.path.basename(a.model))[0] + ("_bn" if a.bn_adapt else "") + ("_lomo" if a.lomo else ""))
with open(os.path.join(a.res, f"real_eval_{tag}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def boot(y, s, g, nb=2000):
    rng = np.random.default_rng(0); ug = np.unique(g); out = []
    for _ in range(nb):
        idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(ug, len(ug))])
        if 0 < y[idx].sum() < len(idx): out.append(auc(y[idx], s[idx]))
    return [round(float(v), 3) for v in np.percentile(out, [2.5, 97.5])]
mol = np.array([r["mol"] for r in rows]); true = np.array([r["true"] for r in rows]); sub = true != "H"
gate = np.array([r["fit_r"] >= 0.5 and r["zok0"] >= 0.98 for r in rows]); edz = np.array([abs(float(r["exo_dz"])) if r["exo_dz"] not in ("", "nan") else np.nan for r in rows])
out = dict(model=tag, classes=CL, n_sites=int(n), n_substituted=int(sub.sum()), n_gated=int(gate.sum()), n_gated_substituted=int((gate & sub).sum()))
for v in ("0", "0_el", "03", "03_el"):
    key = "s" + v; s = np.array([r[key] for r in rows]); top = np.array([r["top" + v] for r in rows]); pt = np.array([r["ptop" + v] for r in rows]); o = {}
    for nm, m in (("all", np.ones(n, bool)), ("gated", gate), ("not_gated", ~gate)):
        o[nm] = dict(n=int(m.sum()), n_sub=int((m & sub).sum()), auc=round(auc(sub[m], s[m]), 3), ci=boot(sub[m], s[m], mol[m]),
                     H_called_H=[int((m & ~sub & (top == "H")).sum()), int((m & ~sub).sum())], sub_called_sub=[int((m & sub & (top != "H")).sum()), int((m & sub).sum())],
                     type_right=[int((m & sub & (top == true)).sum()), int((m & sub).sum())])
    c = gate & (pt >= 0.8); o["gated_confident_0.8"] = dict(n=int(c.sum()), right=int((c & (top == true)).sum()), H_vs_sub_right=int((c & ((top == "H") == ~sub)).sum()))
    o["H_called_H_by_exo_dz"] = {nm: [int((m & ~sub & (top == "H")).sum()), int((m & ~sub).sum())] for nm, m in (("<0.15", edz < 0.15), ("0.15-0.5", (edz >= 0.15) & (edz <= 0.5)), (">0.5", edz > 0.5))}
    out[v] = o
ty = np.array([r["type03_el"] for r in rows])
out["type_given_substituted_03_el"] = dict(gated=[int((gate & sub & (ty == true)).sum()), int((gate & sub).sum())], all=[int((sub & (ty == true)).sum()), int(sub.sum())],
    detail=[dict(mol=r["mol"], true=r["true"], top=r["top03_el"], p=r["ptop03_el"], type_if_sub=r["type03_el"], gated=bool(g)) for r, g in zip(rows, gate) if r["true"] != "H"])
json.dump(out, open(os.path.join(a.res, f"real_eval_{tag}.json"), "w"), indent=1)
print(f"== {tag} ==")
for v in ("0", "0_el", "03", "03_el"):
    o = out[v]; print(f" {v:6s} all AUC {o['all']['auc']:.3f} {o['all']['ci']}  gated AUC {o['gated']['auc']:.3f} {o['gated']['ci']}  not-gated {o['not_gated']['auc']:.3f} | H->H all {o['all']['H_called_H']} gated {o['gated']['H_called_H']} | sub->sub gated {o['gated']['sub_called_sub']} type right gated {o['gated']['type_right']} all {o['all']['type_right']} | conf>=0.8 gated {o['gated_confident_0.8']} | H by exo dz {o['H_called_H_by_exo_dz']}")
print(" type given substituted (03_el):", out["type_given_substituted_03_el"]["gated"], "gated,", out["type_given_substituted_03_el"]["all"], "all")
for r in out["type_given_substituted_03_el"]["detail"]: print("   ", r)
