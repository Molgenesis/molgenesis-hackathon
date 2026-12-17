"""Summarise results/real_controls_sites.csv against Julius's binary detector on the same sites.
    python real_controls_report.py RESULTS_DIR JULIUS_DIR"""
import sys, json, csv, collections
import numpy as np, pandas as pd
from scipy.stats import rankdata
RES, JUL = sys.argv[1], sys.argv[2]
d = pd.read_csv(f"{RES}/real_controls_sites.csv"); b = pd.read_csv(f"{JUL}/side_group_classifier/outputs/binary_sites.csv")
d = d.merge(b[["mol", "x", "y", "p_substituent", "brightness"]], on=["mol", "x", "y"], how="left")
print("sites", len(d), "matched to Julius's table", int(d.p_substituent.notna().sum()), "| substituent sites", int((d.true != "H").sum()))
y = (d.true != "H").values; g = d.mol.values
def auc(y, s):
    r = rankdata(s); n1, n0 = y.sum(), (~y).sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def boot(y, s, g, n=2000):
    rng = np.random.default_rng(0); ug = np.unique(g); o = []
    for _ in range(n):
        idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(ug, len(ug))])
        if 0 < y[idx].sum() < len(idx): o.append(auc(y[idx], s[idx]))
    return np.percentile(o, [2.5, 97.5])
def rk(s): return rankdata(s) / len(s)
S = {"Julius binary (ai3d, closest frame)": d.p_substituent.values, "brightness rule": d.brightness.values}
for k in ["agn0", "agn03", "rel03", "rel15"]:
    S[f"ours {k}"] = d[f"{k}_s"].values; S[f"ours {k} + element prior"] = d[f"{k}_el_s"].values
S["ensemble: Julius + ours agn0 (mean rank)"] = rk(d.p_substituent.values) + rk(d.agn0_s.values)
S["ensemble: Julius + ours agn0+prior (mean rank)"] = rk(d.p_substituent.values) + rk(d.agn0_el_s.values)
out = {}
print(f"\n{'score':48s} AUC   95% CI (molecules resampled)")
for k, s in S.items():
    a = auc(y, s); lo, hi = boot(y, s, g); out[k] = dict(auc=round(float(a), 3), lo=round(float(lo), 3), hi=round(float(hi), 3)); print(f"{k:48s} {a:.3f} [{lo:.2f}, {hi:.2f}]")
# paired difference ours vs Julius
rng = np.random.default_rng(1); ug = np.unique(g); diff = []
for _ in range(2000):
    idx = np.concatenate([np.where(g == k)[0] for k in rng.choice(ug, len(ug))])
    if 0 < y[idx].sum() < len(idx): diff.append(auc(y[idx], d.agn0_s.values[idx]) - auc(y[idx], d.p_substituent.values[idx]))
print("paired AUC difference ours agn0 - Julius: %.3f [%.3f, %.3f]" % (auc(y, d.agn0_s.values) - auc(y, d.p_substituent.values), *np.percentile(diff, [2.5, 97.5])))
out["paired_diff_agn0_minus_julius"] = [round(float(v), 3) for v in (auc(y, d.agn0_s.values) - auc(y, d.p_substituent.values), *np.percentile(diff, [2.5, 97.5]))]
print("\nargmax decisions (non-H called = substituent)")
for k in ["agn0", "agn0_el", "agn03", "agn03_el", "rel03", "rel03_el", "rel15_el"]:
    call = (d[f"{k}_top"] != "H").values; tp, fp = int((call & y).sum()), int((call & ~y).sum())
    print(f"  {k:9s} substituent found {tp}/{y.sum()}  false alarms {fp}/{(~y).sum()}  H recall {1 - fp / (~y).sum():.2f}  precision {tp / max(1, tp + fp):.2f}")
    out[f"argmax_{k}"] = dict(tp=tp, n_sub=int(y.sum()), fp=fp, n_h=int((~y).sum()))
print("\nper molecule (agn0 with element prior): H sites called H | substituent sites: true -> called")
for m, q in d.groupby("mol"):
    h = q[q.true == "H"]; s = q[q.true != "H"]
    print(f"  {m:12s} r {q.fit_r.iloc[0]:.2f}  H {int((h.agn0_el_top == 'H').sum())}/{len(h)} (no prior {int((h.agn0_top == 'H').sum())}/{len(h)})  " + ", ".join(f"{t}->{p}({pp:.2f})" for t, p, pp in zip(s.true, s.agn0_el_top, s.agn0_el_ptop)))
print("\nsubstituent sites, all models (top class, no prior | with prior)")
for _, r in d[d.true != "H"].iterrows():
    print(f"  {r.mol:12s} {r.true:8s} agn0 {r.agn0_top:7s}|{r.agn0_el_top:7s} agn03 {r.agn03_top:7s}|{r.agn03_el_top:7s} rel03 {r.rel03_top:7s}|{r.rel03_el_top:7s} rel15 {r.rel15_top:7s}  julius p {r.p_substituent:.2f}  valid {r.valid}")
print("\nwhat the false alarms on H sites are called (agn0, no prior):", dict(collections.Counter(d[(d.true == 'H')].agn0_top)))
print("with prior:", dict(collections.Counter(d[(d.true == 'H')].agn0_el_top)))
# confident calls
for k in ["agn0", "agn0_el"]:
    for th in (0.8, 0.9):
        c = d[d[f"{k}_ptop"] >= th]; okc = ((c[f"{k}_top"] == "H") == (c.true == "H")).sum()
        print(f"  {k} confidence >= {th}: {len(c)}/{len(d)} sites answered, H-vs-substituent right {okc}/{len(c)}")
# fit quality dependence
for lo, hi in [(0, 0.5), (0.5, 1.0)]:
    q = d[(d.fit_r >= lo) & (d.fit_r < hi)]; yy = (q.true != "H").values
    if 0 < yy.sum() < len(q): print(f"  pose fit r in [{lo},{hi}): {len(q)} sites, {yy.sum()} substituent, AUC ours agn0 {auc(yy, q.agn0_s.values):.3f}, +prior {auc(yy, q.agn0_el_s.values):.3f}, Julius {auc(yy, q.p_substituent.values):.3f}")
# ---- gates: pose quality (fit r >= 0.5, the limit fixed earlier in real_sites.py) and tip at nominal height around the site (real_zmask.py)
if "zok0" in d:
    print("\ngates (H-vs-substituent AUC [95 % CI], H sites called H)")
    G = {"all sites": np.ones(len(d), bool), "tip at height": (d.zok0 >= 0.98).values, "tip NOT at height": (d.zok0 < 0.98).values,
         "pose r >= 0.5": (d.fit_r >= 0.5).values, "pose r < 0.5": (d.fit_r < 0.5).values, "pose r >= 0.5 and tip at height": ((d.fit_r >= 0.5) & (d.zok0 >= 0.98)).values}
    out["gates"] = {}
    for name, m in G.items():
        q = d[m]; yy = (q.true != "H").values; gg = q.mol.values; h = q[q.true == "H"]; e = dict(n=int(m.sum()), n_sub=int(yy.sum()), n_mol=int(q.mol.nunique()))
        for lab, col in [("julius", "p_substituent"), ("ours", "agn0_s"), ("ours_prior", "agn0_el_s")]:
            if 0 < yy.sum() < len(q):
                a = auc(yy, q[col].values); lo, hi = boot(yy, q[col].values, gg); e[lab] = [round(float(v), 3) for v in (a, lo, hi)]
        e["h_called_h"] = [int((h.agn0_top == "H").sum()), int((h.agn0_el_top == "H").sum()), len(h)]
        for th in (0.8, 0.9):
            c = q[q.agn0_el_ptop >= th]; e[f"conf{th}"] = [int(((c.agn0_el_top == "H") == (c.true == "H")).sum()), len(c)]
        out["gates"][name] = e; print(f"  {name:32s} {e}")
    hh = d[d.true == "H"]; out["exo_dz"] = []
    for lo, hi in [(0, .15), (.15, .5), (.5, 9)]:
        q = hh[(hh.exo_dz.abs() >= lo) & (hh.exo_dz.abs() < hi)]; out["exo_dz"].append(dict(lo=lo, hi=hi, n=len(q), h_noprior=int((q.agn0_top == "H").sum()), h_prior=int((q.agn0_el_top == "H").sum())))
    print("  H sites by out-of-plane height of the H in the model geometry:", out["exo_dz"])
json.dump(out, open(f"{RES}/real_controls.json", "w"), indent=1)
