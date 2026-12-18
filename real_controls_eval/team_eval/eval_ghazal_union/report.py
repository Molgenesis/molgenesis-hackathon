"""Summarise every scored checkpoint on the 275 real sites: detection, gates, type; paired comparison with the baseline arm.

    python report.py            # reads runs/*.csv (per-site outputs of real_eval.py) and writes results/*.csv, results/summary.json

Definitions follow Ghazal's published tables (sidegroup_classifier/results/real_controls_union.json), so the frozen
checkpoint reproduces her numbers:
  detection score   1 - P(H); ROC AUC bare vs substituted; 95 % interval by resampling molecules (2000 draws, seed 0)
  uni0 / uni03      closest frame / mean log-probability over the frames within 0.3 A of the closest
  _el               with the element prior of the sample
  gated             pose fit r >= 0.5 and >= 98 % of the patch scanned at the frame's nominal height (her columns fit_r, zok0)
  type              top class equals the true class, on substituted sites
"""
import sys, pathlib; sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common import envfix, paths  # noqa
import json, re, collections
import numpy as np, pandas as pd
from scipy.stats import rankdata

HERE = pathlib.Path(__file__).resolve().parent; RUNS = HERE / "runs"; OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
gates = pd.read_csv(paths.GHAZAL / "results" / "real_controls_sites.csv")[["mol", "x", "y", "fit_r", "zok0", "exo_dz"]]

def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def boot_idx(g, n=2000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(g); where = {k: np.where(g == k)[0] for k in ug}
    return [np.concatenate([where[k] for k in rng.choice(ug, len(ug))]) for _ in range(n)]
def ci(y, s, g):
    v = [auc(y[i], s[i]) for i in boot_idx(g) if 0 < y[i].sum() < len(i)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if v else [float("nan")] * 2
def paired(y, s1, s0, g):
    v = [auc(y[i], s1[i]) - auc(y[i], s0[i]) for i in boot_idx(g, seed=1) if 0 < y[i].sum() < len(i)]
    return [round(auc(y, s1) - auc(y, s0), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]

def load(f):
    d = pd.read_csv(f).merge(gates, on=["mol", "x", "y"], how="left"); assert len(d) == 275 and d.fit_r.notna().all(), f
    return d
def subsets(d):
    return {"all": np.ones(len(d), bool), "gated": ((d.fit_r >= 0.5) & (d.zok0 >= 0.98)).values, "tip_not_at_height": (d.zok0 < 0.98).values}
def summarise(d):
    y = (d.true != "H").values; g = d.mol.values; out = {}
    for name, m in subsets(d).items():
        q = d[m]; yy = y[m]; gg = g[m]; e = dict(n=int(m.sum()), n_sub=int(yy.sum()), n_mol=int(q.mol.nunique()))
        for k in ["uni0", "uni0_el", "uni03", "uni03_el"]:
            s = q[f"{k}_s"].values; e[f"{k}_auc"] = round(auc(yy, s), 3); e[f"{k}_ci"] = ci(yy, s, gg)
            h = q[q.true == "H"]; sub = q[q.true != "H"]
            e[f"{k}_h_called_h"] = [int((h[f"{k}_top"] == "H").sum()), len(h)]
            e[f"{k}_found"] = [int((sub[f"{k}_top"] != "H").sum()), len(sub)]
            e[f"{k}_type_right"] = [int((sub[f"{k}_top"] == sub.true).sum()), len(sub)]
            for t in ["C=O", "CH3", "halogen"]:
                st = sub[sub.true == t]; e[f"{k}_{t}"] = dict(n=len(st), flagged=int((st[f"{k}_top"] != "H").sum()), named_right=int((st[f"{k}_top"] == t).sum()),
                                                              called=dict(collections.Counter(st[f"{k}_top"])))
            for th in (0.8, 0.9):
                c = q[q[f"{k}_ptop"] >= th]; e[f"{k}_conf{th}"] = [int(((c[f"{k}_top"] == "H") == (c.true == "H")).sum()), len(c)]
                cs = c[(c.true != "H")]; e[f"{k}_conf{th}_type"] = [int((cs[f"{k}_top"] == cs.true).sum()), len(cs)]
        out[name] = e
    return out

if __name__ == "__main__":
    files = sorted(RUNS.glob("*.csv")); S, D = {}, {}
    for f in files:
        D[f.stem] = load(f); S[f.stem] = summarise(D[f.stem])
    # paired differences against the baseline arm with the same seed
    for name in list(S):
        m = re.match(r"(.+)_s(\d+)$", name)
        if not m or m.group(1) == "base" or f"base_s{m.group(2)}" not in D: continue
        d1, d0 = D[name], D[f"base_s{m.group(2)}"]; y = (d1.true != "H").values; g = d1.mol.values
        for sub, msk in subsets(d1).items():
            for k in ["uni0", "uni0_el", "uni03_el"]:
                S[name][sub][f"{k}_auc_minus_base"] = paired(y[msk], d1[f"{k}_s"].values[msk], d0[f"{k}_s"].values[msk], g[msk])
    # seed ensembles: mean of the class probabilities over the seeds of an arm (closest frame, and frames within 0.3 A)
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    rows = []
    for name, s in S.items():
        for sub, e in s.items():
            r = dict(run=name, subset=sub, n=e["n"], n_sub=e["n_sub"])
            for k in ["uni0", "uni0_el", "uni03", "uni03_el"]:
                r[f"{k}_auc"] = e[f"{k}_auc"]; r[f"{k}_ci"] = "%.2f-%.2f" % tuple(e[f"{k}_ci"])
                r[f"{k}_H_called_H"] = "%d/%d" % tuple(e[f"{k}_h_called_h"]); r[f"{k}_found"] = "%d/%d" % tuple(e[f"{k}_found"]); r[f"{k}_type_right"] = "%d/%d" % tuple(e[f"{k}_type_right"])
                for t in ["C=O", "CH3", "halogen"]: r[f"{k}_{t}_named"] = "%d/%d" % (e[f"{k}_{t}"]["named_right"], e[f"{k}_{t}"]["n"])
                r[f"{k}_conf0.9"] = "%d/%d" % tuple(e[f"{k}_conf0.9"])
                if f"{k}_auc_minus_base" in e: r[f"{k}_auc_minus_base"] = "%+.3f [%+.3f, %+.3f]" % tuple(e[f"{k}_auc_minus_base"])
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "real_sites_by_run.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    for sub in ["all", "gated", "tip_not_at_height"]:
        print(f"\n===== {sub} =====")
        cols = ["run", "n", "n_sub", "uni0_auc", "uni0_el_auc", "uni0_el_ci", "uni03_el_auc", "uni0_H_called_H", "uni0_el_H_called_H", "uni0_el_found", "uni0_type_right", "uni0_el_type_right",
                "uni0_el_C=O_named", "uni0_el_CH3_named", "uni0_el_halogen_named", "uni0_el_conf0.9"]
        print(T[T.subset == sub][cols].to_string(index=False))
    if "uni0_el_auc_minus_base" in T:
        print("\n===== paired AUC difference vs base, same seed (molecule bootstrap) =====")
        print(T[T.get("uni0_el_auc_minus_base").notna()][["run", "subset", "uni0_auc_minus_base", "uni0_el_auc_minus_base", "uni03_el_auc_minus_base"]].to_string(index=False))
