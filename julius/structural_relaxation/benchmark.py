"""Which way of comparing simulated and experimental images picks the true structure?

    python benchmark.py                 # simulate + score every control and its decoys (mmff arm; resumable)
    python benchmark.py report          # outputs/benchmark.md + outputs/figures/benchmark.png

Benchmark: the 16 control molecules (known structure) each with 6-7 decoys (one small chemical change each,
structures/decoys.csv). A scoring variant is good if the truth outranks its decoys. Every candidate is
simulated once (score.py settings: ppafm CO tip, 0.1 A px, 2 px blur, mmff geometry, both faces) and the
pose (rotation, shift, tip height h0 <= 10.5 A) is fitted twice: on raw images and on high-passed images
(Gaussian 2 A background subtracted). Variants then differ only in what is compared, at those poses:

  raw_all        mean Pearson r over all experimental heights, raw images (the original score.py score)
  hp_all         same, high-passed (score.py --hp 2 --h0-max 10.5, i.e. scores_hp.csv)
  raw_near3      raw, closest 3 experimental heights only
  hp_near3       high-passed, closest 3 heights
  raw_all_mask   raw, only pixels within 2 A of an atom (substrate, adsorbates and junk excluded)
  hp_all_mask    high-passed + mask
  hp_near3_mask  high-passed + mask + closest 3 heights
  hp_dz          high-passed, height differences (frame i - frame i+1) of experiment vs simulation:
                 cancels the smooth background, sensitive to out-of-plane height (multi-height stacks only)

Fitting chi^2 with a free gain and offset (molgenesis.validation.compare) ranks identically to Pearson r on
the same pixels, so it is not a separate variant. Writes outputs/benchmark_views.csv (one line per view).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import score as S

HERE = Path(__file__).resolve().parent
OUT = S.OUT
VIEWS_CSV = OUT / "benchmark_views.csv"
HP, H0_MAX, MASK_R, NEAR = 2.0, 10.5, 2.0, 3
VARIANTS = ["raw_all", "hp_all", "raw_near3", "hp_near3", "raw_all_mask", "hp_all_mask", "hp_near3_mask", "hp_dz"]
FIELDS = ["id", "parent", "truth", "label", "file", "view", "n_heights", "pose_raw", "pose_hp", "seconds"] + VARIANTS


def mol_mask(xyz, win, shape):
    n = int(round(win / S.PIX))
    yy, xx = (np.mgrid[:n, :n] + 0.5) * S.PIX - win / 2
    m = np.zeros((n, n), bool)
    for x, y, _ in xyz:
        m |= (xx - x) ** 2 + (yy - y) ** 2 < MASK_R ** 2
    return S.center_crop(m, shape)


def aligned(sim, pose):
    return [S.transform(sim[k], pose["angle"], pose["shift"], float(np.median(sim[k]))) for k in pose["ks"]]


def mean_r(exp, sims, mask=None, n=None):
    pairs = list(zip(exp, sims))[:n]
    v = [S.pearson(e, s, mask) for e, s in pairs]
    return round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else ""


def score_one(exp, sim, xyz, win):
    dz = exp["zs"] - exp["zs"][0]
    hs = S.sim_heights()
    S.H0_MAX = H0_MAX
    e_raw, e_hp = exp["cube"], S.highpass(exp["cube"], HP)
    s_hp = S.highpass(sim, HP)
    p_raw = S.fit_pose(e_raw, dz, sim, hs)
    p_hp = S.fit_pose(e_hp, dz, s_hp, hs)
    a_raw, a_hp = aligned(sim, p_raw), aligned(s_hp, p_hp)
    m_raw = S.transform(mol_mask(xyz, win, e_raw.shape[1:]).astype(np.float32), p_raw["angle"], p_raw["shift"], 0) > 0.5
    m_hp = S.transform(mol_mask(xyz, win, e_raw.shape[1:]).astype(np.float32), p_hp["angle"], p_hp["shift"], 0) > 0.5
    res = dict(raw_all=mean_r(e_raw, a_raw), hp_all=mean_r(e_hp, a_hp),
               raw_near3=mean_r(e_raw, a_raw, n=NEAR), hp_near3=mean_r(e_hp, a_hp, n=NEAR),
               raw_all_mask=mean_r(e_raw, a_raw, m_raw), hp_all_mask=mean_r(e_hp, a_hp, m_hp),
               hp_near3_mask=mean_r(e_hp, a_hp, m_hp, n=NEAR), hp_dz="")
    if len(dz) >= 2:
        de = [e_hp[i] - e_hp[i + 1] for i in range(len(dz) - 1)]
        ds = [a_hp[i] - a_hp[i + 1] for i in range(len(dz) - 1)]
        ok = [i for i in range(len(de)) if p_hp["ks"][i] != p_hp["ks"][i + 1]]
        if ok:
            res["hp_dz"] = mean_r([de[i] for i in ok], [ds[i] for i in ok])
    return p_raw, p_hp, res


def run(args):
    idx = S.index_relaxed(["mmff"])
    rows = [r for r in S.read_rows(["control", "decoy"], args.ids) if r["struct"] in idx]
    done = set()
    if VIEWS_CSV.exists():
        done = {(r["id"], r["file"], r["view"]) for r in csv.DictReader(open(VIEWS_CSV, encoding="utf-8"))}
    new = not VIEWS_CSV.exists()
    f = open(VIEWS_CSV, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    exps = {}
    print(f"{len(rows)} candidates", flush=True)
    for i, r in enumerate(rows):
        for e in idx[r["struct"]]:
            for view, xyz in S.views(e):
                if (r["id"], e["file"], view) in done:
                    continue
                t0 = time.perf_counter()
                win = S.window_for(xyz)
                try:
                    key = (r["folder"], r["scans"], win)
                    if key not in exps:
                        exps[key] = S.load_experiment(r["folder"], r["scans"].split(";"), win)
                    exp = exps[key]
                    raw = S.simulate(xyz, e["Z"], e["q"], win, args.ppa)
                    sim = S.center_crop(np.stack([ndi.gaussian_filter(s, S.BLUR_PX) for s in raw]), exp["cube"].shape[1:])
                    p_raw, p_hp, res = score_one(exp, sim, xyz, win)
                except Exception as ex:
                    print(f"  FAILED {r['id']} {view}: {type(ex).__name__}: {ex}", flush=True)
                    continue
                pj = lambda p: json.dumps(dict(h0=p["h0"], angle=round(p["angle"], 1), shift=p["shift"], edge=p["edge"]))
                w.writerow(dict(id=r["id"], parent=r["parent"], truth=r["truth"], label=r["label"], file=e["file"],
                                view=view, n_heights=len(exp["zs"]), pose_raw=pj(p_raw), pose_hp=pj(p_hp),
                                seconds=round(time.perf_counter() - t0, 1), **res))
                f.flush()
                print(f"[{i + 1}/{len(rows)}] {r['id']:24s} {view:3s} raw {res['raw_all']} hp {res['hp_all']} "
                      f"hp_mask {res['hp_all_mask']} ({time.perf_counter() - t0:.0f} s)", flush=True)
    f.close()


# ------------------------------------------------------------------ report
def per_molecule(d, var):
    """Truth rank among its candidates (best view per candidate) and margin truth - best decoy."""
    out = {}
    for parent, g in d.groupby("parent"):
        g = g.dropna(subset=[var])
        best = g.groupby("id").agg(s=(var, "max"), truth=("truth", "first"))
        if best.truth.sum() != 1 or len(best) < 2:
            continue
        t = float(best.s[best.truth == 1].iloc[0])
        dec = best.s[best.truth == 0]
        out[parent] = dict(rank=int(1 + (dec > t).sum()), n=len(best), margin=t - float(dec.max()))
    return out


def complete_parents(d):
    """Molecules whose truth and every decoy (structures/decoys.csv) have been scored."""
    import pandas as pd
    want = pd.read_csv(HERE / "structures" / "decoys.csv").groupby("parent").size() + 1
    have = d.groupby("parent").id.nunique()
    return sorted(p for p in have.index if p in want.index and have[p] >= want[p])


LABELS = {"raw_all": "raw, all heights (original)", "hp_all": "background removed", "raw_near3": "raw, closest 3",
          "hp_near3": "bg removed, closest 3", "raw_all_mask": "raw + molecule mask", "hp_all_mask": "bg removed + mask",
          "hp_near3_mask": "bg removed + mask + closest 3", "hp_dz": "height difference dΔf/dz"}


def report(args):
    import pandas as pd
    d = pd.read_csv(VIEWS_CSV)
    for v in VARIANTS:
        d[v] = pd.to_numeric(d[v], errors="coerce")
    done = complete_parents(d)
    d = d[d.parent.isin(done)]
    n_total = 16
    rng = np.random.default_rng(0)
    res, lines = {}, []
    for v in VARIANTS:
        pm = per_molecule(d, v)
        if not pm:
            continue
        mols = sorted(pm)
        wins = np.array([pm[m]["rank"] == 1 for m in mols])
        ranks = np.array([pm[m]["rank"] for m in mols])
        bs = [wins[rng.integers(0, len(wins), len(wins))].mean() for _ in range(2000)]
        res[v] = pm
        lines.append(dict(variant=v, molecules=len(mols), truth_first=f"{wins.sum()}/{len(mols)}",
                          win_rate=round(wins.mean(), 2), ci=f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}",
                          mean_rank=round(ranks.mean(), 2),
                          chance_rank=round(np.mean([(pm[m]["n"] + 1) / 2 for m in mols]), 2),
                          median_margin=round(np.median([pm[m]["margin"] for m in mols]), 4)))
    summ = pd.DataFrame(lines)
    mols = sorted(set().union(*[set(p) for p in res.values()]))
    nh = d.groupby("parent").n_heights.first()
    per = pd.DataFrame({v: {m: (f"{res[v][m]['rank']}/{res[v][m]['n']}" if m in res[v] else "") for m in mols} for v in res})
    per.insert(0, "heights", [int(nh[m]) for m in per.index])
    status = "" if len(done) == n_total else f" **Preliminary: {len(done)} of {n_total} molecules complete.**"
    md = ["# Scoring benchmark: does the true structure beat its decoys?", "",
          "Generated by `benchmark.py report` from `outputs/benchmark_views.csv` (mmff geometries, both faces, "
          "best view per candidate). Truth rank 1 = the variant picks the true structure. CI: 2000 bootstrap "
          "resamples of molecules." + status, "", S.md(summ), "", "## Truth rank per molecule (rank / candidates)", "",
          S.md(per.reset_index().rename(columns={"index": "molecule"})), ""]
    (OUT / "benchmark.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    vs = list(summ.variant)
    order = sorted(mols, key=lambda m: (-nh[m], m))
    R = np.array([[res[v][m]["rank"] if m in res[v] else np.nan for v in vs] for m in order], float)
    nmax = int(max(res[vs[0]][m]["n"] for m in res[vs[0]]))
    ramp = ["#0e3d7e", "#1b64be", "#519ced", "#9dc8f7", "#cce3fd", "#e8f1fc", "#f4f8fd", "#f4f8fd"][:nmax]
    fig = plt.figure(figsize=(12, 0.36 * len(order) + 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.55, left=0.14, right=0.9, top=1 - 0.75 / (0.36 * len(order) + 3.0),
                          bottom=1.9 / fig.get_figheight())
    ax = fig.add_subplot(gs[0])
    ax.imshow(R, cmap=ListedColormap(ramp), vmin=0.5, vmax=nmax + 0.5, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            if np.isfinite(R[i, j]):
                ax.text(j, i, int(R[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if R[i, j] <= 2 else "#191919")
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=7, color="#999999")
    ax.set_xticks(range(len(vs)), [LABELS[v] for v in vs], rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(order)), [f"{m}  ({int(nh[m])} h)" for m in order], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"A  Rank of the true structure among {nmax} candidates (1 = picked)", fontsize=9, loc="left", pad=8)

    ax = fig.add_subplot(gs[1])
    yl = list(range(len(summ)))[::-1]
    for y, (_, r) in zip(yl, summ.iterrows()):
        lo, hi = map(float, r.ci.split("-"))
        ax.plot([lo, hi], [y, y], color="#c4c4c4", lw=2, solid_capstyle="round")
        ax.plot(r.win_rate, y, "o", ms=8, color="#257de0", mec="white", mew=1.5)
        ax.text(1.03, y, f"{r.truth_first}   mean rank {r.mean_rank:.1f}", va="center", fontsize=7.5, color="#191919",
                transform=ax.get_yaxis_transform())
    chance = float(np.mean([1 / res[vs[0]][m]["n"] for m in res[vs[0]]]))
    ax.axvline(chance, color="#999999", ls="--", lw=1)
    ax.text(chance, len(summ) - 0.5, " chance", fontsize=7, color="#666666", va="bottom")
    ax.set_yticks(yl, [LABELS[v] for v in vs], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(summ) - 0.2)
    ax.set_xlabel("share of molecules where the truth ranks first (95 % CI)", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("B  How often each variant picks the truth", fontsize=9, loc="left", pad=8)
    title = "Scoring benchmark: which simulation–experiment comparison picks the true structure?"
    if len(done) < n_total:
        title += f"   PRELIMINARY ({len(done)}/{n_total} molecules)"
    fig.suptitle(title, fontsize=10.5, x=0.02, ha="left", y=0.97)
    fig.text(0.02, 0.012, "Each control molecule vs 6–7 decoys with one small chemical change; mmff geometries, both faces, "
             "best view per candidate. 'h' = number of experimental heights; height-based variants need h > 1.",
             fontsize=7, color="#666666")
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "benchmark.png", dpi=150)
    print("saved outputs/figures/benchmark.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--ppa", type=int, default=10)
    a = ap.parse_args()
    (report if a.command == "report" else run)(a)


if __name__ == "__main__":
    main()
