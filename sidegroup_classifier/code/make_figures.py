"""Presentation figures for the new results. Usage: python make_figures.py WORK_DIR  (WORK_DIR = ~/molgenesis-work)"""
import sys, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
W = sys.argv[1]; R = os.path.join(W, "results"); OUT = os.path.join(W, "figures"); os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200})
C = ["H", "CH3", "CH2CH3", "OH", "NH2", "CHO", "COOH", "OCH3"]; LAB = {"CH2CH3": "ethyl", "CH3": "CH$_3$", "NH2": "NH$_2$", "OCH3": "OCH$_3$"}
def title(ax, t, sub):
    f = ax.figure; f.text(0.015, 0.985, t, fontsize=14, fontweight="bold", color=INK, va="top", ha="left"); f.text(0.015, 0.915, sub, fontsize=10.5, color=INK2, va="top", ha="left")

# 1 accuracy vs baseline
r = json.load(open(os.path.join(R, "cnn16.json")))["splits"]
sets = [("Validation cores\n(pyrene, fluoranthene)", "val_base", 91.3), ("Test cores, never seen\n(pentacene, diazapyrene, quinacridone)", "test_base", 85.6), ("Challenge cores\n(TOAT, H2Pc, PTCDA)", "challenge_base", 77.7)]
fig, ax = plt.subplots(figsize=(9.6, 4.8)); yy = np.arange(3)[::-1]
for (name, k, base), y0 in zip(sets, yy):
    v = 100 * r[k]["top1"]
    ax.barh(y0 + 0.19, v, 0.34, color=S[0]); ax.barh(y0 - 0.19, base, 0.34, color="#b5b5b5")
    ax.text(v + 0.7, y0 + 0.19, f"{v:.1f} %", va="center", fontweight="bold"); ax.text(base + 0.7, y0 - 0.19, f"{base:.1f} %", va="center", color=INK2)
ax.set_yticks(yy); ax.set_yticklabels([s[0] for s in sets]); ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xlabel("Top-1 accuracy, eight side groups (simulated, noisy, site known)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S[0]), plt.Rectangle((0, 0), 1, 1, color="#b5b5b5")], labels=["New CNN, 16 heights", "Tree baseline in the release"], frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=2)
title(ax, "Side groups on cores the model has never seen", "Simulation only. Cores are split, so no test molecule shares a scaffold with training.")
fig.tight_layout(rect=(0, 0.02, 0.93, 0.87)); fig.savefig(os.path.join(OUT, "fig1_accuracy.png"), bbox_inches="tight", pad_inches=0.15); plt.close(fig)

# 2 confusion matrix, test cores
cm = pd.read_csv(os.path.join(R, "cnn16_confusion_test_base.csv"), index_col=0).loc[C, C].values
seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe3f8", "#257de0", "#0d3f7a"])
fig, ax = plt.subplots(figsize=(7.2, 6.4)); pct = cm / cm.sum(1, keepdims=True)
ax.imshow(pct, cmap=seq, vmin=0, vmax=1)
for i in range(8):
    for j in range(8):
        if cm[i, j]: ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, color="white" if pct[i, j] > 0.5 else INK, fontweight="bold" if i == j else "normal")
lab = [LAB.get(c, c) for c in C]
ax.set_xticks(range(8)); ax.set_xticklabels(lab); ax.set_yticks(range(8)); ax.set_yticklabels(lab); ax.set_xlabel("Predicted group"); ax.set_ylabel("True group")
ax.set_xticks(np.arange(-.5, 8), minor=True); ax.set_yticks(np.arange(-.5, 8), minor=True); ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
title(ax, "Where the remaining errors are (test cores, n = 3,280)", "Counts, simulated. Main errors: OCH3 as OH, CH3 and ethyl swapped, CHO as COOH, NH2 as OH.")
fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(os.path.join(OUT, "fig2_confusion.png")); plt.close(fig)

# 3 what the height stack is worth, and what not knowing the absolute height costs
c1 = json.load(open(os.path.join(R, "cnn1.json")))["splits"]["test_base"]["top1"]; rl = json.load(open(os.path.join(R, "rel2.json")))["test"]
A, B = S[0], "#8fbcee"
rows = [("Ideal input: all 16 heights, height and Hz scale known", 100 * r["test_base"]["top1"], A), ("Ideal input: closest plane only", 100 * c1, A),
        ("Real-stack model: 16 frames", 100 * rl["16 frames, start at closest plane"]["top1"], B), ("Real-stack model: 5 frames, starting 0.3 Å higher", 100 * rl["5 frames every 0.2 A, start +0.3 A"]["top1"], B),
        ("Real-stack model: 3 frames", 100 * rl["3 frames every 0.2 A, start at closest"]["top1"], B), ("Real-stack model: 1 frame", 100 * rl["1 frame, closest plane"]["top1"], B),
        ("Real-stack model: 4 frames, all 1.0 Å or more above closest", 100 * rl["4 frames every 0.1 A, start +1.0 A"]["top1"], B)]
fig, ax = plt.subplots(figsize=(10.4, 4.9)); yy = np.arange(len(rows))[::-1]
ax.barh(yy, [v for _, v, _ in rows], 0.6, color=[c for _, _, c in rows])
for y0, (_, v, _) in zip(yy, rows): ax.text(v + 0.8, y0, f"{v:.1f} %", va="center", fontweight="bold")
ax.axvline(12.5, color=INK2, lw=1, ls=(0, (3, 3))); ax.text(13.3, -0.72, "chance (1 in 8)", color=INK2, fontsize=9.5, va="center")
ax.set_yticks(yy); ax.set_yticklabels([n for n, _, _ in rows]); ax.set_xlim(0, 108); ax.set_ylim(-1, len(rows) - 0.4); ax.set_xlabel("Top-1 accuracy on test cores (simulated)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
title(ax, "More heights, more chemistry, even when the absolute height is unknown", "Real-stack model: frames in order, relative spacing known, absolute height and Hz scale unknown, with blur, tilt and noise.")
fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(os.path.join(OUT, "fig3_height_value.png")); plt.close(fig)

# 4 height fingerprint: delta-f relative to the matched bare-H site, per group, vs plane
cat = pd.read_csv(os.path.join(W, "sites/index/catalog.csv")); cat = cat[(cat.registration_stress == 0) & (cat.variant == "base")].set_index("sample_id"); cur, cnt = {}, {}
for b in range(4, 232, 3):
    f = os.path.join(W, f"sites/packs/{b:03d}.npz")
    if not os.path.exists(f): continue
    d = np.load(f); c = d["clean"].astype(np.float32); ids = list(d["sample_id"])
    for i, s in enumerate(ids):
        if s not in cat.index: continue
        h = cat.at[s, "h_control"]
        if h == s or h not in ids: continue
        g = cat.at[s, "site_group"]; cur[g] = cur.get(g, 0) + (c[i] - c[ids.index(h)])[:, 12:17, 19:24].mean((1, 2)); cnt[g] = cnt.get(g, 0) + 1
fig, ax = plt.subplots(figsize=(9.2, 4.8)); z = np.arange(16) * 0.1
order = ["CH2CH3", "COOH", "CH3", "CHO", "NH2", "OCH3", "OH"]; ends = {}
for k, g in enumerate(order):
    v = cur[g] / cnt[g]; ax.plot(z, v, color=S[k], lw=2, marker="o", ms=3.5); ends[g] = v[0]
ys = sorted(ends.items(), key=lambda kv: -kv[1]); last = 9
for g, v in ys:                                                    # direct labels at the close end, nudged apart
    yl = min(v, last - 0.28); last = yl; ax.text(-0.04, yl, LAB.get(g, g), ha="right", va="center", fontsize=11, color=INK)
ax.axhline(0, color=INK2, lw=1); ax.set_xlim(-0.22, 1.55); ax.set_xlabel("Tip height above the closest simulated plane (Å)"); ax.set_ylabel("Δf minus bare-H site (Hz)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.text(0.62, 2.9, "close: repulsion orders groups\nby how far they protrude", color=INK2, fontsize=10.5); ax.text(0.62, -1.05, "far: attraction orders groups by size", color=INK2, fontsize=10.5)
ax.set_ylim(-1.3, 4.6)
title(ax, "A height fingerprint exists: each group has its own Δf(z) curve", f"Simulation, mean of {min(cnt.values())}+ matched panels per group, 2.6 Å outward of the attachment carbon.")
fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(os.path.join(OUT, "fig4_height_fingerprint.png")); plt.close(fig)

# 5 relaxation: gas vs surface on real controls (Julius's committed scores)
sc = os.path.join(W, "wt/julius_structural-relaxation/julius/structural_relaxation/outputs/scores.csv")
if os.path.exists(sc):
    s = pd.read_csv(sc); b = s[s.truth == 1].groupby(["parent", "arm"]).score.max().unstack().dropna(subset=["gas", "surface"]).sort_values("gas")
    fig, ax = plt.subplots(figsize=(8.6, 5.6)); yy = np.arange(len(b))
    for y0, (g, sf) in zip(yy, zip(b.gas, b.surface)): ax.plot([g, sf], [y0, y0], color="#c9c9c9", lw=2, zorder=1)
    ax.scatter(b.gas, yy, s=70, color=S[0], zorder=2, label="Gas-phase geometry", edgecolor="white", linewidth=1.5)
    ax.scatter(b.surface, yy, s=70, color=S[1], zorder=3, label="Surface-relaxed geometry", marker="D", edgecolor="white", linewidth=1.5)
    ax.set_yticks(yy); ax.set_yticklabels(b.index); ax.set_xlabel("Whole-image correlation r between simulation and the real scan"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.legend(frameon=False, loc="lower right")
    d = b.surface - b.gas
    title(ax, "Surface relaxation does not move the whole-image score", f"{len(b)} real control molecules (Julius's scores). Mean change {d.mean():+.4f}; surface better on {(d > 0).sum()} of {len(b)}. Overlapping markers = no change.")
    fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(os.path.join(OUT, "fig5_relaxation_real_controls.png")); plt.close(fig)
print(sorted(os.listdir(OUT)))

# 6 first real-data test: real H2Pc frames, every peripheral C-H site must be called H
rs = os.path.join(R, "real_sites.csv")
if os.path.exists(rs):
    d = pd.read_csv(rs); a = d[(d.molecule == "H2Pc") & d.scored & (d["mode"] == "rel_1frame") & (d.patch_valid >= 0.9)].copy()
    a["num"] = a.scan.str.extract(r"_(\d+)$").astype(int); s = a[a.num.between(110, 124)]; s = s.assign(dz=(s.z_A - s.z_A.min()).round(1))
    g = s.groupby("dz").apply(lambda x: pd.Series(dict(n=len(x), H=(x.pred == "H").sum()))); g["rate"] = 100 * g.H / g.n
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.bar(g.index, g.rate, 0.07, color=[S[0] if z <= 0.3 else "#8fbcee" for z in g.index])
    for z, row in g.iterrows(): ax.text(z, row.rate + 2, f"{int(row.H)}/{int(row.n)}", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(g.index); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlabel("Height of the real frame above the closest frame of the series (Å)"); ax.set_ylabel("Real C-H sites called H (%)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    c = s[s.dz <= 0.3]; f = s[s.dz > 0.3]
    title(ax, "First real-data test: bare sites of real H2Pc are recognised in close frames only",
          f"Truth is H at every site. Within 0.3 Å of the closest frame: {(c.pred == 'H').sum()} of {len(c)}. Higher: {(f.pred == 'H').sum()} of {len(f)}. One molecule, one session.")
    fig.tight_layout(rect=(0, 0, 1, 0.87)); fig.savefig(os.path.join(OUT, "fig6_real_h2pc_controls.png")); plt.close(fig)
    print("fig6", (c.pred == 'H').sum(), len(c), (f.pred == 'H').sum(), len(f))

# 7 positive control on real data: 275 labelled sites of 16 known molecules (sites and poses: Julius; scores: three classifiers)
rc, ru = os.path.join(R, "real_controls.json"), os.path.join(R, "real_controls_union.json")
if os.path.exists(rc) and os.path.exists(ru):
    g = json.load(open(rc))["gates"]; u = json.load(open(ru))
    groups = [("all sites", "All labelled sites"), ("pose r >= 0.5 and tip at height", "Pose fits (r ≥ 0.5) and\ntip at nominal height"), ("tip NOT at height", "Tip not at nominal height\naround the site")]
    series = [("Binary detector (Julius)", S[1], "D", lambda k: g[k]["julius"]), ("Eight-class model + element prior", "#8fbcee", "o", lambda k: g[k]["ours_prior"]),
              ("Ten-class union model + element prior", S[0], "o", lambda k: u[k]["uni0_el"])]
    fig, ax = plt.subplots(figsize=(10.2, 5.4)); y = 0; ticks = []
    for key, lab in groups:
        ys = []
        for i, (name, col, mk, get) in enumerate(series):
            a, lo, hi = get(key); ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle="round", zorder=2)
            ax.scatter([a], [y], s=80, color=col, marker=mk, edgecolor="white", linewidth=1.5, zorder=3, clip_on=False)
            ax.text(1.012, y, f"{a:.2f}", va="center", fontsize=11, fontweight="bold" if i == 2 else "normal"); ys.append(y); y -= 1
        ticks.append((np.mean(ys), f"{lab}\n{g[key]['n']} sites, {g[key]['n_sub']} substituted")); y -= 0.8
    ax.axvline(0.5, color="#9a9a9a", lw=1.2, ls=(0, (4, 3)), zorder=1); ax.text(0.492, 0.78, "chance", ha="right", va="bottom", fontsize=10, color=INK2)
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks]); ax.set_xlim(0.25, 1.0); ax.set_ylim(y + 1.2, 1.4)
    ax.set_xlabel("ROC AUC, bare C–H site vs substituted site (bar: 95 % interval, whole molecules resampled)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker=m, lw=2.2, markersize=8, markeredgecolor="white") for _, c, m, _ in series], labels=[s_[0] for s_ in series], frameon=False, loc="lower center", bbox_to_anchor=(0.40, -0.34), ncol=3, fontsize=10.5)
    title(ax, "Real scans: a side group is detected where the pose fits and the tip was at height",
          "275 labelled sites on 16 known molecules; all models trained on simulation only. Detection only: the type of the group is still wrong on real sites.")
    fig.tight_layout(rect=(0, 0.02, 0.95, 0.87)); fig.savefig(os.path.join(OUT, "fig7_real_controls.png"), bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    print("fig7 written")
