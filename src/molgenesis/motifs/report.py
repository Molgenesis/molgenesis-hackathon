"""Lightweight, standalone figures and tables for the matched-panel study."""
import base64
import csv
from html import escape
import io
import json
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .signals import Z
from .benchmark import write_csv


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def confidence(folder):
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["view"] == "combined" and r["task"] == "eight"
                and r["variant"] == "base"]
    gap = np.array([float(r["vote_gap"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    correct = np.array([r["truth"] == r["predicted"] for r in rows])
    top2 = np.array([r["truth"] in (r["predicted"], r["second"]) for r in rows])
    threshold = float(np.quantile(gap[split == "val"], .2))
    decisions = []
    for fold in ("val", "test", "challenge"):
        use = split == fold
        high = use & (gap >= threshold)
        low = use & ~high
        decisions.append(dict(split=fold, threshold=threshold, n=use.sum(), top2=top2[use].mean(),
                              retained=high.sum(), coverage=high.sum()/use.sum(),
                              retained_accuracy=correct[high].mean(), review_accuracy=correct[low].mean()))
    write_csv(folder / "vote_gaps.csv", decisions)
    return decisions


def png_url(buf):
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def strip(patches, scale, cmap):
    # Draw +y up, +x outward. Keep each eight-group row on a shared physical scale.
    array = np.concatenate(list(patches[:, ::-1, :]), axis=1)
    rgb = matplotlib.colormaps[cmap](.5 + array/(2*scale), bytes=True)[..., :3]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return png_url(buf)


def panel(folder):
    name = "MolGenesis_complex_004"
    base = folder.parent / "MolGenesis_site_run" / "index" / name
    labels = read(base / "site_labels.csv")
    samples = [r for r in labels if r["variant"] == "base" and r["panel_id"] == "b004p00"]
    ids = [r["sample_id"] for r in samples]
    with np.load(folder / "patches" / (name+".npz")) as d, np.load(base / "patches.npz") as p:
        raw = p["noisy_hz"][[p["sample_id"].tolist().index(i) for i in ids]]
        delta = d["delta_hz"][[d["sample_id"].tolist().index(i) for i in ids]]
    planes = []
    for k, z in enumerate(Z):
        scale = np.quantile(abs(raw[:, k]), .995)
        limit = np.quantile(abs(delta[:, k]), .995)
        planes.append(dict(z=f"{z:.1f}", raw=strip(raw[:, k], scale, "gray"),
                           delta=strip(delta[:, k], limit, "RdBu_r"),
                           scale=f"{scale:.2f}", limit=f"{limit:.2f}"))
    np.savez_compressed(folder / "example_panel.npz", sample_id=ids, z_A=Z, raw_hz=raw, delta_hz=delta,
                        site_group=[r["site_group"] for r in samples], pitch_A=.18)
    names = "".join(f"<span>{r['site_group']}</span>" for r in samples)
    return f"""
    <div class="control"><label for="height">Closest tip support</label>
    <input id="height" type="range" min="0" max="15" value="4"><output id="z"></output></div>
    <div class="scroll"><div class="strips"><div class="names">{names}</div>
    <p id="a"></p><img id="raw" alt="Noisy input, eight matched site patches">
    <p id="b"></p><img id="delta" alt="Signed difference from an independently simulated bare backbone">
    </div></div>
    <script>
    const frames={json.dumps(planes)};
    const elem=id=>document.getElementById(id);
    function draw(){{
      const f=frames[elem('height').value];
      elem('z').textContent=f.z+' Å';
      elem('raw').src=f.raw;
      elem('delta').src=f.delta;
      elem('a').textContent='Noisy Δf   ·   black −'+f.scale+' to white +'+f.scale+' Hz';
      elem('b').textContent='Residual   ·   blue −'+f.limit+' to red +'+f.limit+' Hz';
    }}
    elem('height').addEventListener('input',draw);
    draw();
    </script>"""


def registration_plot(folder, records):
    fig, axes = plt.subplots(len(records), 3, figsize=(7.5, len(records)*2.34), squeeze=False,
                             layout="constrained")
    for row, record in zip(axes, records):
        with np.load(folder / (record["map"]+"_delta.npz")) as a:
            valid = a["valid"]
            low, high = np.percentile(a["observed_hz"][valid], [1, 99])
            bound = np.percentile(abs(a["delta_hz"][valid]), 99)
            for i, key in enumerate(("observed_hz", "fitted_hz", "delta_hz")):
                ax = row[i]
                lo, hi = (low, high) if i < 2 else (-bound, bound)
                ax.imshow(np.where(valid, a[key], np.nan), origin="lower", vmin=lo, vmax=hi,
                          cmap="gray" if i < 2 else "RdBu_r", interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_facecolor("#e6ebe9")
                if i == 0:
                    ax.set_ylabel(record["map"], fontsize=10)
                if i == 1:
                    ax.contour(a["core_mask"], levels=[.5], colors=["#1bdaca"], linewidths=.45)
                ax.set_xlabel(f"{lo:.1f} to {hi:.1f} Hz", fontsize=9)
    for ax, title in zip(axes[0], ("Observed", "Fitted backbone", "Residual")):
        ax.set_title(title, fontsize=11, weight="bold")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    plt.close(fig)
    return f'<img class="maps" src="{png_url(buf)}" alt="Real maps, fitted templates and signed residuals">'


def table(head, rows):
    def tr(row, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>"
    return ('<div class="scroll"><table><thead>' + tr(head, "th") + "</thead><tbody>"
            + "".join(tr(r, "td") for r in rows) + "</tbody></table></div>")


def pct(value):
    return f"{float(value):.2%}"


def portable_section(folder):
    if not (folder / "scores.csv").is_file():
        return ""
    rows = read(folder / "scores.csv")
    base = {(r["model"], r["schedule"], r["split"]): r for r in rows if r["subset"] == "base"}
    experiments = [
        ("16 heights", "eight_raw", "all"),
        ("16 heights, position augmentation", "eight_jitter", "all"),
        ("16 heights + residual", "eight_combined", "all"),
        ("1 height, plane 0", "eight_sparse", "one_near"),
        ("3 heights, planes 0, 5, 10", "eight_sparse", "three"),
        ("5 heights, planes 0–4", "eight_sparse", "five_near"),
        ("18 groups, 16 heights", "extended_raw", "all"),
        ("18 groups, 16 heights + residual", "extended_combined", "all")]
    metrics = table(["Portable CNN", "Test N", "Test", "Macro recall", "Challenge"],
                    [[label, base[k,s,"test"]["n"], pct(base[k,s,"test"]["accuracy"]),
                      pct(base[k,s,"test"]["macro_recall"]), pct(base[k,s,"challenge"]["accuracy"])]
                     for label, k, s in experiments])
    details = ""
    if (folder / "robustness.csv").is_file():
        rates = {(r["model"],r["condition"]):r["accuracy"]
                 for r in read(folder/"robustness.csv") if r["split"] == "test"}
        details += "<h3>How sensitive is the classifier to site placement?</h3>"
        details += table(["Displacement", "Standard", "Position augmentation"],
                         [[key, pct(rates["raw",key]), pct(rates["jitter",key])]
                          for key in ("nominal","inward_1","inward_2","outward_1","outward_2","left_2","right_2")])
        details += f"""<p>One pixel is 0.18 Å. Each shifted crop was resampled from the original full scan.
        With an estimated tilt and a correctly centered site, the residual CNN reached
        <strong>{pct(rates['combined','fitted'])}</strong> on the eight-group synthetic test.</p>"""
    controls = ""
    if (folder / "real_controls.csv").is_file():
        data = read(folder / "real_controls.csv")
        scored = [r for r in data if r["status"] == "scored"]
        retained = [r for r in scored if r["review"] == "0"]
        wrong = [r for r in scored if r["first"] != "H"]
        controls = f"""<h3>Negative controls on experimental images</h3>
        <p>Of {len(data)} candidate C–H positions, {len(scored)} had usable crops. The single-frame network
        called H at {len(scored)-len(wrong)} of those. The synthetic review threshold flagged
        {sum(r['review']=='1' for r in wrong)} of {len(wrong)} false positives. It retained
        {len(retained)} calls, including {sum(r['first']=='H' for r in retained)} correct H calls.</p>
        <aside>Only known C–H sites were tested. These related frames cannot measure sensitivity to
        real substituents. Excluded sites and manual reviews reduce coverage.</aside>"""
        per_frame = []
        for name in sorted({r["frame"] for r in data}):
            f = [r for r in scored if r["frame"] == name]
            per_frame.append([name, sum(r["frame"]==name for r in data), len(f),
                              sum(r["first"] == "H" for r in f), sum(r["review"]=="1" for r in f)])
        controls += table(["Frame", "Candidates", "Usable", "Called H", "Review"], per_frame)
    return f"""<section><small>NEW &nbsp; PORTABLE CLASSIFIERS</small>
    <h2>How much can we read from small site crops?</h2>
    <p>These independent convolutional networks use registered 28 × 28 patches.
    The input-only models need no scaffold simulation at inference.
    The residual models here use the recorded tilt. All test and challenge percentages
    below come from synthetic scans with known sites.</p>{metrics}
    <p>Model selection, temperature scaling and the review threshold use validation data only.
    The extended task has as few as five test cases for some classes.</p>
    {controls}<details><summary>Inspect the position stress test</summary>{details}</details>
    </section>"""


def sections(folder):
    yield "PORTABLE", portable_section(folder / "site_net")
    ev = folder / "evaluation"
    scores = read(ev / "scores.csv")
    groups = read(ev / "groups.csv")
    tilt = read(ev / "tilt_scores.csv")
    gaps = confidence(ev)
    with sqlite3.connect((folder / "motifs.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        stats = db.execute("""SELECT count(*), count(DISTINCT mol_id), count(DISTINCT core),
                           count(DISTINCT site_group) FROM motifs""").fetchone()
        counts = db.execute("""SELECT site_group, sum(source='MolGenesis_site_run'),
          sum(source='MolGenesis_SF'), sum(source='MolGenesis_mixed'), count(*)
          FROM motifs GROUP BY site_group ORDER BY count(*) DESC""").fetchall()
    yield "STATS", " · ".join(f"{n:,} {label}" for n, label in zip(stats, ("stacks", "graphs", "cores", "targets")))
    yield "PANEL", panel(folder)
    yield "COUNTS", table(["Target", "Matched", "S/F", "Mixed", "Total"], counts)
    views = list(dict.fromkeys(r["view"] for r in scores if r["task"] == "eight"))
    folds = ["val", "test", "challenge"]
    def score(key, subset, fold, view):
        return next(r for r in scores if r["task"] == key and r["split"] == fold
                    and r["view"] == view and r["subset"] == subset)
    yield "SCORES", table(["Eight-class input", "Validation", "Test", "Challenge"],
                          [[v, *[pct(score("eight", "base", s, v)["accuracy"]) for s in folds]] for v in views])
    pairs = []
    for task in ("six", "eight", "extended"):
        subsets = ["base"] if task != "eight" else ["base", "pentacene", "diazapyrene", "quinacridone",
                   "spectators", "recessed", "tip", "rotamer", "H2Pc", "PTCDA", "TOAT"]
        for subset in subsets:
            fold = "challenge" if subset in ("H2Pc", "PTCDA", "TOAT") else "test"
            a, b = [score(task, subset, fold, k) for k in ("pixels", "combined")]
            pairs.append([task, subset, b["n"], pct(a["accuracy"]), pct(b["accuracy"]), pct(b["macro_recall"])])
    yield "SUBSETS", table(["Task", "Subset", "N", "Pixels", "Combined", "Macro recall"], pairs)
    def recall(group, split, view):
        return next(r for r in groups if r["task"] == "eight" and r["group"] == group
                    and r["split"] == split and r["view"] == view)
    yield "GROUPS", table(["Group", "Test pixels", "Test combined", "Challenge pixels", "Challenge combined"],
                          [[g, *[pct(recall(g, s, v)["recall"]) for s in folds[1:] for v in ("pixels", "combined")]]
                           for g in sorted({r["group"] for r in groups if r["task"] == "eight"})])
    yield "TILT", table(["Split", "Subset", "N", "Flat", "Estimated", "Recorded", "Tilt MAE"],
                        [[r["split"], r["subset"], r["n"], pct(r["flat"]), pct(r["estimated"]), pct(r["known"]),
                          f"{float(r['tilt_mae_deg']):.2f}°"] for r in tilt])
    yield "THRESHOLD", f"{gaps[0]['threshold']:.4f}"
    yield "GAPS", table(["Split", "Top 2", "Kept", "Coverage", "Kept accuracy", "Review accuracy"],
                        [[r["split"], pct(r["top2"]), r["retained"], pct(r["coverage"]),
                          pct(r["retained_accuracy"]), pct(r["review_accuracy"])] for r in gaps])
    path = folder / "experimental"
    if (path / "registration.csv").is_file():
        records = read(path / "registration.csv")
        yield "EXPERIMENT", table(["Frame", "Angle", "Template z", "Core r", "Rim r"],
                                  [[r["map"], f"{float(r['angle_deg']):.0f}°", f"{r['template_z_A']} Å",
                                    f"{float(r['r_core']):.3f}", f"{float(r['r_rim']):.3f}"] for r in records])
        yield "FIGURE", registration_plot(path, records)
    else:
        yield "EXPERIMENT", "No experimental maps supplied."
        yield "FIGURE", ""
