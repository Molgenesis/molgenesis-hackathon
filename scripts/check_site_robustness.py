"""Evaluate measured tilt and site-position sensitivity without touching the model weights."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import os
from pathlib import Path
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from molgenesis.motifs.library import DATA, OUTPUT, reference_name, sources
from molgenesis.motifs.signals import aligned_template
from molgenesis.motifs.catalog import pool_pixels
from molgenesis.site_patches import site_grid
import numpy as np
from scipy.ndimage import map_coordinates


def expanded(stack, row):
    """Add two observed pixels on each side so translated crops never use invented data."""
    grid, _ = site_grid(row, stack.shape)
    u = np.arange(-2, 30)
    coords = (grid[:, :1, :1] + (grid[:, 1:2, :1]-grid[:, :1, :1])*u[:, None]
              + (grid[:, :1, 1:2]-grid[:, :1, :1])*u[None, :])
    if coords.min() < 0 or coords.max() > 127:
        raise ValueError(f"Truncated input for {row['sample_id']}")
    return np.stack([map_coordinates(img, coords, order=1, prefilter=False) for img in stack])


def prepare_batch(job):
    root, folder, batch = job
    stem = Path(batch[0][0]["archive"]).stem
    cache, raw, delta, ids = {}, [], [], []
    with zipfile.ZipFile(root / (stem + ".zip")) as z:
        for row, fitted in batch:
            key = row["sample_id"]
            stack = np.load(io.BytesIO(z.read(stem + "/" + key + "/df_exp.npy")))
            crop = expanded(stack, row)
            angle = int(fitted["fitted_tilt"])
            start = round(float(fitted["fitted_dz"])*10)+2
            idx = (row["panel_id"], angle)
            if idx not in cache:
                path = folder / "references" / reference_name(row["core"], angle)
                cache[idx] = aligned_template(path, row)[2]
            ids.append(key)
            raw.append(crop)
            delta.append(crop[:, 2:30, 2:30] - cache[idx][start:start+16])
    raw = np.stack(raw)
    outputs = {"nominal": pool_pixels(raw[:, :, 2:30, 2:30]), "fitted": pool_pixels(np.stack(delta))}
    for step in (1, 2):
        for label, dy, dx in (("left", step, 0), ("right", -step, 0),
                              ("outward", 0, step), ("inward", 0, -step)):
            outputs[f"{label}_{step}"] = pool_pixels(raw[:, :, 2+dy:30+dy, 2+dx:30+dx])
    return ids, outputs


def main(args):
    with (args.folder / "evaluation/tilt_predictions.csv").open(newline="", encoding="utf-8") as file:
        poses = {r["sample_id"]: r for r in csv.DictReader(file)}
    root, rows = next((p, s) for p, s in sources(args.data) if p.name == "MolGenesis_site_run")
    groups = defaultdict(list)
    for r in rows:
        if r["sample_id"] in poses:
            groups[r["batch"]].append((r, poses[r["sample_id"]]))
    ids, values = [], defaultdict(list)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [(root, args.folder, batch) for batch in groups.values()]
        for i, (keys, views) in enumerate(pool.map(prepare_batch, tasks), 1):
            ids.extend(keys)
            for key, features in views.items():
                values[key].append(features)
            if i % 20 == 0:
                print(f"Checked {i}/{len(tasks)}", flush=True)
    if set(ids) != set(poses) or len(ids) != len(poses):
        raise ValueError("Missing or repeated source IDs")
    from molgenesis.motifs.benchmark import write_csv
    from molgenesis.motifs.site_net import load_model, logits
    import torch

    torch.set_num_threads(args.workers)
    x = {k: torch.from_numpy(np.concatenate(a)).reshape(len(ids), 16, 7, 7) for k, a in values.items()}
    with np.load(args.folder / "features.npz") as f:
        loc = {key: i for i, key in enumerate(f["sample_id"])}
        expected = f["raw_pool"][[loc[key] for key in ids]]
        np.testing.assert_allclose(x["nominal"].numpy().reshape(len(ids), -1), expected, atol=1e-5)
    x["fitted"] = torch.cat((x["nominal"], x["fitted"]), dim=1)
    out = args.folder / "site_net"
    raw, meta = load_model(out/"eight_raw.pt")
    combined, other = load_model(out/"eight_combined.pt")
    jitter, j_meta = load_model(out/"eight_jitter.pt")
    if not meta["labels"] == other["labels"] == j_meta["labels"]:
        raise ValueError("Checkpoints have incompatible label sets")
    y = np.array([poses[k]["truth"] for k in ids])
    folds = np.array([poses[k]["split"] for k in ids])
    report = []
    for condition, inputs in x.items():
        models = {"combined": combined} if condition == "fitted" else {"raw": raw, "jitter": jitter}
        for name, model in models.items():
            scores = logits(model, inputs)
            guess = np.array(meta["labels"])[scores.argmax(1).numpy()]
            for fold in ("val", "test", "challenge"):
                use = folds == fold
                report.append(dict(model=name, condition=condition, split=fold, n=use.sum(),
                                   accuracy=(guess[use]==y[use]).mean()))
    write_csv(out / "robustness.csv", report)
    for r in report:
        if r["split"] == "test":
            print(r["model"], r["condition"], f"{r['accuracy']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args())
