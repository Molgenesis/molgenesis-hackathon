"""Ablate tilt metadata on held-out, noisy eight-class panels without retraining."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from molgenesis.motifs.library import DATA, OUTPUT, sources
from molgenesis.motifs.inference import candidates, combined, fit_classifier, fit_site
import numpy as np


def evaluate_batch(job):
    root, folder, rows = job
    panels = defaultdict(list)
    for r in rows:
        panels[r["panel_id"]].append(r)
    results, raw, fit, flat = [], [], [], []
    with zipfile.ZipFile(root / rows[0]["archive"]) as archive:
        for panel in panels.values():
            views = list(candidates(folder, panel[0]))
            for r in panel:
                prefix = Path(r["archive"]).stem + "/" + r["sample_id"]
                stack = np.load(io.BytesIO(archive.read(prefix + "/df_exp.npy")))
                obs, best, zero = fit_site(stack, r, views)
                results.append(dict(sample_id=r["sample_id"], core=r["core"], split=r["split"],
                                    truth=r["site_group"], actual_tilt=float(r["tilt_deg"]),
                                    fitted_tilt=best["angle"], fitted_dz=best["dz"],
                                    rmse=best["rmse"], flat_rmse=zero["rmse"]))
                raw.append(obs)
                fit.append(best["delta"])
                flat.append(zero["delta"])
    return results, combined(np.stack(raw), np.stack(fit)), combined(np.stack(raw), np.stack(flat))


def main(args):
    from molgenesis.motifs.benchmark import load_index, write_csv, VIEWS

    root, source = next((p, s) for p, s in sources(args.data) if p.name == "MolGenesis_site_run")
    groups = defaultdict(list)
    for row in source:
        if row["split"] != "train" and row["variant"] == "base" and row["registration_stress"] == "0":
            groups[row["batch"]].append(row)
    tasks = [(root, args.folder, rows) for rows in groups.values()]
    results, fits, flats = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (records, fit, flat) in enumerate(pool.map(evaluate_batch, tasks), 1):
            results.extend(records)
            fits.append(fit)
            flats.append(flat)
            if i % 20 == 0:
                print(f"Processed {i}/{len(tasks)}", flush=True)
    cols, features = load_index(args.folder)
    model = fit_classifier(cols, features, jobs=args.workers)
    positions = {key: i for i, key in enumerate(cols["sample_id"])}
    ids = [positions[r["sample_id"]] for r in results]
    known = np.column_stack([features[k][ids] for k in VIEWS["combined"]])
    for key, x in [("known", known), ("flat", np.concatenate(flats)), ("estimated", np.concatenate(fits))]:
        for r, prediction in zip(results, model.predict(x), strict=True):
            r[key] = prediction
    dest = args.folder / "evaluation"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "tilt_predictions.csv", results)
    scores = []
    for split in ("val", "test", "challenge"):
        for subset in ("all", "tilted"):
            subset_rows = [r for r in results if r["split"] == split and (subset == "all" or r["actual_tilt"])]
            if not subset_rows:
                continue
            row = dict(split=split, subset=subset, n=len(subset_rows))
            row["tilt_mae_deg"] = np.mean([abs(r["fitted_tilt"] - r["actual_tilt"]) for r in subset_rows])
            for key in ("flat", "estimated", "known"):
                row[key] = np.mean([r[key] == r["truth"] for r in subset_rows])
            print(split, subset, *(f"{row[k]:.2%}" for k in ("flat", "estimated", "known")), flush=True)
            scores.append(row)
    write_csv(dest / "tilt_scores.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args())
