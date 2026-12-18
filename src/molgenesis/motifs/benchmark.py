"""Frozen comparisons on noisy, registered patches, with disjoint scaffold splits."""
import csv
import sqlite3

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

SIX = ("H", "CH3", "OH", "NH2", "CH2CH3", "COOH")
EIGHT = SIX + ("OCH3", "CHO")
VIEWS = {"pixels": ("raw_pool",), "fingerprints": ("raw_fp",),
         "residual": ("delta_pool",), "pixels+fp": ("raw_pool", "raw_fp"),
         "pixels+residual": ("raw_pool", "delta_pool"),
         "combined": ("raw_pool", "raw_fp", "delta_pool", "delta_fp")}


def load_index(folder):
    db = sqlite3.connect((folder / "motifs.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        by_id = {r["sample_id"]: dict(r) for r in db.execute(
            """SELECT sample_id, mol_id, core, context, site_group, source, split, variant,
            panel_id, registration_stress, site_z_A, fixed_groups FROM motifs""")}
    finally:
        db.close()
    with np.load(folder / "features.npz") as f:
        ids = f["sample_id"]
        if len(set(ids)) != len(ids) or set(ids) != set(by_id):
            raise ValueError("Mismatched feature and catalog IDs")
        cols = {k: np.array([by_id[i][k] for i in ids]) for k in by_id[ids[0]]}
        features = {key: f[key] for key in VIEWS["combined"]}
    if not all(np.isfinite(v).all() for v in features.values()):
        raise ValueError("Non-finite features")
    return cols, features


def blocked(c):
    # A failure on one target excludes its entire panel from the benchmark.
    return np.isin(c["panel_id"], c["panel_id"][c["registration_stress"] != 0])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(folder, trees=96, jobs=3):
    c, features = load_index(folder)
    out = folder / "evaluation"
    out.mkdir(exist_ok=True)
    y = c["site_group"]
    primary = c["source"] == "MolGenesis_site_run"
    ok = ~blocked(c)
    base = c["variant"] == "base"
    spectators = np.array([bool(v) for v in c["fixed_groups"]])
    preds, summary, errors = [], [], []
    for task, keep in [("eight", primary), ("six", primary & np.isin(y, SIX)),
                       ("extended", np.ones(len(y), dtype=bool))]:
        train = ok & keep & (c["split"] == "train")
        held = ok & keep & ~train
        classes = np.unique(y[train])
        if not set(y[held]).issubset(classes):
            raise ValueError("Missing classes in training")
        for view, keys in VIEWS.items():
            if task != "eight" and view not in ("pixels", "combined"):
                continue
            x = np.concatenate([features[k] for k in keys], axis=1)
            model = ExtraTreesClassifier(n_estimators=trees, class_weight="balanced",
                                         random_state=20261216, n_jobs=jobs)
            model.fit(x[train], y[train])
            del x
            scores = model.predict_proba(np.column_stack([features[k][held] for k in keys]))
            decision = np.argsort(-scores, axis=1, kind="stable")
            predicted = np.full_like(y, "")
            predicted[held] = classes[decision[:, 0]]
            for j, i in enumerate(np.flatnonzero(held)):
                first, second = decision[j, :2]
                preds.append(dict(task=task, view=view, sample_id=c["sample_id"][i],
                                  split=c["split"][i], core=c["core"][i], variant=c["variant"][i],
                                  truth=y[i], predicted=predicted[i], second=classes[second],
                                  vote_gap=round(scores[j, first]-scores[j, second], 5)))
            del model
            for split in ("val", "test", "challenge"):
                use = held & (c["split"] == split)
                for subset, mask in [("base", base), ("tip", ~base & (c["variant"] != "rot180")),
                                     ("rotamer", c["variant"] == "rot180"),
                                     ("recessed", base & (c["site_z_A"] < -.8)),
                                     ("spectators", base & spectators),
                                     *[(core, base & (c["core"] == core)) for core in np.unique(c["core"][use])]]:
                    sub = use & mask
                    if not sub.any():
                        continue
                    truth, guess = y[sub], predicted[sub]
                    unique = np.unique(truth)
                    recalls = [np.mean(guess[truth == g] == g) for g in unique]
                    summary.append(dict(task=task, view=view, split=split, subset=subset,
                                        train=train.sum(), trees=trees, n=len(truth), correct=(truth == guess).sum(),
                                        accuracy=round(np.mean(truth == guess), 6),
                                        macro_recall=round(np.mean(recalls), 6)))
                    if subset == "base":
                        for g, recall in zip(unique, recalls):
                            wrong = guess[(truth == g) & (guess != g)]
                            errors.append(dict(task=task, view=view, split=split, group=g,
                                               n=(truth == g).sum(), recall=round(recall, 6),
                                               errors="|".join(f"{h}:{(wrong==h).sum()}" for h in np.unique(wrong))))
                        print(task, view, split, len(truth), f"{np.mean(truth==guess):.2%}", flush=True)
            write_csv(out / "scores.csv", summary)
            write_csv(out / "groups.csv", errors)
    write_csv(out / "predictions.csv", preds)
