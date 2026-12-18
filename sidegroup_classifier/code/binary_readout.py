"""Fit and evaluate a binary readout over frozen simulation-trained patch encoders."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

from gated_sites import POSE_R_MIN, ZOK_MIN


class SiteEncoder(nn.Module):
    """The union/matched checkpoint architecture."""

    def __init__(self, classes):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
            )

        self.b1 = block(1, 48)
        self.b2 = block(48, 96)
        self.b3 = block(96, 144)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(288, classes))

    def features(self, x):
        x = self.b3(F.max_pool2d(self.b2(F.max_pool2d(self.b1(x), 2)), 2))
        return torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)

    def forward(self, x):
        return self.head(self.features(x))


def embedding(patches, offsets, checkpoints):
    """One vector per site, averaged over both lateral reflections and close planes."""
    near = np.isfinite(offsets) & (offsets <= 0.31)
    if not near.any(axis=1).all() or not np.isfinite(patches[near]).all():
        raise ValueError("Each site needs a finite patch within 0.31 Å of the closest frame")
    sites = np.where(near)[0]
    x = torch.from_numpy(patches[near, None].astype(np.float32))
    x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True, correction=0) + 1e-6)
    pooled = []
    for path in checkpoints:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        encoder = SiteEncoder(len(ck["classes"]))
        encoder.load_state_dict(ck["state"])
        encoder.eval()
        with torch.inference_mode():
            vectors = [(encoder.features(b) + encoder.features(b.flip(2))).numpy() / 2 for b in x.split(64)]
        vectors = np.concatenate(vectors)
        pooled.append(np.stack([vectors[sites == i].mean(axis=0) for i in range(len(patches))]))
    return np.concatenate(pooled, axis=1)


def family_for(molecule):
    if molecule.startswith("TOAT"):
        return "TOAT family"
    if molecule in {"PP-TI108", "PP-TI160"}:
        return "methyl controls"
    return molecule


def fit_readout(x, y, families, l2=0.1, *, emphasis=None):
    """Balance classes and families within each class, then fit a ridge logistic head."""
    weights = np.zeros(len(y))
    if emphasis is None:
        emphasis = np.ones(len(y))
    for positive in (False, True):
        group = y == positive
        unique = np.unique(families[group])
        if not len(unique):
            raise ValueError("Training fold is missing a binary class")
        for family in unique:
            same = group & (families == family)
            weights[same] = 0.5 * emphasis[same] / (len(unique) * emphasis[same].sum())

    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.1)
    z = (x - mean) / scale

    def objective(params):
        logits = z @ params[:-1] + params[-1]
        loss = weights @ (np.logaddexp(0, logits) - y * logits) + l2 / 2 * (params[:-1] @ params[:-1])
        residual = weights * (expit(logits) - y)
        gradient = np.r_[residual @ z + l2 * params[:-1], residual.sum()]
        return loss, gradient

    result = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=result.x[:-1].tolist(),
                intercept=float(result.x[-1]))


def score_readout(x, model):
    return expit((x - model["mean"]) / model["scale"] @ model["weights"] + model["intercept"])


def hold_out_families(x, y, families, gate, *, emphasis=None):
    scores = np.full(len(y), np.nan)
    for family in np.unique(families):
        held = families == family
        train = ~held & gate
        hold_score = held & np.isfinite(x).all(axis=1)
        if hold_score.any():
            train_emphasis = None if emphasis is None else emphasis[train]
            model = fit_readout(x[train], y[train], families[train], emphasis=train_emphasis)
            scores[hold_score] = score_readout(x[hold_score], model)
    return scores


def metrics(y, scores):
    positives, negatives = int(y.sum()), int((~y).sum())
    auc = (rankdata(scores)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    # Group tied scores so precision and recall are measured at real thresholds.
    order = np.argsort(-scores)
    rank_ends = np.flatnonzero(np.r_[scores[order][1:] != scores[order][:-1], True])
    true_positive = y[order].cumsum()[rank_ends]
    ap = np.diff(np.r_[0, true_positive]) @ (true_positive / (rank_ends + 1)) / positives
    return dict(auc=round(float(auc), 4), average_precision=round(float(ap), 4),
                found_at_half=int((y & (scores >= 0.5)).sum()),
                false_alarms_at_half=int((~y & (scores >= 0.5)).sum()))


def read_predictions(path, data):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(r["mol"], r["true"], float(r["x"]), float(r["y"])) for r in rows]
    if keys != list(zip(data["mol"], data["true"], data["x"], data["y"])):
        raise ValueError(f"{path}: site order differs from patch file")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("results", type=Path, help="directory with the frozen checkpoints and original predictions")
    parser.add_argument("julius_sites", type=Path, help="Julius's binary_sites.csv")
    parser.add_argument("out", type=Path, help="directory for model, metrics and held-out predictions")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = np.load(args.patches)
    rows = read_predictions(args.results / "real_eval_union.csv", data)
    lomo = read_predictions(args.results / "real_eval_matched_lomo.csv", data)
    julius = read_predictions(args.julius_sites, data)
    checkpoints = [args.results / name for name in ("union.pt", "matched.pt")]
    features = embedding(data["P"], data["dz"], checkpoints)
    y = data["true"] != "H"
    families = np.array([family_for(m) for m in data["mol"]])
    gate = np.array([float(r["fit_r"]) >= POSE_R_MIN and float(r["zok0"]) >= ZOK_MIN for r in rows])
    union = np.array([float(r["s03"]) for r in rows])
    union_prior = np.array([float(r["s03_el"]) for r in rows])
    published = (union_prior + np.array([float(r["s03_el"]) for r in lomo])) / 2
    scores = {
        "julius_binary": np.array([float(r["p_substituent"]) for r in julius]),
        "union_image_only": union,
        "union_element_prior": union_prior,
        "published_molecule_holdout_ensemble": published,
        "binary_readout_family_holdout": hold_out_families(features, y, families, gate),
    }
    subsets = {"all": np.ones(len(y), bool), "gated": gate, "off_gate": ~gate,
               "methyl_controls": families == "methyl controls"}
    report = {name: {part: metrics(y[use], v[use]) for part, use in subsets.items()}
              for name, v in scores.items()}
    for key, value in subsets.items():
        report.setdefault("counts", {})[key] = dict(sites=int(value.sum()), substituted=int((y & value).sum()))
    model = fit_readout(features[gate], y[gate], families[gate])
    model["encoders"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "binary_readout.json").write_text(json.dumps(model, separators=(",", ":")) + "\n", encoding="utf-8")
    (args.out / "binary_readout_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out / "binary_readout_holdout.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mol", "x", "y", "true", "held_out_family", "gated", *scores])
        for i, row in enumerate(rows):
            writer.writerow([row["mol"], row["x"], row["y"], row["true"], families[i], int(gate[i]),
                             *(f"{v[i]:.8f}" for v in scores.values())])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
