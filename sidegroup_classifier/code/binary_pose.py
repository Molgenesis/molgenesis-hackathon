"""Range of binary substitution scores under small in-plane registration shifts."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F

from binary_readout import SiteEncoder, metrics, read_predictions
from gated_sites import CONF_MIN, NEEDS, POSE_R_MIN, ZOK_MIN


# Two pixels in the registered 0.18 Å patch coordinate convention.
SHIFT_PIXELS = 2


def score_interval(model, classes, patches, close, elements, shift=SHIFT_PIXELS):
    """Return one [min, max] score per site after shifting by 0 or ±shift along either axis."""
    near = np.asarray(close, dtype=bool)
    if not near.any(axis=1).all() or not np.isfinite(patches[near]).all():
        raise ValueError("Each site needs at least one valid close patch")
    ids = np.where(near)[0]
    x = torch.from_numpy(patches[near, None].astype(np.float32))
    supported = {**NEEDS, "C=O": "O"}
    weights = np.array([
        [bool(set(el) & {"F", "Cl", "Br", "I"}) if name == "halogen"
         else all(atom in el for atom in supported[name]) for name in classes]
        for el in elements
    ])
    offsets = [(0, 0)] if shift == 0 else [(0, 0), (shift, 0), (-shift, 0), (0, shift), (0, -shift)]
    scores = []
    with torch.inference_mode():
        padded = F.pad(x, (shift, shift, shift, shift), mode="replicate") if shift else x
        h, w = x.shape[2:]
        for dy, dx in offsets:
            p = padded[:, :, shift + dy:shift + dy + h, shift + dx:shift + dx + w]
            logp = []
            for batch in p.split(64):
                b = (batch - batch.mean((1, 2, 3), keepdim=True)) / (batch.std((1, 2, 3), keepdim=True) + 1e-6)
                logp.append(torch.log(((model(b).softmax(1) + model(b.flip(2)).softmax(1)) / 2).clamp_min(1e-30)).numpy())
            q = np.concatenate(logp)
            p_site = softmax(np.stack([q[ids == i].mean(axis=0) for i in range(len(near))]), axis=1)
            p_site *= weights
            scores.append(1 - p_site[:, classes.index("H")] / p_site.sum(axis=1))
    return np.stack((np.min(scores, axis=0), np.max(scores, axis=0)), axis=1)


def decide_binary(low, high, pose_r, valid_fraction):
    """Use the same decision thresholds throughout the plausible pose neighborhood."""
    if not np.isfinite([low, high, pose_r, valid_fraction]).all():
        return "abstain"
    if pose_r < POSE_R_MIN or valid_fraction < ZOK_MIN:
        return "abstain"
    if low >= CONF_MIN:
        return "substituted"
    if high <= 1 - CONF_MIN:
        return "bare"
    return "abstain"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("results", type=Path, help="directory with the frozen union model and original predictions")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = np.load(args.patches)
    rows = read_predictions(args.results / "real_eval_union.csv", data)
    lomo = read_predictions(args.results / "real_eval_matched_lomo.csv", data)
    ck = torch.load(args.results / "union.pt", map_location="cpu", weights_only=True)
    model = SiteEncoder(len(ck["classes"]))
    model.load_state_dict(ck["state"])
    model.eval()
    elements = [set(re.findall("[A-Z][a-z]*", token)) for token in data["elements"]]
    near = np.isfinite(data["dz"]) & (data["dz"] <= 0.31)
    intervals = score_interval(model, list(ck["classes"]), data["P"], near, elements)
    union = np.array([float(r["s03_el"]) for r in rows])
    old = (union + np.array([float(r["s03_el"]) for r in lomo])) / 2
    pose = np.array([float(r["fit_r"]) for r in rows])
    valid = np.array([float(r["zok0"]) for r in rows])
    truth = np.where(data["true"] == "H", "bare", "substituted")
    gate = (pose >= POSE_R_MIN) & (valid >= ZOK_MIN)
    report = {}
    predictions = {}
    for name, scores in {
        "single_pose_union": np.stack((union, union), axis=1),
        "published_molecule_holdout_ensemble": np.stack((old, old), axis=1),
        "union_pose_interval": intervals,
    }.items():
        calls = np.array([decide_binary(a, b, r, z) for (a, b), r, z in zip(scores, pose, valid)])
        predictions[name] = calls
        report[name] = dict(metrics(truth == "substituted", scores[:, 0]),
                            gated_sites=int(gate.sum()), answered=int((calls != "abstain").sum()),
                            correct=int((calls == truth).sum()),
                            found=int(((calls == "substituted") & (truth == "substituted")).sum()),
                            false_alarms=int(((calls == "substituted") & (truth == "bare")).sum()),
                            missed=int(((calls == "bare") & (truth == "substituted")).sum()))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "binary_pose_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out / "binary_pose_calls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mol", "x", "y", "true", "gated", "score_min", "score_max", *predictions])
        for i, row in enumerate(rows):
            writer.writerow([row["mol"], row["x"], row["y"], row["true"], int(gate[i]),
                             *(f"{v:.8f}" for v in intervals[i]), *(v[i] for v in predictions.values())])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
