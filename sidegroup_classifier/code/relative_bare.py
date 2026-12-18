"""Retrospective test of molecule-relative, H-versus-substituted screening."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from binary_readout import embedding, family_for, hold_out_families, read_predictions
from gated_sites import POSE_R_MIN, ZOK_MIN


def relative_features(values, scores, molecules, valid):
    """Subtract an unlabelled reference derived from the lowest third of valid sites.

    Ties at the reference boundary are included together. A molecule with fewer
    than four eligible sites has no reference. No held-out truth is consulted.
    """
    values = np.asarray(values, dtype=float)
    residual = np.full(values.shape, np.nan)
    for name in np.unique(molecules):
        use = (molecules == name) & valid
        observed = scores[use]
        if len(observed) < 4:
            continue
        limit = np.partition(observed, len(observed) // 3 - 1)[len(observed) // 3 - 1]
        reference = values[use & (scores <= limit)].mean(axis=0)
        residual[use] = values[use] - reference
    return residual


def budget_calls(scores, y, families, valid, budget, *, strata=None):
    """Set each held-out threshold using only other families' bare sites.

    Scores tied at the cutoff are not flagged. Missing scores or calibration
    sites yield an untested call, not a bare-H assignment.
    """
    thresholds = np.full(len(scores), np.nan)
    testable = valid & np.isfinite(scores)
    if strata is None:
        strata = np.zeros(len(scores), dtype=int)
    for stratum in np.unique(strata):
        same = strata == stratum
        for family in np.unique(families[same]):
            held = families == family
            bare = np.sort(scores[~held & same & ~y & testable])
            if len(bare):
                allowed = int(np.floor(budget * len(bare)))
                thresholds[held & same & testable] = bare[len(bare) - allowed - 1]
    return thresholds, scores > thresholds


def summarize(y, scores, molecules, select, thresholds=None, calls=None, hard=None):
    use = select & np.isfinite(scores)
    pairs = 0
    wins = 0.
    by_molecule = {}
    for mol in np.unique(molecules[use]):
        sites = use & (molecules == mol)
        labels = y[sites]
        positive, negative = int(labels.sum()), int((~labels).sum())
        if positive and negative:
            n_pairs = positive * negative
            n_wins = rankdata(scores[sites])[labels].sum() - positive * (positive + 1) / 2
            by_molecule[str(mol)] = round(float(n_wins / n_pairs), 4)
            wins += n_wins
            pairs += n_pairs
    sampled = y[use]
    p, n = int(sampled.sum()), int((~sampled).sum())
    auc = (rankdata(scores[use])[sampled].sum() - p * (p + 1) / 2) / (p * n) if p and n else None
    info = dict(sites=int(select.sum()), scored=int(use.sum()), positives=p, bare=n,
                auc=None if auc is None else round(float(auc), 4),
                within_molecule_auc=None if not pairs else round(wins / pairs, 4),
                within_molecule_pairs=pairs, per_molecule_auc=by_molecule)
    if thresholds is None and hard is not None:
        half = use & (scores >= 0.5)
        info.update(found_at_half=int((half & y).sum()), false_alarms_at_half=int((half & ~y).sum()),
                    hard_bare_at_half=int((half & hard).sum()))
    if thresholds is not None:
        screened = use & np.isfinite(thresholds)
        info.update(screened=int(screened.sum()), positives_screened=int((screened & y).sum()),
                    bare_screened=int((screened & ~y).sum()), flagged_substituted=int((screened & y & calls).sum()),
                    false_alarms=int((screened & ~y & calls).sum()),
                    hard_bare_screened=int((screened & hard).sum()),
                    hard_bare_false_alarms=int((screened & hard & calls).sum()))
    return info


def substrates_for(path, molecules):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    index = {r["id"]: r for r in rows}
    substrate = []
    for mol in molecules:
        row = index[mol]
        prefix = {stem.split("-", 1)[0] for stem in row["scans"].split(";")}
        if prefix != {row["substrate"]}:
            raise ValueError(f"{mol}: substrate disagrees with scan names")
        substrate.append(row["substrate"])
    return np.array(substrate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("controls", type=Path, help="Julius's structures/controls.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, default=3/139)
    args = parser.parse_args()
    if not 0 <= args.budget < 1:
        parser.error("--budget must be in [0, 1)")
    torch.set_num_threads(2)
    data = np.load(args.patches)
    rows = read_predictions(args.results / "real_eval_union.csv", data)
    checkpoint_paths = [args.results / name for name in ("union.pt", "matched.pt")]
    features = embedding(data["P"], data["dz"], checkpoint_paths)
    mol = data["mol"]
    families = np.array([family_for(m) for m in mol])
    substrate = substrates_for(args.controls, mol)
    y = data["true"] != "H"
    gate = np.array([float(r["fit_r"]) >= POSE_R_MIN and float(r["zok0"]) >= ZOK_MIN for r in rows])
    hard = ~y & (np.abs([float(r["exo_dz"] or "nan") for r in rows]) > 0.5)
    scores = np.array([float(r["s03"]) for r in rows])
    centered = relative_features(scores, scores, mol, gate)
    eligible = np.isfinite(centered)
    delta = relative_features(features, scores, mol, gate)
    emphasis = np.where(hard, 3., 1.)
    # Same held-out families and same training-site cohort in all readout comparisons.
    readouts = {
        "absolute": hold_out_families(features, y, families, eligible),
        "relative": hold_out_families(delta, y, families, eligible),
        "relative_hard_H": hold_out_families(delta, y, families, eligible, emphasis=emphasis),
    }
    methods = {"frozen_absolute": scores, "frozen_relative": centered}
    calibrated = {name: budget_calls(s, y, families, eligible, args.budget) for name, s in methods.items()}
    by_substrate = {
        name: budget_calls(s, y, families, eligible, args.budget, strata=substrate)
        for name, s in methods.items()
    }
    models = {**methods, **readouts}
    parts = {"all": np.ones(len(y), bool), **{str(s): substrate == s for s in np.unique(substrate)}}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "budget": args.budget,
        "scanned_by_substrate": {name: {"sites": int(p.sum()), "substituted": int((p & y).sum()),
                                       "gated": int((p & gate).sum()), "gated_substituted": int((p & gate & y).sum())}
                                 for name, p in parts.items()},
        "same_cohort": {
            name: {part: summarize(y, s, mol, p & eligible, *calibrated.get(name, (None, None)), hard=hard)
                   for part, p in parts.items()}
            for name, s in models.items()
        },
        "same_substrate_budget": {
            name: {part: summarize(y, methods[name], mol, p & eligible, *calibration, hard=hard)
                   for part, p in parts.items() if part != "all"}
            for name, calibration in by_substrate.items()
        },
        "gated_without_reference": int((gate & ~eligible).sum()),
    }
    (args.output / "relative_bare_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "relative_bare_sites.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mol", "x", "y", "true", "substrate", "gated", "hard_bare_H", *models,
                         "absolute_threshold", "relative_threshold", "absolute_call", "relative_call",
                         "absolute_same_substrate_call", "relative_same_substrate_call"])

        def call_for(calibration, i):
            threshold, flagged = calibration
            if not np.isfinite(threshold[i]):
                return "untested"
            return "substituted" if flagged[i] else "not_flagged"

        for i, row in enumerate(rows):
            writer.writerow([mol[i], row["x"], row["y"], row["true"], substrate[i], int(gate[i]), int(hard[i]),
                             *(f"{v[i]:.8f}" if eligible[i] and np.isfinite(v[i]) else "" for v in models.values()),
                             *(f"{t[i]:.8f}" if np.isfinite(t[i]) else "" for t, _ in calibrated.values()),
                             *(call_for(c, i) for c in calibrated.values()),
                             *(call_for(c, i) for c in by_substrate.values())])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
