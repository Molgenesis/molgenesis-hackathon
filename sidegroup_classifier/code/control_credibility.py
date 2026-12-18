"""Reproduce the uncertainty, substrate-transfer, and height-selection audits."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, rankdata

from gated_sites import POSE_R_MIN, ZOK_MIN


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def exact_interval(k, n):
    if not 0 <= k <= n or n == 0:
        raise ValueError("Expected 0 <= successes <= trials and positive trials")
    return [0. if k == 0 else float(beta.ppf(.025, k, n - k + 1)),
            1. if k == n else float(beta.ppf(.975, k + 1, n - k))]


def auc(rows, column):
    labels = np.array([r["true"] != "H" for r in rows], dtype=bool)
    p = int(labels.sum())
    n = len(labels) - p
    if not p or not n:
        return None
    ranks = rankdata([float(r[column]) for r in rows])
    return round(float((ranks[labels].sum() - p * (p + 1) / 2) / (p * n)), 6)


def pairs(rows):
    return {"sites": len(rows), "positives": sum(r["true"] != "H" for r in rows)}


def site_key(row):
    return row["mol"], round(float(row["x"]), 2), round(float(row["y"]), 2), row["true"]


def group_by_molecule(rows):
    return {mol: [r for r in rows if r["mol"] == mol] for mol in sorted({r["mol"] for r in rows})}


def call_counts(rows):
    pos = [r for r in rows if r["true"] != "H"]
    neg = [r for r in rows if r["true"] == "H"]
    outcomes = Counter(r["union_pose_interval"] for r in neg)
    return {
        "substituted_sites": len(pos),
        "substituted_detected": sum(r["union_pose_interval"] == "substituted" for r in pos),
        "bare_sites": len(neg),
        "bare_called_bare": outcomes["bare"],
        "bare_abstained": outcomes["abstain"],
        "bare_called_substituted": outcomes["substituted"],
    }


def audit(results, paired_height):
    calls = read(results / "binary_pose_calls.csv")
    relative = read(results / "relative_bare_sites.csv")
    if [site_key(r) for r in calls] != [site_key(r) for r in relative]:
        raise ValueError("Control call and substrate tables do not align")
    gated = [r for r in calls if r["gated"] == "1"]
    by_mol = {mol: call_counts(group) for mol, group in group_by_molecule(gated).items()}
    npart = sum(r["substituted_sites"] for r in by_mol.values())
    found = sum(r["substituted_detected"] for r in by_mol.values())

    # Calibration uses only the gated, bare Ag and Au controls, with no Cu scores.
    eligible = [(r, c) for r, c in zip(relative, calls) if r["gated"] == "1"]
    if any(r["substrate"] not in {"Ag111", "Au111", "Cu111"} for r, _ in eligible):
        raise ValueError("Unexpected substrate")
    calibration = [r for r, _ in eligible if r["substrate"] != "Cu111" and r["true"] == "H"]
    cu = [r for r, _ in eligible if r["substrate"] == "Cu111" and r["true"] == "H"]
    cut = max(float(r["frozen_absolute"]) for r in calibration)
    flags = sum(float(r["frozen_absolute"]) > cut for r in cu)
    fixed = call_counts([c for r, c in eligible if r["substrate"] == "Cu111" and r["true"] == "H"])
    cu_by_mol = {mol: {"bare_sites": len(group),
                      "non_cu_calibrated_false_alarms": sum(float(r["frozen_absolute"]) > cut for r in group),
                      **{k: v for k, v in by_mol[mol].items() if k.startswith("bare_called") or k == "bare_abstained"}}
                 for mol, group in group_by_molecule(cu).items()}

    strata = {}
    for model in ("union", "matched", "matched_lomo"):
        rows = read(results / f"real_eval_{model}.csv")
        if [site_key(r) for r in rows] != [site_key(r) for r in calls]:
            raise ValueError(f"{model}: prediction rows do not align")
        pose = [r for r in rows if float(r["fit_r"]) >= POSE_R_MIN]
        good = [r for r in rows if float(r["zok0"]) >= ZOK_MIN]
        bad = [r for r in rows if float(r["zok0"]) < ZOK_MIN]
        both = [r for r in pose if float(r["zok0"]) >= ZOK_MIN]
        strata[model] = {
            label: {**pairs(subset), "image_only_auc": auc(subset, "s03"), "element_prior_auc": auc(subset, "s03_el")}
            for label, subset in (("all_sites", rows), ("pose_only", pose), ("nominal_height_only", good),
                                  ("off_nominal_height", bad), ("pose_and_height", both))
        }
    paired_all = read(paired_height)
    if [site_key(r) for r in paired_all] != [site_key(r) for r in calls]:
        raise ValueError("Paired height rows do not align")
    common = [r for r in paired_all if r["nominal_close_score_paired"]]
    paired_auc = {
        label: {**pairs(group),
                "all_close_auc": auc(group, "all_close_score_paired"),
                "nominal_close_auc": auc(group, "nominal_close_score_paired"),
                "plane_count_changed": sum(r["close_planes"] != r["nominal_close_planes"] for r in group)}
        for label, group in (("common_sites", common),
                             ("common_pose_passing", [r for r in common if float(r["fit_r"]) >= POSE_R_MIN]))
    }
    frames = read(results / "topo_qc_controls.csv")
    return {
        "headline": {"detected": found, "positives": npart, "positive_molecules": sum(bool(r["substituted_sites"]) for r in by_mol.values()),
                     "site_independence_only_exact_95": exact_interval(found, npart), **call_counts(gated)},
        "per_molecule": by_mol,
        "cu_transfer": {"calibration_bare_ag_au": len(calibration), "image_only_strict_cutoff": cut,
                        "cu_bare": len(cu), "cu_calibrated_false_alarms": flags,
                        "site_independence_only_exact_95": exact_interval(flags, len(cu)),
                        "frozen_pose_interval": fixed, "per_cu_molecule": cu_by_mol},
        "height_gate_stratification": strata,
        "height_paired_rescore": paired_auc,
        "frame_qc": {"controls": len(frames), "classified_heuristic_window_wrong": sum(r["flag"] == "heuristic-window-wrong" for r in frames),
                     "classified_z_change_inside": sum(r["flag"] == "z-change-inside" for r in frames),
                     "iou_below_0_9_regardless_of_flag": sum(bool(r["heuristic_iou"]) and float(r["heuristic_iou"]) < .9 for r in frames)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("paired_height", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.results, args.paired_height), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
