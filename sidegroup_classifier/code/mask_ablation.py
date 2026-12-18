"""Rescore identical sites with all close planes and with only nominal-height planes."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from binary_pose import score_interval
from binary_readout import SiteEncoder, read_predictions
from gated_sites import ZOK_MIN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("julius_dir", type=Path)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("patches", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # real_zmask reads the first two arguments as the Julius and results directories.
    import real_zmask as zm

    torch.set_num_threads(2)
    data = np.load(args.patches)
    rows = read_predictions(args.results_dir / "real_eval_union.csv", data)
    structure_dir = args.julius_dir / "structural_relaxation"
    with (structure_dir / "structures/controls.csv").open(newline="", encoding="utf-8") as handle:
        metadata = {row["id"]: row for row in csv.DictReader(handle)}
    best = {}
    with (structure_dir / "outputs/scores_hp.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            mol = row["id"]
            if row["set"] == "control" and row["truth"] == "1":
                if mol not in best or float(row["score"]) > float(best[mol]["score"]):
                    best[mol] = row

    dz = data["dz"]
    near = np.isfinite(dz) & (dz <= 0.31)
    valid = np.zeros_like(near)
    for mol in np.unique(data["mol"]):
        ids = np.flatnonzero(data["mol"] == mol)
        fit = best[mol]
        folder, scans, win = fit["folder"], metadata[mol]["scans"].split(";"), float(fit["win"])
        cube, mask, heights = zm.cube_and_mask(folder, scans, win)
        original = zm.S.load_experiment(folder, scans, win)
        if cube.shape != original["cube"].shape or not np.allclose(cube, original["cube"], atol=1e-4):
            raise ValueError(f"{mol}: mask cube differs from registered patch inputs")
        if not np.allclose(dz[ids, :len(heights)], np.abs(heights - heights[0])):
            raise ValueError(f"{mol}: relative heights differ from cached patches")
        yy, xx = np.ogrid[:mask.shape[1], :mask.shape[2]]
        for i in ids:
            row = rows[i]
            disc = ((yy - float(row["y"]) / zm.PIX) ** 2 + (xx - float(row["x"]) / zm.PIX) ** 2
                    <= (4.0 / zm.PIX) ** 2)
            if disc.any():
                valid[i, :len(heights)] = (mask[:, disc] > .5).mean(axis=1) >= ZOK_MIN

    selected = valid & near
    paired = selected.any(axis=1)
    ck = torch.load(args.results_dir / "union.pt", map_location="cpu", weights_only=True)
    model = SiteEncoder(len(ck["classes"]))
    model.load_state_dict(ck["state"])
    model.eval()
    weights = set("CHNOS") | {"F", "Cl", "Br", "I"}
    # The complete supported element list leaves the image-only union score unchanged.
    elements = [weights] * int(paired.sum())
    values = data["P"][paired]
    before = score_interval(model, ck["classes"], values, near[paired], elements, shift=0)[:, 0]
    after = score_interval(model, ck["classes"], values, selected[paired], elements, shift=0)[:, 0]
    pair_scores = dict(zip(np.flatnonzero(paired), zip(before, after)))

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mol", "x", "y", "true", "fit_r", "close_planes", "nominal_close_planes",
                         "all_close_score_paired", "nominal_close_score_paired"])
        for i, row in enumerate(rows):
            scores = [f"{v:.8f}" for v in pair_scores[i]] if paired[i] else ["", ""]
            writer.writerow([row["mol"], row["x"], row["y"], row["true"], row["fit_r"],
                             int(near[i].sum()), int(selected[i].sum()), *scores])


if __name__ == "__main__":
    main()
