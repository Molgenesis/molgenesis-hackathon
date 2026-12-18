import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sidegroup_classifier" / "code"))
from binary_pose import decide_binary, score_interval
from binary_readout import fit_readout, hold_out_families
from compare_extract_formulas import compare, read_extract


def test_formula_comparison_respects_dbe_and_separates_h_offsets(tmp_path):
    extract = tmp_path / "extract.txt"
    extract.write_text("# C H N O DBE\n30 15 0 2 23\n30 17 0 2 23\n29 15 0 2 24\n")
    candidates = [
        {"formula": "C30H16O2", "id": "second"},
        {"formula": "C30H16O2", "id": "first"},
        {"formula": "C29H14O2", "id": "bare"},
    ]
    first, second = compare(candidates, {"acetone": read_extract(extract)})
    assert first["acetone_one_H_more"] == 0
    assert second["candidate_ids"] == "first;second"
    assert (second["acetone_as_listed"], second["acetone_one_H_less"], second["acetone_one_H_more"]) == (0, 1, 1)


def test_published_formula_comparison_covers_all_candidates():
    path = Path(__file__).resolve().parents[1] / "sidegroup_classifier/results/f10_extract_formulas.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 30
    assert sum(int(row["candidates"]) for row in rows) == 64
    matches = [r for r in rows if r["acetone_one_H_less"] == "1" or r["acetone_one_H_more"] == "1"]
    assert len(matches) == 26
    assert sum(int(row["candidates"]) for row in matches) == 58


def test_pose_interval_requires_consensus_and_quality():
    assert decide_binary(0.81, 0.9, 0.61, 0.99) == "substituted"
    assert decide_binary(0.32, 0.95, 0.61, 0.99) == "abstain"
    assert decide_binary(0.02, 0.19, 0.61, 0.99) == "bare"
    assert decide_binary(0.81, 0.9, 0.49, 0.99) == "abstain"
    assert decide_binary(0.81, 0.9, 0.61, float("nan")) == "abstain"


def test_shift_interval_brackets_single_pose_and_respects_element_mask():
    class EdgeModel(torch.nn.Module):
        def forward(self, patch):
            contrast = patch[:, 0, :, 3].mean(dim=1)
            return torch.stack((torch.zeros_like(contrast), contrast, contrast + 1), dim=1)

    model = EdgeModel()
    patches = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8)
    close = np.array([[True]])
    classes = ["H", "CH3", "OH"]
    default = score_interval(model, classes, patches, close, [{"C", "H"}], shift=0)
    broad = score_interval(model, classes, patches, close, [{"C", "H"}], shift=2)
    assert broad[0, 0] < default[0, 0] < broad[0, 1]
    with_oxygen = score_interval(model, classes, patches, close, [{"C", "H", "O"}], shift=2)
    assert np.all(with_oxygen > broad)


def test_held_family_labels_do_not_aid_its_prediction():
    x = np.arange(8, dtype=float).reshape(-1, 1)
    y = np.array([False, True] * 4)
    families = np.repeat(["a", "b", "c", "d"], 2)
    gate = np.ones(8, bool)
    y_changed = y.copy()
    y_changed[:2] = ~y_changed[:2]
    first = hold_out_families(x, y, families, gate)
    changed = hold_out_families(x, y_changed, families, gate)
    np.testing.assert_array_equal(first[:2], changed[:2])
    assert len(fit_readout(x, y, families)["weights"]) == 1
