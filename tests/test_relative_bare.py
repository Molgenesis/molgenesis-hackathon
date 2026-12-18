from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sidegroup_classifier" / "code"))
from relative_bare import budget_calls, relative_features, summarize


def test_references_use_only_the_same_molecules_valid_sites():
    scores = np.array([3., 1., 2., 4., -20., 100., 101., 102.])
    mol = np.array(["a"] * 5 + ["b"] * 3)
    valid = np.array([True] * 4 + [False] + [True] * 3)
    result = relative_features(scores, scores, mol, valid)
    np.testing.assert_array_equal(result[:4], [2., 0., 1., 3.])
    assert np.isnan(result[4:]).all()


def test_calibration_excludes_held_truth_and_abstains_at_cutoff():
    scores = np.array([0.2, 0.8, 0.2, 0.8, float("nan")])
    labels = np.array([False, True, False, False, True])
    families = np.array(["a", "a", "b", "b", "b"])
    thresholds, flags = budget_calls(scores, labels, families, np.ones(5, bool), budget=0)
    changed = labels.copy()
    changed[:2] = ~changed[:2]
    updated, _ = budget_calls(scores, changed, families, np.ones(5, bool), budget=0)
    np.testing.assert_array_equal(thresholds[:2], updated[:2])
    np.testing.assert_array_equal(flags, [False, False, False, True, False])
    assert np.isnan(thresholds[-1])


def test_pairwise_auc_has_no_cross_molecule_pairs():
    y = np.array([False, True, False, True])
    scores = np.array([3., 4., 1., 2.])
    mol = np.array(["a", "a", "b", "b"])
    summary = summarize(y, scores, mol, np.ones(4, bool))
    assert summary["auc"] == .75
    assert summary["within_molecule_auc"] == 1.
    assert summary["within_molecule_pairs"] == 2


def test_substrate_calibration_requires_an_independent_bare_site():
    scores = np.array([0.2, 0.9, 0.1, 0.3])
    families = np.array(["a", "a", "b", "c"])
    substrates = np.array(["Ag", "Ag", "Cu", "Cu"])
    y = np.array([False, True, False, False])
    threshold, flags = budget_calls(scores, y, families, np.ones(4, bool), budget=0, strata=substrates)
    assert np.isnan(threshold[:2]).all()
    np.testing.assert_array_equal(flags, [False, False, False, True])
