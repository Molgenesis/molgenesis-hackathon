from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from sidegroup_classifier.code.audit_real_results import audit
from sidegroup_classifier.code.pose_heights import assign_heights, refine_heights


def test_height_path_matches_exhaustive_search():
    heights = np.arange(6) * 0.1
    nominal = heights[[1, 2, 4, 4]]
    scores = np.random.default_rng(42).normal(size=(4, 6))
    scores[1, 2] = np.nan
    paths = []
    for path in combinations_with_replacement(range(len(heights)), len(nominal)):
        if np.all(np.abs(heights[list(path)] - nominal) <= 0.2 + 1e-8):
            values = scores[range(len(path)), path]
            if np.isfinite(values).all():
                paths.append((values.sum(), list(path)))
    assert assign_heights(scores, heights, nominal, 0.2) == max(paths)[1]


def test_empty_and_tied_paths():
    heights = np.arange(4) * 0.1
    scores = np.ones((3, 4))
    nominal = heights[[1, 1, 2]]
    assert assign_heights(scores, heights, nominal, 0.2) == [1, 1, 2]
    scores[1] = np.nan
    assert assign_heights(scores, heights, nominal, 0.2) is None


def test_refinement_uses_measured_pixels_and_preserves_pose():
    class Scorer:
        @staticmethod
        def transform(image, angle, shift, fill):
            return image

        @staticmethod
        def pearson(a, b, mask):
            return np.corrcoef(a[mask], b[mask])[0, 1]

    simulation = np.random.default_rng(1).normal(size=(4, 8, 8))
    experiment = simulation[[1, 3]].copy()
    mask = np.ones_like(experiment)
    mask[:, :3] = 0
    experiment[:, :3] = 10_000 * simulation[[0, 2], :3]
    pose = {"angle": 23, "shift": (2, 4), "ks": [0, 2]}
    heights = np.arange(4) * 0.1
    assert refine_heights(Scorer, experiment, mask, simulation, heights, pose, 0.1) == {
        **pose, "ks": [1, 3]
    }
    assert refine_heights(Scorer, experiment[:1], mask[:1], simulation, heights,
                          {**pose, "ks": [0]}, 0.1)["ks"] == [0]


def test_committed_results_reproduce_baselines_and_gated_calls():
    results = Path(__file__).resolve().parents[1] / "sidegroup_classifier" / "results"
    report = audit(results)
    assert report["gated_sites"] == 149
    assert report["gated_substituted_sites"] == 10
    assert report["type"] == {"coarse_correct": 6, "all_polar_baseline_correct": 7, "exact_correct": 1}
    assert report["f10_pose_passing_calls"] == {
        "R1": {"bare": 5, "abstain": 1},
        "R2": {"substituted": 1, "abstain": 5},
        "drawn COOH": {"substituted": 4, "abstain": 2},
    }
