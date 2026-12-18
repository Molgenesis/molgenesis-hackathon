import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "sidegroup_classifier" / "results"
sys.path.insert(0, str(ROOT / "sidegroup_classifier" / "code"))
from control_credibility import audit, exact_interval


def test_site_interval_for_ten_successes():
    low, high = exact_interval(10, 10)
    assert low == pytest.approx(0.6915028922)
    assert high == 1.0


def test_credibility_results_reproduce():
    actual = audit(RESULTS, RESULTS / "paired_height_ablation.csv")
    stored = json.loads((RESULTS / "control_credibility.json").read_text())
    assert actual == stored
    assert actual["cu_transfer"]["cu_calibrated_false_alarms"] == 7
    assert actual["headline"]["positive_molecules"] == 2
    assert actual["height_paired_rescore"]["common_pose_passing"]["plane_count_changed"] == 0


def test_prediction_lock_records_detectors_and_abstentions():
    manifest = json.loads((RESULTS / "unknown_predictions_lock.json").read_text())
    assert hashlib.sha256((RESULTS / "union.pt").read_bytes()).hexdigest() == (
        manifest["detector_sha256"]["sidegroup_classifier/results/union.pt"]
    )
    sites = manifest["F10-4"]["site_calls"]
    assert len(sites) == 14
    assert len(manifest["F10-4"]["raw_input_sha256"]) == 18
    assert all(r["binary_pose_call"] == "abstain" for r in sites if r["site"] in {"R1", "R2"} or r["drawn"] == "COOH")
    assert sum(r["call"] == "abstain" for r in manifest["other_fields"]) == 5
