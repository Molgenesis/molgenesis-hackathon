"""Exercise the portable site classifier without training data or released weights."""
from pathlib import Path
import csv
import importlib.util
import json
from datetime import datetime

import numpy as np
import pytest
import torch

from molgenesis.motifs.site_net import SiteNet, logits, read_inputs, sparse_channels, pooled, predict

ROOT = Path(__file__).resolve().parents[1]


def test_five_channels_preserve_order_and_common_contrast():
    x = torch.linspace(-1, 1, 2*3*7*7).reshape(2, 3, 7, 7)
    a = sparse_channels(x)
    torch.testing.assert_close(a, sparse_channels(2*x+3))
    assert a.shape == (2, 5, 7, 7)
    assert torch.equal(a[:, 0], a[:, 1])
    assert torch.equal(a[:, 3], a[:, 4])
    assert (a[:, 0] < a[:, 2]).all() and (a[:, 2] < a[:, 4]).all()
    with pytest.raises(ValueError):
        sparse_channels(x[:, :2])


def test_pack_alignment_and_closed_inputs(tmp_path):
    x = np.random.default_rng(42).standard_normal((2,16,28,28)).astype("f")
    src, diff = tmp_path / "source.npz", tmp_path / "delta.npz"
    np.savez(src, sample_id=["b","a"], noisy_hz=x)
    np.savez(diff, sample_id=["a","b"], delta_hz=x[::-1])
    ids, a = read_inputs(src, diff)
    assert ids.tolist() == ["b","a"] and torch.equal(a[:, :16], a[:, 16:])
    _, short = read_inputs(src, sparse=True, planes=[0,5,10])
    assert short.shape == (2,5,7,7)
    with pytest.raises(ValueError):
        read_inputs(src, sparse=True, planes=[5,0,10])
    with pytest.raises(ValueError):
        read_inputs(src, planes=[0])
    with pytest.raises(ValueError):
        pooled(x.astype("d"))
    np.savez(diff, sample_id=["a","a"], delta_hz=x)
    with pytest.raises(ValueError):
        read_inputs(src, diff)
    np.savez(src, sample_id=["a","b"], noisy_hz=x, z_A=np.arange(16)[::-1])
    with pytest.raises(ValueError):
        read_inputs(src)
    np.savez(src, sample_id=["a","b"], noisy_hz=x, pitch_A=.125)
    with pytest.raises(ValueError):
        read_inputs(src)
    np.savez(src, sample_id=["a","b"], noisy_hz=np.zeros_like(x))
    with pytest.raises(ValueError):
        read_inputs(src)


def test_portable_inference_on_unlabeled_pack(tmp_path):
    model = SiteNet(16, 3)
    x = np.random.default_rng(1).normal(size=(2,16,28,28)).astype("f")
    src, ckpt, dest = tmp_path / "patches.npz", tmp_path / "small.pt", tmp_path / "pred.csv"
    torch.save(dict(state=model.state_dict(), channels=16, labels=["H","OH","NH2"],
                    temperature=1., review_gap=.3), ckpt)
    np.savez(src, sample_id=["sample1","sample2"], noisy_hz=x)
    predict(ckpt, src, dest)
    with dest.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 and rows[1]["sample_id"] == "sample2"
    assert sum(float(v) for k,v in rows[0].items() if k.startswith("p_")) == pytest.approx(1.)
    a = torch.from_numpy(pooled(x))
    torch.testing.assert_close(logits(model, a), logits(model, a.flip(2)))


def test_monitor_ignores_old_wifi_and_pause(tmp_path):
    spec = importlib.util.spec_from_file_location("monitor", ROOT / "scripts/upload_status.py")
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    names = ["MolGenesis_sites_001.zip","MolGenesis_complex_001.zip"]
    digest = "f"*64
    (tmp_path/"plan.json").write_text(json.dumps([dict(name=n, sha256=digest) for n in names]))
    (tmp_path/"progress.txt").write_text(
        "2026-12-17T13:00:00 | Sending MolGenesis_complex_002.zip | 50.0% | 20.00 Mbps\n"
        "4 / 8 verified files | 50% transferred\n1 / 3 full batches | 1 / 3 site packs\n1 GiB verified of 3 GiB")
    (tmp_path/"upload.log").write_text(
        f"2026-12-17T12:52:00 OK {names[1]} SHA-256 {digest} in 800.0s\n"
        "2026-12-17T12:55:00 Retry in 15s\n"
        f"2026-12-17T12:56:00 OK {names[0]} SHA-256 {digest} in 4.0s\n"
        f"2026-12-17T12:59:00 OK {names[1]} SHA-256 {digest} in 80.0s\n")
    now = datetime(2026,12,17,13,0,0)
    assert "13:02" in monitor.snapshot(tmp_path, now)[-1]
    assert "No fresh" in monitor.snapshot(tmp_path, now.replace(minute=8))[0]
    (tmp_path/"PAUSE").touch()
    assert "Pause" in monitor.snapshot(tmp_path, now)[0]


def test_real_site_projection_and_mask():
    spec = importlib.util.spec_from_file_location("real_sites", ROOT / "scripts/check_real_sites.py")
    controls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls)
    y, x = np.indices((128,128))
    fit = dict(angle_deg=90., shift_x_A=0., shift_y_A=0., pitch=.18, center_yx=[63.5,63.5],
               valid=np.ones_like(y, dtype=bool), observed_hz=(y + 2*x).astype("f"))
    raw, coverage = controls.observed_patch(fit, [0.,0.,0.], [1.,0.,0.])
    assert coverage == 1 and raw.shape == (28,28)
    np.testing.assert_allclose(np.diff(raw, axis=1), 1., atol=1e-5)
    np.testing.assert_allclose(np.diff(raw, axis=0), -2., atol=1e-5)
    fit["valid"][64,64] = False
    raw, coverage = controls.observed_patch(fit, [0.,0.,0.], [1.,0.,0.])
    assert raw is None and 0 < coverage < 1
