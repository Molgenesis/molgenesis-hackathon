"""Small, deterministic tests. No local releases or PPAFM scans are needed."""
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from molgenesis.motifs.catalog import neighborhood, pool_pixels
from molgenesis.motifs.inference import combined, fit_site
from molgenesis.motifs.registration import register, _scores
from molgenesis.motifs.signals import FEATURES, PROFILE, Z, fingerprints, interpolate, subtract
from molgenesis.site_patches import extract_patch


def test_fingerprint_units_and_axes():
    blank = np.zeros((2, 16, 28, 28), dtype="f")
    blank[0, :, :, 9:] = (Z-6.8)[:, None, None] * 2
    flat = fingerprints(blank)
    assert flat.shape == (2, len(FEATURES))
    assert np.isfinite(flat).all()
    curves = flat[:, :-3].reshape(2, 16, len(PROFILE))
    np.testing.assert_allclose(curves[0, :, PROFILE.index("d_contrast_dz")], 2., atol=3e-5)
    assert abs(curves[0, -1, PROFILE.index("centroid_y_A")]) < 1e-5
    with pytest.raises(ValueError):
        fingerprints(blank[:, :15])
    blank[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fingerprints(blank)


def test_reference_interpolation_matches_patch_sampler():
    stack = np.random.default_rng(42).standard_normal((16, 20, 20)).astype("f")
    y, x = np.array([3.5, 6., 19.]), np.array([2.0, 8.3, 19.])
    expected = [map_coordinates(z, (y, x), order=1) for z in stack]
    np.testing.assert_allclose(interpolate(stack, y, x), expected, atol=1e-6)
    with pytest.raises(ValueError):
        interpolate(stack, y-5, x)


def test_shared_z_and_core_only_fit():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(46, 28, 28)).astype("f")
    r, c = np.arange(20), np.arange(20)
    core = rng.normal(size=(46, len(r))).astype("f")
    windows = np.stack([core[i:i+16] for i in range(31)])
    obs = np.zeros((16, 128, 128), dtype="f")
    obs[:, r, c] = core[8:24]
    row = dict(row_px=64., column_px=64., outward_x=1., outward_y=0.)
    obs[:, 64, 74] = 100
    raw, _ = extract_patch(obs, row)
    delta, dz, err = subtract(obs, raw, ((r, c), windows, ref))
    assert dz == pytest.approx(.6) and err == 0
    np.testing.assert_allclose(delta, raw-ref[8:24])
    _, best, flat = fit_site(obs, row, [(0, ((r, c), windows + 2, ref)), (5, ((r, c), windows, ref))])
    assert best["angle"] == 5 and flat["angle"] == 0
    np.testing.assert_allclose(combined(raw[None], delta[None]), np.column_stack(
        [pool_pixels(raw[None]), fingerprints(raw[None]), pool_pixels(delta[None]), fingerprints(delta[None])]))


def test_context_uses_scaffold_only():
    info = neighborhood("c1ccccc1", 0)
    assert info["ring_sizes"] == "6" and info["heteroatoms_2hop"] == 0
    assert info["context"] == neighborhood("c1ccccc1", 4)["context"]
    assert neighborhood("c1ncccc1", 0)["heteroatoms_2hop"] == 1


def test_masked_pearson():
    a = np.arange(60, dtype="f").reshape(3, 20)
    keep = np.ones_like(a, dtype=bool)
    keep[0, :3] = False
    keep[1, :6] = False
    a[0, :3] = -100.
    scores = _scores(a, keep, np.stack((a[2], -a[2])))
    np.testing.assert_allclose(scores[0], [1., -1.], atol=1e-6)
    assert np.isneginf(scores[1]).all()


def test_experimental_registration_and_excluded_atom():
    atoms = np.array([[-2., 0, 0], [0., 0, 0], [2., 0, 0], [0, 2., 0], [0, -2., 0], [2, 2, 0]])
    y, x = (np.indices((128,128))-63.5)*.18
    image = sum((i+1)*np.exp(-((x-a)**2+(y-b)**2)/.4) for i, (a, b, _) in enumerate(atoms))
    ref = dict(symbols=np.array(["C"]*len(atoms)), coords_A=atoms, pitch=.18,
               z_A=np.array([7.2]), df=image.astype("f")[None])
    valid = np.ones_like(image, dtype=bool)
    valid[0] = False
    result = register(image * 1.5 - 2, valid, .18, [63.5, 63.5], ref, [0])
    assert result["r_core"] > .99
    assert not (result["core_mask"] & result["rim_mask"]).any()
    assert not result["core_mask"][64, 52]
    assert np.isnan(result["delta_hz"][0]).all()
    with pytest.raises(ValueError):
        register(image * 0, valid, .18, [63.5, 63.5], ref)
