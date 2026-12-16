import numpy as np
from scipy import ndimage

from molgenesis.preprocessing.alignment import align_stack
from molgenesis.preprocessing.noise import estimate_noise
from molgenesis.validation.compare import compare

N = 160


def blobs(points, size=N, width=3.0):
    """Toy 'molecule': Gaussian blobs at atom positions (pixels, relative to centre)."""
    yy, xx = np.mgrid[:size, :size] - size / 2
    img = np.zeros((size, size))
    for y, x in points:
        img += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * width ** 2))
    return img


CORE = [(r * np.sin(t), r * np.cos(t)) for r in (12, 24) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]
SIDE_GROUP = [(0, 38)]  # one extra feature at the edge


def test_alignment_recovers_drift():
    rng = np.random.default_rng(1)
    true = np.cumsum(rng.uniform(-1.5, 1.5, (8, 2)), axis=0)
    true -= true[0]
    base = blobs(CORE)
    # contrast changes with height, as in a real stack
    frames = [ndimage.shift(base * (1 + 0.1 * i), -s) + rng.normal(0, 0.02, base.shape)
              for i, s in enumerate(true)]
    _, shifts = align_stack(frames)
    assert np.abs(shifts - true).max() < 0.15


def test_noise_estimate():
    rng = np.random.default_rng(2)
    img = blobs(CORE) + 0.05 * np.linspace(-1, 1, N)[None, :]  # tilted background
    sigma = 0.03
    est = estimate_noise(img + rng.normal(0, sigma, img.shape))
    assert abs(est / sigma - 1) < 0.05


def test_compare_prefers_true_side_group():
    rng = np.random.default_rng(3)
    sigma = 0.05
    truth = blobs(CORE + SIDE_GROUP)
    exp = 3.0 * ndimage.shift(ndimage.rotate(truth, 30, reshape=False, order=1), (4, -3)) \
        + 0.5 + rng.normal(0, sigma, truth.shape)
    good = compare(blobs(CORE + SIDE_GROUP), exp, sigma)
    bad = compare(blobs(CORE), exp, sigma)
    assert good.chi2_red < 1.5          # explains the data down to the noise
    assert bad.chi2_red > 2 * good.chi2_red
    assert abs(good.gain - 3.0) < 0.2
