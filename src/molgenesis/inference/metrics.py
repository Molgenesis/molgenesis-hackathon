import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.feature import peak_local_max


def peaks(img, thresh=0.3, min_distance=3):
    return peak_local_max(img, min_distance=min_distance, threshold_abs=thresh)


def peak_f1(pred, target, tol_px=3.0, thresh=0.3):
    """Atom-level score: predicted disk centres vs true ones, matched one-to-one within tol_px.

    Returns (precision, recall, f1). Both maps are peak-detected the same way, so the
    score does not depend on the simulator's coordinate system.
    """
    p, t = peaks(pred, thresh), peaks(target, thresh)
    if len(p) == 0 or len(t) == 0:
        return 0.0, 0.0, 0.0
    d = cdist(p, t)
    r, c = linear_sum_assignment(d)
    tp = int((d[r, c] <= tol_px).sum())
    prec, rec = tp / len(p), tp / len(t)
    return prec, rec, (2 * prec * rec / (prec + rec) if tp else 0.0)
