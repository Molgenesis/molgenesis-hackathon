"""Refine a stack's simulated heights at a fixed in-plane pose."""

import numpy as np


def assign_heights(scores, heights, nominal, max_shift):
    """Maximize summed frame scores with bounded, nondecreasing heights.

    For equal scores, prefer the path closest to the original height assignment.
    Invalid frame/height pairs have non-finite scores.
    """
    offsets = np.abs(heights[None, :] - nominal[:, None])
    scores = np.where((offsets <= max_shift + 1e-8) & np.isfinite(scores), scores, -np.inf)
    totals = scores[0].copy()
    drift = offsets[0].copy()
    predecessors = np.zeros(scores.shape, dtype=int)
    for frame in range(1, len(scores)):
        best = 0
        for height in range(len(heights)):
            if (totals[height], -drift[height]) > (totals[best], -drift[best]):
                best = height
            predecessors[frame, height] = best
        prev = predecessors[frame]
        totals = scores[frame] + totals[prev]
        drift = offsets[frame] + drift[prev]
    if not np.isfinite(totals).any():
        return None
    height = max(range(len(heights)), key=lambda k: (totals[k], -drift[k]))
    path = [height]
    for frame in range(len(scores) - 1, 0, -1):
        height = predecessors[frame, height]
        path.append(height)
    return path[::-1]


def refine_heights(score_module, experiment, masks, simulation, heights, pose, max_shift):
    """Return a diagnostic pose scored on valid pixels only."""
    baseline = np.asarray(pose["ks"])
    heights = np.asarray(heights)
    nominal = heights[baseline]
    masks = masks > 0.5
    use = [i for i, mask in enumerate(masks) if mask.sum() >= 20]
    if len(use) < 2:
        return pose

    scores = np.full((len(use), len(heights)), np.nan)
    offsets = np.abs(heights[None, :] - nominal[use, None])
    allowed = offsets <= max_shift + 1e-8
    for k in np.flatnonzero(allowed.any(axis=0)):
        image = simulation[k]
        image = score_module.transform(image, pose["angle"], pose["shift"], float(np.median(image)))
        for j in np.flatnonzero(allowed[:, k]):
            frame = use[j]
            scores[j, k] = score_module.pearson(experiment[frame], image, masks[frame])

    path = assign_heights(scores, heights, nominal[use], max_shift)
    if path is None:
        return pose

    # Frames without enough measured pixels retain their original height unless
    # the neighboring assignments require moving them to preserve ordering.
    assigned = baseline.copy()
    assigned[use] = path
    for i, left, right in zip(range(1, len(use)), use[:-1], use[1:]):
        assigned[left + 1:right] = np.clip(baseline[left + 1:right], path[i - 1], path[i])
    assigned[:use[0]] = np.minimum(baseline[:use[0]], path[0])
    assigned[use[-1] + 1:] = np.maximum(baseline[use[-1] + 1:], path[-1])
    return {**pose, "ks": assigned.tolist()}
