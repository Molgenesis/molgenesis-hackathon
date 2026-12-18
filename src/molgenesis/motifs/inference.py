"""Known-site inference on calibrated, noisy, MolGenesis-format stacks."""
import numpy as np

from .catalog import pool_pixels
from .library import TILTS, reference_name
from .signals import aligned_template, subtract, fingerprints
from molgenesis.site_patches import extract_patch


def candidates(folder, row, angles=TILTS):
    """Use exactly the same core pixels to score every candidate tilt."""
    pixels = None
    for theta in angles:
        name = reference_name(row["core"], theta, row.get("klat_N_m", .34), row.get("amplitude_pm", 60))
        alignment = aligned_template(folder / "references" / name, row, pixels)
        pixels = alignment[0]
        yield theta, alignment


def fit_site(stack, row, alignments):
    """Compare fitted and flat alternatives without reading a true tilt or group."""
    if stack.shape != (16, 128, 128) or not np.isfinite(stack).all():
        raise ValueError("Expected finite 16 x 128 x 128 input")
    raw, valid = extract_patch(stack, row)
    if not valid.all():
        raise ValueError("Incomplete patch")
    options = []
    for angle, alignment in alignments:
        delta, dz, error = subtract(stack, raw, alignment)
        options.append(dict(angle=angle, dz=round(dz, 2), rmse=error, delta=delta))
    return raw, min(options, key=lambda a: a["rmse"]), options[0]


def combined(raw, delta):
    return np.column_stack([pool_pixels(raw), fingerprints(raw), pool_pixels(delta), fingerprints(delta)])


def fit_classifier(cols, features, jobs=3):
    from .benchmark import blocked, VIEWS, ExtraTreesClassifier

    mask = ((cols["source"] == "MolGenesis_site_run") & (cols["split"] == "train")
            & ~blocked(cols))
    model = ExtraTreesClassifier(n_estimators=96, class_weight="balanced", random_state=20261216,
                                 n_jobs=jobs)
    return model.fit(np.column_stack([features[k][mask] for k in VIEWS["combined"]]),
                     cols["site_group"][mask])
