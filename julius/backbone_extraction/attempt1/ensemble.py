"""Augmentation ensemble and height-window selection for ASD-AFM.

Ensemble
--------
ASD-AFM is not rotation/reflection equivariant, so feeding the 8 dihedral
transforms of a stack (4 rotations x mirror), mapping the outputs back and
comparing them measures how stable each predicted atom is. Members can also
come from several height windows of the same series.

Consensus: sites are detected on the mean maps; every member's own detected
sites are matched to them (Hungarian, <= 0.5 Å). A site's ``p_exist`` is the
fraction of members that detect it; a bond's ``p_bond`` is the fraction of
members whose own distance-based bonding connects the two matched sites.

Window selection
----------------
For every 0.9 Å window inside the measured height range, run the dihedral
ensemble and score it (heuristic, higher = better):

    score = mean_p * geom_frac * sqrt(n_sites / max_n_sites over windows)

    mean_p     mean p_exist of the consensus sites (reproducibility)
    geom_frac  fraction of confident sites (p >= 0.5) whose nearest confident
               neighbour is at a bond-like distance (1.15-1.75 Å)
    n_sites    number of confident sites (coverage; stops the score favouring
               windows that only show a few very stable atoms)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from asdafm import AsdMaps, predict
from reconstruct import Site, detect_sites, detection_map, find_bonds
from stack_builder import PreparedSeries, make_stack, window_candidates

DIHEDRAL = [(k, flip) for flip in (False, True) for k in range(4)]  # identity first
MAP_NAMES = ("atomic_disks", "vdw_spheres", "height_map")


def _fwd(a: np.ndarray, k: int, flip: bool) -> np.ndarray:
    a = np.rot90(a, k, axes=(0, 1))
    return a[:, ::-1] if flip else a


def _inv(m: np.ndarray, k: int, flip: bool) -> np.ndarray:
    m = m[:, ::-1] if flip else m
    return np.rot90(m, -k, axes=(0, 1))


def predict_tta(X: np.ndarray, pixel: float, n_aug: int = 8, weights: str = "asdafm-heavy") -> list[AsdMaps]:
    """Predict on dihedral transforms of X and map each output back to the original frame."""
    members = []
    for k, flip in DIHEDRAL[:n_aug]:
        out = predict(np.ascontiguousarray(_fwd(X, k, flip)), pixel, weights=weights)
        maps = [np.ascontiguousarray(_inv(getattr(out, n), k, flip)) for n in MAP_NAMES]
        members.append(AsdMaps(*maps, pixel=pixel))
    return members


def reduce_maps(members: list[AsdMaps], fn=np.mean) -> AsdMaps:
    return AsdMaps(*[fn(np.stack([getattr(m, n) for m in members]), axis=0) for n in MAP_NAMES], pixel=members[0].pixel)


def match_sites(ref: list[Site], other: list[Site], max_dist: float = 0.5) -> dict[int, int]:
    """ref index -> other index for Hungarian-matched pairs closer than max_dist (Å, in-plane)."""
    if not ref or not other:
        return {}
    a = np.array([[s.x, s.y] for s in ref])
    b = np.array([[s.x, s.y] for s in other])
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    r, c = linear_sum_assignment(d)
    return {int(i): int(j) for i, j in zip(r, c) if d[i, j] <= max_dist}


@dataclass
class EnsembleResult:
    mean: AsdMaps
    std: AsdMaps
    sites: list[Site]                         # consensus sites (detected on mean maps) with p_exist
    bond_probs: dict[tuple[int, int], float]  # over consensus-site index pairs
    n_members: int
    labels: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def consensus(members: list[AsdMaps], labels: list[str] | None = None, detect_kw: dict | None = None,
              match_A: float = 0.5, p_conf: float = 0.5, member_threshold_factor: float = 0.5) -> EnsembleResult:
    """Consensus sites on the mean maps + per-site/bond support across members.

    Members are noisier than the mean, so a member "sees" a site if it has a peak
    within ``match_A`` at ``member_threshold_factor`` x the detection threshold.
    """
    detect_kw = dict(detect_kw or {})
    mean, std = reduce_maps(members, np.mean), reduce_maps(members, np.std)
    ref = detect_sites(mean, **detect_kw)
    member_kw = {**detect_kw, "rel_threshold": detect_kw.get("rel_threshold", 0.08) * member_threshold_factor}
    M = len(members)
    counts = np.zeros(len(ref))
    bond_counts: dict[tuple[int, int], int] = {}
    for m in members:
        s_m = detect_sites(m, **member_kw)
        mp = match_sites(ref, s_m, match_A)
        for i in mp:
            counts[i] += 1
        inv = {v: k for k, v in mp.items()}
        for i, j, _ in find_bonds(s_m):
            if i in inv and j in inv:
                key = (min(inv[i], inv[j]), max(inv[i], inv[j]))
                bond_counts[key] = bond_counts.get(key, 0) + 1
    for s, c in zip(ref, counts):
        s.p_exist = float(c / M)
    bond_probs = {k: v / M for k, v in bond_counts.items()}

    # metrics used for window scoring
    conf = [s for s in ref if s.p_exist >= p_conf]
    if len(conf) >= 2:
        xyz = np.array([[s.x, s.y, s.z] for s in conf])
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = d.min(1)
        geom = float(((nn >= 1.15) & (nn <= 1.75)).mean())
        nn_med = float(np.median(nn))
    else:
        geom, nn_med = 0.0, float("nan")
    mask = mean.vdw_spheres > 0.25 * np.percentile(mean.vdw_spheres, 99.9)
    dm = detection_map(mean, mask)
    corr = [np.corrcoef(detection_map(m, mask)[mask], dm[mask])[0, 1] for m in members] if mask.sum() > 10 else [np.nan]
    metrics = {
        "n_sites": len(ref), "n_conf": len(conf),
        "mean_p": float(np.mean([s.p_exist for s in ref])) if ref else 0.0,
        "geom_frac": geom, "nn_median_A": nn_med, "agreement": float(np.nanmean(corr)),
    }
    return EnsembleResult(mean, std, ref, bond_probs, M, labels or [], metrics)


@dataclass
class WindowScan:
    z_closest: np.ndarray
    metrics: list[dict]
    scores: np.ndarray
    order: np.ndarray  # window indices, best first


def scan_windows(prep: PreparedSeries, n_aug: int = 8, step: float = 0.1, weights: str = "asdafm-heavy",
                 crop_A: float | None = None, detect_kw: dict | None = None, verbose: bool = True) -> WindowScan:
    zc = window_candidates(prep, step=step)
    metrics = []
    for z in zc:
        st = make_stack(prep, z_closest=float(z), crop_A=crop_A)
        res = consensus(predict_tta(st.X, st.pixel, n_aug, weights), detect_kw=detect_kw)
        metrics.append(res.metrics)
        if verbose:
            m = res.metrics
            print(f"  window z_closest={z:7.2f}: sites {m['n_sites']:3d} (conf {m['n_conf']:3d})  mean_p {m['mean_p']:.2f}  "
                  f"geom {m['geom_frac']:.2f}  NN {m['nn_median_A']:.2f} Å  agree {m['agreement']:.2f}")
    n_max = max(1, max(m["n_conf"] for m in metrics))
    scores = np.array([m["mean_p"] * m["geom_frac"] * np.sqrt(m["n_conf"] / n_max) for m in metrics])
    for m, s in zip(metrics, scores):
        m["score"] = float(s)
    return WindowScan(zc, metrics, scores, np.argsort(-scores))


def ensemble_from_windows(prep: PreparedSeries, z_list, n_aug: int = 8, weights: str = "asdafm-heavy",
                          crop_A: float | None = None, detect_kw: dict | None = None):
    """Pool dihedral members from several windows into one consensus. Returns (result, stacks)."""
    members, labels, stacks = [], [], []
    for z in z_list:
        st = make_stack(prep, z_closest=float(z), crop_A=crop_A)
        stacks.append(st)
        ms = predict_tta(st.X, st.pixel, n_aug, weights)
        members += ms
        labels += [f"z{z:.2f}_r{k * 90}{'m' if f else ''}" for k, f in DIHEDRAL[:n_aug]]
    return consensus(members, labels, detect_kw), stacks
