"""Evaluate the frozen single-frame classifier on known C-H negative controls."""
import argparse
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from molgenesis.motifs.library import OUTPUT, reference_name
from molgenesis.motifs.registration import register
from molgenesis.motifs.benchmark import write_csv
from molgenesis.motifs.site_net import pooled, sparse_channels, load_model, logits
from molgenesis.site_patches import site_grid, STEP_A
from rdkit import Chem
from scipy.ndimage import map_coordinates
import numpy as np
import torch


def ch_sites(ref):
    graph = Chem.AddHs(Chem.MolFromSmiles(str(ref["smiles"])))
    if not np.array_equal([a.GetSymbol() for a in graph.GetAtoms()], ref["symbols"]):
        raise ValueError("Reference atom order mismatch")
    for atom in graph.GetAtoms():
        hydrogens = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        if atom.GetAtomicNum() == 6 and atom.GetIsAromatic() and len(hydrogens) == 1:
            yield atom.GetIdx(), hydrogens[0]


def observed_patch(fit, carbon, hydrogen):
    """Project the reference C-H direction, then sample at the training pitch."""
    angle = np.deg2rad(fit["angle_deg"])
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c,-s],[s,c]])
    xy = rot @ np.asarray(carbon[:2]) + [fit["shift_x_A"], fit["shift_y_A"]]
    direction = rot @ (np.array(hydrogen[:2])-np.array(carbon[:2]))
    dx, dy = direction / np.linalg.norm(direction)
    row = dict(row_px=63.5+xy[1]/STEP_A, column_px=63.5+xy[0]/STEP_A, outward_x=dx, outward_y=dy)
    grid, _ = site_grid(row, (128,128))
    grid = (grid-63.5)*STEP_A/fit["pitch"] + np.asarray(fit["center_yx"])[:,None,None]
    valid = map_coordinates(fit["valid"].astype("f"), grid, order=1, prefilter=False) > .99999
    if not valid.all():
        return None, valid.mean()
    signal = map_coordinates(fit["observed_hz"], grid, order=1, prefilter=False)
    if not np.isfinite(signal).all() or signal.std() < 1e-6:
        return None, valid.mean()
    return signal, valid.mean()


def main(folder):
    torch.set_num_threads(2)
    dest = folder / "site_net"
    model, meta = load_model(dest / "eight_sparse.pt")
    labels = np.array(meta["labels"])
    records, accepted, signals = [], [], []
    for path in sorted((folder / "real_input").glob("*.npz")):
        core = path.stem.rsplit("_", 1)[0]
        if core not in ("H2Pc", "PTCDA"):
            continue
        with np.load(path) as a, np.load(folder / "references" / reference_name(core)) as ref:
            coords = ref["coords_A"]
            hz, valid, pitch, center = a["Hz"], a["valid"], float(a["pitch"]), a["center_yx"]
            for site, hydrogen in ch_sites(ref):
                record = dict(frame=path.stem, carbon=site, expected="H", status="unregistered",
                              angle_deg="", r_core="", r_rim="", valid_fraction="",
                              first="", second="", gap="", review="")
                records.append(record)
                try:
                    fit = register(hz, valid, pitch, center, ref, exclude_atoms=[site])
                except ValueError as exc:
                    record["status"] = str(exc)
                    continue
                signal, coverage = observed_patch(fit, coords[site], coords[hydrogen])
                record.update(angle_deg=fit["angle_deg"], r_core=fit["r_core"], r_rim=fit["r_rim"],
                              valid_fraction=coverage, status="masked" if signal is None else "scored")
                if signal is not None:
                    accepted.append(record)
                    signals.append(signal)
        print(path.stem, len(accepted), "usable sites so far", flush=True)
    if not records:
        raise ValueError("Expected known H2Pc or PTCDA frames in real_input")
    if signals:
        x = sparse_channels(torch.from_numpy(pooled(np.stack(signals)[:,None], sparse=True)))
        p = (logits(model,x)/meta["temperature"]).softmax(1).numpy()
        for row, probs in zip(accepted, p, strict=True):
            i, j = np.argsort(-probs, kind="stable")[:2]
            gap = float(probs[i]-probs[j])
            row.update(first=labels[i], second=labels[j], gap=gap, review=int(gap < meta["review_gap"]))
    write_csv(dest / "real_controls.csv", records)
    print(f"{len(accepted)}/{len(records)} usable, {sum(r['first']=='H' for r in accepted)} called H")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    main(parser.parse_args().folder)
