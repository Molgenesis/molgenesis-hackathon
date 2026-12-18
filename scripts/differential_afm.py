"""Fit and subtract a known bare template for individual experimental maps."""
import argparse
import csv
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from molgenesis.motifs.library import OUTPUT, reference_name
from molgenesis.motifs.registration import register
import numpy as np


def main(args):
    args.output.mkdir(exist_ok=True, parents=True)
    records = []
    for path in args.maps:
        core = args.core or path.stem.rsplit("_", 1)[0]
        ref_name = reference_name(core, args.tilt, args.stiffness, args.amplitude)
        with np.load(args.references / ref_name) as ref, np.load(path) as a:
            hz = a["Hz"]
            center = a["center_yx"] if "center_yx" in a else (np.array(hz.shape)-1)/2
            result = register(hz, a.get("valid", np.isfinite(hz)), float(a["pitch"]), center,
                              ref, args.exclude_atoms)
        result["reference_file"] = ref_name
        np.savez_compressed(args.output / (path.stem + "_delta.npz"), **result)
        record = {"map": path.stem, **{k: v for k, v in result.items() if np.ndim(v) == 0}}
        print(path.name, f"core r={record['r_core']:.3f}, rim r={record['r_rim']:.3f}", flush=True)
        records.append(record)
    with (args.output / "registration.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path, nargs="+")
    parser.add_argument("--references", type=Path, default=OUTPUT / "references")
    parser.add_argument("--output", type=Path, default=OUTPUT / "experimental")
    parser.add_argument("--core", help="Defaults to filename without trailing frame number")
    parser.add_argument("--exclude-atoms", type=int, nargs="*", default=[])
    parser.add_argument("--tilt", type=float, default=0.)
    parser.add_argument("--stiffness", type=float, default=.34)
    parser.add_argument("--amplitude", type=int, default=60)
    main(parser.parse_args())
