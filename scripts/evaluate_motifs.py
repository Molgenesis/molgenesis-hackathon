"""Evaluate fingerprints and independent differential images against a pixel baseline."""
import argparse
from pathlib import Path
from molgenesis.motifs.library import OUTPUT
from molgenesis.motifs.benchmark import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--trees", type=int, default=96)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.trees, args.jobs)
