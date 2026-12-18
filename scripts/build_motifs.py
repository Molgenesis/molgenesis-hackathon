"""Extract site features and residuals from verified matched panels, then index them."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from collections import defaultdict
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from molgenesis.motifs.library import DATA, OUTPUT, sources
from molgenesis.motifs.catalog import process


def main(args):
    jobs = []
    (args.output / "patches").mkdir(parents=True, exist_ok=True)
    for root, rows in sources(args.data):
        groups = defaultdict(list)
        for row in rows:
            groups[int(row["batch"])].append(row)
        with (root / "batches.csv").open(newline="", encoding="utf-8") as file:
            info = {int(r["batch"]): r for r in csv.DictReader(file)}
        jobs.extend((root, group, info[b]) for b, group in groups.items())
    print(f"Processing {len(jobs)} batches", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(process, *job, args.output, args.rebuild): job[2]["batch"] for job in jobs}
        failed = []
        for i, f in enumerate(as_completed(tasks), 1):
            if f.exception():
                failed.append(tasks[f])
                print(f"Batch {tasks[f]}: {f.exception()!r}", flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f"Checked {i}/{len(jobs)}", flush=True)
        if failed:
            raise RuntimeError(f"Fix and resume failed batches {failed}")
    if not args.extract_only:
        from molgenesis.motifs.index import build_index
        build_index(jobs, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    main(parser.parse_args())
