"""Compare the F10-4 neutral candidates with Zenodo's CHNO/DBE extract tables."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

from audit_real_results import candidate_formulas


def read_extract(path):
    rows = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 5 or any(not f.isdecimal() for f in fields):
            raise ValueError(f"{path}:{line_number}: expected C H N O DBE integer columns")
        rows.add(tuple(map(int, fields)))
    if not rows:
        raise ValueError(f"No assigned formulas in {path}")
    return rows


def neutral_counts(formula):
    if not re.fullmatch(r"C\d*H\d*(?:N\d*)?(?:O\d*)?", formula):
        raise ValueError(f"Expected a neutral CHNO formula, got {formula!r}")
    atoms = {element: int(n or 1) for element, n in re.findall(r"([CHNO])(\d*)", formula)}
    carbon, hydrogen, nitrogen, oxygen = (atoms.get(element, 0) for element in "CHNO")
    dbe, remainder = divmod(2 + 2 * carbon - hydrogen + nitrogen, 2)
    if remainder or dbe < 0:
        raise ValueError(f"Expected an integral, nonnegative neutral DBE for {formula!r}")
    return carbon, hydrogen, nitrogen, oxygen, dbe


def compare(candidates, extracts):
    by_formula = defaultdict(list)
    for candidate in candidates:
        by_formula[candidate["formula"]].append(candidate["id"])
    for formula, ids in sorted(by_formula.items()):
        carbon, hydrogen, nitrogen, oxygen, dbe = neutral_counts(formula)
        row = dict(formula=formula, neutral_dbe=dbe, candidates=len(ids), candidate_ids=";".join(sorted(ids)))
        for label, table in extracts.items():
            for kind, delta in (("as_listed", 0), ("one_H_less", -1), ("one_H_more", 1)):
                row[f"{label}_{kind}"] = int((carbon, hydrogen + delta, nitrogen, oxygen, dbe) in table)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", type=Path, help="Julius's structures/meteorite.csv")
    parser.add_argument("acetone", type=Path, help="Zenodo's Formulas-CnHnNnOn-DBE-Acetone.txt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--chloroform", type=Path, help="Optional same-format cross-extract comparison")
    args = parser.parse_args()
    extracts = {"acetone": read_extract(args.acetone)}
    if args.chloroform:
        extracts["chloroform"] = read_extract(args.chloroform)
    rows = list(compare(candidate_formulas(args.structures, "F10-4"), extracts))
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, table in extracts.items():
        matches = [r for r in rows if any(r[f"{name}_{kind}"] for kind in ("as_listed", "one_H_less", "one_H_more"))]
        print(f"{name}: {len(table)} distinct rows; {len(matches)}/{len(rows)} neutral formulas "
              f"({sum(r['candidates'] for r in matches)}/{sum(r['candidates'] for r in rows)} candidates) matched")


if __name__ == "__main__":
    main()
