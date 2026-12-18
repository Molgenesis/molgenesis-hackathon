"""Reproduce the real-control and F10-4 summaries from committed predictions."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path


F10_BACKBONES = ("", "_dh-bridge", "_dh-5ring", "_dh-all")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def coarse(group):
    if group in {"CH3", "CH2CH3"}:
        return "alkyl"
    if group in {"OH", "NH2", "C=O", "CHO", "COOH", "OCH3"}:
        return "polar O/N"
    if group in {"halogen", "F", "Cl", "Br", "I"}:
        return "halogen"
    if group == "H":
        return "bare"
    raise ValueError(f"Unrecognized group: {group}")


def candidate_formulas(structures, parent):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    candidates = []
    for row in read_csv(structures):
        if row["parent"] != parent:
            continue
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None or any(atom.GetFormalCharge() for atom in molecule.GetAtoms()):
            raise ValueError(f"Expected a neutral candidate structure for {row['id']}")
        candidates.append({
            "id": row["id"],
            "formula": CalcMolFormula(molecule),
            "neutral_exact_mass": round(CalcExactMolWt(molecule), 6),
        })
    if not candidates:
        raise ValueError(f"No candidates for {parent} in {structures}")
    return candidates


def audit(results):
    union = read_csv(results / "real_eval_union.csv")
    gated = [r for r in union if float(r["fit_r"]) >= 0.5 and float(r["zok0"]) >= 0.98]
    positives = [r for r in gated if r["true"] != "H"]

    # The published ensemble was evaluated at full precision. Preserve its
    # stored counts because rounded per-site CSV scores can move threshold ties.
    ensemble = json.loads((results / "real_eval_ensemble.json").read_text(encoding="utf-8"))["mean"]["gated"]

    f10 = {"R1": Counter(), "R2": Counter(), "drawn COOH": Counter()}
    for suffix in F10_BACKBONES:
        for row in read_csv(results / f"meteorite_sites{suffix}.csv"):
            if row["parent"] != "F10-4" or float(row["pose_r"]) < 0.5:
                continue
            site = "drawn COOH" if row["drawn"] == "COOH" else row["site"]
            if site in f10:
                f10[site][row["call"]] += 1

    swap = {}
    for tip in ("default", "q0k04"):
        rows = [r for r in read_csv(results / f"swap_{tip}.csv") if r["gated"] == "1"]
        swap[tip] = {
            label: {"correct": sum(r["best"] == label for r in rows if r["true"] == label),
                    "total": sum(r["true"] == label for r in rows)}
            for label in sorted({r["true"] for r in rows})
        }

    return {
        "gated_sites": len(gated),
        "gated_substituted_sites": len(positives),
        "substituted_molecules": sorted({r["mol"] for r in positives}),
        "published_detection": ensemble,
        "type": {
            "coarse_correct": sum(coarse(r["true"]) == coarse(r["type03_el"]) for r in positives),
            "all_polar_baseline_correct": sum(coarse(r["true"]) == "polar O/N" for r in positives),
            "exact_correct": sum(r["true"] == r["type03_el"] for r in positives),
        },
        "f10_pose_passing_calls": f10,
        "swap": swap,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--structures", type=Path, help="Julius's structures/meteorite.csv")
    args = parser.parse_args()
    report = audit(args.results)
    if args.structures:
        candidates = candidate_formulas(args.structures, "F10-4")
        report["f10_formulas"] = {
            "unique_count": len({r["formula"] for r in candidates}),
            "candidates": candidates,
        }
    print(json.dumps(report, indent=2))
