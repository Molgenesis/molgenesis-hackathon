"""Identify similar training motifs and score a calibrated 16-height site."""
import argparse
from pathlib import Path
import sqlite3

from molgenesis.motifs.library import OUTPUT
from molgenesis.motifs.benchmark import VIEWS, blocked, load_index
from molgenesis.motifs.inference import candidates, combined, fit_classifier, fit_site
from molgenesis.motifs.catalog import neighborhood
from molgenesis.motifs.signals import fingerprints
import numpy as np


def neighbors(cols, features, query, context=None, mol_id=None, count=5):
    """Fingerprint RMS distance, standardized on training data, one hit per graph."""
    use = (cols["split"] == "train") & ~blocked(cols)
    if mol_id:
        use &= cols["mol_id"] != mol_id
    idx = np.flatnonzero(use)
    library = np.column_stack([features[k][idx] for k in ("raw_fp", "delta_fp")])
    scale = library.std(0).clip(min=1e-6)
    d = np.sqrt(np.mean(((library-query)/scale)**2, axis=1))
    seen = set()
    for j in np.argsort(d):
        i = idx[j]
        if context is not None and cols["context"][i] != context:
            continue
        if cols["mol_id"][i] in seen:
            continue
        seen.add(cols["mol_id"][i])
        yield i, float(d[j])
        if len(seen) == count:
            break


def main(args):
    cols, features = load_index(args.folder)
    mol_id = None
    if args.sample:
        found = np.flatnonzero(cols["sample_id"] == args.sample)
        if len(found) != 1:
            raise ValueError(f"Unknown ID {args.sample}")
        i = found[0]
        query = np.concatenate([features[k][i] for k in ("raw_fp", "delta_fp")])
        x = np.concatenate([features[k][i] for k in VIEWS["combined"]])[None]
        mol_id = cols["mol_id"][i]
        context = cols["context"][i]
        predict = cols["split"][i] != "train" and cols["source"][i] == "MolGenesis_site_run"
    else:
        if not (args.core and args.anchor and args.outward and args.azimuth is not None):
            raise ValueError("Supply --core, --anchor ROW COL, --outward DX DY and --azimuth DEG")
        row = dict(core=args.core, azimuth_deg=args.azimuth, row_px=args.anchor[0], column_px=args.anchor[1],
                   outward_x=args.outward[0], outward_y=args.outward[1])
        stack = np.load(args.stack)
        raw, best, _ = fit_site(stack, row, candidates(args.folder, row))
        delta = best["delta"]
        print(f"Fitted tilt {best['angle']} deg, z offset {best['dz']} A, core RMSE {best['rmse']:.3f} Hz")
        query = np.concatenate([fingerprints(p[None])[0] for p in (raw, delta)])
        x = combined(raw[None], delta[None])
        context = None
        if args.same_context:
            if args.site_index is None:
                raise ValueError("--site-index is required to infer the scaffold context")
            with sqlite3.connect((args.folder / "motifs.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
                smiles = db.execute("SELECT core_smiles FROM motifs WHERE core=? LIMIT 1", (args.core,)).fetchone()[0]
            context = neighborhood(smiles, args.site_index)["context"]
        predict = True
    if args.same_context:
        print(f"Filtering neighbors by scaffold context {context}")
    print("Distance  Sample                 Scaffold           Target")
    hits = list(neighbors(cols, features, query, context if args.same_context else None, mol_id, args.count))
    if not hits:
        print("No matching training graph. Try without --same-context.")
    for i, d in hits:
        print(f"{d:8.3f}  {cols['sample_id'][i]:21}  {cols['core'][i]:17}  {cols['site_group'][i]}")
    if predict and not args.lookup_only:
        model = fit_classifier(cols, features)
        votes = model.predict_proba(x)[0]
        order = np.argsort(-votes, kind="stable")
        print("Eight-class votes (uncalibrated):", "  ".join(
            f"{model.classes_[i]} {votes[i]:.1%}" for i in order[:3]))
        print(f"Top-two gap {votes[order[0]]-votes[order[1]]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample")
    source.add_argument("--stack", type=Path, help="Noisy 16 x 128 x 128 float32 NPY at the standard settings")
    parser.add_argument("--core")
    parser.add_argument("--anchor", nargs=2, type=float, metavar=("ROW", "COL"))
    parser.add_argument("--outward", nargs=2, type=float, metavar=("DX", "DY"))
    parser.add_argument("--azimuth", type=float)
    parser.add_argument("--same-context", action="store_true")
    parser.add_argument("--site-index", type=int)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--lookup-only", action="store_true")
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    main(parser.parse_args())
