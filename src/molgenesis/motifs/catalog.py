"""Join the original molecular annotations and observed patches by sample ID."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from rdkit import Chem

from .library import reference_name
from .signals import aligned_template, fingerprints, subtract, Z
from molgenesis.site_patches import core_split


@lru_cache(maxsize=None)
def neighborhood(smiles, site):
    """Two-hop scaffold fragment, rooted at atom map 1. No target atoms."""
    graph = Chem.MolFromSmiles(smiles)
    atom = graph.GetAtomWithIdx(site)
    atom.SetAtomMapNum(1)
    shell = np.flatnonzero(Chem.GetDistanceMatrix(graph)[site] <= 2).tolist()
    rings = graph.GetRingInfo().AtomRings()
    neighbors = list(atom.GetNeighbors())
    return dict(
        core_smiles=smiles,
        context=Chem.MolFragmentToSmiles(graph, atomsToUse=shell),
        neighbors="|".join(sorted(f"{n.GetSymbol()}:{graph.GetBondBetweenAtoms(site, n.GetIdx()).GetBondType()}"
                                  for n in neighbors)),
        ring_sizes="|".join(map(str, sorted(len(r) for r in rings if site in r))),
        fused_neighbors=sum(sum(n.GetIdx() in r for r in rings) > 1 for n in neighbors),
        heteroatoms_2hop=sum(graph.GetAtomWithIdx(i).GetAtomicNum() not in (1, 6) for i in shell),
    )


def annotate(row, meta):
    site = int(row["site_index"])
    first = meta["attachments"][0]
    if (meta["sample_id"] != row["sample_id"] or meta["mol_id"] != row["mol_id"]
            or first["attachment_index"] != site or first["group"] != row["site_group"]
            or row["split"] != core_split(row["core"])
            or not np.allclose(meta["scan"]["z_closest_A"], Z)):
        raise ValueError(f"Inconsistent source for {row['sample_id']}")
    coords = np.array(meta["coords_A"])
    indices = first["group_indices"]
    vec = coords[indices[0]] - coords[site]
    length = np.linalg.norm(vec)
    return dict(**neighborhood(meta["core_smiles"], site), bond_A=float(length),
                elevation_deg=float(np.degrees(np.arcsin(vec[2]/length))),
                group_z_max_A=float(coords[indices, 2].max()),
                group_rise_A=float(coords[indices, 2].max() - coords[site, 2]),
                attachment_indices=json.dumps(indices))


def pool_pixels(p):
    return p.reshape(len(p), 16, 7, 4, 7, 4).mean(axis=(3, 5)).reshape(len(p), -1)


def process(root, rows, info, out, rebuild):
    stem = Path(rows[0]["archive"]).stem
    dest = out / "patches" / (stem + ".npz")
    archive = root / (stem + ".zip")
    patches = root / "index" / stem / "patches.npz"
    ids = np.array([r["sample_id"] for r in rows])
    if len(set(ids)) != int(info["stacks"]) or len(set(ids)) != len(rows):
        raise ValueError(f"Bad sample count in {stem}")
    names = [reference_name(r["core"], r["tilt_deg"], r["klat_N_m"], r["amplitude_pm"]) for r in rows]
    refs = out / "references"
    signature = hashlib.sha256(json.dumps([rows, info, archive.stat().st_mtime_ns,
        sorted((n, (refs/n).stat().st_mtime_ns) for n in set(names))], sort_keys=True).encode()).hexdigest()
    if not rebuild and dest.exists():
        with np.load(dest) as d:
            if str(d["signature"]) == signature and np.array_equal(d["sample_id"], ids):
                return
    if hashlib.sha256(patches.read_bytes()).hexdigest() != info["patches_sha256"]:
        raise ValueError(f"Bad patch hash for {stem}")
    with np.load(patches) as d:
        loc = {key: i for i, key in enumerate(d["sample_id"])}
        if not d["valid"].all() or set(loc) != set(ids):
            raise ValueError(f"Incomplete patches in {stem}")
        raw = d["noisy_hz"][[loc[key] for key in ids]]
    diff = np.empty_like(raw)
    alignments = {}
    annotations = []
    with zipfile.ZipFile(archive) as z:
        for i, row in enumerate(rows):
            prefix = stem + "/" + row["sample_id"] + "/"
            meta = json.loads(z.read(prefix + "metadata.json"))
            annotation = annotate(row, meta)
            key = (row["panel_id"], names[i])
            if key not in alignments:
                alignments[key] = aligned_template(refs / names[i], row)
            observed = np.load(io.BytesIO(z.read(prefix + "df_exp.npy")))
            if (observed.shape != (16,128,128) or observed.dtype != np.float32
                    or hashlib.sha256(observed.tobytes()).hexdigest() != row["exp_sha256"]):
                raise ValueError(f"Bad experimental stack for {ids[i]}")
            diff[i], dz, rmse = subtract(observed, raw[i], alignments[key])
            annotation.update(reference_file=names[i], fit_dz_A=round(dz, 2), core_rmse_hz=rmse,
                              delta_rms_hz=float(np.sqrt((diff[i]**2).mean())))
            annotations.append(json.dumps(annotation))
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, signature=signature, sample_id=ids, annotations=annotations,
                 delta_hz=diff, z_A=Z, raw_fp=fingerprints(raw), delta_fp=fingerprints(diff),
                 raw_pool=pool_pixels(raw), delta_pool=pool_pixels(diff))
    tmp.replace(dest)
