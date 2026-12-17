"""Build the structure lists for the relaxation study (run once on a machine that has the dataset).

    python candidates.py                 # writes structures/{controls,decoys,meteorite}.csv
    python candidates.py --extended-r    # meteorite R options also include COOH and CHO

Every row is one (structure, experiment) pair:

  id          unique row id
  set         control | decoy | meteorite
  struct      structure key = <readable name>__<hash of (canonical SMILES, substrate)>; rows that share a
              struct are relaxed once
  parent      control id (decoys) or backbone key (meteorite)
  smiles      SMILES; atom-map numbers mark sites of interest (R attachment atoms, modified decoy site)
  substrate   Cu111 | Ag111 | Au111 (taken from the scan file prefix)
  folder      dataset folder (inside HRAFM-exp-images)
  scans       ';'-separated scan stems, e.g. 'Cu111-Ar5x-733'; file = <stem>-Xp-McBSP-Freq.nc
  label       R groups (meteorite), decoy description, or 'truth'
  truth       1 for the reference structure of a control, else 0
  priority    queue order for relax.py (lower first)

Controls: the four named molecules (organizers' structures, TOATs with carbonyl bridges) and every
CPTsample scan whose label matches a structure in the organizers' CDXML files. Decoys: deterministic
near-miss variants of each control (side group added / swapped / removed, carbonyl <-> ether / CH2,
one radical site), to test whether the true structure is *picked out*, not only fitted.
Meteorite: the paper backbones (Frye-Jones et al. 2026, Fig. 10 / C2) x all R-group assignments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
RDLogger.DisableLog("rdApp.*")

from backbones import BACKBONES, GROUPS, R_OPTIONS, enumerate_candidates, substitute  # noqa: E402
from groundtruth import NAMED, cdxml_structures  # noqa: E402
from paths import data_dir  # noqa: E402

OUT = HERE / "structures"
FIELDS = ["id", "set", "struct", "parent", "smiles", "substrate", "folder", "scans", "label", "truth", "priority"]

# named controls: folder, scan-number range (the height series used before), dataset key
NAMED_CONTROLS = [
    ("PTCDA", "PTCDA", (1342, 1342)),
    ("H2Pc", "H2Pc", (110, 124)),
    ("TOAT", "TOAT_exp", (182, 192)),
    ("TOAT-Cl-2Br", "TOAT-Cl-2Br", (415, 434)),
]
# meteorite backbone -> scan-number range used for scoring (Meteorite-04: curated in attempt 3)
METEORITE_SCANS = {"F10-4": (733, 741)}
CDXML_FILES = ("CPT-TS-structures.cdxml", "CPT-TI-structures.cdxml", "PP-TI-structures.cdxml",
               "PP-TS-structures.cdxml")
SUBSTRATE = {"Cu111": "Cu111", "Ag111": "Ag111", "Au111": "Au111"}


# ------------------------------------------------------------------ helpers

def canon(mol: Chem.Mol) -> str:
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def struct_key(name: str, mol: Chem.Mol, substrate: str) -> str:
    h = hashlib.sha1(f"{canon(mol)}|{substrate}".encode()).hexdigest()[:8]
    return f"{re.sub(r'[^A-Za-z0-9.-]+', '-', name)[:40]}__{h}"


def scan_files(folder: str, lo: int | None = None, hi: int | None = None, token: str | None = None) -> list[str]:
    """Scan stems in a folder: by number range, or the files whose stem ends with ``token``."""
    stems = sorted(p.name.replace("-Xp-McBSP-Freq.nc", "") for p in (data_dir() / folder).glob("*-Xp-McBSP-Freq.nc"))
    if token is not None:
        return [s for s in stems if s.endswith(token)]
    out = []
    for s in stems:
        m = re.search(r"(\d+)$", s)
        if m and lo <= int(m.group(1)) <= hi:
            out.append(s)
    return out


def substrate_of(stem: str) -> str:
    for k in SUBSTRATE:
        if stem.startswith(k):
            return SUBSTRATE[k]
    raise ValueError(f"unknown substrate for scan {stem}")


def sanitized(mol: Chem.Mol) -> Chem.Mol | None:
    try:
        m = Chem.Mol(mol)
        Chem.SanitizeMol(m)
        m = Chem.RemoveHs(m)
        return Chem.MolFromSmiles(Chem.MolToSmiles(m))      # clean round trip (drops CDXML props)
    except Exception:
        return None


# ------------------------------------------------------------------ decoys

ALT = {"H": None, "CH3": "C", "OH": "O", "NH2": "N", "Cl": "Cl", "Br": "Br"}


def _sym_classes(mol):
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False))


def _tag(mol, idx):
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(idx).SetAtomMapNum(1)
    return rw


def _finish(rw) -> Chem.Mol | None:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        return Chem.MolFromSmiles(Chem.MolToSmiles(m))
    except Exception:
        return None


def decoys(mol: Chem.Mol, n_max: int = 6) -> list[tuple[str, Chem.Mol]]:
    """Deterministic near-miss variants (label, mol), round-robin over the variant types."""
    ranks = _sym_classes(mol)
    kinds: dict[str, list] = {"add": [], "swap": [], "carbonyl": [], "radical": []}

    # aromatic CH sites, one per symmetry class
    seen, ch = set(), []
    for a in mol.GetAtoms():
        if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() > 0 and ranks[a.GetIdx()] not in seen:
            seen.add(ranks[a.GetIdx()])
            ch.append(a.GetIdx())
    for i in ch[:: max(1, len(ch) // 2)][:2]:               # two spread-out sites
        for g in ("CH3", "OH", "NH2"):
            rw = _tag(mol, i)
            j = rw.AddAtom(Chem.Atom(Chem.MolFromSmiles(ALT[g]).GetAtomWithIdx(0).GetAtomicNum()))
            rw.AddBond(i, j, Chem.BondType.SINGLE)
            kinds["add"].append((f"add {g} at atom {i}", rw))
    if ch:
        rw = _tag(mol, ch[0])
        a = rw.GetAtomWithIdx(ch[0])
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(max(0, a.GetTotalNumHs() - 1))
        a.SetNumRadicalElectrons(1)
        kinds["radical"].append((f"radical at atom {ch[0]}", rw))

    # terminal single-bonded substituents on ring atoms
    seen = set()
    for a in mol.GetAtoms():
        if a.GetDegree() != 1 or a.IsInRing() or ranks[a.GetIdx()] in seen:
            continue
        b = a.GetBonds()[0]
        nb = b.GetOtherAtom(a)
        if b.GetBondType() != Chem.BondType.SINGLE or not nb.IsInRing():
            continue
        sym = {"C": "CH3", "O": "OH", "N": "NH2"}.get(a.GetSymbol(), a.GetSymbol())
        if sym not in ALT:
            continue
        seen.add(ranks[a.GetIdx()])
        for g, smi in ALT.items():
            if g == sym:
                continue
            rw = _tag(mol, nb.GetIdx())
            if smi is None:
                rw.RemoveAtom(a.GetIdx())
            else:
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(Chem.MolFromSmiles(smi).GetAtomWithIdx(0).GetAtomicNum())
                rw.GetAtomWithIdx(a.GetIdx()).SetFormalCharge(0)
                rw.GetAtomWithIdx(a.GetIdx()).SetNoImplicit(False)
                rw.GetAtomWithIdx(a.GetIdx()).SetNumExplicitHs(0)
            kinds["swap"].append((f"{sym} -> {g} at atom {nb.GetIdx()}", rw))

    # exocyclic C=O on a ring carbon -> ring ether (C=O replaced by O) or CH2 (on the Kekule form, so
    # that RDKit-aromatic carbonyls such as TOAT's bridges are included)
    kmol = Chem.Mol(mol)
    Chem.Kekulize(kmol, clearAromaticFlags=True)
    seen = set()
    for a in kmol.GetAtoms():
        if a.GetSymbol() != "C" or not a.IsInRing() or ranks[a.GetIdx()] in seen:
            continue
        oxo = [b.GetOtherAtom(a) for b in a.GetBonds()
               if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == "O"
               and b.GetOtherAtom(a).GetDegree() == 1]
        if not oxo:
            continue
        seen.add(ranks[a.GetIdx()])
        o = oxo[0].GetIdx()
        ring_o_nb = any(n.GetSymbol() == "O" and n.IsInRing() for n in a.GetNeighbors())
        if not ring_o_nb:                                    # ether: C(=O) -> O (not next to a ring O)
            rw = _tag(kmol, a.GetIdx())
            rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(8)   # change element before removing (indices shift)
            rw.RemoveAtom(o)
            kinds["carbonyl"].append((f"C=O -> ring O at atom {a.GetIdx()}", rw))
        rw = _tag(kmol, a.GetIdx())                          # CH2
        rw.RemoveAtom(o)
        kinds["carbonyl"].append((f"C=O -> CH2 at atom {a.GetIdx()}", rw))

    out, seen_smi = [], {canon(mol)}
    order = ["swap", "carbonyl", "add", "radical"]
    while len(out) < n_max and any(kinds[k] for k in order):
        for k in order:
            while kinds[k]:
                label, rw = kinds[k].pop(0)
                m = _finish(rw)
                if m is None or canon(m) in seen_smi:
                    continue
                seen_smi.add(canon(m))
                out.append((label, m))
                break
            if len(out) >= n_max:
                break
    return out


# explicit decoys: the ether-bridged TOATs (the reference we used before the organizers' correction)
EXTRA_DECOYS = {
    "TOAT": [("all C=O -> ring O (old reference)", "c1cc2Oc3cccc4Oc5cccc6Oc(c1)c2n(c34)c56")],
    "TOAT-Cl-2Br": [("all C=O -> ring O (old reference)", "Clc1cc2Oc3cc(Br)cc4Oc5cc(Br)cc6Oc(c1)c2n(c34)c56")],
}


# ------------------------------------------------------------------ builders

def row(**kw):
    kw.setdefault("truth", 0)
    return kw


def controls(n_decoys: int):
    rows, drows = [], []
    items = []
    for key, folder, (lo, hi) in NAMED_CONTROLS:
        stems = scan_files(folder, lo, hi)
        items.append((key, key, folder, stems, Chem.MolFromSmiles(NAMED[key])))
    cpt = {}
    for f in CDXML_FILES:
        try:
            cpt.update({k: v for k, v in cdxml_structures(f).items() if k not in cpt})
        except (OSError, FileNotFoundError):
            pass
    skipped = []
    for label, raw in sorted(cpt.items()):
        stems = scan_files("CPTsample", token=label)
        if not stems:
            continue
        mol = sanitized(raw)
        if mol is None or mol.GetNumAtoms() < 6:
            skipped.append(label)
            continue
        items.append((label, label, "CPTsample", stems, mol))
    if skipped:
        print("skipped CPT labels (structure did not sanitize):", ", ".join(skipped))

    decoyed = set()
    for cid, name, folder, stems, mol in items:
        sub = substrate_of(stems[0])
        sk = struct_key(name, mol, sub)
        rows.append(row(id=cid, set="control", struct=sk, parent=cid, smiles=canon(mol), substrate=sub,
                        folder=folder, scans=";".join(stems), label="truth", truth=1, priority=0))
        if canon(mol) in decoyed:            # same molecule imaged in several CPT scans: decoys once
            continue
        decoyed.add(canon(mol))
        extra = [(lab, Chem.MolFromSmiles(smi)) for lab, smi in EXTRA_DECOYS.get(cid, [])]
        for k, (dlabel, dm) in enumerate(extra + decoys(mol, n_decoys)):
            drows.append(row(id=f"{cid}~d{k}", set="decoy", struct=struct_key(f"{name}~d{k}", dm, sub), parent=cid,
                             smiles=Chem.MolToSmiles(dm), substrate=sub, folder=folder, scans=";".join(stems),
                             label=dlabel, priority=2))
    # decoys apply to every scan of the same molecule: duplicate rows for the other scans
    by_smiles = {}
    for r in rows:
        by_smiles.setdefault(r["smiles"], []).append(r)
    extra = []
    for d in drows:
        parent = next(r for r in rows if r["id"] == d["parent"])
        for other in by_smiles[parent["smiles"]]:
            if other["id"] != parent["id"]:
                extra.append({**d, "id": d["id"].replace(parent["id"], other["id"], 1), "parent": other["id"],
                              "folder": other["folder"], "scans": other["scans"]})
    return rows, drows + extra


def meteorite(extended_r: bool):
    if extended_r:
        R_OPTIONS.update({"COOH": GROUPS["COOH"], "CHO": GROUPS["CHO"]})
    rows = []
    for bb in BACKBONES:
        m = re.findall(r"\d+", bb.scans)
        nums = [int(v) for v in m[:2]]
        lo, hi = METEORITE_SCANS.get(bb.key, (min(nums), max(nums)))
        if bb.key == "F10-12":                     # listed scans, not a range
            stems = [s for s in scan_files(bb.folder, 300, 400) if re.search(r"-(349|353|354)$", s)]
        else:
            stems = scan_files(bb.folder, lo, hi)
        if not stems:
            print(f"warning: no scans found for {bb.key} in {bb.folder} ({bb.scans})")
            continue
        sub = substrate_of(stems[0])
        for variant in bb.variant_names:
            for label, mol in enumerate_candidates(bb, variant=variant):
                tagged = Chem.Mol(mol)
                for a in tagged.GetAtoms():                   # R attachment atoms -> atom-map numbers
                    if a.HasProp("rattach"):
                        a.SetAtomMapNum(a.GetIntProp("rattach"))
                name = f"{bb.key}.{variant}.{label}"
                prio = 1 if bb.key == "F10-4" and variant == "drawn" else 3 if bb.key == "F10-4" else \
                    4 if bb.key in ("F10-5", "F10-13", "F10-1", "C2-1") else 5
                rows.append(row(id=name, set="meteorite", struct=struct_key(name, mol, sub), parent=bb.key,
                                smiles=Chem.MolToSmiles(tagged), substrate=sub, folder=bb.folder,
                                scans=";".join(stems), label=label, priority=prio))
    return rows


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n_struct = len({r["struct"] for r in rows})
    print(f"wrote {OUT / name}: {len(rows)} rows, {n_struct} unique structures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoys", type=int, default=6, help="decoys per control molecule")
    ap.add_argument("--extended-r", action="store_true", help="meteorite R options also COOH, CHO")
    a = ap.parse_args()
    c, d = controls(a.decoys)
    write("controls.csv", c)
    write("decoys.csv", d)
    write("meteorite.csv", meteorite(a.extended_r))


if __name__ == "__main__":
    main()
