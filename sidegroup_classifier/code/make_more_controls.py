"""Every pitch scan of the share that has an expert-drawn structure and is NOT one of the 16 controls -> a table in the
format of structures/meteorite.csv, so that meteorite_sites.py --table can fit it and call its sites.

    HRAFM_DATA=<HRAFM-exp-images> python make_more_controls.py JULIUS_DIR OUT.csv

Structures come from the organisers' ChemDraw files (label -> nearest drawn fragment, the rule of
julius/structural_relaxation/lib/groundtruth.py); the reader is checked against the 12 pitch controls already in use. Nothing about these molecules was used to choose any threshold or to train any model.
"""
import csv, os, sys
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
JUL, OUT = Path(sys.argv[1]).resolve(), sys.argv[2]; SR = JUL / "structural_relaxation"; sys.path[:0] = [str(SR), str(SR / "lib")]
import re, xml.etree.ElementTree as ET
import numpy as np
D = Path(os.environ["HRAFM_DATA"]) / "CPTsample"; scans = sorted(p.name.replace("Cu111-", "").replace("-Xp-McBSP-Freq.nc", "") for p in D.glob("Cu111-*-Xp-McBSP-Freq.nc"))
ctrl = {r["id"]: r["smiles"] for r in csv.DictReader(open(SR / "structures" / "controls.csv", encoding="utf-8"))}; used = set(ctrl); found = {}
ORDER = {"1": Chem.BondType.SINGLE, "2": Chem.BondType.DOUBLE, "3": Chem.BondType.TRIPLE, "1.5": Chem.BondType.AROMATIC}
def structures(path):
    """label -> mol, read directly from the ChemDraw XML (own reader: RDKit's CDXML reader returns nothing for one of the files)."""
    root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff \r\n\t")); parent = {c: p for p in root.iter() for c in p}; frags = {}
    for fr in root.iter("fragment"):
        if parent[fr].tag == "n": continue                                  # nested fragment = abbreviation, handled by skipping its owner
        ns = fr.findall("n")
        if not ns or any(n.get("NodeType") not in (None, "Element") for n in ns): continue
        rw = Chem.RWMol(); idx = {}; pts = []
        for n in ns:
            at = Chem.Atom(int(n.get("Element", 6))); at.SetFormalCharge(int(n.get("Charge", 0))); idx[n.get("id")] = rw.AddAtom(at); pts.append([float(v) for v in n.get("p").split()[:2]])
        try:
            for b in fr.findall("b"): rw.AddBond(idx[b.get("B")], idx[b.get("E")], ORDER[b.get("Order", "1")])
            m = rw.GetMol(); Chem.SanitizeMol(m)
        except Exception: continue
        frags[fr.get("id")] = (m, np.array(pts))
    labels = []
    for t in root.iter("t"):
        txt = "".join(x.text or "" for x in t.iter("s")).strip()
        if re.search(r"(TS|TI)\s*\d", txt) and t.get("p") and parent[t].tag != "n": labels.append((txt, np.array([float(v) for v in t.get("p").split()[:2]])))
    def dist(pt, xy): lo, hi = xy.min(0), xy.max(0); return float(np.hypot(*np.maximum(np.maximum(lo - pt, pt - hi), 0)))
    out = {}
    for txt, pt in labels:                                                  # same assignment rule as julius/.../lib/groundtruth.py
        c = sorted(frags, key=lambda k: dist(pt, frags[k][1]))[:3]
        if not c: continue
        d0 = dist(pt, frags[c[0]][1]); near = [k for k in c if dist(pt, frags[k][1]) <= d0 + 15]; k = max(near, key=lambda k: frags[k][0].GetRingInfo().NumRings())
        for line in txt.splitlines():
            mm = re.search(r"(CPT|PP)-?\s*(TS|TI|I)\s*(\d+)", line)
            if mm: out.setdefault(f"{mm.group(1)}-{mm.group(2)}{int(mm.group(3)):03d}", frags[k][0])
    return out
for f in ("CPT-TS-structures.cdxml", "PP-TI-structures.cdxml", "CPT-TI-structures.cdxml", "PP-TS-structures.cdxml"):
    try: s = structures(D / "CDXMLs" / f)
    except Exception as ex: print(f, "failed:", type(ex).__name__, str(ex)[:100]); continue
    print(f, len(s), "labelled structures"); found.update({k: v for k, v in s.items() if k not in found})
flat = lambda smi: Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)
chk = [(k, flat(Chem.MolToSmiles(found[k])) == flat(v)) for k, v in ctrl.items() if k in found]
print("check against the 12 pitch controls already in controls.csv: same structure for", sum(ok for _, ok in chk), "of", len(chk), "| differing:", [k for k, ok in chk if not ok])
rows, el = [], set()
for lab in scans:
    if lab in used: continue
    if lab not in found: print(lab, "no labelled structure"); continue
    try:
        m = Chem.Mol(found[lab]); Chem.SanitizeMol(m); m = Chem.RemoveHs(m); smi = Chem.MolToSmiles(m)
        if "." in smi or Chem.MolFromSmiles(smi) is None: raise ValueError("fragmented or unparsable")
    except Exception as ex: print(lab, "structure not usable:", type(ex).__name__, str(ex)[:60]); continue
    el |= {a.GetSymbol() for a in m.GetAtoms()}
    rows.append(dict(id=lab, set="control2", struct=lab, parent=lab, smiles=smi, substrate="Cu111", folder="CPTsample", scans="Cu111-" + lab, label="truth", truth=1, priority=0))
    print(f"{lab:10s} heavy {m.GetNumHeavyAtoms():3d} CH3 {len(m.GetSubstructMatches(Chem.MolFromSmarts('[CH3]'))):2d} elements {''.join(sorted({a.GetSymbol() for a in m.GetAtoms()}))}")
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "new labelled molecules ->", OUT, "| elements in the sample:", "".join(sorted(el | {"H"})))
