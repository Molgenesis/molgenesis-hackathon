"""Proposed meteorite backbones (Frye-Jones et al., PSJ 7:213, 2026) with unknown R sites.

Each backbone is transcribed atom-by-atom from the paper's drawings (Fig. 10 and Fig. C2) as a
ring/edge graph.  Carbons are sp2 unless listed in ``sp3``; double bonds are assigned by a perfect
matching on the sp2 carbons, so the result is a valid Kekule structure (RDKit then perceives the
aromaticity).  Drawn sp3 centres (CH, CH2) are kept exactly as drawn.

Unknown side groups are dummy atoms ``[*:k]``; :func:`substitute` replaces them with concrete
groups.  Explicitly drawn groups (COOH, OH, CHO, ...) are part of the backbone.

    python julius/attempt3/backbones.py        # print SMILES / formulas, write backbones.png
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path

import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors

# side groups the paper lists (Fig. 10 / C2 captions); SMILES fragment attached via its first atom
R_OPTIONS = {"H": None, "CH3": "C", "OH": "O", "NH2": "N"}

# substituent fragments that appear explicitly in the drawings
GROUPS = {"COOH": "C(=O)O", "CHO": "C=O", "OH": "O", "CH3": "C"}


@dataclass
class Spec:
    rings: list[str]                      # each ring: space-separated atom names, in cyclic order
    edges: list[tuple[str, str]] = field(default_factory=list)   # extra C-C bonds (links, chains)
    sp3: str = ""                         # space-separated names of sp3 ring/chain carbons
    groups: list[tuple[str, str]] = field(default_factory=list)  # (atom, GROUPS key)
    r_sites: list[str] = field(default_factory=list)             # atoms carrying R1, R2, ...


@dataclass
class Backbone:
    key: str
    paper: str
    folder: str
    scans: str
    match: str            # how the folder was tied to the paper panel
    hints: list[str]      # per R site, what the paper says
    spec: Spec
    notes: str = ""
    # alternative saturation patterns of the drawn backbone: name -> sp3 atom string (overrides
    # spec.sp3).  "drawn" (the paper's version) is always available.
    variants: dict[str, str] = field(default_factory=dict)

    @property
    def mol(self) -> Chem.Mol:
        return build(self.spec)

    def variant_mol(self, name: str = "drawn") -> Chem.Mol:
        if name == "drawn":
            return self.mol
        return build(replace(self.spec, sp3=self.variants[name]))

    @property
    def variant_names(self) -> list[str]:
        return ["drawn", *self.variants]

    @property
    def smiles(self) -> str:
        return Chem.MolToSmiles(self.mol)

    @property
    def n_r(self) -> int:
        return len(self.spec.r_sites)


def build(spec: Spec) -> Chem.Mol:
    g = nx.Graph()
    for ring in spec.rings:
        names = ring.split()
        g.add_edges_from(zip(names, names[1:] + names[:1]))
    g.add_edges_from(spec.edges)
    sp3 = set(spec.sp3.split())
    unknown = sp3 - set(g)
    assert not unknown, f"sp3 atoms not in graph: {unknown}"
    for a in g:
        assert g.degree(a) <= 3, f"{a} has degree {g.degree(a)}"
    for a, _ in spec.groups + [(r, None) for r in spec.r_sites]:
        assert a in g and g.degree(a) <= 2 + (a in sp3), f"cannot substitute {a}"

    sp2 = g.subgraph([a for a in g if a not in sp3])
    matching = nx.max_weight_matching(sp2, maxcardinality=True)
    assert 2 * len(matching) == sp2.number_of_nodes(), (
        f"no Kekule structure: {sp2.number_of_nodes() - 2 * len(matching)} sp2 atoms unmatched")
    double = {frozenset(e) for e in matching}

    m = Chem.RWMol()
    idx = {a: m.AddAtom(Chem.Atom(6)) for a in g}
    for u, v in g.edges:
        bt = Chem.BondType.DOUBLE if frozenset((u, v)) in double else Chem.BondType.SINGLE
        m.AddBond(idx[u], idx[v], bt)
    for a, key in spec.groups:
        frag = Chem.MolFromSmiles(GROUPS[key])
        offset = m.GetNumAtoms()
        m.InsertMol(frag)
        m.AddBond(idx[a], offset, Chem.BondType.SINGLE)
    for k, a in enumerate(spec.r_sites, 1):
        d = Chem.Atom(0)
        d.SetAtomMapNum(k)
        m.AddBond(idx[a], m.AddAtom(d), Chem.BondType.SINGLE)
    mol = m.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def substitute(mol: Chem.Mol, choice: dict[int, str]) -> Chem.Mol:
    """Replace each dummy [*:k] by R_OPTIONS[choice[k]] (H removes the dummy).

    Atoms are tagged with int props: ``rattach`` = k on the backbone atom carrying site k, and
    ``rsite`` = k on the substituent's heavy atoms (none for H).
    """
    rw = Chem.RWMol(mol)
    dummies = sorted((a.GetAtomMapNum(), a.GetIdx()) for a in rw.GetAtoms() if a.GetAtomicNum() == 0)
    for k, i in dummies:
        nbr = rw.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
        rw.GetAtomWithIdx(nbr).SetIntProp("rattach", k)
        smi = R_OPTIONS[choice[k]]
        if smi is None:
            continue
        frag = Chem.MolFromSmiles(smi)
        for a in frag.GetAtoms():
            a.SetIntProp("rsite", k)
        offset = rw.GetNumAtoms()
        rw.InsertMol(frag)
        rw.AddBond(nbr, offset, Chem.BondType.SINGLE)
    for _, i in sorted(dummies, key=lambda t: -t[1]):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


def enumerate_candidates(bb: Backbone, options=tuple(R_OPTIONS), variant: str = "drawn"):
    """Yield (label, mol) for every assignment of options to the R sites."""
    base = bb.variant_mol(variant)
    for combo in itertools.product(options, repeat=bb.n_r):
        choice = dict(enumerate(combo, 1))
        yield "-".join(combo), substitute(base, choice)


# ---------------------------------------------------------------------------------------------
# Backbones.  Atom names follow the transcription sketches; only the topology matters.

BACKBONES = [
    Backbone(
        key="F10-1", paper="Fig. 10 #1", folder="Meteorite-03", scans="690-711",
        match="z labels (C3 panel 1: 38.7-40.7 A) = folder icon",
        hints=["unresolved; caption: H/CH3/OH/NH2", "unresolved; caption: H/CH3/OH/NH2",
               "unresolved; caption: H/CH3/OH/NH2"],
        notes="Archipelago: 4H-benz[de]anthracene + pyrene-COOH + dihydro-benz[a]anthracene "
              "linked through a 1,3,5-benzene (one link via CH2).",
        spec=Spec(
            rings=[
                # upper-left benzanthrene unit (B3 = CH2)
                "A1 A2 A3 A4 A5 A6", "A3 B1 B2 B3 B4 A4", "A4 B4 C1 C2 C3 A5", "C3 C2 D1 D2 D3 D4",
                # central 1,3,5-benzene
                "Z1 Z2 Z3 Z4 Z5 Z6",
                # pyrene
                "P1 P2 P3 P4 P5 P6", "P2 Q1 Q2 Q3 Q4 P3", "Q3 S1 S2 S3 S4 Q4", "P3 Q4 S4 T1 T2 P4",
                # lower-left dihydro unit (V1 = CH2, V2 = CH)
                "U1 U2 U3 U4 U5 U6", "U5 V1 V2 V3 V4 U6", "V2 W1 W2 W3 W4 V3", "W4 W3 X1 X2 X3 X4",
            ],
            edges=[("D1", "Z1"), ("Z3", "P6"), ("Z5", "L"), ("L", "W1")],
            sp3="B3 V1 V2 L",
            groups=[("Q2", "COOH")],
            r_sites=["A1", "T1", "U1"],
        ),
    ),
    Backbone(
        key="F10-4", paper="Fig. 10 #4", folder="Meteorite-04", scans="729-744",
        match="z labels (C3 panel 4: 41.0-42.8 A) = folder icon",
        hints=["likely CH3 or NH2 (by size)", "likely CH3 or NH2 (by size)"],
        spec=Spec(
            rings=["1 2 3 4 5 6", "3 7 8 9 10 4", "7 11 12 13 14 8", "8 14 15 16 17 9",
                   "10 9 17 18 19 20", "19 18 21 22 23 24", "17 16 25 26 21 18", "21 26 27 28 22"],
            sp3="25 26 27 28",
            groups=[("13", "COOH")],
            r_sites=["1", "24"],
        ),
        # drawn: 25 = CH2 bridge, 26 = CH, 27-28 = CH2-CH2 of the five-membered ring
        variants={"dh-bridge": "27 28",      # 25=26 -> fully conjugated six-ring
                  "dh-5ring": "25 26",       # 27=28 -> cyclopenta-fused (acenaphthylene-like)
                  "dh-all": ""},             # everything sp2, planar
    ),
    Backbone(
        key="F10-5", paper="Fig. 10 #5", folder="Meteorite-00", scans="591-596",
        match="z labels (C4 panel 5: 31.25-32.40 A) = folder icon",
        hints=["well resolved but unknown", "unresolved; caption: H/CH3/OH/NH2"],
        notes="11H-benzo[a]fluorene-type unit + p-terphenyl chain.",
        spec=Spec(
            rings=["A1 A2 A3 A4 A5 A6", "A4 K B1 B2 A5", "B2 B1 B3 B4 B5 B6", "B6 C2 C3 C4 C5 B5",
                   "P1 P2 P3 P4 P5 P6", "Q1 Q2 Q3 Q4 Q5 Q6"],
            edges=[("C4", "P2"), ("P5", "Q2")],
            sp3="K",
            r_sites=["A1", "Q5"],
        ),
    ),
    Backbone(
        key="F10-12", paper="Fig. 10 #12", folder="Meteorite-misc", scans="349, 353, 354",
        match="visual (bright central blob over a fused-ring sheet)",
        hints=["unresolved", "unresolved"],
        notes="Pyrene-COOH linked by CH2CH2 to a phenyl-substituted five-ring sheet with a m-hydroxyphenyl.",
        spec=Spec(
            rings=["P1 P2 P3 P4 P5 P6", "P6 T1 T2 T3 T4 P5", "T3 S1 S2 S3 S4 T4", "P4 P5 T4 S4 B1 B2",
                   "q1 q2 q3 q4 q5 q6", "q5 q4 r1 r2 r3 r4", "r3 r2 s1 s2 s3 s4",
                   "s1 t1 t2 t3 t4 s2", "t1 u1 u2 u3 u4 t2",
                   "ph1 ph2 ph3 ph4 ph5 ph6", "h1 h2 h3 h4 h5 h6"],
            edges=[("B1", "L1"), ("L1", "L2"), ("L2", "q1"), ("q3", "ph1"), ("u3", "h1")],
            sp3="L1 L2",
            groups=[("P1", "COOH"), ("h5", "OH")],
            r_sites=["S1", "S2"],
        ),
    ),
    Backbone(
        key="F10-13", paper="Fig. 10 #13", folder="Meteorite-01", scans="600-629",
        match="z labels (C4 panel 13: 35.35-38.8 A) = folder icon",
        hints=["unresolved", "unresolved (on the CH2)", "unresolved"],
        notes="Phenanthrene-(m-phenylene)-dihydrocyclopenta-phenalene with an aldehyde.",
        spec=Spec(
            rings=["A1 A2 A3 A4 A5 A6", "A3 B1 B2 B3 B4 A4", "B4 B3 C1 C2 C3 C4",
                   "M1 M2 M3 M4 M5 M6",
                   "L1 L2 L3 L4 L5 L6", "L2 N1 N2 N3 N4 L3", "L3 N4 O1 O2 O3 L4", "L5 L4 O3 P2 P1"],
            edges=[("B1", "X"), ("C3", "M2"), ("M4", "L1")],
            sp3="X O3 P2 P1",
            groups=[("P2", "CHO")],
            r_sites=["A1", "X", "P1"],
        ),
    ),
    Backbone(
        key="F10-14", paper="Fig. 10 #14", folder="Meteorite-10", scans="892-921",
        match="visual (same scan-line artifact at the lower edge)",
        hints=["OH or CH3 (paper)"],
        notes="Largest core; partly saturated. The paper notes a molecule dragged on the tip cut the image.",
        spec=Spec(
            rings=["a1 a2 a3 a4 a5 a6", "a3 b1 b2 b3 b4 a4", "b2 c1 c2 c3 b3",
                   "c3 c2 e1 e2 e3 e4", "e4 e3 f1 f2 f3 f4", "f3 f2 g1 g2 g3 g4",
                   "g3 g2 n1 h2 h3 h4", "n1 n2 n3 n4 g1 g2", "f1 j1 n7 n4 g1 f2",
                   "n4 n7 n8 n9 n10 n3", "n2 n3 n10 n13 n12 n11", "n10 n9 n14 n15 n16 n13",
                   "n14 n17 n18 n19 n20 n15", "n16 n15 n20 n21 n22 n23", "n12 n13 n16 n23 n24 n25",
                   "n24 n23 n22 n26 n27 n28", "n11 n12 n25 n30 n29", "n29 n31 n32 n33 n34 n30"],
            sp3="b3 e1 e2 e3 e4 f1 f2 f3 f4 g1 g2 g3 g4 h2 h3 h4 j1 n1 n4 n11 n12 n17 n18 n19 n21",
            r_sites=["a1"],
        ),
    ),
    Backbone(
        key="C2-1", paper="Fig. C2 #1", folder="Meteorite-11", scans="981 (maybe 969)",
        match="visual (bright spot at upper-left edge, dark ring sheet)",
        hints=["unresolved; caption: H/CH3/OH/NH/NH2"],
        notes="Paper: the left ring may be larger than C6 (likely C8); drawn as C6.",
        spec=Spec(
            rings=["A1 A2 A3 A4 A5 A6", "A3 F1 F2 F3 A4", "F3 F2 B1 B2 B3 B4",
                   "B1 C1 C2 B5 B2", "C1 C3 C4 C5 C6 C2", "C4 D1 D2 D3 D4 C5"],
            sp3="A4 B5",
            r_sites=["A1"],
        ),
    ),
]


def main():
    out = Path(__file__).resolve().parent
    mols, legends = [], []
    for bb in BACKBONES:
        m = bb.mol
        h = Chem.AddHs(substitute(m, {k: "H" for k in range(1, bb.n_r + 1)}))
        n_cand = len(R_OPTIONS) ** bb.n_r
        print(f"{bb.key:7s} {bb.folder:15s} R={bb.n_r}  all-H {rdMolDescriptors.CalcMolFormula(h):12s} "
              f"{Descriptors.MolWt(h):6.1f} g/mol  candidates={n_cand}\n        {bb.smiles}")
        mols.append(m)
        legends.append(f"{bb.paper}  ({bb.folder})")
    img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(520, 520), legends=legends)
    img.save(out / "backbones.png")
    print("wrote", out / "backbones.png")


if __name__ == "__main__":
    main()
