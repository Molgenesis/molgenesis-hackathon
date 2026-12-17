"""Draw every candidate structure in structures/*.csv as 2D structure grids.

    python draw_structures.py            # -> outputs/figures/structures_*.png

One image for the controls, one for the decoys (grouped by control, each row starts with the
true structure), one per meteorite field. Atoms carrying an atom-map number (R-group sites,
decoy modifications) are highlighted in orange.
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "figures"
CELL = (420, 360)
HL = (1.0, 0.6, 0.2)


def read(name):
    p = HERE / "structures" / name
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def unique(rows):
    seen, out = set(), []
    for r in rows:
        if r["struct"] not in seen:
            seen.add(r["struct"])
            out.append(r)
    return out


LEGEND_H = 70
_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.load_default(size=size)
    return _fonts[size]


def clean_mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    hl = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomMapNum()]
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return m, hl


def draw(row, title=None, ref=None):
    """Structure cell with a text legend below; ``ref`` (a 2D-depicted substructure) fixes the orientation."""
    m, hl = clean_mol(row["smiles"])
    rdDepictor.SetPreferCoordGen(True)
    ok = False
    if ref is not None and m.HasSubstructMatch(ref):
        try:
            rdDepictor.GenerateDepictionMatching2DStructure(m, ref)
            ok = True
        except Exception:
            pass
    if not ok:
        rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DCairo(CELL[0], CELL[1] - LEGEND_H)
    o = d.drawOptions()
    o.addStereoAnnotation = False
    o.padding = 0.06
    d.DrawMolecule(m, highlightAtoms=hl, highlightAtomColors={i: HL for i in hl}, highlightBonds=[])
    d.FinishDrawing()
    cell = Image.new("RGB", CELL, "white")
    cell.paste(Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB"), (0, 0))
    dr = ImageDraw.Draw(cell)
    lines = [(title or row["id"], 17, "black")]
    if row["label"] not in ("truth", row["id"], ""):
        lines.append((row["label"], 15, (190, 90, 0)))
    lines.append((f"{CalcMolFormula(m)}  |  {row['substrate']}", 14, (90, 90, 90)))
    y = CELL[1] - LEGEND_H + 4
    for text, size, col in lines:
        w = dr.textlength(text, font=font(size))
        if w > CELL[0] - 8:                      # shrink long names
            size = max(10, int(size * (CELL[0] - 8) / w))
            w = dr.textlength(text, font=font(size))
        dr.text(((CELL[0] - w) / 2, y), text, fill=col, font=font(size))
        y += size + 5
    return cell


def reference(rows):
    """2D depiction of the all-H member (or the first row) to orient the whole group."""
    base = next((r for r in rows if set(r["label"].split("-")) == {"H"}), rows[0])
    m, _ = clean_mol(base["smiles"])
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    return m


def grid(cells, ncol, title, path, row_labels=None):
    """cells: list of rows (list of PIL images or None)."""
    fnt = font(28)
    head = 60
    rows = [r[i:i + ncol] for r in cells for i in range(0, len(r), ncol)] if row_labels is None else cells
    w = CELL[0] * ncol
    img = Image.new("RGB", (w, head + CELL[1] * len(rows)), "white")
    dr = ImageDraw.Draw(img)
    dr.text((15, 15), title, fill="black", font=fnt)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            if c is not None:
                img.paste(c, (j * CELL[0], head + i * CELL[1]))
        dr.line([(0, head + i * CELL[1]), (w, head + i * CELL[1])], fill=(220, 220, 220), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    print(f"wrote {path.relative_to(HERE)} ({len(rows)} rows)")


def main():
    controls = unique(read("controls.csv"))
    decoys = unique(read("decoys.csv"))
    meteor = unique(read("meteorite.csv"))
    ctl_by_id = {r["id"]: r for r in controls}

    # controls
    imgs = [draw(r) for r in controls]
    grid([imgs], 4, f"Controls ({len(controls)}) - known structures", OUT / "structures_controls.png")

    # decoys: one row per control, truth first
    by_parent = defaultdict(list)
    for r in decoys:
        by_parent[r["parent"]].append(r)
    n = max(len(v) for v in by_parent.values()) + 1
    rows = []
    for parent, ds in by_parent.items():
        truth = ctl_by_id.get(parent)
        ref = reference([truth]) if truth else None
        rows.append([draw(truth, f"{parent} (TRUE)", ref) if truth else None] + [draw(r, ref=ref) for r in ds])
    grid(rows, n, f"Decoys ({len(decoys)}) - first column = true structure, orange = modified atom",
         OUT / "structures_decoys.png", row_labels=True)

    # meteorite: one image per field, one row per backbone variant
    by_field = defaultdict(list)
    for r in meteor:
        by_field[r["parent"]].append(r)
    for field, rs in by_field.items():
        by_var = defaultdict(list)
        for r in rs:
            by_var[r["id"].split(".")[1] if r["id"].count(".") >= 2 else "drawn"].append(r)
        ncol = 8
        rows = []
        for var, vs in by_var.items():
            ref = reference(vs)
            imgs = [draw(r, ref=ref) for r in vs]
            rows += [imgs[i:i + ncol] for i in range(0, len(imgs), ncol)]
        grid(rows, ncol, f"{field} ({rs[0]['folder']}): {len(rs)} candidates "
             f"({', '.join(f'{v} {len(x)}' for v, x in by_var.items())}) - orange = R sites",
             OUT / f"structures_{field}.png", row_labels=True)


if __name__ == "__main__":
    main()
