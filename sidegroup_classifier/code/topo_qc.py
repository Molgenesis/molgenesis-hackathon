"""Which pixels of a frame were really scanned at that frame's height? Read it from the Topo-Z channel.

    python topo_qc.py LOADER_DIR OUT.csv FOLDER [FOLDER ...]

LOADER_DIR holds spm_loader.py and stack_builder.py (julius/structural_relaxation/lib).

HR-AFM frames are constant-height scans, so inside the scanned area the recorded Z equals the setpoint. GXSM frames
are often re-scanned in a smaller rectangle; the rest of the array keeps STALE data from earlier scans at other heights
(and Z shows it: it differs from the setpoint there). Per the instrument scientists, Z should be flat; where it is
not, the height was adjusted by hand or the tip was lifted for safety. Either way, a pixel whose Z is not the setpoint
does not belong to this frame's height and must not be compared with a simulation at that height.

    at-height pixel:  |Z - z_setpoint| <= 2 pm
    (if almost no pixel is at the setpoint, the metadata is offset: the most common Z is used and the offset reported)

Per frame
  at_height     fraction of the whole array scanned at the frame's height
  box           rows r0-r1, cols c0-c1 of the at-height rectangle
  fill          at-height fraction inside that rectangle: 1.00 = clean; lower = Z changed inside the scan
  heuristic_iou overlap of that rectangle with the noise-based window (stack_builder.valid_rect) used so far;
                low = the heuristic window includes stale pixels from other heights
  flag          ok | z-change-inside (fill < 0.99) | heuristic-window-wrong (iou < 0.90)
real_zmask.py applies the same mask per site patch.
"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1] / "pydeps"))        # scikit-image for stack_builder
sys.path.insert(0, sys.argv[1])
from spm_loader import load_scan  # noqa: E402
from stack_builder import valid_rect  # noqa: E402
TOL = 0.02

def qc(s):
    z = np.asarray(s.topo, float); ref = float(s.meta["z_setpoint"]); ok = np.abs(z - ref) <= TOL; off = 0.0
    if ok.mean() < 0.05:
        v, n = np.unique(np.round(z, 2), return_counts=True); mode = float(v[n.argmax()]); off = mode - ref; ok = np.abs(z - mode) <= TOL
    rows = np.where(ok.mean(1) > 0.5 * ok.mean(1).max())[0]; cols = np.where(ok.mean(0) > 0.5 * ok.mean(0).max())[0]
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
    d = dict(at_height=round(float(ok.mean()), 3), box=f"{r0}-{r1},{c0}-{c1}", fill=round(float(ok[r0:r1, c0:c1].mean()), 3), setpoint_offset_A=round(off, 3), heuristic_iou="")
    if s.df is not None:
        a0, a1, b0, b1 = valid_rect(np.asarray(s.df, np.float64)); A = np.zeros(z.shape, bool); A[a0:a1, b0:b1] = True; B = np.zeros(z.shape, bool); B[r0:r1, c0:c1] = True
        d["heuristic_iou"] = round(float((A & B).sum() / (A | B).sum()), 3)
    d["flag"] = "z-change-inside" if d["fill"] < 0.99 else "heuristic-window-wrong" if d["heuristic_iou"] != "" and d["heuristic_iou"] < 0.90 else "ok"
    return d

def main():
    out, rows = sys.argv[2], []
    for folder in sys.argv[3:]:
        for f in sorted(Path(folder).rglob("*-Topo.nc")):
            try:
                s = load_scan(f)
                if s.topo is None: continue
                d = qc(s)
            except Exception as ex:
                rows.append(dict(folder=Path(folder).name, scan=f.name, flag=f"unreadable: {type(ex).__name__}")); continue
            d.update(folder=Path(folder).name, scan=f.name.replace("-M-Xp-Topo.nc", ""), z_setpoint=s.meta.get("z_setpoint")); rows.append(d)
    keys = ["folder", "scan", "z_setpoint", "flag", "at_height", "box", "fill", "heuristic_iou", "setpoint_offset_A"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
    by = {}
    for r in rows: by.setdefault(r["folder"], []).append(r["flag"])
    for k, v in by.items(): print(f"{k:16s} frames {len(v):3d}  ok {v.count('ok'):3d}  heuristic-window-wrong {v.count('heuristic-window-wrong'):3d}  z-change-inside {v.count('z-change-inside'):3d}  unreadable {sum(x.startswith('unreadable') for x in v)}")
    print(f"{len(rows)} frames -> {out}")

if __name__ == "__main__":
    main()
