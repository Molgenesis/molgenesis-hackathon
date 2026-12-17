"""Offline digest and tabulation checks. Python standard library only."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def require(test, label):
    if not test:
        raise SystemExit("FAILED: " + label)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def count(data, key):
    return sum(int(row[key]) for row in data)

def main():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        sha, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path.is_file() and digest(path) == sha, name)
    print("Verified SHA-256 for", len(lines), "files")
    info = json.loads((ROOT / "run1/run.json").read_text())
    require(info["checkpoint_sha256"] == digest(ROOT/"run1/selected.pt"), "checkpoint")
    data = rows("run1/ranked.csv")
    base = [r for r in data if r["variant"] == "base"]
    controls = [r for r in data if r["variant"] != "base"]
    require(len(set(r["sample_id"] for r in data)) == len(data) == 100, "site IDs")
    require((len(base), sum(r["truth"]==r["first"] for r in base),
             sum(int(r["truth_rank"])<=3 for r in base)) == (80,44,70), "235 base")
    require((len(controls), count(controls,"stable"), sum(r["truth"]==r["first"] for r in controls)) == (20,15,16), "controls")
    for g in rows("run1/groups.csv"):
        subset = [r for r in base if r["truth"]==g["group"]]
        require([len(subset),sum(r["truth"]==r["first"] for r in subset),
                 sum(int(r["truth_rank"])<=3 for r in subset)] ==
                [int(g[k]) for k in ("n","test_correct","test_top3")], g["group"])
    print("Sites | epoch",info["epoch"],"| top 1 44/80 | top 3 70/80 | 15/20 stable controls")
    v4 = rows("evidence/V4/stacks/runs.csv")
    require((len(v4), count(v4,"count"))==(8,42), "V4")
    folder="evidence/ResolveMulti/fusion_results/"
    test = [r for r in rows(folder+"predictions.csv") if r["stage"]=="Independent" and r["split"]=="test"]
    require((len(test),sum(r["rank"]=="1" for r in test),sum(int(r["rank"])<=5 for r in test),
             count(test,"accept"),count(test,"false_accept")) == (162,134,162,30,8), "Fusion")
    require(all(r["rank"]=="1" for r in test if int(r["accept"])), "accepted errors")
    shift = [r for r in rows(folder+"probe_shift.csv") if r["stage"]=="Independent" and r["truth"]=="outside"]
    require((len(shift),count(shift,"accept"))==(36,14), "probe shift")
    fields = [r for r in rows(folder+"fields.csv") if r["experimental_status"]=="unresolved"]
    require((len(fields),count(fields,"scans"))==(13,68), "unresolved fields")
    six=rows(folder+"site_test.csv")
    require([sum(r[k]==r["truth"] for r in six) for k in ("single","stack")]==[79,87], "six groups")
    print("V4 | 42 frames, 8 runs. Fusion | top 1 134/162 | top 5 162/162 | 13 unresolved fields")
    geom=rows("evidence/Geometry/baseline/summary.csv")
    require({r["series"]:round(float(r["delta"]),3) for r in geom if r["pm"]=="60" and r["mode"]=="shared"} ==
            {"primary":0.196,"repeat":0.189}, "H2Pc")
    print("PASS | Saved results only. No inference or external data access.")

if __name__ == "__main__":
    main()
