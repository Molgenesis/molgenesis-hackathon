"""Valency MCP Bond: second literature pass, on the topics the first pass (amit/valency-bond, 39 calls) did NOT search.

Focus: WHY side groups are hard in CO-tip HR-AFM and WHAT to do about it.
    export VALENCY_TOKEN=...      (Valency Hub > Access tokens; never commit it)
    python valency_sidegroups.py [OUT_DIR]

Writes OUT_DIR/sidegroup_literature.md, .json (titles, ids, years, links only - no abstracts, per Valency terms)
and OUT_DIR/sidegroup_calls.json (every call, for the "best use of Valency" log).
Uses the client in scripts/valency_literature.py from branch amit/valency-bond: check that file out, or point
VALENCY_CLIENT_DIR at the folder that contains it.
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ.get("VALENCY_CLIENT_DIR", str(Path(__file__).resolve().parents[2] / "scripts")))   # scripts/valency_literature.py lives on branch amit/valency-bond
from valency_literature import Bond, papers, table

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "valency_out"); OUT.mkdir(parents=True, exist_ok=True)

# topic -> (why we ask, [semantic queries]).  Each topic maps to one open problem in docs/STATUS_AND_NEXT_STEPS.md
TOPICS = {
 "P1 side-group contrast physics": ("What does a CH3 / CH2 / OH / NH2 / COOH / C=O look like under a CO tip, and at which height?", [
    "atomic force microscopy CO tip contrast of methyl and aliphatic groups on polycyclic aromatic hydrocarbons",
    "distinguishing hydroxyl amine and carboxyl functional groups in high-resolution non-contact AFM images",
    "carbonyl versus ether oxygen contrast in CO-tip AFM images of aromatic molecules",
    "heteroatom discrimination nitrogen oxygen in aromatic molecules by AFM frequency shift contrast"]),
 "P2 height-dependent fingerprints": ("Can delta-f(z) curves / 3D force maps identify a group when one image cannot?", [
    "three-dimensional force spectroscopy frequency shift versus distance curves chemical identification of functional groups on a single molecule",
    "tip height dependent contrast inversion non-planar molecule atomic force microscopy",
    "Kelvin probe force microscopy local contact potential difference polar functional group single molecule",
    "van der Waals radius or atom identification from short-range force minimum AFM"]),
 "P3 non-planar molecules and adsorption geometry": ("Relaxation did not obviously help - what do others do for 3D geometry?", [
    "imaging non-planar molecules with atomic force microscopy variable tip height or multi-height slices",
    "adsorption geometry tilt of substituents on Au(111) Cu(111) determined by AFM and density functional theory",
    "machine learning interatomic potential for organic molecules adsorbed on metal surfaces for AFM simulation",
    "Bayesian optimization adsorption structure search compared with AFM images"]),
 "P4 simulation to experiment gap": ("Why real images score r 0.6-0.9 when simulated ones score 0.9+", [
    "probe particle model versus full density based model accuracy for functional groups electrostatics",
    "CO tip tilt asymmetry and lateral stiffness fitting to experimental AFM images",
    "domain adaptation or style transfer from simulated to experimental scanning probe microscopy images",
    "inverse fitting of tip parameters to experimental AFM images of known molecules"]),
 "P5 image to structure models": ("Is there a model that reads substituents directly?", [
    "machine learning molecular structure prediction from atomic force microscopy images functional groups",
    "graph neural network or transformer predicting molecular graph from AFM image stack",
    "chemical formula or mass spectrometry constraint combined with AFM image for molecule identification"]),
 "P6 complex mixtures by AFM": ("How did Gross / Schuler / Kaiser assign side groups in asphaltenes, soot, Murchison, Titan haze?", [
    "atomic force microscopy structure elucidation of asphaltenes alkyl side chains",
    "single molecule AFM meteorite insoluble or soluble organic matter polycyclic aromatic hydrocarbons side groups",
    "aliphatic moieties identification in hydrocarbon mixtures by AFM with model compounds"]),
 "P7 complementary channels": ("We record tunnelling current too - does STM / orbital imaging discriminate substituents?", [
    "scanning tunneling microscopy orbital imaging substituent effect combined with AFM structure determination",
    "tip-enhanced Raman or inelastic tunneling spectroscopy functional group identification single molecule"]),
}
SEEDS = {  # known anchor papers: expand forwards with get_citing_papers / sideways with find_similar_papers
    "Schuler 2017 aliphatic moieties (Chem Sci)": "10.1039/C6SC04698C",
    "Zahl & Zhang 2019 heteroatom guide (Energy Fuels)": "10.1021/acs.energyfuels.9b00165",
    "Alldritt 2020 automated structure discovery (Sci Adv)": "10.1126/sciadv.aay6913",
    "Kaiser 2022 Murchison AFM (MAPS)": "10.1111/maps.13784",
}

bond = Bond(); tools = bond.tools(); log = []; out = {}
def call(name, **kw):
    t = time.time()
    try: r = bond.call(name, **kw); ok = True
    except Exception as e: r = {"error": str(e)[:200]}; ok = False
    log.append(dict(tool=name, args=kw, ok=ok, seconds=round(time.time() - t, 1), n=len(papers(r)))); return r

md = ["# Side-group literature through Valency MCP Bond", "", f"Run {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Titles and identifiers only; a hit is a lead, not a verified citation.", ""]
for topic, (why, qs) in TOPICS.items():
    seen, rows = set(), []
    for q in qs:
        for lim, start in ((12, None), (8, "2024")):                    # classics, then recent
            kw = dict(query=q, limit=lim); kw.update(start_date=start) if start else None
            for pp in papers(call("semantic_search_papers", **kw)):
                key = pp.get("doi") or pp.get("id") or pp["title"]
                if key not in seen: seen.add(key); pp["query"] = q; rows.append(pp)
    out[topic] = dict(why=why, queries=qs, papers=rows)
    md += [f"## {topic}", "", f"*{why}* ({len(rows)} distinct hits from {len(qs)} queries)", "", table(rows[:25], ["title", "year", "doi", "id", "url"]), ""]
md += ["## Forward and sideways from anchor papers", ""]
for label, pid in SEEDS.items():
    for tool, kw in (("get_citing_papers", dict(paper_id=pid, limit=15, sort_by="year")), ("find_similar_papers", dict(paper_id=pid, limit=10, start_date="2023"))):
        if tool in tools:
            rows = papers(call(tool, **kw)); out[f"{label} / {tool}"] = rows
            md += [f"### {label}: {tool} ({len(rows)})", "", table(rows[:15], ["title", "year", "doi", "id", "url"]) if rows else "No hits.", ""]
if "get_keyword_trends" in tools:                                         # how much literature exists per group x AFM
    md += ["## How often is each side group discussed together with AFM (abstract co-mentions per year, summed)", "", "| group | papers |", "|---|---|"]
    for g in ["methyl", "ethyl", "hydroxyl", "amine", "carboxylic acid", "aldehyde", "methoxy", "carbonyl"]:
        r = call("get_keyword_trends", query=f"{g} atomic force microscopy CO tip", granularity="year")
        md.append(f"| {g} | {sum(p.get('paper_count', 0) for p in r.get('periods', []))} |")
(OUT / "sidegroup_literature.md").write_text("\n".join(md), encoding="utf-8")
(OUT / "sidegroup_literature.json").write_text(json.dumps(out, indent=1))
(OUT / "sidegroup_calls.json").write_text(json.dumps(log, indent=1))
print("wrote", OUT / "sidegroup_literature.md", "|", len(log), "calls,", sum(l["ok"] for l in log), "answered")
