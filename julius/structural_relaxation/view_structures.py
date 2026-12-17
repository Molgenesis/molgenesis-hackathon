"""Interactive 3D comparison of the mmff / gas / surface geometries of each relaxed structure.

    python view_structures.py                 # every relaxed structure -> outputs/figures/compare_structures.html
    python view_structures.py --ids PTCDA     # only ids containing these strings

Open the HTML in a browser (needs internet once, for 3Dmol.js). For every structure, conformer and
adsorption face it shows:
  * overlay: mmff (grey), gas (blue) and surface (orange), with mmff and gas rigidly superimposed
    onto the surface geometry (Kabsch on heavy atoms, proper rotations only), so only the internal
    geometry differs. The surface frame is kept: z = height above the top metal layer (z = 0).
  * side by side: the three geometries in element colours, cameras linked.
  * optional top-layer metal atoms under the surface geometry (from outputs/full/).
  * a table: heavy-atom RMSD between arms, max atom displacement, out-of-plane deviation from the
    best-fit plane, adsorption height, E_ads, convergence and bond-change flags.
Only numpy is needed (no ASE / RDKit).
"""
import argparse
import json
import shlex
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
REL = OUT / "relaxed"
ARMS = ("mmff", "gas", "surface")


def read_extxyz(path):
    """(symbols, positions, info) of a single-frame extxyz file."""
    lines = path.read_text().splitlines()
    n = int(lines[0])
    info = {}
    for tok in shlex.split(lines[1]):
        if "=" in tok:
            k, v = tok.split("=", 1)
            info[k] = v
    sym, pos = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        sym.append(p[0])
        pos.append([float(x) for x in p[1:4]])
    return sym, np.array(pos), info


def kabsch(mobile, ref, sel):
    """Superimpose mobile onto ref (same atom order) using atoms in sel; proper rotation only."""
    pm, pr = mobile[sel].mean(0), ref[sel].mean(0)
    h = (mobile[sel] - pm).T @ (ref[sel] - pr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (mobile - pm) @ r.T + pr


def planarity(xyz):
    """(rms, max) distance of the atoms from their best-fit plane."""
    c = xyz - xyz.mean(0)
    normal = np.linalg.svd(c)[2][-1]
    dev = np.abs(c @ normal)
    return float(np.sqrt((dev ** 2).mean())), float(dev.max())


def xyz_block(sym, pos, title=""):
    return f"{len(sym)}\n{title}\n" + "\n".join(f"{s} {x:.4f} {y:.4f} {z:.4f}" for s, (x, y, z) in zip(sym, pos))


def metal_patch(name, mol_rel, n_mol):
    """Top two metal layers from outputs/full/<name>.extxyz in the frame of the surface file."""
    p = OUT / "full" / f"{name}.extxyz"
    if not p.exists():
        return None
    sym, pos, _ = read_extxyz(p)
    metal_sym, metal = sym[:-n_mol], pos[:-n_mol]
    shift = (pos[-n_mol:] - mol_rel).mean(0)              # full-system frame -> surface-file frame
    metal = metal - shift
    zs = np.unique(np.round(metal[:, 2], 1))
    keep = metal[:, 2] > (zs[-2] - 0.5 if len(zs) > 1 else -1e9)
    return xyz_block([s for s, k in zip(metal_sym, keep) if k], metal[keep])


def fnum(v, nd=2):
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def collect(ids):
    entries = []
    for p in sorted((REL / "mmff").glob("*.extxyz")) + sorted((REL / "gas").glob("*.extxyz")):
        cname = p.stem
        if any(e["cname"] == cname for e in entries):
            continue
        if ids and not any(i in cname for i in ids):
            continue
        geo = {}
        for arm in ("mmff", "gas"):
            f = REL / arm / f"{cname}.extxyz"
            if f.exists():
                geo[arm] = read_extxyz(f)
        surf = sorted((REL / "surface").glob(f"{cname}__f*.extxyz"))
        for f in surf or [None]:
            face = f.stem.split("__f")[-1] if f else "-"
            g = dict(geo)
            if f:
                g["surface"] = read_extxyz(f)
            entries.append(build(cname, face, g, f.stem if f else None))
    return entries


def build(cname, face, geo, surf_name):
    ref_arm = "surface" if "surface" in geo else ("gas" if "gas" in geo else "mmff")
    sym, ref, info_ref = geo[ref_arm]
    heavy = np.array([s != "H" for s in sym])
    aligned = {}
    for arm, (s, xyz, info) in geo.items():
        if len(s) != len(sym):
            continue
        aligned[arm] = xyz if arm == ref_arm else kabsch(xyz, ref, heavy)
    models, stats = {}, {}
    for arm, xyz in aligned.items():
        info = geo[arm][2]
        rms, mx = planarity(xyz[heavy])
        stats[arm] = {
            "planar_rms": round(rms, 3), "planar_max": round(mx, 3),
            "converged": info.get("converged"), "broken": info.get("bonds_broken"), "formed": info.get("bonds_formed"),
            "e_ads": fnum(info.get("e_ads")), "ads_height": fnum(info.get("ads_height")),
            "min_heavy_metal": fnum(info.get("min_heavy_metal")), "n_chem": info.get("n_chem_contacts"),
            "start": info.get("start"), "seconds": info.get("seconds"),
        }
        models[arm] = xyz_block(sym, xyz, f"{cname} {arm}")
    pairs = {}
    present = [a for a in ARMS if a in aligned]
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            d = np.linalg.norm(aligned[a] - aligned[b], axis=1)
            pairs[f"{a} vs {b}"] = {"rmsd_heavy": round(float(np.sqrt((d[heavy] ** 2).mean())), 3),
                                    "max_disp": round(float(d.max()), 3)}
    metal = metal_patch(surf_name, aligned["surface"], len(sym)) if surf_name and "surface" in aligned else None
    return {"cname": cname, "face": face, "label": f"{cname}" + (f"  face {face}" if face != "-" else ""),
            "set": info_ref.get("set"), "substrate": info_ref.get("substrate"), "smiles": info_ref.get("smiles"),
            "models": models, "stats": stats, "pairs": pairs, "metal": metal}


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relaxed geometry comparison</title>
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.4.0/build/3Dmol-min.js"></script>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#ddddd6;--card:#fff;--mmff:#8a8a85;--gas:#2f6fd0;--surf:#e07b1f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#eceae4;--mut:#a09e97;--line:#33332f;--card:#1f1f1d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px;align-items:center}
h1{font-size:16px;margin:0 12px 0 0}select,button{font:inherit;padding:4px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
select#pick{min-width:280px;max-width:100%}button.on{border-color:var(--fg)}label{display:inline-flex;gap:4px;align-items:center}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px}
main{padding:12px 16px;display:grid;gap:12px}
.views{display:grid;gap:8px}.views.one{grid-template-columns:1fr}.views.three{grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.vw{position:relative;height:62vh;min-height:320px;border:1px solid var(--line);border-radius:8px;background:var(--card);overflow:hidden}
.views.three .vw{height:48vh}.vw span{position:absolute;left:8px;top:6px;z-index:5;font-size:12px;color:var(--mut)}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}td,th{padding:3px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}.meta{color:var(--mut);font-size:12px;word-break:break-all}.tables{display:flex;flex-wrap:wrap;gap:24px}
</style></head><body>
<header><h1>mmff / gas / surface</h1>
<select id="pick"></select>
<button id="bOverlay" class="on">Overlay</button><button id="bSide">Side by side</button>
<button id="bTop">Top view</button><button id="bEdge">Edge view</button>
<label><input type="checkbox" id="cm" checked><span class="sw" style="background:var(--mmff)"></span>mmff</label>
<label><input type="checkbox" id="cg" checked><span class="sw" style="background:var(--gas)"></span>gas</label>
<label><input type="checkbox" id="cs" checked><span class="sw" style="background:var(--surf)"></span>surface</label>
<label><input type="checkbox" id="cmet" checked>metal</label>
<label><input type="checkbox" id="clab">atom labels</label>
</header>
<main><div id="views" class="views one"></div><div class="meta" id="meta"></div><div class="tables" id="tables"></div></main>
<script>
const DATA = __DATA__;
const COL = {mmff:'#8a8a85', gas:'#2f6fd0', surface:'#e07b1f'};
const ARMS = ['mmff','gas','surface'];
let mode = 'overlay', viewers = [], cur = 0;
const pick = document.getElementById('pick');
DATA.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${d.label}  (${d.set}, ${d.substrate})`;pick.appendChild(o);});
const bg = () => getComputedStyle(document.body).backgroundColor;
function on(arm){return document.getElementById({mmff:'cm',gas:'cg',surface:'cs'}[arm]).checked;}
function addMol(v, d, arm, colored){
  const m = v.addModel(d.models[arm], 'xyz');
  const style = colored ? {stick:{radius:0.14, color:COL[arm]}, sphere:{scale:0.18, color:COL[arm]}}
                        : {stick:{radius:0.14}, sphere:{scale:0.22}};
  m.setStyle({}, style);
  if (document.getElementById('clab').checked && arm==='surface' || (document.getElementById('clab').checked && !d.models.surface && arm==='gas'))
    m.atoms.forEach((a,i)=>{ if(a.elem!=='H') v.addLabel(String(i),{position:a,fontSize:10,showBackground:false,fontColor:'#888'}); });
}
function addMetal(v, d){
  if (!d.metal || !document.getElementById('cmet').checked) return;
  const m = v.addModel(d.metal,'xyz'); m.setStyle({}, {sphere:{scale:0.55, opacity:0.35}});
}
function render(){
  const d = DATA[cur]; const box = document.getElementById('views');
  box.innerHTML=''; viewers=[];
  const arms = ARMS.filter(a=>d.models[a]);
  if (mode==='overlay'){
    box.className='views one';
    const el=document.createElement('div');el.className='vw';box.appendChild(el);
    const v=$3Dmol.createViewer(el,{backgroundColor:bg()});
    arms.filter(on).forEach(a=>addMol(v,d,a,true));
    if (d.models.surface && on('surface')) addMetal(v,d);
    viewers.push(v);
  } else {
    box.className='views three';
    arms.filter(on).forEach(a=>{
      const el=document.createElement('div');el.className='vw';el.innerHTML=`<span style="color:${COL[a]}">${a}</span>`;box.appendChild(el);
      const v=$3Dmol.createViewer(el,{backgroundColor:bg()}); addMol(v,d,a,false); if(a==='surface') addMetal(v,d); viewers.push(v);
    });
    viewers.forEach(v=>viewers.forEach(w=>{ if(v!==w) v.linkViewer(w); }));
  }
  viewers.forEach(v=>{v.zoomTo({model:0}); v.render();});
  tables(d);
}
function setView(kind){
  // top: look down -z onto the surface; edge: look along the molecule's long in-plane axis (y), z up
  const q = kind==='top' ? [0,0,0,1] : [-Math.SQRT1_2,0,0,Math.SQRT1_2];
  viewers.forEach(v=>{const cv=v.getView(); cv[4]=q[0];cv[5]=q[1];cv[6]=q[2];cv[7]=q[3]; v.setView(cv); v.render();});
}
const f = x => (x===null||x===undefined) ? '–' : x;
function tables(d){
  document.getElementById('meta').textContent = `${d.cname}  ·  ${d.smiles||''}  ·  mmff and gas superimposed onto ${d.models.surface?'surface':(d.models.gas?'gas':'mmff')} (heavy atoms); surface frame z = height above top metal layer`;
  const arms = ARMS.filter(a=>d.stats[a]);
  let t1 = `<table><tr><th>arm</th><th>out-of-plane rms Å</th><th>max Å</th><th>converged</th><th>bonds broken/formed</th><th>ads height Å</th><th>min heavy–metal Å</th><th>E_ads eV</th><th>chem contacts</th><th>start</th><th>s</th></tr>`;
  arms.forEach(a=>{const s=d.stats[a]; t1+=`<tr><td style="color:${COL[a]}">${a}</td><td>${f(s.planar_rms)}</td><td>${f(s.planar_max)}</td><td>${f(s.converged)}</td><td>${f(s.broken)}/${f(s.formed)}</td><td>${f(s.ads_height)}</td><td>${f(s.min_heavy_metal)}</td><td>${f(s.e_ads)}</td><td>${f(s.n_chem)}</td><td>${f(s.start)}</td><td>${f(s.seconds)}</td></tr>`;});
  t1+='</table>';
  let t2 = `<table><tr><th>pair</th><th>heavy-atom RMSD Å</th><th>max displacement Å</th></tr>`;
  Object.entries(d.pairs).forEach(([k,p])=>{t2+=`<tr><td>${k}</td><td>${p.rmsd_heavy}</td><td>${p.max_disp}</td></tr>`;});
  document.getElementById('tables').innerHTML = t1 + t2 + '</table>';
}
pick.onchange = ()=>{cur=+pick.value; render();};
document.getElementById('bOverlay').onclick=()=>{mode='overlay';bOverlay.classList.add('on');bSide.classList.remove('on');render();};
document.getElementById('bSide').onclick=()=>{mode='side';bSide.classList.add('on');bOverlay.classList.remove('on');render();};
document.getElementById('bTop').onclick=()=>setView('top');
document.getElementById('bEdge').onclick=()=>setView('edge');
['cm','cg','cs','cmet','clab'].forEach(id=>document.getElementById(id).onchange=render);
document.addEventListener('keydown',e=>{ if(e.target.tagName==='SELECT')return;
  if(e.key==='ArrowDown'||e.key==='j'){cur=Math.min(DATA.length-1,cur+1);pick.value=cur;render();}
  if(e.key==='ArrowUp'||e.key==='k'){cur=Math.max(0,cur-1);pick.value=cur;render();}});
if (DATA.length) render(); else document.getElementById('meta').textContent='No relaxed structures found.';
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--out", default=str(OUT / "figures" / "compare_structures.html"))
    args = ap.parse_args()
    entries = collect(args.ids)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", json.dumps(entries)), encoding="utf-8")
    print(f"wrote {out} ({len(entries)} structure/face entries, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
