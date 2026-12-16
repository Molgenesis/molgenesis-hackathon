from pathlib import Path
import csv,json
def write(result,table,manifest,graphs):
    with open('scan3d.csv') as f: rows=list(csv.DictReader(f))
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Resolve3D • Meteorite 02</title><style>
body{max-width:960px;margin:4vh auto;padding:18px;color:#172e42;font:17px/1.5 system-ui}
small,a,h2{color:#006e65}h1{font-size:clamp(30px,5vw,52px);line-height:1.1}
table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:left;border-bottom:1px solid #dfe7ec}
div{overflow:auto}section{padding:16px;background:#eff5f8}img,canvas{width:100%}
select,button{font:inherit;padding:5px}strong{color:#006e65}summary{cursor:pointer}canvas{touch-action:none;cursor:grab}</style>
<small>MOLGENESIS / RESOLVE3D &nbsp; • &nbsp; METEORITE 02</small>
<h1>Can we distinguish OH from H?</h1>
<section>At position 0 the preferred group changes with probe charge and torsion. The data leave the substitution unresolved. Pentacene is assumed throughout this test.</section>
<h2>01 &nbsp; Inspect the candidate</h2>
<select id="pick" aria-label="Geometry"></select> &nbsp; <a id="mol">Save 3D MOL</a>
<canvas id="scene" width="960" height="350"></canvas>
<small>Drag to rotate. Carbon is navy, hydrogen gray, oxygen red and nitrogen blue. The number after the group gives the torsion offset in degrees.</small>
<p>Scan 648 · 60 pm · 0.50 N/m · neutral probe · position 0</p>
<center style="display:grid;grid-template-columns:repeat(3,1fr)"> <span>Measured Δf</span><span>Simulated Δf</span><span>Residual</span></center>
<img id="strip" alt="Experimental, simulated and residual maps">
<small>18 Å diameter. Each map is standardized on the fitting region. Red indicates positive measured minus simulated contrast, blue negative. Display clipped at ±3 standardized units. Green marks the local test region.</small>
<h2>02 &nbsp; Local correlations</h2>
<p>Compare the original geometry to the mean over torsion offsets. Gain is relative to H. The interval spans the middle 95% of 5,000 paired scan resamples. Wins count probe settings out of 15.</p>"""
    for s in range(4):
        html+=f'<details {"open" if not s else ""}><summary>Position {s}</summary><div><table><tr><th>Group<th>Original<th>Mean<th>Gain<th>Resampling interval<th>Wins'
        for r in result[6*s:6*s+6]:
            orig=[float(a[r['group']+'_0']) for a in rows if int(a['position'])==s]
            html+=f"<tr><td>{r['group']}<td>{sum(orig)/len(orig):.4f}<td>{r['mean']:.4f}<td>{r['gain']:+.4f}<td>{r['low']:+.4f} to {r['high']:+.4f}<td>{r['wins']}"
        html+='</table></div></details>'
    html+='<h2>03 &nbsp; Probe sensitivity at position 0</h2><table><tr><th>N/m<th>Charge (e)<th>pm<th>OH − H<th>Leader'
    for r in table[::4]:
        html+=f"<tr><td>{r['k']}<td>{r['q']}<td>{r['pm']}<td>{r['OH']-r['H']:+.4f}<td>{r['leader']}"
    html+='''</table><h2>04 &nbsp; Limits</h2>
<p>131 of 150 scan and probe fits chose an endpoint of the height grid. The bare-core alignment may favor H. Scans are correlated and the candidate family was selected on these images. Resampling measures sensitivity only. Equal weighting includes strained geometries, especially for Et. The point charges are hypothetical. See the <a href="README.md">methods</a>.</p>
<a href="scan3d.csv">Per scan</a> · <a href="settings3d.csv">Settings</a> · <a href="summary3d.csv">Summary</a> · <a href="core.html">Core report</a>
<script>const data='''+json.dumps([dict(g,elements=graphs[g['key']]['elements'],bonds=graphs[g['key']]['bonds']) for g in manifest])+'''
const c=document.querySelector('#scene'),ctx=c.getContext('2d'),sel=document.querySelector('#pick');
data.forEach(g=>sel.add(new Option(g.name,g.name)));sel.selectedIndex=1;
let a=.35,b=.12;
function draw(){
 const g=data[sel.selectedIndex],cos=Math.cos,sin=Math.sin;
 const p=g.coords.map(([x,y,z])=>{let v=y*cos(a)-z*sin(a),w=y*sin(a)+z*cos(a);return [480+48*(x*cos(b)+w*sin(b)),175+48*v,w*cos(b)-x*sin(b)]});
 ctx.clearRect(0,0,960,350);ctx.strokeStyle='#8296aa';ctx.lineWidth=5;
 for(let [i,j] of g.bonds){ctx.beginPath();ctx.moveTo(...p[i]);ctx.lineTo(...p[j]);ctx.stroke()}
 p.map((v,i)=>[...v,i]).sort((l,r)=>l[2]-r[2]).forEach(([x,y,z,i])=>{let e=g.elements[i];ctx.fillStyle=({C:'#193451',H:'#b7c8d1',O:'#dd442f',N:'#3473ff'})[e];ctx.beginPath();ctx.arc(x,y,e=='H'?8:15,0,7);ctx.fill()})
}
sel.onchange=()=>{let s='probes/'+sel.value;document.querySelector('#strip').src=s+'.png';document.querySelector('#mol').href=s+'.mol';draw()};
c.onpointerdown=e=>c.setPointerCapture(e.pointerId);
c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){a+=e.movementY*.01;b+=e.movementX*.01;draw()}};
sel.onchange()</script>'''
    Path('field02.html').write_text(html,encoding='utf8')
