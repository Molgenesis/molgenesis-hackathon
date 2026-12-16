<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Resolve AI | MolGenesis</title>
<style>body{margin:4vh auto;padding:16px;max-width:1060px;font:16px/1.5 system-ui;color:#183748;background:#f3f6f7}h1{font-size:clamp(28px,5vw,44px);margin:8px 0}small,a{color:#006659}table{border-collapse:collapse;width:100%;margin-bottom:20px}th,td{text-align:left;padding:9px;border-bottom:1px solid #ccdadd}select{font:inherit;padding:8px;border:1px solid #aac6bf;border-radius:6px}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}article{background:white;border-radius:10px;padding:14px;overflow-wrap:anywhere}img{width:100%}aside{background:#ffefd0;padding:14px;margin:12px 0;overflow-wrap:anywhere}</style>
<small>MOLGENESIS / RETRIEVAL BENCHMARK</small><h1>Which candidates survive the comparison?</h1>
<p>192 molecular graphs · 89 experimental images · 2 known compounds. Lower ranks are better. The repeat series uses the same H₂Pc compound.</p>
<table><thead><tr><th>Reference</th><th>Physics</th><th>CNN</th><th>Hybrid</th></tr></thead><tbody id="controls"></tbody></table>
<label>Explore a field <select id="field"></select></label>
<aside id="leaders"></aside><p>Eight leading hybrid hypotheses. Win percentages show stability across resampled scans, not confidence in chemical identity. <a href="rankings.csv">All rankings</a></p>
<div id="cards"></div>
<script>
const data=DATA_JSON, get=id=>document.getElementById(id), f=get('field');
data.forEach(({summary:s},i)=>{
 f.add(new Option(s.field=='repeat'?'H₂Pc repeat':s.known=='unresolved'?'Meteorite-'+s.field:s.field,i));
 if(s.known!='unresolved')get('controls').innerHTML+='<tr><td>'+(i==2?'H₂Pc repeat':s.field)+'</td><td>'+s.physics_ref_rank+'</td><td>'+s.CNN_ref_rank+'</td><td>'+s.hybrid_ref_rank+'</td></tr>'});
function show(){const {summary:s,top}=data[f.selectedIndex];get('leaders').textContent=s.scans+' scans · Physics leads with '+s.physics_leader+' · CNN leads with '+s.CNN_leader+' · '+(s.known=='unresolved'?'Identity unresolved':'Reference '+s.known);
get('cards').innerHTML=top.map(v=>`<article><b>${v.hybrid_rank} · ${v.id}</b><img alt="Candidate" src="library/${v.id}.png">${v.formula} · <a href="library/${v.id}.mol" download>3D MOL</a><p>Physics #${v.physics_rank} · CNN #${v.CNN_rank}<br>${v.hybrid_win===''?'One scan only':(100*v.hybrid_win).toFixed(1)+'% hybrid wins'}</p><code>${v.smiles}</code></article>`).join('')}
f.selectedIndex=5;f.onchange=show;show()
</script>
