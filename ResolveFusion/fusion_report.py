from fusion_model import OUT,json,Path,STAGES,np
import csv
from html import escape

def read(name):return list(csv.DictReader(open(OUT/(name+'.csv'))))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def dashboard():
    config=json.loads((OUT/'model.json').read_text())
    pick=config['selected']
    results=read('benchmark')
    test=[a for a in results if a['subset']=='test']
    chosen=next(a for a in test if a['stage']==pick)
    n=int(chosen['n'])
    html="""<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>ResolveFusion | MolGenesis</title><style>
*{box-sizing:border-box}body{margin:0;color:#173044;background:#f6f7f5;font:16px/1.55 system-ui}
main{width:min(1080px,94%);margin:38px auto}h1{font-size:clamp(34px,6vw,64px);letter-spacing:-.05em;line-height:1.04;margin:20px 0}
h2{font-size:28px;letter-spacing:-.03em;margin:42px 0 10px}p{max-width:85ch}small,a{color:#036859}header{background:#102e41;color:white;border-radius:20px;padding:4%}header small{color:#76e3c3;letter-spacing:.14em}
section{display:flex;flex-wrap:wrap;gap:14px}article{flex:1;min-width:135px;padding:12px 0}b{font-size:32px;display:block;color:#a6f2de}
.scroll{overflow:auto;background:white;border-radius:12px}table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}
td,th{padding:12px;text-align:right;border-bottom:1px solid #e6eaeb;white-space:nowrap}th{color:#41626f;background:#e6eeed}td:first-child,th:first-child{text-align:left}
select{font:inherit;padding:7px 18px;border:1px solid #548f84;border-radius:6px}aside{background:#fff1d5;padding:16px;border-radius:12px}
#cards{margin-top:16px}figure{padding:12px;border-radius:12px;background:white;flex:1;margin:0;min-width:165px;word-break:break-word}img{width:100%}footer{margin:36px 0}a{font-weight:600}</style><main>
<header><small>MOLGENESIS &nbsp; / &nbsp; RESOLVEFUSION</small>
<h1>What do extra heights buy us?</h1>"""
    html+=f'<p>Calibration selected {pick}. Results below cover {n} synthetic stacks from {n//2} molecules across eight test families.</p><section>'
    for title,key in [('Exact graph','top1'),('In top five','top5'),('Family','family'),('Accepted','accepted')]:
        html+=f"<article><b>{int(chosen[key])/n:.1%}</b>{title} · {chosen[key]}/{n}</article>"
    html+='</section></header><h2>01 &nbsp; Same test stacks, seven methods</h2>'
    html+=table(['Method','Top 1','Top 5','Family','Core + group','Accepted','Correct accepted','False accepts if absent'],
        [[r[key] for key in ['stage','top1','top5','family','joint_group','accepted','correct_accepted','false_accept']] for r in test])
    html+='''<p>Counts share the same denominator. Single uses the middle image. Independent allows each image to rotate separately. Shared locks rotation. Local adds peripheral contrast. Hard learns from confusing alternatives. Adapted adds experimental noise spectra in training. Hierarchy restricts the adapted model to five families.</p>
<aside>All candidates are searchable in the main test. A second trial removes the true graph. Thresholds come from missing-answer trials on separate calibration families. Neither the scores nor the acceptance flags give experimental probabilities.</aside>'''
    cases=read('predictions')
    rng=np.random.default_rng(95283)
    def hits(method):
        vals={}
        for a in cases:
            if a['stage']==method and a['split']=='test':
                vals.setdefault(a['truth'],[]).append(int(a['rank']=='1'))
        return np.array([np.mean(vals[k]) for k in sorted(vals)])
    diff=hits(pick)-hits('Single')
    ci=np.percentile(diff[rng.integers(len(diff),size=(5000,len(diff)))].mean(1),[2.5,97.5])
    html+=f"""<p>Paired change in exact recovery versus Single is {100*diff.mean():+.1f} percentage points. The middle 95% of 5,000 resamples by molecule runs from {100*ci[0]:+.1f} to {100*ci[1]:+.1f} points. This range describes these simulations only.</p>"""
    shift=read('probe_shift')
    html+='<h2>Probe transfer and unseen structures</h2><p>Separate stress test with altered probe charge or stiffness. Five known graphs and three missing positional variants each contribute twelve stacks. The acceptance threshold is unchanged. The same chemical structures recur across settings.</p>'
    shifts=[]
    for stage in STAGES:
        known=[r for r in shift if r['stage']==stage and r['truth']!='outside']
        absent=[r for r in shift if r['stage']==stage and r['truth']=='outside']
        shifts.append([stage,sum(r['truth']==r['prediction'] for r in known),sum(int(r['accept']) for r in known),sum(int(r['accept']) for r in absent)])
    html+=table(['Method','Exact / 60','Accepted / 60','False accepts / 36'],shifts)
    html+="<p><strong>Transfer warning.</strong> Near analogues can win by a wide margin even when the exact positional variant is missing. Do not use the synthetic gate as a chemical identification rule.</p>"
    checks=read('site_test')
    html+='<h2>02 &nbsp; Can we tell side groups apart?</h2><p>Here the core, site and alignment are given. Twelve alternate probe conditions and two trials per group produce 144 synthetic cases. The single map gets '+str(sum(a['truth']==a['single'] for a in checks))+' correct. Three heights get '+str(sum(a['truth']==a['stack'] for a in checks))+' correct. Rows show truth and columns show the three-height prediction.</p>'
    groups=list(dict.fromkeys(r['truth'] for r in checks))
    html+=table(['Group']+groups,[[g]+[sum(a['truth']==g and a['stack']==p for a in checks) for p in groups] for g in groups])
    fields=read('fields')
    ranks=read('ranks')
    html+='<h2>03 &nbsp; Experimental controls</h2><p>Rank of the actual graph on previously inspected scans. Lower is better. The repeat series is the same H₂Pc compound. A dash means the graph fell outside the shortlist.</p>'
    controls=[]
    for field in ['PTCDA','H2Pc','repeat']:
        actual=('H2Pc' if field=='repeat' else field)+'_ref'
        rows=[a for a in ranks if a['field']==field]
        truth=next(a for a in rows if a['candidate']==actual)
        controls.append([field]+[1+sum(bool(a[k]) and float(a[k])>float(truth[k]) for a in rows) if truth[k] else '–' for k in STAGES])
    html+=table(['Reference']+STAGES,controls)
    html+='<h2>04 &nbsp; Inspect an experimental field</h2><p>These are ranked hypotheses. No unknown structure is confirmed. Family pooling and individual graph scoring can give different leaders. The simulation gate is diagnostic only.</p>'
    html+='<label>Field <select id="field">'+''.join(f'<option {"selected" if a["field"]=="02" else ""}>{a["field"]}</option>' for a in fields)+'</select></label><p id="status"></p><section id="cards"></section>'
    html+='<h2>05 &nbsp; Field 02 at position 0</h2><p>Local residuals after fitting the rest of each simulated image. Lower is better. Geometry and probe settings are averaged equally. H and NH₂ are close. Early and late scans prefer different candidates.</p>'
    html+=table(['Group','Mean loss','First five','Last five','Reference setting'],[[a['group']]+[f'{float(a[k]):.4f}' for k in ['loss','early','late','reference']] for a in read('site_field02') if a['site']=='0'])
    html+='<footer><a href="FUSION.md">Methods</a> · <a href="fusion_results/benchmark.csv">Metrics</a> · <a href="fusion_results/ranks.csv">All candidates</a> · <a href="fusion_results/predictions.csv">Test cases</a> · <a href="multi.html">Current and TopoZ</a> · <a href="field02.html">3D viewer</a> · <a href="validation.html">Prior audit</a></footer>'
    data={a['field']:[a,[r for r in ranks if r['field']==a['field']][:5]] for a in fields}
    html+='<script>const data='+json.dumps(data).replace('<','\\u003c')+'''
const sel=document.getElementById("field");
function render(){
 const [s,rows]=data[sel.value];
 document.getElementById("status").textContent=s.scans+" scans · Family "+s.family+" · "+s.experimental_status+" · Simulation gate "+s.simulation_gate;
 const cards=document.getElementById('cards');
 cards.innerHTML='';
 for(const r of rows){
 const fig=document.createElement('figure'),pic=document.createElement('img'),link=document.createElement('a');
 pic.src='library/'+r.candidate+'.png';pic.alt=r.candidate;
 link.href='library/'+r.candidate+'.mol';link.textContent=r.rank+' · '+r.candidate;
 fig.append(pic,link,document.createElement('br'),r.formula+' · '+Number(r.score).toFixed(4));cards.append(fig);
 }}
sel.onchange=render;render()</script></main></html>'''
    Path('fusion.html').write_text(html,encoding='utf8')
if __name__=='__main__':dashboard()
