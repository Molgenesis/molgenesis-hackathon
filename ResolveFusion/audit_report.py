import csv
from pathlib import Path
import numpy as np

def report():
    data=list(csv.DictReader(open('audit_cases.csv')))
    assert len(data)==384 and len({(a['id'],a['stress']) for a in data})==384
    cal,test=([a for a in data if a['split']==k] for k in ['cal','test'])
    families=lambda rows:set(r['family'] for r in rows)
    assert families(cal).isdisjoint(families(test))
    assert all(r['id']!=r['missing_prediction'] for r in data)
    limit=np.quantile([float(a['missing_margin']) for a in cal],.95,method='higher')
    for r in data:
        r['accept']=int(float(r['margin'])>limit)
        r['missing_accept']=int(float(r['missing_margin'])>limit)
    def line(name,rows):
        accepted=[r for r in rows if r['accept']]
        correct=sum(r['rank']=='1' for r in accepted)
        return dict(group=name,n=len(rows),top1=sum(r['rank']=='1' for r in rows),
                    top5=sum(int(r['rank'])<=5 for r in rows),
                    family=sum(r['family']==r['family_winner'] for r in rows),
                    accepted=len(accepted),correct_accepted=correct,
                    false_accept_missing=sum(r['missing_accept'] for r in rows))
    summary=[line('Calibration',cal),line('Test',test)]
    for k in ['mild','strong']:
        summary.append(line(k,[r for r in test if r['stress']==k]))
    for k in sorted(families(test)):
        summary.append(line(k,[r for r in test if r['family']==k]))
    for name,records in [('audit_summary',summary),('decisions',data)]:
        with open(name+'.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    print(limit,summary[:4])
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>MolGenesis | Retrieval audit</title><style>
body{max-width:980px;margin:6vh auto;padding:18px;font:17px/1.53 system-ui;color:#172e42}
table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}
td,th{padding:10px;text-align:right;border-bottom:1px solid #dfe7ec}th:first-child,td:first-child{text-align:left}
h2,a,small{color:#006e65}div{overflow:auto}section,tr:nth-child(3){padding:20px;background:#def6ef}
h1{font-size:clamp(28px,5vw,46px);line-height:1.12}</style>
<small>MOLGENESIS / SYNTHETIC VALIDATION / 192 GRAPHS</small>
<h1>What happens when the right molecule is missing?</h1>"""
    d=summary[1]
    html+=f"""<section>With the answer in the library, the physics matcher ranked it first in <b>{d['top1']} of {d['n']}</b> test images. The margin rule accepted {d['accepted']} predictions, including {d['accepted']-d['correct_accepted']} errors. Removing the answer led to <b>{d['false_accept_missing']} false accepts</b> in {d['n']} trials.</section>
<h2>How to read the test</h2>
<p>Two distorted images per molecule share a simulator with the library. Nine families set the threshold. Ten other families test it. Their templates remain searchable until the missing-answer trial. Family means and individual graph ranks are separate predictions.</p>
<p>The rule accepts a graph when its lead over the runner-up exceeds {limit:.6f}, the upper empirical 95th percentile of missing-answer margins in calibration. The threshold is specific to these simulations. It does not assign a chemical probability.</p>
<h2>Counts by stress level and test family</h2>
<div><table><tr><th>Subset<th>Images<th>Top 1<th>Top 5<th>Family correct<th>Accepted<th>Correct among accepted<th>Accepted if missing"""
    for r in summary:html+='<tr>'+''.join('<td>'+str(v) for v in r.values())
    html+='''</table></div><p>Rows overlap. Each test image appears once in the test total, once by stress level and once by family. Missing trials remove only the true graph. Close analogues remain.</p>
<h2>Where retrieval fails</h2><p>First ten strong-distortion test errors in library order.</p>
<div><table><tr><th>Truth<th>Prediction<th>Truth rank<th>Decision'''
    for r in [a for a in test if a['stress']=='strong' and a['rank']!='1'][:10]:
        html+=f"<tr><td>{r['id']}<td>{r['prediction']}<td>{r['rank']}<td>{'Accept' if r['accept'] else 'Abstain'}"
    html+='''</table></div>
<h2>Scope</h2><p>This is single-map Δf template retrieval. It does not validate the CNN, experimental current contrast or molecular identities in field 02. Experimental blind validation requires previously unused, independently labeled measurements. Keep all scans of each compound together and lock predictions before opening labels.</p>
<a href="VALIDATION.md">Methods</a> · <a href="decisions.csv">All cases</a> · <a href="audit_summary.csv">Summary</a> · <a href="multi.html">Field 02</a>'''
    Path('validation.html').write_text(html,encoding='utf8')
if __name__=='__main__':report()
