from html import escape
from pathlib import Path
import json,csv

def table(headers,rows):
    return '<div><table><tr>'+''.join('<th>'+escape(str(v)) for v in headers)+''.join('<tr>'+''.join('<td>'+escape(str(v)) for v in row) for row in rows)+'</table></div>'
def render(rows,exp,model):
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>MolGenesis | Sam's pilot</title>
<style>body{margin:4vh auto;max-width:1070px;padding:18px;color:#183346;background:#f6f7f4;font:16px/1.6 system-ui}
div{overflow:auto}h1{font-size:clamp(28px,5vw,47px);letter-spacing:-.03em;line-height:1.1}h2{margin-top:32px}
table{width:100%;border-collapse:collapse;font:15px system-ui;background:white}
td,th{padding:10px;text-align:left;border-bottom:1px solid #dfe7ec;white-space:nowrap}th{background:#e6eeed}
aside{padding:18px;background:#fff0d6}small,a{color:#006e65}article{display:flex;gap:14px;flex-wrap:wrap}
figure{background:white;margin:0;padding:14px;flex:1;min-width:190px}img{width:100%}footer{margin-top:30px}
</style><small>MOLGENESIS / RESOLVEFUSION / PILOT EXTENSION</small>
<h1>Can the model distinguish side groups on the same core?</h1>
<p>20 synthetic stacks · 18 molecular graphs · 195 candidate structures</p>
<aside>Each column counts exact graph matches. The two middle columns supply the true core. The last column uses the core of the strongest physics match. Five reserved molecules form a small diagnostic set, including only two substituted pyrenes.</aside>"""
    summary=[]
    for name in ['reserved','cross-fit']:
        subset=[r for r in rows if r['split']==name]
        summary.append([name,len(subset)]+[sum(r[k]==r['truth'] for r in subset) for k in ['global_physics','conditional_physics','reranked','two_stage']])
    page+=table(['Split','Stacks','Physics','Given core','Given core + learned','Two stages'],summary)
    page+='<p>Development scores exclude every pose of the query graph from its own fit. Rotated or tilted views of a molecule remain correlated. The reserved cores are pentacene, perylene and pyrene. Pilot data had already been inspected before this split.</p>'
    page+='<h2>Three additions to the search library</h2><article>'
    for g in json.loads(Path('sam_extension/extra.json').read_text()):
        p='sam_extension/library/'+g['id']
        page+=f'<figure><img alt="{g["id"]}" src="{p}.png"><a href="{p}.mol">{g["id"]}</a><br>{g["formula"]}</figure>'
    page+='</article><h2>Individual predictions</h2>'
    page+=table(['Sample','Split','Global rank','Given core rank','Learned rank','Two-stage prediction'],
        [[r[k] for k in ('sample','split','global_rank','conditional_physics_rank','reranked_rank','two_stage')] for r in sorted(rows,key=lambda a:a['split'],reverse=True)])
    local=list(csv.DictReader(open('sam_extension/local.csv')))
    page+='<h2>Known-site diagnostic</h2><p>Here the attachment carbon and orientation are supplied from the reference structures. Eight matched naphthalene patches serve as prototypes. This exploratory comparison was designed after viewing the first test results. It cannot infer an unknown attachment position.</p>'
    page+=table(['Sample','Actual group','Nearest group','True group rank'],[[r[k] for k in ['sample','truth','predicted','group_rank']] for r in local])
    page+='<h2>Field 02 assuming a pentacene core</h2><p>Physics remains the default. The learned score failed to improve transfer and is shown only as a diagnostic. None of the learning examples came from pentacene. These are candidate IDs and their ranks within the pentacene family. A group label alone cannot resolve a position.</p>'
    page+=table(['Learned rank','Candidate','Physics rank','Formula'],[[r[k] for k in ('conditional_rank','candidate','conditional_physics_rank','formula')] for r in exp if r['sample']=='02' and r['assumed_core']=='pentacene'])
    page+='<footer><a href="sam_extension/evaluation.csv">Pilot predictions</a> · <a href="sam_extension/experimental.csv">Experimental ranks</a> · <a href="sam_extension/ranker.json">Model</a> · <a href="SAM_EXTENSION.md">Methods</a> · <a href="fusion.html">Original benchmark</a></footer>'
    Path('sam.html').write_text(page,encoding='utf8')
