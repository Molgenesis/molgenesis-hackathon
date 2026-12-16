"""Reanalyse cached retrieval and test local contrast on field 02."""
import json, os
from pathlib import Path
import numpy as np
from rank import views, poses, x, y, sample, dump
os.chdir(Path(__file__).resolve().parent)
cat=json.loads(Path('catalog.json').read_text())
graphs={g['id']:g for g in cat+json.loads(Path('extra.json').read_text())}
families={}
for j,g in enumerate(cat):
    c=g['core']
    families.setdefault({'phenanthrene_alt':'phenanthrene','hydroxy_pyrene':'pyrene'}.get(c,c),[]).append(j)
names=list(families)
sets=list(families.values())
def means(scores):
    return np.array([scores[s].mean() for s in sets])

def compare():
    rng=np.random.default_rng(42)
    rows=[]
    p,a=np.load('physics.npz'),np.load('ai.npz')
    picks=np.array([rng.choice(s,10000) for s in sets])
    for field in p.files:
        scores=p[field].astype(float)
        assert scores.shape[1:]==(len(cat),36) and np.isfinite(scores).all()
        def pooled(v):
            return v.mean(0).max(1)
        raw=pooled(scores)
        avg=means(raw)
        cnn=means(a[field].mean(0))
        wins=raw[picks].argmax(0)
        loo=[means(pooled(np.delete(scores,k,0))).argmax() for k in range(len(scores))] if len(scores)>1 else []
        order=avg.argsort()[::-1]
        ref='H2Pc' if field=='repeat' else field
        print(field,names[order[0]],names[np.bincount(wins).argmax()],list(order).index(names.index(ref))+1 if ref in names else '-')
        for rank,i in enumerate(order,1):
            rows.append(dict(field=field,family=names[i],variants=len(sets[i]),rank=rank,
                mean_physics=avg[i],best=cat[sets[i][raw[sets[i]].argmax()]]['id'],
                mean_cnn=cnn[i],balanced_win=np.mean(wins==i),leave_one_out_wins=loo.count(i) if loo else '',scans=len(scores)))
    dump('families.csv',rows)
    return rows

def corr(a,b,m):
    n=m.sum(-1,keepdims=True)
    def center(v):
        return m*(v-(v*m).sum(-1,keepdims=True)/np.maximum(n,1))
    u,v=center(a),center(b)
    den=np.sqrt((u*u).sum(-1)*(v*v).sum(-1))
    return np.where((n[...,0]>=15)&(den>1e-10),(u*v).sum(-1)/np.maximum(den,1e-10),-np.inf)

def local():
    keys=['H','Me_4','OH_4','NH2_4','Et_4','COOH_4']
    base=np.array(graphs['pentacene_H']['coords'])[:22,:2]
    models=[]
    for key in keys:
        g=graphs['pentacene_'+key]
        start=g['side_atoms']
        xy=np.array(g['coords'])[start:start+22,:2]
        u,_,vt=np.linalg.svd(base.T@xy)
        rot=u@vt
        rms=np.sqrt(np.mean(((base@rot-xy)**2).sum(1)))
        assert rms<.2
        print(key,'core RMS Å',round(rms,3))
        models.append(np.load('library/'+g['id']+'.npy'))
        g['rotation']=rot
    scans=sorted(Path('maps').glob('02_*.npz'))
    data=[views(np.load(f)) for f in scans]
    flips=np.array([[1,1],[-1,1],[1,-1],[-1,-1]])
    points=np.column_stack([x,y])
    center=base[4]+[0,1.45]
    distances=np.linalg.norm(points[None,:,:]-flips[:,None,:]*center,axis=2)
    outside=distances.min(0)>2.6
    rows=[]
    for ai,amp in enumerate([50,60,70]):
        def template(i,flip):
            xx,yy=((points*flip)@graphs['pentacene_'+keys[i]]['rotation']).T
            return np.array([sample(layer,[27.5+yy/.4,27.5+xx/.4]) for layer in models[i][ai]])
        bare=template(0,flips[0])
        fits=np.array([np.stack([corr(obs,t,valid&outside) for t in bare],1).reshape(36,125)
                       for obs,_,valid in data])
        angle=fits.max(2).mean(0).argmax()
        assert np.isfinite(fits[:,angle].max(1)).all()
        for side,flip in enumerate(flips):
            sims=np.array([template(i,flip) for i in range(len(keys))])
            for j,(obs,_,valid) in enumerate(data):
                offset,h=divmod(fits[j,angle].argmax(),5)
                idx=25*angle+offset
                mask=valid[idx]&(distances[side]<=2.6)
                scores=corr(obs[idx],sims[:,h],mask)
                assert np.isfinite(scores).all()
                rows.append(dict(scan=scans[j].stem,pm=amp,position=side,angle_deg=angle*10,
                    dy=poses[idx,1],dx=poses[idx,2],height_index=h,pixels=mask.sum(),
                    **dict(zip(keys,scores))))
    dump('local.csv',rows)
    summary=[]
    for pm in [50,60,70]:
        for side in range(4):
            scores=np.array([[r[k] for k in keys] for r in rows if r['pm']==pm and r['position']==side])
            mean=scores.mean(0)
            i=mean.argmax()
            print(pm,side,keys[i],mean.round(3))
            summary.append(dict(pm=pm,position=side,leader=keys[i],scan_wins=int((scores.argmax(1)==i).sum()),**dict(zip(keys,mean))))
    dump('sensitivity.csv',summary)
    return summary

def report(rows,tests):
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>MolGenesis · Core and site tests</title>
<style>body{max-width:980px;margin:5vh auto;padding:20px;font:17px/1.5 system-ui;color:#172e42}
small,a,h2{color:#006e65}h1{font-size:clamp(30px,5vw,52px);line-height:1.1}
table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:left;border-bottom:1px solid #dfe7ec}
div{overflow:auto}b,mark{color:#006e65;background:#def6ef;padding:2px}
section{padding:16px;background:#eff5f8}img{width:32%}</style>
<small>MOLGENESIS &nbsp; / &nbsp; EXPERIMENTAL NC-AFM &nbsp; / &nbsp; 89 MAPS</small>
<h1>Which molecular features survive a closer look?</h1>
<section>Field 02 · Compare the whole-field family ranking with the independent scoring region below. The family and site were selected using the same data. All unknown identities remain open.</section>
<h2>01 &nbsp; Family rankings</h2>
<p>Each of 192 candidates gets its best shared angle after averaging scan scores. We average these scores within each of 19 families. The draw column shows how often the leading family wins when we randomly choose one variant per family 10,000 times. The last column counts wins after dropping each scan in turn.</p>
<div><table><tr><th>Field<th>Leader<th>Mean<th>Runner-up<th>Mean<th>Draw wins<th>Drop one"""
    for r,s in zip(rows[::19],rows[1::19]):
        leave=str(r['leave_one_out_wins'])+'/'+str(r['scans']) if r['scans']>1 else '—'
        html+=f"<tr><td>{r['field']}<td>{r['family']}<td>{r['mean_physics']:.4f}<td>{s['family']}<td>{s['mean_physics']:.4f}<td>{r['balanced_win']:.2%}<td>{leave}"
    html+="""</table></div><p>PTCDA and H₂Pc each have one variant, which can favor them against family averages. Repeat is another H₂Pc series. Two known structures cannot establish general accuracy. Draw wins measure library sensitivity only.</p>
<h2>02 &nbsp; Field 02 · Site 4</h2>
<p>Bare pentacene, methyl and hydroxyl models, in order. Site 4 is a zero-based atom index in the starting graph.</p>"""
    for k in ['H','Me_4','OH_4']:
        html+=f'<a href="library/pentacene_{k}.mol"><img alt="{k}" src="library/pentacene_{k}.png"></a>'
    html+="""<p>Average local Δf Pearson correlation over ten scans. Compare across each row. Highlighting indicates the largest value before rounding. Positions 0–3 reflect the same site across the fitted core axes (original, x reversed, y reversed, both reversed). H means no added group.</p>
<div><table><tr><th>pm<th>Position<th>H<th>Me<th>OH<th>NH₂<th>Et<th>COOH<th>Leader wins</tr>"""
    for row in tests:
        html+=f"<tr><td>{row['pm']}<td>{row['position']}"
        for k,v in list(row.items())[4:]:
            html+='<td>'+ (f'<mark>{v:.4f}</mark>' if k==row['leader'] else f'{v:.4f}')
        html+=f"<td>{row['scan_wins']}/10"
    html+="""</table></div><h2>03 &nbsp; Interpretation limits</h2>
<p>We align projected carbon coordinates by orthogonal least squares. The fitting mask excludes all four disks of radius 2.6 Å centered 1.45 Å outward from the site. At each amplitude, bare pentacene sets one shared angle and a shift and simulated height per scan using the remaining valid Δf pixels. Every alternative inherits that pose. Smoothing can mix neighboring pixels across the mask boundary.</p>
<p>The local test uses a different metric from the global hybrid. A bare-core fit can favor H. Small margins may change with tip chemistry, local distortion, charge, adsorption geometry or conformer choice. The three extra graphs enter only the local comparison. No chemical probabilities are calibrated.</p>
<a href="families.csv">Families</a> · <a href="local.csv">Scan scores</a> · <a href="sensitivity.csv">Site means</a> · <a href="index.html">Original CNN and physics dashboard</a>"""
    Path('core.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    report(compare(),local())
