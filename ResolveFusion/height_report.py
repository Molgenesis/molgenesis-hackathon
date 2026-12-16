from resolve3d import np,Path,groups,labels,names,dump

def report(refs,rows):
    best=max(refs,key=lambda r:r['mean'])
    print('Reference selection',best)
    rng=np.random.default_rng(42)
    boot=rng.integers(10,size=(5000,10))
    summaries=[]
    html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>ResolveHeight • Meteorite 02</title><style>
body{max-width:950px;margin:5vh auto;padding:16px;font:17px/1.5 system-ui;color:#142f48}
table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:left;border-bottom:1px solid #dfe7ec}
h2,a,small{color:#006e65}div{overflow:auto}section,tr.selected{background:#e2f5ef}section{padding:14px}
h1{font-size:clamp(28px,5vw,46px);line-height:1.1}</style>
<small>MOLGENESIS / FIELD 02 / HEIGHT SENSITIVITY</small>
<h1>Does a wider height range change the assignment?</h1>
<p>Ten measured scans × fifteen probe settings. Each fit uses one pentacene core and excludes the four possible attachment regions. Counts below describe fits to repeated data.</p>"""
    for tag in ['original','expanded']:
        subset=[r for r in rows if r['grid']==tag]
        fits=[r for r in subset if r['position']==0]
        z=np.array([r['z_offset_A'] for r in fits])
        count=sum(r['endpoint'] for r in fits)
        print(tag,count,np.unique(z,return_counts=True))
        html+=f'<h2>{tag.title()} grid · {count} of 150 fits at a limit</h2>'
        for v in (range(5) if tag=='original' else range(-2,9)):
            n=int((z==round(.4*v,2)).sum())
            html+=f'<p style="display:grid;grid-template-columns:85px 1fr 40px;margin:2px"><span>{v*.4:+.1f} Å</span><span style="background:#148475;width:{n/1.5}%;height:14px;margin-top:6px"></span>{n}</p>'
        arr=np.array([[r[k] for k in names] for r in subset]).reshape(15,10,4,-1)
        vals=np.stack([arr[...,ids].mean(-1) for ids in groups],-1)
        html+='<p>Position 0 · Mean local Pearson correlation. Gain relative to H includes the middle 95% of paired scan resamples.</p><div><table><tr><th>Setting<th>Group<th>Score<th>Gain<th>Resampling interval'
        for mode,ids in [('All',range(15)),('Reference pick',[best['setting']]),('PTCDA pick',[max(refs,key=lambda r:r['PTCDA'])['setting']]),('H2Pc pick',[max(refs,key=lambda r:r['H2Pc'])['setting']])]:
            for s in range(4):
                means=vals[list(ids),:,s].mean(0)
                for j,label in enumerate(labels):
                    d=means[:,j]-means[:,0]
                    lo,hi=np.percentile(d[boot].mean(1),[2.5,97.5])
                    avg=means[:,j].mean()
                    summaries.append(dict(grid=tag,mode=mode,position=s,group=label,score=avg,gain=d.mean(),low=lo,high=hi))
                    if s==0 and mode in ['All','Reference pick']:
                        html+=f'<tr><td>{mode}<td>{label}<td>{avg:.4f}<td>{d.mean():+.4f}<td>{lo:+.4f} to {hi:+.4f}'
        html+='</table></div>'
    dump('height_summary.csv',summaries)
    html+='<h2>Reference screen</h2><section>Green marks the largest equal-weight mean of PTCDA and H₂Pc correlations. The repeat series was excluded from selection. It measures the same H₂Pc compound. A higher score does not establish the physical tip charge.</section><div><table><tr><th>N/m<th>e<th>pm<th>PTCDA<th>H₂Pc<th>Mean<th>Repeat'
    for r in refs:
        html+=('<tr class=selected>' if r==best else '<tr>')+''.join(f'<td>{r[k]:.4f}' for k in ['k','q','pm','PTCDA','H2Pc','mean','repeat'])
    html+='''</table></div><h2>How to read this test</h2>
<p>Offsets are relative to the original lower simulation limit. Endpoint counts depend on the grid. Even an interior solution cannot establish absolute clearance. The core choice and bare-core alignment may favor H. Equal weighting includes strained geometries. Scan resampling holds the fitted poses fixed and cannot account for shared drift, model error or the prior choice of site.</p>
<a href="height_summary.csv">All positions</a> · <a href="height_scans.csv">Individual fits</a> · <a href="controls.csv">Controls</a> · <a href="field02.html">Earlier 3D viewer</a>'''
    Path('height.html').write_text(html,encoding='utf8')
