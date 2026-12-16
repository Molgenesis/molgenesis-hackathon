"""Field 02. Use frozen AFM poses. Test current repeatability after adjusting for contrast."""
from resolve3d import x,y,dist,scans,labels,groups,names,graphs,manifest,dump,Path,np,outside
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image,ImageDraw
from rank import disk
import csv
rows=[r for r in csv.DictReader(open('height_scans.csv')) if r['grid']=='expanded' and r['position']=='0']
assert len(rows)==150
audit=[]
maps={}
for file in scans:
    q=np.load(file)
    assert str(q['unit'])=='nA'
    v=q['valid']
    z=q['Z_A']
    valid=v&(abs(z-np.median(z[v]))<=.02)
    audit.append(dict(scan=file.stem,valid=v.mean(),strict=valid.mean(),median_Z_A=np.median(z[v]),
                      Z_span_valid_A=np.ptp(z[v]),pA_05=np.percentile(q['current'][v]*1000,5),
                      pA_95=np.percentile(q['current'][v]*1000,95)))
    maps[file.stem]=q,valid
dump('quality.csv',audit)
def extract(r):
    q,v=maps[r['scan']]
    a=np.deg2rad(float(r['angle']))
    cy,cx=q['center_yx']
    pitch=float(q['pitch'])
    coords=[cy+(y*np.cos(a)+x*np.sin(a)+float(r['dy']))/pitch,
            cx+(x*np.cos(a)-y*np.sin(a)+float(r['dx']))/pitch]
    def get(t):return map_coordinates(t.astype(float),coords,order=1,mode='constant')
    m=get(v)>.99
    def smooth(t):
        def blur(b):return gaussian_filter(b,.45/pitch)
        return get(blur(np.where(v,t,0))/np.maximum(blur(v.astype(float)),1e-10))
    f=smooth(q['Hz'])
    i=smooth(q['current']*1000)
    train=outside&m
    def standard(b):return (b-b[train].mean())/b[train].std()
    u=standard(f)
    radius=(x*x+y*y)/81
    X=np.column_stack([np.ones(len(x)),u,u*u,radius,radius**2])
    residual=i-X@np.linalg.lstsq(X[train],i[train],rcond=None)[0]
    Y=np.column_stack([X,x,y])
    flat=i-Y@np.linalg.lstsq(Y[train],i[train],rcond=None)[0]
    return np.array([u,standard(i),standard(residual),standard(flat)]),m,residual
def pearson(a,b):
    if len(a)<15 or min(a.std(),b.std())==0:return np.nan
    return np.corrcoef(a,b)[0,1]
def render(stack,mask):
    canvas=Image.new('RGB',(960,320),'white')
    for j,ch in enumerate(stack[:3]):
        im=np.full((31,31,3),245,dtype=np.uint8)
        t=np.clip(ch[:,None]/3,-1,1)
        color=250-abs(t)*np.where(t>0,[18,157,200],[215,142,58])
        im[disk]=np.where(mask[:,None],color,245)
        pic=Image.fromarray(im).resize((310,310),Image.Resampling.BILINEAR)
        draw=ImageDraw.Draw(pic)
        for s in range(4):
            h=np.argmin(dist[s])
            cx,cy=155+x[h]*10/.6,155+y[h]*10/.6
            draw.ellipse((cx-43,cy-43,cx+43,cy+43),outline='#08342f',width=2)
            draw.text((cx-4,cy-60),str(s),fill='black')
        canvas.paste(pic,(320*j,0))
    return canvas
results=[]
splits=[]
for setting in range(15):
    block=sorted([r for r in rows if int(r['setting'])==setting],key=lambda r:r['scan'])
    stack,valid,resid=map(np.array,zip(*(extract(r) for r in block)))
    common=valid.all(0)
    if setting==14:
        render(stack.mean(0),common).save('contrast.png')
        np.savez_compressed('aligned.npz',standardized=stack,valid=valid,current_residual_pA=resid,x=x,y=y,scans=[r['scan'] for r in block])
    for s in range(4):
        m=common&(dist[s]<=2.6)
        assert m.sum()>=15
        early=stack[:5].mean(0)
        late=stack[5:].mean(0)
        splits.append(dict(setting=setting,site=s,pixels=m.sum(),**{k:pearson(a[m],b[m]) for k,a,b in zip(['df','current','residual','plane'],early,late)}))
        for j,r in enumerate(block):
            other=(stack.sum(0)-stack[j])/9
            results.append(dict(setting=setting,site=s,scan=r['scan'],residual_pA=resid[j,m].mean(),
                 **{k:pearson(a[m],b[m]) for k,a,b in zip(['df','current','residual','plane'],stack[j],other)}))
dump('repeatability.csv',results)
dump('split.csv',splits)
chem=[]
for label,ids in zip(labels,groups):
    g=graphs[manifest[ids[0]]['key']]
    assert set(g['elements'])<=set('CHNO')
    score=np.array([np.mean([float(r[names[i]]) for i in ids]) for r in rows])
    keep=np.array([r['endpoint']=='0' for r in rows])
    chem.append(dict(group=label,formula=g['formula'],smiles=g['smiles'],all_fits=score.mean(),
                     interior=score[keep].mean(),early=score.reshape(15,10)[:,:5].mean(),late=score.reshape(15,10)[:,5:].mean()))
dump('chemistry.csv',chem)
for s in range(4):
    p=[r for r in splits if r['site']==s]
    print(s,p[-1],np.percentile([r['residual'] for r in p],[0,50,100]),np.median([r['residual'] for r in results if r['site']==s and r['setting']==14]))
assert len(chem)==6 and len(splits)==60 and len(results)==600
assert all(np.isfinite(r[k]) for r in results+splits for k in ['df','current','residual','plane'])
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Field 02 | Multimodal evidence</title>
<style>body{max-width:960px;margin:5vh auto;padding:18px;font:17px/1.5 system-ui;color:#172e42}
table{width:100%;border-collapse:collapse;font:15px system-ui;font-variant-numeric:tabular-nums}td,th{padding:10px;text-align:left;border-bottom:1px solid #dfe7ec}
h2,a,small{color:#006e65}div{overflow:auto}section{padding:18px;background:#eff5f8}img{width:100%}header{display:grid;grid-template-columns:repeat(3,1fr);text-align:center}</style>
<small>MOLGENESIS / METEORITE 02 / TEN SCANS</small>
<h1>Does the current map support a side group?</h1>
<section>Site 0 remains unresolved. Sites 2 and 3 show repeatable current structure even though their AFM fits favor bare pentacene. Repeated contrast alone cannot identify an element.</section>
<h2>01 &nbsp; Registered scan averages</h2>
<header><b>Δf</b><b>Signed current</b><b>Adjusted current</b></header>
<img src="contrast.png" alt="Aligned maps showing four numbered test regions">
<small>18 Å disks at reference setting 14. Blue is low, orange high. Scale ±3 standard deviations per scan before averaging. Gray outside shared coverage. Circles indicate alternative locations of the same site.</small>
<h2>02 &nbsp; Does the pattern persist across heights?</h2>
<p>Local Pearson correlations compare mean images for scans 648–654 and 656–661. The two sets differ in recorded Z and acquisition order. Adjusted current removes fitted Δf and radial trends. The last column also removes a plane.</p>
<div><table><tr><th>Site<th>Δf<th>Current<th>Adjusted<th>Adjusted range across 15 settings<th>With plane</tr>"""
for s in range(4):
    p=[r for r in splits if r['site']==s]
    r=p[-1]
    v=[a['residual'] for a in p]
    html+=f"<tr><td>{s}<td>{r['df']:.3f}<td>{r['current']:.3f}<td>{r['residual']:.3f}<td>{min(v):.3f} to {max(v):.3f}<td>{r['plane']:.3f}"
html+='''</table></div><h2>03 &nbsp; Site 0 chemistry</h2>
<p>AFM correlation averaged over probe settings and geometries. Interior excludes height endpoints. NH₂ leads in the first five scans and H in the last five. The measured current has no calibrated group-specific prediction, so it receives no chemical ranking weight.</p>
<div><table><tr><th>Group<th>Formula<th>All fits<th>Interior<th>First five<th>Last five'''
for r in sorted(chem,key=lambda a:-a['all_fits']):
    html+=f"<tr><td>{r['group']}<td>{r['formula']}"+''.join(f'<td>{r[k]:.4f}' for k in ['all_fits','interior','early','late'])
html+='''</table></div><p><a href="https://doi.org/10.3847/PSJ/ae9a8d">Frye-Jones et al. (2026)</a> report bulk formula diversity including nitrogen and oxygen species. All six candidates fit the broad elemental bounds. No individual mass spectrum links a formula to this image.</p>
<h2>04 &nbsp; Measurement quality</h2><p>Recorded Z is an instrument coordinate. The strict mask retains the original valid pixels within 0.02 Å of their median Z. Current percentiles use valid pixels before smoothing.</p>
<div><table><tr><th>Scan<th>Z (Å)<th>Strict coverage<th>5th percentile (pA)<th>95th percentile (pA)'''
for r in audit:
    html+=f"<tr><td>{r['scan']}<td>{r['median_Z_A']:.3f}<td>{r['strict']:.3%}<td>{r['pA_05']:.2f}<td>{r['pA_95']:.2f}"
html+='''</table></div><p><a href="MULTI.md">Methods</a> · <a href="split.csv">All settings</a> · <a href="repeatability.csv">Per scan</a> · <a href="chemistry.csv">Structures</a> · <a href="quality.csv">Quality</a> · <a href="height.html">Height analysis</a></p>'''
Path('multi.html').write_text(html,encoding='utf8')
