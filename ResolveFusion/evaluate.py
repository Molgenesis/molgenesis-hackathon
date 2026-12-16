from pathlib import Path
import numpy as np,json,csv,os,html
os.chdir(Path(__file__).resolve().parent)
def save(file,rows):
 with open(file,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rank(a):return (-a).argsort(kind='stable').argsort()+1
def blend(p,a):return -.8*rank(p)-.2*rank(a)
G=json.loads(Path('catalog.json').read_text())
ids=[g['id'] for g in G]
training=json.loads(Path('training.json').read_text())
assert len(ids)==len(set(g['smiles'] for g in G))==192
assert set(ids)==set(training['train'])|set(training['excluded'])
assert set(training['train']).isdisjoint(training['excluded'])
assert all(g['id'] in training['excluded'] for g in G if g['core'] in ['H2Pc','PTCDA','pentacene','pyrene'])
A=np.load('ai.npz');P=np.load('physics.npz')
assert set(A.files)==set(P.files) and len(A.files)==16
rng=np.random.default_rng(2026)
rows=[];summary=[];display=[]
for field in P.files:
 p,a=P[field],A[field]
 assert len(p)==len(a) and np.isfinite(p).all() and np.isfinite(a).all()
 def scores(ix):
  ps=p[ix].mean(0).max(1);ai=a[ix].mean(0)
  return [ps,ai,blend(ps,ai)]
 sc=scores(np.arange(len(p)))
 ranks=np.stack([rank(v) for v in sc])
 wins=np.zeros((3,len(G)))
 if len(p)>1:
  for _ in range(500):
   for j,v in enumerate(scores(rng.integers(len(p),size=len(p)))):
    tied=np.where(np.isclose(v,v.max(),rtol=0,atol=1e-7))[0]
    wins[j,tied]+=1/len(tied)
 truth={'H2Pc':'H2Pc_ref','PTCDA':'PTCDA_ref','repeat':'H2Pc_ref'}.get(field)
 methods=['physics','CNN','hybrid']
 row=dict(field=field,scans=len(p),known=truth or 'unresolved')
 for j,name in enumerate(methods):
  row[name+'_leader']=ids[sc[j].argmax()]
  row[name+'_ref_rank']=int(ranks[j,ids.index(truth)]) if truth else ''
 summary.append(row)
 print(field,*[row[k+'_ref_rank'] if truth else row[k+'_leader'] for k in methods])
 for i in np.argsort(ranks[2]):
  g=G[i]
  d=dict(field=field,id=ids[i],smiles=g['smiles'],formula=g['formula'],core=g['core'],variant=g['group'])
  for j,name in enumerate(methods):
   d[name+'_rank']=ranks[j,i];d[name+'_score']=sc[j][i];d[name+'_win']=round(wins[j,i]/500,4) if len(p)>1 else ''
  rows.append(d)
 display.append(dict(summary=row,top=rows[-len(G):][:8]))
save('rankings.csv',rows);save('comparison.csv',summary)
assert sum(d['scans'] for d in summary)==89
page=Path('view.tpl').read_text().replace('DATA_JSON',json.dumps(display,default=lambda x:x.item()))
Path('index.html').write_text(page)
