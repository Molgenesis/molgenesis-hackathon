"""Run from an extracted ResolveMulti with wide/ and probes/. No fitting."""
import sys, csv
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from fusion_site import compare,project,manifest,groups,labels,corr,outside,np,names
sim=np.stack([project(g) for g in manifest])
rng=np.random.default_rng(426120)
out=[]
for j,group in enumerate(groups):
 for c in range(3,15):
  for rep in range(2):
   k=group[0] if j==0 else group[1+rep]
   obs=[]
   for height in [2,4,6]:
    x=sim[k,c,height,0].astype(float)
    obs.append(x+rng.normal(size=len(x))*x.std()*.16)
   r=dict(truth=labels[j],condition=c,geometry=names[k],rep=rep)
   for method,setting,indices in [('baseline',1,[0]),('probe_oracle',c,[0]),('opposite',1,[2-rep]),('excluded',1,[0,2-rep]),('bank',1,[0,1,2]),('both',c,[0,1,2])]:
    banks=[]
    for idx in indices:
     bank=sim[[g[idx] if len(g)>1 else g[0] for g in groups],setting,:,0]
     scores=[]
     for x in obs:
      z=corr(x,bank[0],outside).argmax()
      scores.append(compare(x,bank[:,z],np.ones_like(x,bool),0))
     banks.append(np.mean(scores,0))
    r[method]=labels[np.max(banks,0).argmax()]
   out.append(r)
ref=list(csv.DictReader(open('fusion_results/site_test.csv')))
assert len(ref)==len(out)==144
for a,b in zip(ref,out):
 assert all(a[t]==str(b[t]) for t in ('truth','condition','geometry','rep')) and a['stack']==b['baseline']
for g in labels+['all']:
 print(g,[sum(r[t]==r['truth'] for r in out if g in ('all',r['truth'])) for t in list(out[0])[4:]])
with open('site_ablation.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
