"""Six-way fixed-site test and field 02 reranking with the same residual metric."""
from height import project
from resolve3d import (np,Path,views,poses,scans,manifest,groups,names,labels,dist,outside,corr)
from fusion_model import write
import csv

def compare(obs,sim,valid,site):
    # Fit gain and offset on the rest of the molecule. Never fit these on the test site.
    train=valid&outside
    test=valid&(dist[site]<=2.6)
    if train.sum()<60 or test.sum()<15:raise ValueError('Insufficient local coverage')
    y=(obs-obs[train].mean())/max(obs[train].std(),1e-10)
    X=sim-sim[:,train].mean(1,keepdims=True)
    gain=(X[:,train]@y[train])/np.maximum((X[:,train]**2).sum(1),1e-12)
    residual=(X[:,test]*np.maximum(0,gain[:,None])-y[test])
    # Mean smooth absolute loss limits the influence of a corrupted pixel.
    return -np.mean(np.sqrt(residual**2+.05**2),axis=1)

def run_site():
    sim=np.stack([project(g) for g in manifest])
    original=[idx[0] for idx in groups]
    assert all(manifest[i]['delta']==0 for i in original)
    bank=sim[original,1,:,0]   # 60 pm, 0.5 N/m, neutral, original conformers only
    rng=np.random.default_rng(426120)
    rows=[]
    for j,group in enumerate(groups):
        for condition in range(3,15):
            for rep in range(2):
                k=group[0] if j==0 else group[1+rep]
                scores=[]
                for height in [2,4,6]:
                    obs=sim[k,condition,height,0].astype(float)
                    noise=rng.normal(size=len(obs))
                    obs+=noise*obs.std()*.16
                    valid=np.ones_like(obs,bool)
                    z=corr(obs,bank[0],outside).argmax()
                    scores.append(compare(obs,bank[:,z],valid,0))
                row=dict(truth=labels[j],condition=condition,geometry=names[k],rep=rep,
                         single=labels[np.argmax(scores[1])],stack=labels[np.mean(scores,0).argmax()])
                rows.append(row)
    write('site_test.csv',rows)
    print('Registered site benchmark',len(rows),[sum(r[m]==r['truth'] for r in rows) for m in ['single','stack']])
    data={f.stem:views(np.load(f)) for f in scans}
    records=[]
    with open('height_scans.csv') as f:
        for r in csv.DictReader(f):
            if r['grid']!='expanded':continue
            i=int(r['setting']); s=int(r['position'])
            obs,_,valid=data[r['scan']]
            p=np.flatnonzero((poses==[float(r[k]) for k in ['angle','dy','dx']]).all(1)).item()
            z=round(float(r['z_offset_A'])/.4)+2
            scores=compare(obs[p],sim[:,i,z,s],valid[p],s)
            records.append(dict(scan=r['scan'],setting=i,site=s,
                         **{label:scores[ids].mean() for label,ids in zip(labels,groups)}))
    write('site_scans.csv',records)
    summary=[]
    for site in range(4):
        for label in labels:
            arr=np.array([r[label] for r in records if r['site']==site]).reshape(15,10)
            summary.append(dict(site=site,group=label,loss=-arr.mean(),early=-arr[:,:5].mean(),
                                late=-arr[:,5:].mean(),reference=-arr[14].mean()))
    write('site_field02.csv',summary)
if __name__=='__main__':run_site()
