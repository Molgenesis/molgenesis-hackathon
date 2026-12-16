"""Reproduce the expanded-height diagnostic from precomputed PPAFM maps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['VECLIB_MAXIMUM_THREADS']='1'
from resolve3d import (np,Path,views,poses,points,base,flips,graphs,manifest,
    names,settings,scans,groups,labels,dist,outside,corr,sample,x,y,dump)
import csv
def fit(data,models,mask,angles=36):
    # Correlation over each pose's own valid pixels, all models at once.
    t=models.reshape(-1,len(x)).astype(float)
    results=[]
    for obs,_,valid in data:
        m=(valid&mask).astype(float)
        n=m.sum(1,keepdims=True)
        a=m*(obs-(obs*m).sum(1,keepdims=True)/np.maximum(n,1))
        var=m@(t*t).T-(m@t.T)**2/np.maximum(n,1)
        den=np.sqrt((a*a).sum(1,keepdims=True)*np.maximum(0,var))
        r=np.where((n>=15)&(den>1e-10),a@t.T/np.maximum(den,1e-10),-np.inf)
        results.append(r.reshape(36,25,15,-1)[:angles].transpose(2,0,1,3))
    scores=np.stack(results,axis=1)
    angle=scores.max((3,4)).mean(1).argmax(1)
    fits=scores[np.arange(15),:,angle].reshape(15,len(data),-1)
    best=fits.max(2)
    assert np.isfinite(best).all()
    offset,h=divmod(fits.argmax(2),models.shape[1])
    return best,angle[:,None]*25+offset,h

def meta(i):
    k,q=settings[i//3]
    return dict(setting=i,k=k,q=q,pm=50+10*(i%3))
def references():
    rows=[meta(i) for i in range(15)]
    for ref,folder,prefix in [('PTCDA','maps','PTCDA'),('H2Pc','maps','H2Pc'),('repeat','repeat_maps','H2Pc')]:
        files=sorted(Path(folder).glob(prefix+'_*.npz'))
        data=[views(np.load(f)) for f in files]
        assert len(data)==dict(PTCDA=1,H2Pc=6,repeat=14)[ref]
        for key in ['PTCDA','H2Pc']:
            layers=np.load('wide/'+key+'.npy').reshape(-1,56,56)
            t=np.array([sample(layer,[27.5+y/.4,27.5+x/.4]) for layer in layers]).reshape(15,11,-1)
            scores,_,h=fit(data,t,True)
            for i,row in enumerate(rows):
                row[ref if key==prefix else ref+'_other']=scores[i].mean()
                if key==prefix:row[ref+'_edges']=int(np.isin(h[i],[0,10]).sum())
    for r in rows:r['mean']=(r['PTCDA']+r['H2Pc'])/2
    dump('controls.csv',rows)
    return rows

def project(g):
    n=graphs[g['key']]['side_atoms']
    xy=np.array(g['coords'])[n:n+22,:2]
    u,_,vt=np.linalg.svd(base.T@xy)
    xx,yy=((points*flips[:,None,:])@u@vt).transpose(2,0,1)
    arr=np.load('wide/'+g['name']+'.npy')
    return np.array([sample(layer,[27.5+yy/.4,27.5+xx/.4]) for layer in arr.reshape(-1,56,56)]).reshape(15,11,4,-1)

def measure():
    data=[views(np.load(f)) for f in scans]
    templates=np.stack([project(g) for g in manifest])
    rows=[]
    for tag,start,end in [('original',2,7),('expanded',0,11)]:
        scores,idx,h=fit(data,templates[0,:,start:end,0],outside,18)
        h+=start
        for i in range(15):
            for j,(obs,_,valid) in enumerate(data):
                p=idx[i,j]
                angle,dy,dx=poses[p]
                for s in range(4):
                    mask=valid[p]&(dist[s]<=2.6)
                    v=corr(obs[p],templates[:,i,h[i,j],s],mask)
                    assert np.isfinite(v).all()
                    rows.append(dict(grid=tag,**meta(i),scan=scans[j].stem,position=s,
                        angle=angle,dy=dy,dx=dx,z_offset_A=round(.4*(int(h[i,j])-2),2),
                        endpoint=int(h[i,j] in (start,end-1)),core=scores[i,j],**dict(zip(names,v))))
    dump('height_scans.csv',rows)
    return rows
if __name__=='__main__':
    refs=references()
    from height_report import report
    report(refs,measure())
