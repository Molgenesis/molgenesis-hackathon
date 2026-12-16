"""Resolve V2. Run next to rank.py. No PPAFM or compilation required."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['VECLIB_MAXIMUM_THREADS']='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import numpy as np,csv,json
from scipy.ndimage import gaussian_filter as gf
import rank as r
O=Path('benchmark')
O.mkdir(exist_ok=True)
def ncc(t,f,m):
    # f is zero on missing pixels and centered and normalized on measured pixels
    m=m.astype('f')
    norm=(t*t)@m.T-(t@m.T)**2/np.maximum(m.sum(1),1)
    return np.clip((t@f.T)/np.sqrt(np.maximum(norm,1e-10)),-1,1)
def center(v,m):
    a=np.where(m,v,0)
    a=np.where(m,a-a.sum(1,keepdims=True)/np.maximum(m.sum(1,keepdims=True),1),0)
    return (a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)).astype('f')
def templates(graphs):
    a=np.concatenate([np.load(r.L/(g['id']+'.npy'))[1] for g in graphs])
    def sample(b):return r.unit(np.stack([r.sample(v,[27.5+r.y/.4,27.5+r.x/.4]) for v in b]))
    b=gf(a,(0,.27/.4,.27/.4))
    return sample(b),sample(b-gf(b,(0,1.15/.4,1.15/.4)))
def evaluate(q,t,h):
    f,i,m=r.views(q)
    d=q['pitch']
    a=q['Hz'];valid=q['valid']
    l,u=np.percentile(a[valid],[.2,99.8])
    smooth=gf(np.where(valid,np.clip(a,l,u),0),1.15/d)/np.maximum(gf(valid.astype(float),1.15/d),1e-8)
    detail=r.views(dict(q,Hz=a-smooth))[0]
    broad=ncc(t,f,m)
    fine=ncc(h,detail,m)
    proxy=ncc(r.unit(abs(t)),i,m)
    score=.60*broad+.35*fine+.05*proxy
    score[:,m.mean(1)<.70]=-2
    table=score.reshape(-1,5,36,25).transpose(0,2,1,3).reshape(-1,36,125)
    return table.max(2),table.argmax(2)
def main():
    graphs=json.loads((r.O/'catalog.json').read_text())
    t,h=templates(graphs)
    ids=[g['id'] for g in graphs]
    rows=[];summary=[];fit=[]
    base={(v['field'],v['candidate']):int(v['rank']) for v in csv.DictReader(open(r.O/'ranking.csv'))}
    for group in ['PTCDA','H2Pc']+[g for g in r.targets if g not in ('PTCDA','H2Pc')]:
        files=sorted(Path('maps').glob(group+'_*.npz'))
        arr=[]
        for p in files:
            with np.load(p) as q:arr.append(evaluate(q,t,h))
        s,k=map(np.stack,zip(*arr))
        assert np.isfinite(s).all()
        avg=s.mean(0)
        ang=avg.argmax(1);score=avg.max(1)
        order=np.argsort(-score)
        lead=order[0]
        truth=group+'_ref'
        ref=ids.index(truth) if truth in ids else None
        rank=int(np.where(order==ref)[0][0])+1 if ref is not None else ''
        print(group,ids[lead],rank or 'unknown',flush=True)
        rng=np.random.default_rng(42)
        counts=rng.multinomial(len(files),np.full(len(files),1/len(files)),size=500)
        win=np.argmax((counts@s.reshape(len(files),-1)).reshape(500,len(ids),36).max(2),axis=1)
        for pos,j in enumerate(order,1):
            rows.append(dict(field=group,candidate=ids[j],rank=pos,old_rank=base[group,ids[j]],score=score[j],angle=10*ang[j],resample_win=np.mean(win==j) if len(files)>1 else ''))
            for z,p in enumerate(files):
                layer,offset=divmod(k[z,j,ang[j]],25)
                angle,dy,dx=r.poses[25*ang[j]+offset]
                fit.append(dict(field=group,scan=p.stem.split('_')[1],candidate=ids[j],angle=angle,dy_A=dy,dx_A=dx,index=layer,score=s[z,j,ang[j]]))
        summary.append(dict(field=group,frames=len(files),leader=ids[lead],runner_up=ids[order[1]],gap=score[lead]-score[order[1]],known=truth if ref is not None else '',old_ref=base[group,truth] if ref is not None else '',new_ref=rank))
    r.dump(O/'ranking.csv',rows);r.dump(O/'summary.csv',summary);r.dump(O/'fits.csv',fit)
if __name__=='__main__':main()
