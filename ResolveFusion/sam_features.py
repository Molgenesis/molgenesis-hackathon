"""Generate 195-template features in an isolated process without changing ResolveFusion files."""
from pathlib import Path
import os,sys,hashlib
import csv,zipfile,json
from functools import lru_cache
from multiprocessing import Pool
from sam_pilot import index,load
import fusion_data as fd
from fusion_data import np, r, gf
from fusion_model import design

ROOT=Path('sam_extension')
EXTRA=json.loads((ROOT/'extra.json').read_text())
CAT=fd.CAT+EXTRA
IDS=[g['id'] for g in CAT]
FAMILY=np.r_[fd.FAM,[g['core'] for g in EXTRA]]
assert len(set(IDS))==len(CAT)
BASE=fd.bank

@lru_cache(None)
def expanded():
    t0,h0,m0=BASE()
    a=np.concatenate([np.load(ROOT/'library'/(g['id']+'.npy'))[1] for g in EXTRA])
    def sample(b):return r.unit(np.stack([r.sample(v,[27.5+r.y/.4,27.5+r.x/.4]) for v in b]))
    b=gf(a,(0,.27/.4,.27/.4))
    t=sample(b); h=sample(b-gf(b,(0,1.15/.4,1.15/.4)))
    masks=[]
    for g in EXTRA:
        pts=np.array(g['coords'])[:g['side_atoms'],:2]
        masks.append(((pts[:,0,None]-r.x)**2+(pts[:,1,None]-r.y)**2).min(0)<2.6**2)
    return np.vstack([t0,t]),np.vstack([h0,h]),np.vstack([m0,masks])

def extract(qs):
    old=fd.bank,fd.N
    try:
        fd.bank,fd.N=expanded,len(IDS)
        free,aligned,ang=fd.features(qs)
    finally:
        fd.bank,fd.N=old
    # Core physics, peripheral match, z response and margins across heights.
    fixed=aligned[:,:,0]
    detail=aligned[:,:,2]
    side=(aligned[:,:,3]*.6+aligned[:,:,4]*.35)/.95
    n=max(1,len(qs)//3)
    X=design(free,aligned)
    extra=[]
    for v in [free,fixed,detail,side]:
        extra.extend((v[:n].mean(0),v[-n:].mean(0),np.median(v,axis=0),v.std(0)))
    return np.column_stack([X,*extra]),free.mean(0),ang

def task(job):
    archive,prefix,row=job
    with zipfile.ZipFile(archive) as z:
        a,meta,qs=load(z,prefix,row)
    X,base,ang=extract(qs)
    print(row['sample_id'],IDS[base.argmax()],flush=True)
    return X,base,ang
def process(path,out,workers=2):
    prefix,rows=index(path)
    with Pool(workers) as pool:
        result=pool.map(task,[(path,prefix,r) for r in rows],chunksize=1)
    X,base,ang=map(np.stack,zip(*result))
    np.savez_compressed(out,X=X,base=base,angles=ang,ids=IDS,samples=[r['sample_id'] for r in rows],sha=hashlib.sha256(path.read_bytes()).hexdigest())
    return rows
if __name__=='__main__':
    source=Path(sys.argv[1]).resolve()
    rows=process(source,ROOT/'pilot.npz')
    (ROOT/'manifest.json').write_text(json.dumps(rows,indent=2))
