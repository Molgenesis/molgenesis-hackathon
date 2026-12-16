"""Probe-shift stress set, including real omissions from the 192-graph library."""
from fusion_data import CACHE,N,features,r,np,IDS,Path
from fusion_model import design,scores,STAGES,write,rank
from multiprocessing import Pool

TRUTH={'H_0':'pentacene_H','OH_0':'pentacene_OH_4','Me_0':'pentacene_Me_4',
       'PTCDA':'PTCDA_ref','H2Pc':'H2Pc_ref','NH2_0':'outside','Et_0':'outside','COOH_0':'outside'}
def create(item):
    j,k=item
    name=list(TRUTH)[j]
    f=CACHE/f'shift_{name}_{k}.npz'
    if f.exists():return
    rng=np.random.default_rng(515000+j*73+k)
    sim=np.load('wide/'+name+'.npy').reshape(15,11,56,56)[k]
    theta=rng.uniform(-np.pi,np.pi)
    c,s=np.cos(theta),np.sin(theta)
    qs=[]
    for z in [2,4,6]:
        y,x=(np.indices((64,64))-31.5)*.4
        dx,dy=rng.uniform(-1,1,2)
        y-=dy
        x-=dx
        img=r.sample(sim[z],[27.5+(y*c+x*s)/.4,27.5+(x*c-y*s)/.4])
        img+=rng.normal(size=img.shape)*img.std()*.22
        qs.append(dict(Hz=img,pitch=.4,valid=np.ones_like(img,bool),center_yx=(31.5,31.5)))
    a,b,_=features(qs)
    np.savez_compressed(f,free=a,aligned=b)
def build_shift(workers=2):
    todo=[(j,k) for j in range(len(TRUTH)) for k in range(3,15)]
    with Pool(workers) as pool:pool.map(create,todo)
def assess(config):
    records=[]
    for name,truth in TRUTH.items():
        for k in range(3,15):
            with np.load(CACHE/f'shift_{name}_{k}.npz') as q:
                values=scores(q['free'][1],design(q['free'],q['aligned']),config['models'])
            for stage,v in zip(STAGES,values):
                order=rank(v)
                margin=float(v[order[0]]-v[order[1]])
                rec=dict(graph=name,truth=truth,setting=k,stage=stage,prediction=IDS[order[0]],
                         margin=margin,accept=int(margin>config['thresholds'][stage]))
                records.append(rec)
    write('probe_shift.csv',records)
if __name__=='__main__':build_shift()
