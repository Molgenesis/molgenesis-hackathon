"""Synthetic retrieval audit. Run from ResolveMulti."""
from benchmark import np,r,templates,evaluate,gf,json,Path
import csv
cat=json.loads(Path('catalog.json').read_text())
ids=[g['id'] for g in cat]
alias={'phenanthrene_alt':'phenanthrene','hydroxy_pyrene':'pyrene'}
family=np.array([alias.get(g['core'],g['core']) for g in cat])
cores=np.unique(family)
split=set(np.random.default_rng(864).permutation(cores)[:9])
assert len(ids)==len(set(ids))==192 and len(cores)==19
def query(j,hard):
    rng=np.random.default_rng(704+j+1000*hard)
    amp=int(rng.choice([0,2]))
    z=int(rng.integers(4))
    a=np.load('library/'+ids[j]+'.npy')[amp,z:z+2].mean(0)
    y,x=(np.indices((64,64))-31.5)*.4
    theta=rng.uniform(0,2*np.pi)
    dy,dx=rng.uniform(-1.2,1.2,2)
    y=y-dy
    x=x-dx+y*rng.uniform(-1,1)*(.08 if hard else .02)
    c,s=np.cos(theta),np.sin(theta)
    b=r.sample(a,[27.5+(y*c+x*s)/.4,27.5+(x*c-y*s)/.4])
    b=gf(b,1.2 if hard else .45)
    sd=b.std()
    b+=sd*(rng.normal(size=b.shape)*(.5 if hard else .15)+rng.normal(size=(64,1))*(.2 if hard else .05))
    mask=np.ones(b.shape,bool)
    if hard:
        k=int(rng.integers(10,50))
        mask[k:k+5]=False
    return dict(Hz=b,current=np.zeros_like(b),valid=mask,pitch=.4,center_yx=(31.5,31.5))
def run():
    t,h=templates(cat)
    with open('audit_cases.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['id','family','split','stress','prediction','rank','family_winner','score','margin','missing_prediction','missing_score','missing_margin'])
        for j,key in enumerate(ids):
            for hard in [0,1]:
                scores=evaluate(query(j,hard),t,h)[0].max(1)/.95
                assert np.isfinite(scores).all()
                order=np.argsort(-scores)
                missing=order[order!=j]
                winner=cores[np.argmax([scores[family==k].mean() for k in cores])]
                def stats(o):return scores[o[0]],scores[o[0]]-scores[o[1]]
                writer.writerow([key,family[j],'cal' if family[j] in split else 'test','strong' if hard else 'mild',ids[order[0]],list(order).index(j)+1,winner,*stats(order),ids[missing[0]],*stats(missing)])
            if j%10==0:f.flush();print(j,flush=True)
if __name__=='__main__':
    run()
    from audit_report import report
    report()
