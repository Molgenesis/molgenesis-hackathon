"""Linear ridge classifier on spatially centered site maps. No target-dependent features."""
from pathlib import Path
import numpy as np
import csv,json
from local_model import LABELS

def features(images,mode):
    x=np.asarray(images,dtype=np.float64)
    if mode=='closest':x=x[:,:1]
    x=x-x.mean((-1,-2),keepdims=True)
    x=x.reshape(len(x),-1)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def train(images,labels,mode):
    x=features(images,mode)
    y=np.eye(len(LABELS))[np.asarray(labels)]
    alpha=np.linalg.solve(x@x.T+.1*np.eye(len(x)),y)
    return x.T@alpha

def scores(images,weights,mode):
    return features(images,mode)@weights

def pilot(root,out):
    import audit,patch_data
    t=audit.load(root)
    b=next(q for q in t['batches'] if q['batch']=='232')
    img=patch_data.fetch(root,b,t['catalog'],'noisy')
    rows=[r for r in t['catalog'] if r['batch']=='232' and r['variant']=='base']
    folds=((0,1,2),(3,4),(5,),(6,7),(8,9))
    records=[]
    for j,fold in enumerate(folds):
        held=[r for r in rows if int(r['panel_id'][-2:]) in fold]
        seen={r['smiles'] for r in held}
        tr=[r for r in rows if int(r['panel_id'][-2:]) not in fold and r['smiles'] not in seen]
        assert seen.isdisjoint({r['smiles'] for r in tr}) and set(r['site_group'] for r in tr)==set(LABELS)
        results=[dict(fold=j,sample_id=r['sample_id'],truth=r['site_group']) for r in held]
        for mode in ('closest','stack'):
            w=train([img[r['sample_id']] for r in tr],[LABELS.index(r['site_group']) for r in tr],mode)
            logits=scores([img[r['sample_id']] for r in held],w,mode)
            for record,s in zip(results,logits):
                record[mode]=LABELS[s.argmax()]
                record[mode+'_rank']=int(list(np.argsort(-s)).index(LABELS.index(record['truth']))+1)
        records.extend(results)
    assert len({r['sample_id'] for r in records})==len(records)==80
    summary={}
    for mode in ('closest','stack'):
        by={}
        for g in LABELS:
            a=[r for r in records if r['truth']==g]
            by[g]=[sum(r[mode]==g for r in a),len(a)]
        summary[mode]=dict(n=len(records),top1=sum(r[mode+'_rank']==1 for r in records),top3=sum(r[mode+'_rank']<=3 for r in records),macro_recall=sum(a/b for a,b in by.values())/len(by),by_group=by)
        print(mode,summary[mode])
    out.mkdir(parents=True,exist_ok=True)
    (out/'ridge_summary.json').write_text(json.dumps(summary,indent=2))
    with open(out/'ridge_predictions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':
    import sys
    pilot(Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches',Path('ridge_cpu'))
