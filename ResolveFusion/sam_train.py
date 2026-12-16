"""Frozen core split, pairwise side-group reranking and molecule-level validation."""
from sam_features import CAT,FAMILY,ROOT,IDS,np,json,csv,Path
from scipy.optimize import minimize
from scipy.special import expit
from collections import Counter
import html
HOLD={'pentacene','perylene','pyrene'}
# Observation descriptors only. No sample IDs, molecular formulas or group names.
COLUMNS=[0,1,2,3,4,5,7,8,9,11,16,17,18,21,22,25,26,29,30]
LABELS=['joint','broad','detail','side','side_detail','minimum','free','shift_spread',
        'height_range','weak_side','slip','first_free','last_free','first_joint','last_joint',
        'first_detail','last_detail','first_side','last_side']

def save(path,rows):
    with (ROOT/path).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def arrays(path):
    with np.load(ROOT/path,allow_pickle=False) as a:
        assert a['ids'].tolist()==IDS
        samples=a['samples'].tolist()
        X=a['X'][:,:,COLUMNS].astype(float)
        base=a['base']
    assert np.isfinite(X).all() and np.isfinite(base).all()
    return samples,X,base

def fit(X,y,train,exclude=None):
    # Each graph gets equal mass even when multiple poses exist.
    rows=[i for i in train if y[i]!=exclude]
    counts=Counter(y[i] for i in rows)
    pairs=[]; weights=[]
    for i in rows:
        t=y[i]
        assert FAMILY[t] not in HOLD
        alts=np.array([k for k in range(len(IDS)) if FAMILY[k]==FAMILY[t] and k!=t and k!=exclude])
        top=alts[np.argsort(-X[i,alts,6])[:6]]
        for k in top:
            pairs.append(X[i,t]-X[i,k])
            weights.append(1/(counts[t]*len(top)))
    D=np.array(pairs)
    weights=np.array(weights)/sum(weights)
    scale=np.maximum(.02,np.sqrt(weights@(D*D)))
    Z=D/scale
    def objective(w):
        gap=Z@w
        return weights@np.logaddexp(0,-gap)+.05*w@w, -Z.T@(weights*expit(-gap))+.1*w
    res=minimize(objective,np.zeros(len(LABELS)),jac=True,method='L-BFGS-B')
    if not res.success:raise RuntimeError(res.message)
    return res.x/scale,len(D)

def rank_within(score,core):
    pool=np.flatnonzero(FAMILY==core)
    return pool[np.argsort(-score[pool],kind='stable')]

def position(order,t):
    return int(np.where(order==t)[0][0])+1

def conditional_export(path,weights,dest):
    samples,X,base=arrays(path)
    rows=[]
    for name,x,b in zip(samples,X,base):
        learned=x@weights
        core=FAMILY[b.argmax()]
        for fam in sorted(set(FAMILY)):
            ids=rank_within(learned,fam)
            physics=rank_within(b,fam)
            for j,k in enumerate(ids,1):
                rows.append(dict(sample=name,assumed_core=fam,global_physics_leader=IDS[b.argmax()],
                    physics_leader_core=int(fam==core),conditional_rank=j,conditional_physics_rank=position(physics,k),
                    candidate=IDS[k],group=CAT[k]['group'],formula=CAT[k]['formula'],smiles=CAT[k]['smiles'],
                    ranker_score=float(learned[k]),physics_score=float(b[k])))
    save(dest,rows)
    return rows

def train():
    samples,X,base=arrays('pilot.npz')
    meta=json.loads((ROOT/'manifest.json').read_text())
    assert samples==[r['sample_id'] for r in meta]
    with (ROOT/'truth.csv').open() as f:
        lookup={r['sample']:r['graph_id'] for r in csv.DictReader(f)}
    y=np.array([IDS.index(lookup[name]) for name in samples])
    train_ids=[i for i,t in enumerate(y) if FAMILY[t] not in HOLD]
    test_ids=[i for i,t in enumerate(y) if FAMILY[t] in HOLD]
    assert set(y[train_ids]).isdisjoint(y[test_ids])
    assert len(set(y))==18 and len(test_ids)==5
    w,n=fit(X,y,train_ids)
    model=dict(method='same-core pairwise logistic',features=LABELS,columns=COLUMNS,coef=w.tolist(),
        pairs=n,train_graphs=sorted(set(IDS[y[i]] for i in train_ids)),
        holdout_cores=sorted(HOLD),holdout_graphs=sorted(set(IDS[y[i]] for i in test_ids)))
    (ROOT/'ranker.json').write_text(json.dumps(model,indent=2))
    predictions=[]
    for i,(name,t) in enumerate(zip(samples,y)):
        fam=FAMILY[t]
        # Validation scores for development molecules always come from a fresh fit.
        weight=w if i in test_ids else fit(X,y,train_ids,t)[0]
        learned=X[i]@weight
        order=rank_within(learned,fam)
        physics=rank_within(base[i],fam)
        global_order=np.argsort(-base[i])
        chosen_core=FAMILY[global_order[0]]
        choice=rank_within(learned,chosen_core)[0]
        predictions.append(dict(sample=name,split='reserved' if i in test_ids else 'cross-fit',
            truth=IDS[t],core=fam,group=meta[i]['group'],global_physics=IDS[global_order[0]],
            global_rank=position(global_order,t),conditional_physics=IDS[physics[0]],
            conditional_physics_rank=position(physics,t),reranked=IDS[order[0]],reranked_rank=position(order,t),
            two_stage=IDS[choice],same_core_candidates=len(physics)))
    save('evaluation.csv',predictions)
    exp=conditional_export('fields.npz',w,'experimental.csv')
    report(predictions,exp,model)
    print('Trained on',len(model['train_graphs']),'graphs. Training pairs',n)
    for split in ['cross-fit','reserved']:
        rows=[r for r in predictions if r['split']==split]
        print(split,len(rows),{k:sum(r[k]==r['truth'] for r in rows) for k in ['global_physics','conditional_physics','reranked','two_stage']})
    return predictions

def report(rows,exp,model):
    from sam_report import render
    render(rows,exp,model)
if __name__=='__main__':train()
