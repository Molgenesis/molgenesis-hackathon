"""Pairwise learning, family ranking, decision thresholds and experiments."""
from fusion_data import (np,Path,CACHE,CAT,IDS,N,GROUP,CORES,FAM,split,TRAIN,CAL,TEST,
                         features,generate,json,tasks)
from scipy.optimize import minimize
from scipy.special import expit
import csv
OUT=Path('fusion_results')
OUT.mkdir(exist_ok=True)
STAGES=['Single','Independent','Shared','Local','Hard','Adapted','Hierarchy']
COLS=['joint','broad','detail','side','side_detail','minimum','maximum','independent',
      'position_spread','height_range','height_diversity','weak_side','edge_gain','joint_squared',
      'detail_squared','local_squared','slip']
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def design(free,aligned):
    a=aligned.astype(float)
    joint,broad,detail,side,sd,z,dy,dx,coverage=a.transpose(2,0,1)
    local=(side* .6+sd*.35)/.95
    av=joint.mean(0)
    # No monotonicity assumption on Z and no scan-order feature.
    values=[av,broad.mean(0),detail.mean(0),side.mean(0),sd.mean(0),joint.min(0),
            joint.max(0),free.mean(0),dy.std(0)+dx.std(0),np.ptp(z,axis=0),
            z.std(0),local.min(0),np.mean((local-joint)*joint,0),
            av**2,detail.mean(0)**2,local.mean(0)**2,free.mean(0)-av]
    X=np.stack(values,axis=1)
    if not np.isfinite(X).all() or np.any(joint< -1.01):
        raise ValueError('No valid shared orientation. Check registration and coverage.')
    return X

def read_cases():
    out=[]
    for j,rep,style in tasks():
        with np.load(CACHE/f'{j:03d}_{rep}_{int(style)}.npz') as q:
            out.append((j,rep,style,q['free'][1],design(q['free'],q['aligned'])))
    return out

def learn(cases,adapt):
    # Only training families may appear on either side of a training pair.
    pool=np.flatnonzero(np.isin(FAM,list(TRAIN)))
    pairs=[]
    for j,rep,style,_,X in cases:
        if split(j)!='train' or (style and not adapt):continue
        negatives=pool[pool!=j]
        def hard(a,n):return a[np.argsort(-X[a,0])[:n]]
        near=hard(negatives,6)
        same=hard(negatives[FAM[negatives]==FAM[j]],4)
        pairs.append(X[j]-X[np.unique(np.r_[near,same])])
    D=np.vstack(pairs)
    scale=np.maximum(.015,np.sqrt((D*D).mean(0)))
    D=D/scale
    def loss(w):
        gap=D@w
        return np.logaddexp(0,-gap).mean()+.005*(w@w), -D.T@expit(-gap)/len(D)+.01*w
    fit=minimize(loss,np.zeros(len(COLS)),jac=True,method='L-BFGS-B')
    if not fit.success:raise RuntimeError(fit.message)
    return dict(weights=(fit.x/scale).tolist(),pairs=len(D),loss=float(fit.fun))

def scores(single,X,models):
    out=[single,X[:,7],X[:,0],.85*X[:,0]+.15*(.60*X[:,3]+.35*X[:,4])/.95]
    out.extend(X@models[name]['weights'] for name in ['Hard','Adapted'])
    out.append(shortlist(out[-1]))
    return np.array(out)
def families(scores):
    # Pool the strongest three variants. Singleton families use their only graph.
    return np.array([np.sort(scores[FAM==core])[-3:].mean() for core in CORES])
def shortlist(s,remove=None):
    keep=np.arange(N)!=remove if remove is not None else np.ones(N,bool)
    support=[]
    for core in CORES:
        a=s[(FAM==core)&keep]
        support.append(np.sort(a)[-3:].mean() if len(a) else -np.inf)
    top=np.array(CORES)[rank(np.array(support))[:5]]
    return np.where(np.isin(FAM,top)&keep,s,-np.inf)
def rank(s):
    return np.argsort(-s,kind='stable')
def decision(s,truth):
    order=rank(s)
    missing=order[order!=truth]
    return (int(np.flatnonzero(order==truth)[0])+1,order[0],s[order[0]]-s[order[1]],
            missing[0],s[missing[0]]-s[missing[1]])
def evaluate(cases):
    models={name:learn(cases,name=='Adapted') for name in ['Hard','Adapted']}
    rows=[]
    for j,rep,style,single,X in cases:
        if split(j)=='train':continue
        values=scores(single,X,models)
        for stage,s in zip(STAGES,values):
            rk,k,margin,m,dm=decision(s,j)
            if stage=='Hierarchy':
                removed=shortlist(values[-2],j)
                m,m2=rank(removed)[:2]
                dm=removed[m]-removed[m2]
                if not np.isfinite(s[j]):rk=N+1
            fam=CORES[families(s).argmax()]
            rows.append(dict(stage=stage,split=split(j),stress=['mild','strong'][rep],
                truth=IDS[j],family=FAM[j],group=GROUP[j],prediction=IDS[k],rank=rk,
                family_pick=fam,group_pick=GROUP[k],joint_group=int(FAM[k]==FAM[j] and GROUP[k]==GROUP[j]),
                margin=margin,missing_pick=IDS[m],missing_margin=dm))
    limits={}
    for stage in STAGES:
        ca=[r['missing_margin'] for r in rows if r['stage']==stage and r['split']=='cal']
        limits[stage]=float(np.quantile(ca,.95,method='higher'))
    for r in rows:
        t=limits[r['stage']]
        r.update(accept=int(r['margin']>t),false_accept=int(r['missing_margin']>t))
    summary=[]
    for stage in STAGES:
        for subset in ['cal','test','mild','strong']:
            a=[r for r in rows if r['stage']==stage and (r['split']==subset or
                    (r['split']=='test' and r['stress']==subset))]
            summary.append(dict(stage=stage,subset=subset,n=len(a),top1=sum(r['rank']==1 for r in a),
                top5=sum(r['rank']<=5 for r in a),family=sum(r['family_pick']==r['family'] for r in a),
                joint_group=sum(r['joint_group'] for r in a),accepted=sum(r['accept'] for r in a),
                correct_accepted=sum(r['accept']*(r['rank']==1) for r in a),
                false_accept=sum(r['false_accept'] for r in a),threshold=limits[stage]))
    write('benchmark.csv',summary)
    write('predictions.csv',rows)
    # Choose the deployment model on calibration top-1 only. Earlier stage wins ties.
    options=[a for a in summary if a['subset']=='cal' and a['stage']!='Single']
    pick=max(options,key=lambda a:a['top1'])['stage']
    config=dict(models=models,selected=pick,features=COLS,thresholds=limits,
                train=sorted(TRAIN),cal=sorted(CAL),test=sorted(TEST))
    (OUT/'model.json').write_text(json.dumps(config,indent=2))
    print('Calibration choice',pick)
    for a in summary:
        if a['subset']=='test':print(a)
    return config

def experimental():
    from prepare import targets
    for name in list(targets)+['repeat']:
        folder=Path('repeat_maps') if name=='repeat' else Path('maps')
        files=sorted(folder.glob('*.npz' if name=='repeat' else name+'_*.npz'))
        path=CACHE/f'field_{name}.npz'
        if path.exists():continue
        qs=[]
        for file in files:
            with np.load(file) as q:
                qs.append({key:q[key] for key in ['Hz','pitch','valid','center_yx']})
        free,aligned,angles=features(qs)
        np.savez_compressed(path,free=free,aligned=aligned,angles=angles,scans=[p.stem for p in files])
        print(name,len(files),flush=True)
if __name__=='__main__':experimental()
