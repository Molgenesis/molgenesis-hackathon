"""ResolveFusion CLI. No compiler, GPU or internet connection required."""
import argparse
from pathlib import Path
import os
import sys
import hashlib
launch=Path.cwd()
os.chdir(Path(__file__).resolve().parent)
from fusion_model import (OUT,CACHE,STAGES,IDS,GROUP,CORES,FAM,CAT,np,json,rank,features,design,
                          families,scores,evaluate,experimental,read_cases,write)
from fusion_data import build

def predict(name,free,aligned,angles,model):
    X=design(free,aligned)
    values=scores(free[len(free)//2],X,model['models'])
    stage=model['selected']
    s=values[STAGES.index(stage)]
    order=rank(s)
    first,second=order[:2]
    pooled=families(s)
    threshold=model['thresholds'][stage]
    ref={'PTCDA':'PTCDA_ref','H2Pc':'H2Pc_ref','repeat':'H2Pc_ref'}.get(name)
    summary=dict(field=name,scans=len(free),family=CORES[pooled.argmax()],leader=IDS[first],
                 margin=float(s[first]-s[second]),stage=stage,
                 simulation_gate='single scan' if len(free)==1 else ('pass' if s[first]-s[second]>threshold else 'abstain'),
                 experimental_status='known control' if ref else 'unresolved',
                 reference_rank=list(order).index(IDS.index(ref))+1 if ref else '')
    detail=[]
    for i,k in enumerate(order):
        if not np.isfinite(s[k]):continue
        row=dict(field=name,rank=i+1,candidate=IDS[k],core=FAM[k],side=GROUP[k],
                 score=float(s[k]),shared_angle_deg=int(angles[k]*10),formula=CAT[k]['formula'],smiles=CAT[k]['smiles'])
        for key,v in zip(STAGES,values):
            row[key]=float(v[k]) if np.isfinite(v[k]) else ''
        detail.append(row)
    return summary,detail

def fields(model):
    summaries=[];details=[];poses=[]
    for path in sorted(CACHE.glob('field_*.npz')):
        name=path.stem[6:]
        with np.load(path) as a:
            row,rows=predict(name,a['free'],a['aligned'],a['angles'],model)
            summaries.append(row)
            details.extend(rows)
            for candidate in rows[:5]:
                j=IDS.index(candidate['candidate'])
                for scan,stats in zip(a['scans'],a['aligned'][:,j]):
                    poses.append(dict(scan=scan,candidate=IDS[j],shared_angle_deg=candidate['shared_angle_deg'],
                                height_index=int(stats[5]),dy_A=stats[6],dx_A=stats[7],valid_fraction=stats[8],
                                global_score=stats[0],local_broad=stats[3],local_detail=stats[4]))
    assert len(summaries)==16 and sum(r['scans'] for r in summaries)==89
    write('fields.csv',summaries)
    write('ranks.csv',details)
    write('poses.csv',poses)

def custom(folder):
    folder=(launch/folder).resolve()
    files=sorted(folder.glob('*.npz'))
    if not files:raise ValueError('Provide a directory of NPZ scans of ONE registered compound.')
    qs=[]
    for f in files:
        with np.load(f,allow_pickle=False) as q:
            qs.append({key:q[key] for key in ['Hz','pitch','valid','center_yx']})
    model=json.loads((OUT/'model.json').read_text())
    summary,rows=predict('external',*features(qs),model)
    write('external.csv',rows)
    summary['inputs']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'external.json').write_text(json.dumps(summary,indent=2))
    print(summary)
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',nargs='?',default='run',choices=['run','rebuild','predict','check'])
    parser.add_argument('folder',nargs='?',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.action=='predict':
        if args.folder is None:parser.error('predict needs a directory')
        return custom(args.folder)
    if args.action=='check':
        from fusion_check import check
        return check()
    if args.action=='rebuild':
        from fusion_data import tasks
        for j,rep,style in tasks():
            (CACHE/f'{j:03d}_{rep}_{int(style)}.npz').unlink(missing_ok=True)
        for pattern in ('field_*.npz','shift_*.npz'):
            for f in CACHE.glob(pattern):f.unlink()
    build(args.workers)
    experimental()
    model=evaluate(read_cases())
    fields(model)
    from fusion_shift import build_shift,assess
    build_shift(args.workers)
    assess(model)
    from fusion_site import run_site
    run_site()
    from fusion_report import dashboard
    dashboard()
    print('Open fusion.html')
if __name__=='__main__':run()
