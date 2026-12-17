"""Exploratory evaluation on perylene only. No official validation/test rows."""
from pathlib import Path
from collections import Counter
import csv,json,argparse
import numpy as np
import torch
import audit,patch_data
from local_model import LABELS,net,fit,normalize

def run(root,out,device,epochs=25,seed=2026):
    torch.set_num_threads(2)
    t=audit.load(root)
    b=next(x for x in t['batches'] if x['batch']=='232')
    img=patch_data.fetch(root,b,t['catalog'],'noisy')
    rows=[r for r in t['catalog'] if r['batch']=='232' and r['variant']=='base']
    folds=((0,1,2),(3,4),(5,),(6,7),(8,9))
    def data(rows):
        return rows,torch.from_numpy(np.stack([img[r['sample_id']] for r in rows])).to(device),torch.tensor([LABELS.index(r['site_group']) for r in rows],device=device)
    records=[];schedule=[]
    for j,fold in enumerate(folds):
        held=[r for r in rows if int(r['panel_id'][-2:]) in fold]
        seen={r['smiles'] for r in held}
        tr=[r for r in rows if int(r['panel_id'][-2:]) not in fold and r['smiles'] not in seen]
        assert seen.isdisjoint({r['smiles'] for r in tr}) and set(r['site_group'] for r in tr)==set(LABELS)
        schedule.append(dict(fold=j,held_panels=fold,train=len(tr),held=len(held),excluded=len(rows)-len(tr)-len(held)))
        print(schedule[-1],flush=True)
        a=data(tr)
        _,x,y=data(held)
        results=[dict(fold=j,sample_id=r['sample_id'],truth=r['site_group']) for r in held]
        for mode in ('closest','stack'):
            ck=fit(a,None,mode,epochs,seed)
            model=net(1 if mode=='closest' else 16).to(device)
            model.load_state_dict(ck['state']);model.eval()
            with torch.no_grad():
                logits=model(normalize(x,ck['mean'],ck['std'],mode))
                ranks=(logits.argsort(1,descending=True)==y[:,None]).long().argmax(1)+1
            for record,i,rank in zip(results,logits.argmax(1).tolist(),ranks.tolist()):
                record[mode]=LABELS[i];record[mode+'_rank']=rank
        records.extend(results)
    assert len({r['sample_id'] for r in records})==len(records)==80
    summary={'seed':seed,'epochs':epochs,'device':device,'torch':str(torch.__version__),'folds':schedule}
    for mode in ('closest','stack'):
        by={}
        for g in LABELS:
            a=[r for r in records if r['truth']==g]
            by[g]=[sum(r[mode]==g for r in a),len(a)]
        summary[mode]=dict(n=len(records),top1=sum(r[mode+'_rank']==1 for r in records),top3=sum(r[mode+'_rank']<=3 for r in records),macro_recall=sum(a/b for a,b in by.values())/len(by),by_group=by)
        print(mode,summary[mode])
    out.mkdir(parents=True,exist_ok=True)
    (out/'pilot_summary.json').write_text(json.dumps(summary,indent=2))
    with open(out/'pilot_predictions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.home()/'MolGenesis_batches')
    p.add_argument('--out',type=Path,default=Path('pilot_run'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=2026)
    run(**vars(p.parse_args()))
