"""Known-site classifier for compact S/F ZIPs. See README.md."""
from pathlib import Path
import argparse, csv, io, json, zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import audit, patch_data

LABELS=('H','F','CF3','SH','SCH3','OCF3','SO2CH3','CHF2','SO3H')
def dataset(t,root,split,device,signal):
    rows=[];patches=[]
    for b in t['batches']:
        if b['split']!=split:continue
        images=patch_data.fetch(root,b,t['catalog'],signal)
        subset=[r for r in t['catalog'] if r['batch']==b['batch']]
        if split=='train':subset=[r for r in subset if r['variant']=='base']
        rows.extend(subset)
        patches.extend(torch.from_numpy(images[r['sample_id']]) for r in subset)
    if len({tuple(v.shape) for v in patches})!=1: raise ValueError('Different patch grids')
    return rows,torch.stack(patches).to(device),torch.tensor([LABELS.index(r['site_group']) for r in rows],device=device)

def net(layers):
    return nn.Sequential(nn.Conv2d(layers,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(24,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,3)),
        nn.Flatten(),nn.Dropout(.2),nn.Linear(288,len(LABELS)))

def normalize(x,mean,std,mode):
    x=(x-mean)/std
    return x[:,:1] if mode=='closest' else x

@torch.no_grad()
def metrics(logits,rows,y):
    rank=(logits.argsort(1,descending=True)==y[:,None]).long().argmax(1).cpu().numpy()+1
    result={}
    for variant in ['base','k025','k050','A50','A70','rot180','base_without_pilot']:
        ids=[i for i,r in enumerate(rows) if r['variant']==variant or
             (variant=='base_without_pilot' and r['variant']=='base' and not r['prior_batches'])]
        if not ids:continue
        by={g:[i for i in ids if rows[i]['site_group']==g] for g in LABELS}
        per={g:dict(n=len(v),correct=int(sum(rank[v]==1))) for g,v in by.items() if v}
        result[variant]=dict(n=len(ids),top1=float(np.mean(rank[ids]==1)),top3=float(np.mean(rank[ids]<=3)),
            macro_recall=float(np.mean([v['correct']/v['n'] for v in per.values()])),by_group=per)
    return result

def fit(train,val,mode,epochs,seed):
    torch.manual_seed(seed)
    tr,x,y=train
    vr,v,vy=val if val is not None else ([],x[:1],y[:1])
    if any(r['split']!='train' or r['variant']!='base' for r in tr) or any(r['split']!='val' for r in vr):
        raise ValueError('Invalid partition')
    # Fit a single scalar normalization on training patches only.
    ref=x[:,:1] if mode=='closest' else x
    mean,std=ref.mean().item(),ref.std().clamp_min(1e-6).item()
    x=normalize(x,mean,std,mode)
    v=normalize(v,mean,std,mode)
    if x.shape[1:]!=v.shape[1:]:raise ValueError('Check train/validation patch geometry')
    model=net(x.shape[1]).to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    weight=1/torch.bincount(y,minlength=len(LABELS)).float().clamp_min(1)
    best=None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x),device=x.device).split(24):
            batch=x[idx]
            if torch.rand(1).item()<.5:batch=batch.flip(-2)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(batch),y[idx],weight=weight)
            loss.backward();opt.step()
        model.eval()
        if val is None:
            if epoch+1<epochs:continue
            s=None
        else:
            with torch.no_grad():s=metrics(model(v),vr,vy)['base']['macro_recall']
        if best is None or s>best['val_score']:
            best=dict(spatial=tuple(x.shape[-2:]),mode=mode,seed=seed,mean=mean,std=std,epoch=epoch+1,val_score=s,
                state={k:w.detach().cpu().clone() for k,w in model.state_dict().items()})
    return best

@torch.no_grad()
def evaluate(ck,data,out,prefix,t):
    rows,x,y=data
    if tuple(x.shape[-2:])!=ck['spatial']:raise ValueError('Patch geometry changed')
    x=normalize(x,ck['mean'],ck['std'],ck['mode'])
    model=net(x.shape[1]).to(x.device)
    model.load_state_dict(ck['state']);model.eval()
    logits=model(x)
    stats=metrics(logits,rows,y)
    pred={r['sample_id']:LABELS[i] for r,i in zip(rows,logits.argmax(1).tolist())}
    for table,k1,k2 in [('swap_pairs','first_id','second_id'),('depth_pairs','lower_id','higher_id'),('matched_pairs','target_id','alternative_id')]:
        pairs=[(p[k1],p[k2]) for p in t[table] if p[k1] in pred and p[k2] in pred]
        truth={r['sample_id']:r['site_group'] for r in rows}
        stats[table]=dict(n=len(pairs),both_correct=sum(pred[a]==truth[a] and pred[b]==truth[b] for a,b in pairs))
    (out/(prefix+'.json')).write_text(json.dumps(stats,indent=2))
    with open(out/(prefix+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','variant','truth','prediction','pilot_overlap'])
        for r in rows:w.writerow([r['sample_id'],r['variant'],r['site_group'],pred[r['sample_id']],r['prior_batches']])
    print(prefix,'base macro recall',stats['base']['macro_recall'])
    return stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['train','test'])
    p.add_argument('--root',type=Path,default=Path.home()/'MolGenesis_batches')
    p.add_argument('--out',type=Path,default=Path('run'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--signal',choices=['clean','noisy'],default='noisy')
    p.add_argument('--epochs',type=int,default=40)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable. Use --device cpu or a CUDA environment.')
    t=audit.load(args.root)
    digest=audit.sha(audit.one(args.root,'MolGenesis_SF_index.zip'))
    out=args.out
    if args.stage=='train':
        if args.epochs<1:p.error('Need a positive epoch count')
        if out.exists():raise SystemExit('Use a new --out directory for each run')
        a=dataset(t,args.root,'train',args.device,args.signal)
        b=dataset(t,args.root,'val',args.device,args.signal)
        out.mkdir(parents=True)
        choices=[]
        for mode in ('closest','stack'):
            ck=fit(a,b,mode,args.epochs,2026)
            ck.update(index=digest,signal=args.signal,labels=LABELS)
            evaluate(ck,b,out,'validation_'+mode,t)
            torch.save(ck,out/(mode+'.pt'))
            choices.append(ck)
        chosen=max(choices,key=lambda v:v['val_score'])
        torch.save(chosen,out/'selected.pt')
        print('Frozen from validation',chosen['mode'],chosen['epoch'])
    else:
        ck=torch.load(out/'selected.pt',weights_only=True,map_location='cpu')
        if ck['index']!=digest or ck['labels']!=LABELS:raise ValueError('Mismatched index or classes')
        if (out/'test.json').exists():raise SystemExit('Test already recorded')
        d=dataset(t,args.root,'test',args.device,ck['signal'])
        evaluate(ck,d,out,'test',t)
if __name__=='__main__':main()
