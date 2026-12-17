"""Score matched geometry pairs on fixed regions of experimental delta-f maps."""
from pathlib import Path
import argparse, csv, hashlib, json
from itertools import product
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
from torch.nn.functional import grid_sample

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def observations(path,x,y):
    with np.load(path,allow_pickle=False) as q:
        d=float(q['pitch'])
        cy,cx=q['center_yx']
        f=q['Hz'].astype(float)
        valid=q['valid'].astype(bool)&np.isfinite(f)
    if d<=0 or not valid.any(): raise ValueError(f'Bad data {path}')
    sig=.27/d
    # Smooth measured pixels only. No global clip or global contrast matching.
    f=gaussian_filter(np.where(valid,f,0),sig,truncate=3)/np.maximum(gaussian_filter(valid.astype(float),sig,truncate=3),1e-10)
    ij=[cy+y/d,cx+x/d]
    v=map_coordinates(f,ij,order=1)
    m=map_coordinates(valid.astype(float),ij,order=1)>.999
    masks=np.stack([m&(x<=-1.2+1e-6),m&(x>=1.2-1e-6)])
    if masks.sum(1).min()<100: raise ValueError(f'Too few valid points in one half of {path}')
    return v,masks

def projections(maps,device,chunk):
    y,x=np.mgrid[-14:15,-14:15]*.6
    keep=x*x+y*y<=8.4**2
    x,y=x[keep],y[keep]
    poses=np.array(list(product(np.arange(0,360,10),np.arange(-2,3)*.8,np.arange(-2,3)*.8)))
    ang,dy,dx=poses.T[:,:,None]
    t=np.deg2rad(ang)
    u=(x-dx)*np.cos(t)+(y-dy)*np.sin(t)
    v=(y-dy)*np.cos(t)-(x-dx)*np.sin(t)
    grid=np.stack((u,v),axis=-1)/11.
    assert abs(grid).max()<=1
    grid=torch.as_tensor(grid,dtype=torch.float32,device=device)
    a=gaussian_filter(maps,(0,0,0,.27/.4,.27/.4)).reshape(-1,56,56)
    a=torch.as_tensor(a[None],device=device,dtype=torch.float32)
    return x,y,poses,a,grid.split(chunk)

def correlations(a,grids,obs,mask):
    # Score all scans using matrix products over the same physical sample points.
    f=torch.as_tensor(obs,dtype=torch.float32,device=a.device)
    m=torch.as_tensor(mask,dtype=torch.float32,device=a.device)
    n=m.sum(-1,keepdim=True)
    b=m*(f-(m*f).sum(-1,keepdim=True)/n)
    norm=b.norm(dim=1,keepdim=True)
    if norm.min().item()<1e-9: raise ValueError('Flat observation')
    b=b/norm
    parts=[]
    for g in grids:
        sim=grid_sample(a,g[None],mode='bilinear',align_corners=True)[0].flatten(0,1)
        sim=sim-sim.mean(1,keepdim=True)
        sim=sim/sim.norm(dim=1,keepdim=True).clamp_min(1e-10)
        var=m@sim.square().T-(m@sim.T).square()/n
        r=(b@sim.T)/var.clamp_min(1e-10).sqrt()
        parts.append(r.clamp(-1,1).reshape(len(f),2,3,11,len(g)))
    return torch.cat(parts,-1).cpu().numpy()

def compare(r,poses,series,frames,valid):
    rows=[]
    for ai,pm in enumerate([50,60,70]):
        for fold in [0,1]:
            # One angle per experimental series. One shift and height per frame.
            fit=r[fold,:,:,ai].reshape(len(frames),2,11,36,25).transpose(0,1,3,2,4).reshape(len(frames),2,36,-1)
            test=r[1-fold,:,:,ai].reshape(fit.shape[0],2,11,36,25).transpose(0,1,3,2,4).reshape(fit.shape)
            for mode in ('shared','refit'):
                scores=np.repeat(fit.mean(1,keepdims=True),2,axis=1) if mode=='shared' else fit
                angles=scores.max(-1).mean(0).argmax(-1)
                for i,frame in enumerate(frames):
                    row=dict(series=series,scan=frame,pm=pm,fit_half=['left','right'][fold],mode=mode,points=int(valid[i,1-fold].sum()))
                    for j,prefix in enumerate(('gas','alt')):
                        k=angles[j]
                        h,shift=divmod(int(scores[i,j,k].argmax()),25)
                        angle,dy,dx=poses[k*25+shift]
                        row.update({prefix+'_angle':int(angle),prefix+'_dx':dx,prefix+'_dy':dy,prefix+'_layer':h,
                                    prefix+'_ncc':float(test[i,j,k,h*25+shift])})
                    row['delta']=row['alt_ncc']-row['gas_ncc']
                    rows.append(row)
    return rows

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

@torch.inference_mode()
def run(pair,manifest,out,device,chunk):
    torch.set_num_threads(2)
    if device=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('No CUDA. Check your environment or use --device cpu.')
        torch.backends.cuda.matmul.allow_tf32=False
        print(torch.cuda.get_device_name())
    with np.load(pair,allow_pickle=False) as z:
        maps=z['maps']
        meta=json.loads(str(z['meta']))
    if maps.shape!=(2,3,11,56,56) or not np.isfinite(maps).all(): raise ValueError('Bad geometry pair')
    with open(manifest) as f: entries=list(csv.DictReader(f))
    if not entries or len({e['sha256'] for e in entries})!=len(entries): raise ValueError('Empty manifest or duplicate observations')
    x,y,poses,a,grids=projections(maps,device,chunk)
    results=[];summary=[]
    for group in dict.fromkeys(e['series'] for e in entries):
        data=[];frames=[]
        for e in entries:
            if e['series']!=group: continue
            path=manifest.parent/e['file']
            if digest(path)!=e['sha256']: raise ValueError('Changed observation '+str(path))
            if meta.get('surface',e['surface'])!=e['surface']: raise ValueError('Surface mismatch')
            data.append(observations(path,x,y))
            frames.append(path.stem)
        f,m=map(np.stack,zip(*data))
        corr=correlations(a,grids,np.tile(f,(2,1)),np.vstack([m[:,0],m[:,1]])).reshape(2,len(f),2,3,11,900)
        rows=compare(corr,poses,group,frames,m)
        results.extend(rows)
        for mode,pm in product(['shared','refit'],[50,60,70]):
            sel=[v for v in rows if v['mode']==mode and v['pm']==pm]
            delta=np.array([v['delta'] for v in sel]).reshape(2,-1).mean(0)
            mean=lambda key:round(float(np.mean([v[key] for v in sel])),6)
            edges=sum(v['gas_layer'] in (0,10) or v['alt_layer'] in (0,10) for v in sel)
            summary.append(dict(series=group,mode=mode,pm=pm,n=len(frames),gas=mean('gas_ncc'),alternative=mean('alt_ncc'),
                                delta=mean('delta'),alt_wins=int((delta>0).sum()),edge_fits=edges,total_fits=len(sel)))
            print(summary[-1])
    out.mkdir(exist_ok=True,parents=True)
    save(out/'folds.csv',results);save(out/'summary.csv',summary)
    meta.update(device=device,torch=str(torch.__version__),pair=digest(pair),manifest=digest(manifest),script=digest(Path(__file__)))
    if device=='cuda': meta.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    (out/'run.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pair',type=Path,default=Path('control/pair.npz'))
    p.add_argument('--manifest',type=Path,default=Path('h2pc.csv'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--chunk',type=int,default=32)
    run(**vars(p.parse_args()))
