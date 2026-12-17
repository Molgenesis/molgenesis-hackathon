"""Generate V4 tensors from the V3 manifest. Run in the project root."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw
import csv,json

N=256
PITCH=.137
SCALE=20.
K=5
def grid(a,pitch):
    # Both origins at image center. Never extrapolate or stretch the scan.
    xy=(np.indices((N,N))-(N-1)/2)*PITCH
    coords=xy/np.asarray(pitch)[:,None,None]+(np.array(a.shape[1:])[:,None,None]-1)/2
    mask=np.all((coords>=0)&(coords<=np.array(a.shape[1:])[:,None,None]-1),axis=0)
    hz=np.stack([map_coordinates(frame,coords,order=1,mode='constant',cval=0.,output=np.float32) for frame in a])
    return hz,mask
def preview(a,m):
    im=np.uint8(np.clip((a+10)*255/30,0,255))
    rgb=np.repeat(im[...,None],3,axis=-1)
    rgb[~m]=[21,50,68]
    return Image.fromarray(rgb)
def build():
    out=Path('inputs')
    out.mkdir(exist_ok=True)
    windows=[]
    rows=[]
    meta={int(r['scan']):r for r in csv.DictReader(open('stacks/metadata.csv'))}
    for record in csv.DictReader(open('stacks/runs.csv')):
        name=record['run']
        with np.load('stacks/'+name+'.npz') as q:
            ids,z,pitch,a=[q[k] for k in ('scan','setpoint','pitch_yx_A','Hz')]
        hz,m=grid(a,pitch)
        assert np.isfinite(hz).all() and np.all(np.diff(z)>0)
        np.savez_compressed(out/(name+'.npz'),Hz=hz,scan=ids,setpoint=z,relative_z=z-z[0],spatial_mask=m,pitch_A=PITCH)
        family=meta[int(ids[0])]['group'][:2]
        for j,ix in enumerate(np.array_split(np.arange(len(ids)),int(np.ceil(len(ids)/K)))):
            key=f'{name}_w{j+1}'
            windows.append(dict(key=key,run=name,family=family,start=int(ix[0]),stop=int(ix[-1]+1),scans=ids[ix].tolist()))
            panel=Image.new('RGB',(5*264,312),'#0c1e2d')
            d=ImageDraw.Draw(panel)
            for i in range(K):
                x=i*264+4
                if i>=len(ix):
                    d.text((x+60,144),'No measured layer',fill='#94aabb')
                    continue
                t=ix[i]
                panel.paste(preview(hz[t],m),(x,6))
                d.text((x+6,270),f'Scan {ids[t]}    Z {z[t]:.2f}',fill='white')
                d.text((x+6,288),f'{m.mean():.1%} valid area',fill='#7fffd4')
                val=hz[t,m]
                rows.append([key,ids[t],z[t],*pitch,*a.shape[1:],m.mean(),*np.percentile(val,[1,50,99]),np.std(val)/np.std(a[t])])
            panel.save(out/(key+'.png'))
    (out/'windows.json').write_text(json.dumps(windows,indent=2))
    with open(out/'metrics.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('window scan z_setpoint dy_A dx_A native_h native_w valid_fraction p01_Hz median_Hz p99_Hz std_ratio_to_native'.split())
        w.writerows(rows)
    folds={g:dict(held_out=[w['key'] for w in windows if w['family']==g],remaining=[w['key'] for w in windows if w['family']!=g]) for g in sorted(set(w['family'] for w in windows))}
    (out/'folds.json').write_text(json.dumps(folds,indent=2))
    dataset=AFM()
    batch=[dataset[i] for i in range(len(dataset))]
    np.savez_compressed(out/'batch.npz',**{k:np.stack([b[k] for b in batch]) for k in batch[0]})
    print(len(windows),len(rows),min(r[7] for r in rows),max(r[7] for r in rows))
class AFM:
    """Map-style dataset for torch DataLoader. Augmentation is opt-in and seeded."""
    def __init__(self,root='inputs',keys=None,augment=False,seed=0):
        self.root=Path(root)
        self.rows=[w for w in json.loads((self.root/'windows.json').read_text()) if keys is None or w['key'] in keys]
        self.augment=augment
        self.seed=seed
        self.epoch=0
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        w=self.rows[i]
        sl=slice(w['start'],w['stop'])
        n=w['stop']-w['start']
        x=np.zeros((K,N,N),np.float32)
        z=np.zeros(K,np.float32)
        scan=np.full(K,-1,np.int64)
        valid=np.arange(K)<n
        with np.load(self.root/(w['run']+'.npz')) as q:
            x[:n]=q['Hz'][sl]/SCALE
            m=q['spatial_mask']
            z[:n]=q['relative_z'][sl]
            scan[:n]=q['scan'][sl]
        k=dy=dx=0
        if self.augment:
            rng=np.random.default_rng([self.seed,self.epoch,i])
            k=int(rng.integers(4))
            x=np.rot90(x,k,(1,2))
            m=np.rot90(m,k)
            margin=np.minimum(np.array(np.where(m)).min(1),5)
            dy,dx=rng.integers(-margin,margin+1)
            x=np.roll(x,(dy,dx),(1,2))
            m=np.roll(m,(dy,dx),(0,1))
            if n>2 and rng.random()<.3:
                drop=rng.integers(n)
                valid[drop]=False
                x[drop]=0
                z[drop]=0
                scan[drop]=-1
        return dict(X=x.copy(),relative_z=z,scan=scan,height_mask=valid,spatial_mask=m.copy(),transform=np.array([k,dy,dx],dtype=np.int64))
if __name__=='__main__':build()
