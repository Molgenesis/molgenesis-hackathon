"""Finite-library retrieval on experimental fields. No probability calibration."""
from prepare import *
from scipy.ndimage import gaussian_filter as gf,map_coordinates
from itertools import product
L=Path('library')
O=Path('results')
O.mkdir(exist_ok=True)
grid=np.arange(-15,16)*.6
Y,X=np.meshgrid(grid,grid,indexing='ij')
disk=X**2+Y**2<=81
y,x=Y[disk],X[disk]
poses=np.array(list(product(np.arange(0,360,10),[-1.6,-.8,0,.8,1.6],[-1.6,-.8,0,.8,1.6])))
theta=np.deg2rad(poses[:,0,None])
def unit(a):
 b=a-a.mean(-1,keepdims=True)
 return (b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-10)).astype('f')
def sample(a,coords):
 return map_coordinates(a,coords,order=1,mode='nearest')
def bank(graphs):
 models=[]
 for g in graphs:
  df=np.load(L/(g['id']+'.npy'))
  models.append([[sample(layer,[27.5+y/.4,27.5+x/.4]) for layer in amp] for amp in df])
 models=np.array(models)
 return models,unit(models)
def views(q):
 d=float(q['pitch']);cy,cx=q['center_yx']
 coords=[cy+(y*np.cos(theta)+x*np.sin(theta)+poses[:,1,None])/d,cx+(x*np.cos(theta)-y*np.sin(theta)+poses[:,2,None])/d]
 m=q['valid']
 valid=map_coordinates(m.astype(float),coords,order=1,mode='constant')>.99
 def smooth(a,sig):
  l,h=np.percentile(a[m],[.2,99.8])
  b=gf(np.where(m,np.clip(a,l,h),0),sig/d)/np.maximum(gf(m.astype(float),sig/d),1e-9)
  v=sample(b,coords)
  return np.where(valid,v-np.sum(v*valid,1,keepdims=True)/np.maximum(valid.sum(1,keepdims=True),1),0)
 f=smooth(q['Hz'],.27)
 cur=q['current']
 i=smooth(abs(cur-np.median(cur[m])),.65)
 return unit(f),unit(i),valid
def evaluate(q,templates):
 obs,cur,valid=views(q)
 n=len(templates)
 T=templates[:,1].reshape(-1,len(x))
 fm=T@obs.T
 envelope=unit(abs(T))
 cm=envelope@cur.T
 scores=.9*fm+.1*cm
 scores[:,valid.mean(1)<.70]=-2
 if scores.max()<=-2:raise ValueError('insufficient coverage')
 best=scores.reshape(n,-1).argmax(1)
 layer,pose=np.divmod(best,len(poses))
 ix=np.arange(n)
 f=templates[ix,:,layer]
 afm=f*obs[pose,None]
 current=unit(abs(f))*cur[pose,None]
 contrib=.9*afm+.1*current
 return dict(pose=pose,layer=layer,afm=afm[:,1].sum(-1),current=current[:,1].sum(-1),scores=contrib.sum(-1),coverage=valid[pose].mean(1),local=contrib[:,1])
def main():
 graphs=list({g['smiles']:g for g in json.loads((L/'graphs.json').read_text())}.values())
 models,T=bank(graphs)
 (O/'catalog.json').write_text(json.dumps(graphs))
 rng=np.random.default_rng(2026)
 rankings=[];fits=[];sensitivity=[]
 blocks=((y+9)//3*7+(x+9)//3).astype(int)
 B=(blocks[:,None]==np.unique(blocks)).astype('f')
 for group in targets:
  frames=[];scans=[]
  for p in sorted(Path('maps').glob(group+'_*.npz')):
   with np.load(p) as q:
    try:v=evaluate(q,T)
    except ValueError:print('skip',p);continue
   frames.append(v);scans.append(int(p.stem.split('_')[1]))
  if not frames:continue
  S=np.stack([r['scores'] for r in frames])
  mean=S[:,:,1].mean(0)
  ix=np.argsort(-mean)
  boot=S[rng.integers(len(S),size=(1000,len(S))),:,rng.integers(3,size=(1000,1))].mean(1)
  # Resample spatial contributions at fixed pose, independently by scan
  block=np.stack([r['local']@B for r in frames])
  counts=rng.multinomial(B.shape[1],np.ones(B.shape[1])/B.shape[1],size=(1000,len(frames)))
  samples=np.einsum('brk,rck->bc',counts,block)/len(frames)
  for rank,j in enumerate(ix,1):
   g=graphs[j]
   delta=samples[:,j]-samples[:,ix[1 if rank==1 else 0]]
   rankings.append(dict(field=group,rank=rank,candidate=g['id'],formula=g['formula'],smiles=g['smiles'],score=mean[j],afm=np.mean([r['afm'][j] for r in frames]),current_proxy=np.mean([r['current'][j] for r in frames]),frame_amp_win=np.mean(boot.argmax(1)==j),block_win=np.mean(samples.argmax(1)==j),gap_low=np.percentile(delta,2.5),gap_high=np.percentile(delta,97.5)))
   for s,r in zip(scans,frames):
    angle,dy,dx=poses[r['pose'][j]]
    fits.append(dict(field=group,scan=s,candidate=g['id'],angle=angle,dy_A=dy,dx_A=dx,index=r['layer'][j],coverage=r['coverage'][j],score=r['scores'][j,1]))
  for k,label in enumerate(['50pm','60pm','70pm','AFM_at_joint_pose']):
   metric=S[:,:,k].mean(0) if k<3 else np.mean([r['afm'] for r in frames],0)
   sensitivity.append(dict(field=group,condition=label,leader=graphs[metric.argmax()]['id'],score=metric.max()))
  print(group,len(scans),graphs[ix[0]]['id'],round(mean.max(),3),'ref rank',next((i+1 for i,j in enumerate(ix) if graphs[j]['core']==group),'unlabeled'),flush=True)
 dump(O/'ranking.csv',rankings);dump(O/'fits.csv',fits);dump(O/'sensitivity.csv',sensitivity)
if __name__=='__main__':main()
