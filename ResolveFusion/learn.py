"""Simulation-only contrastive training and independent experimental retrieval."""
from pathlib import Path
import numpy as np,json
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates,gaussian_filter
import os,sys
os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(2)
torch.manual_seed(2026)
rng=np.random.default_rng(2026)
graphs=json.loads(Path('catalog.json').read_text())
train=np.array([i for i,g in enumerate(graphs) if g['core'] not in {'PTCDA','H2Pc','pyrene','hydroxy_pyrene','pentacene'}])
test=np.setdiff1d(np.arange(len(graphs)),train)
Y,X=np.indices((32,32))-15.5
mask=torch.tensor((X**2+Y**2)<=15**2).float()[None,None]
def sample(a,p=.4,cy=27.5,cx=27.5):
 return map_coordinates(a,[cy+Y*.6/p,cx+X*.6/p],order=1,mode='constant')
def standard(x):
 x=(x-(x*mask).sum((-2,-1),keepdim=True)/mask.sum())*mask
 return (x/x.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-6)).clamp(-4,4)
def transform(a,angle,shifts):
 c,s=angle.cos(),angle.sin()
 mat=torch.stack((c,-s,shifts[:,0],s,c,shifts[:,1]),1).reshape(-1,2,3)
 return F.grid_sample(a,F.affine_grid(mat,a.shape,align_corners=False),align_corners=False)
class Embed(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.Sequential(nn.Conv2d(1,12,5,2,2),nn.BatchNorm2d(12),nn.SiLU(),
   nn.Conv2d(12,24,3,2,1),nn.BatchNorm2d(24),nn.SiLU(),
   nn.Conv2d(24,32,3,2,1),nn.BatchNorm2d(32),nn.SiLU(),nn.Flatten(),nn.Linear(512,64))
 def forward(self,x):return F.normalize(self.layers(x),dim=1)
net=Embed()
sims=torch.tensor(np.stack([np.stack([sample(a) for a in np.load('library/'+g['id']+'.npy').reshape(-1,56,56)]) for g in graphs]),dtype=torch.float32)
def jitter(idx):
 n=len(idx)
 a=sims[idx,rng.integers(15,size=n)][:,None]
 a=standard(transform(a,torch.rand(n)*6.283185,(torch.rand(n,2)-.5)*.24))
 a=a+torch.randn_like(a)*torch.rand(n,1,1,1)*.28+torch.randn(n,1,32,1)*.06
 return standard(a)
if '--train' in sys.argv:
 opt=torch.optim.AdamW(net.parameters(),lr=.002)
 history=[]
 for step in range(600):
  ids=rng.choice(train,32,replace=False)
  a,b=net(torch.cat([jitter(ids),jitter(ids)])).chunk(2)
  scores=a@b.T/.10
  target=torch.arange(len(ids))
  loss=(F.cross_entropy(scores,target)+F.cross_entropy(scores.T,target))/2
  opt.zero_grad();loss.backward();opt.step()
  history.append(loss.item())
  if step%100==99:print(step+1,np.mean(history[-100:]),flush=True)
 torch.save(net.state_dict(),'encoder.pt')
 Path('training.json').write_text(json.dumps(dict(loss=history,train=[graphs[i]['id'] for i in train],excluded=[graphs[i]['id'] for i in test])))
net.load_state_dict(torch.load('encoder.pt',map_location='cpu',weights_only=True))
net.eval()
def experiment(p):
 with np.load(p) as q:
  a=q['Hz'];m=q['valid'];d=float(q['pitch'])
  lo,hi=np.percentile(a[m],[.2,99.8])
  b=gaussian_filter(np.where(m,np.clip(a,lo,hi),0),.27/d)/np.maximum(gaussian_filter(m.astype(float),.27/d),1e-6)
  return sample(np.where(m,b,np.median(b[m])),d,*q['center_yx'])
with torch.no_grad():
 bank=net(standard(sims[:,5:10].reshape(-1,1,32,32))).reshape(len(graphs),5,-1)
 def score(a):
  # match an experimental frame against all simulated levels
  b=net(standard(a[:,None]))
  return (b@bank.flatten(0,1).T).reshape(len(a),len(graphs),5).amax(2).numpy()
 rng=np.random.default_rng(701)
 torch.manual_seed(701)
 ids=np.repeat(test,4)
 held=jitter(ids)[:,0]
 ranks=np.argsort(np.argsort(-score(held),axis=1),axis=1)[np.arange(len(ids)),ids]+1
 np.savetxt('synthetic.csv',np.stack([ids,ranks],1),fmt='%d',delimiter=',',header='catalog_index,rank',comments='')
 print('Held out',len(test),np.median(ranks),np.mean(ranks<=10))
 results={}
 for g in ['PTCDA','H2Pc','repeat']+[i for i in ('00','01','02','02b','03','04','05','06','07','08','09','10','11')]:
  files=sorted(Path('repeat_maps').glob('*.npz') if g=='repeat' else Path('maps').glob(g+'_*.npz'))
  a=torch.tensor(np.stack([experiment(p) for p in files]),dtype=torch.float32)
  results[g]=score(a)
 np.savez_compressed('ai.npz',**results)
