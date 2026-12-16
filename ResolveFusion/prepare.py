from inspect_data import read,img
import numpy as np,csv,json
from pathlib import Path
from scipy.io import netcdf_file
from PIL import Image,ImageDraw
# Approximate centers on a 120 x 120 full-frame preview. Each row is a target field.
targets={'00':(37,34,[593,594,595,596]),'01':(62,65,[611,613,615,617,619,621,623]),'02':(80,50,[648,649,650,651,654,656,658,659,660,661]),'02b':(44,63,[679,680,684,685,686]),'03':(57,59,[696,697,698,699,700]),'04':(52,52,[733,734,735,736,737,738]),'05':(55,40,[764,765,766,767,768,769]),'06':(72,66,[804,805,806,807,808,811]),'07':(49,56,[823,824,825,826,827,828]),'08':(62,45,[845]),'09':(51,26,[860,861,862,863,864]),'10':(56,32,[910,911]),'11':(62,60,[952,953,954,955,956]),'PTCDA':(57,60,[1342])}
targets['H2Pc']=(58,52,[82,83,84,85,91,95])
def dump(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def build():
 import re
 out=Path('maps');out.mkdir(exist_ok=True)
 rows=[]
 for p in sorted(Path('raw').glob('*/*Freq.nc')):
  group=p.parent.name.replace('Meteorite-','')
  s=int(re.search(r'(\d+)-Xp-McBSP',p.name)[1])
  paths=[p,p.with_name(p.name.replace('McBSP-Freq','MixmIn-0mITunnel')),p.with_name(p.name.replace('Xp-McBSP-Freq','M-Xp-Topo'))]
  (f,d),(a,da),(z,dz)=map(read,paths)
  assert f.shape==a.shape==z.shape and np.allclose([da,dz],d)
  with netcdf_file(paths[1],mmap=False) as ff:label=ff.variables['dz'].unit.decode()
  row=dict(group=group,scan=s,source=str(p),pitch_A=d,current_display=label,selected=False,z_mode_A='',valid_fraction='',status='outside manual selection')
  rows.append(row)
  if group not in targets or s not in targets[group][2]:continue
  x,y,_=targets[group]
  y,x=np.rint(np.array([y,x])*f.shape/120).astype(int)
  n=round(11/d)
  sl=np.s_[max(0,y-n):y+n,max(0,x-n):x+n]
  Z=z[sl];valid=np.isfinite(f+a+z)&(z!=0)
  values,count=np.unique(np.round(Z[valid[sl]],2),return_counts=True)
  if not len(values):continue
  center=values[count.argmax()]
  mask=valid&(abs(z-center)<=.06)
  frac=mask[sl].mean()
  row.update(selected=True,z_mode_A=center,valid_fraction=frac,status='rank' if frac>=.42 else 'low Z coverage')
  np.savez_compressed(out/f'{group}_{s}.npz',Hz=f[sl],current=a[sl],unit='V' if label=='V' else 'nA',Z_A=Z,valid=mask[sl],center_yx=[min(y,n),min(x,n)],origin_yx=[max(0,y-n),max(0,x-n)],pitch=d)
 dump('audit.csv',rows)
 print(len(rows),sum(r['selected'] for r in rows),[r['scan'] for r in rows if r['status']=='low Z coverage'])
if __name__=='__main__':build()
