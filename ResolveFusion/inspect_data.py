from scipy.io import netcdf_file
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
def read(p):
 with netcdf_file(p,mmap=False) as f:
  v=f.variables
  key=next(k for k in v if k.endswith('Field'))
  return v[key].data[0,0].astype(float)*float(v['dz'].data),float(v['dx'].data)
def img(a):
 l,h=np.percentile(a,[1,99.5])
 return Image.fromarray(np.uint8(np.clip((a-l)*255/max(1e-8,h-l),0,255)))
if __name__=='__main__':
 pics=[]
 for d in sorted(Path('raw').iterdir()):
  files=sorted(d.glob('*Freq.nc'))
  print(d,len(files),[p.name.split('-')[-4] for p in files][::4])
  for p in files[::max(1,len(files)//4)][:5]:
   a,dx=read(p)
   pics.append((d.name[10:]+' '+p.name.split('-')[-4],img(a)))
 out=Image.new('L',(960,140*((len(pics)+7)//8)))
 for i,(l,a) in enumerate(pics):
  x=i%8*120;y=i//8*140;out.paste(a.resize((119,119)),(x,y));ImageDraw.Draw(out).text((x,y+119),l,255)
 out.save('../all.png')
