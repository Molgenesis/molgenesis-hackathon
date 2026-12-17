"""Estimate robust, short-range roughness proxies without retaining any experimental pixels."""
import numpy as np
from pathlib import Path
from scipy.ndimage import map_coordinates
import csv
source=Path('../MolGenesis_Branches/feature/experimental-preprocessing-v4/data/processed/experimental_v4/inputs')
allowed=set(range(611,628))|set(range(648,651))|set(range(658,665))|{679,680,828}
def mad(x):
    return float(1.4826*np.median(abs(x-np.median(x))))
def roughness(a,m):
    out=[]
    for b,t in [(a,m),(a.T,m.T)]:
        d=np.diff(b,2,axis=1)[t[:,:-2]&t[:,1:-1]&t[:,2:]]
        out.append(mad(d)/np.sqrt(6))
    return out
if __name__=='__main__':
    rows=[]
    for file in sorted(source.glob('*.npz')):
        if file.stem=='batch': continue
        with np.load(file) as data:
            t=np.arange(0,255,.18/float(data['pitch_A']))
            grid=np.array(np.meshgrid(t,t,indexing='ij'))
            m=map_coordinates(data['spatial_mask'].astype(float),grid,order=1)>.99999
            for n,d in zip(data['scan'],data['Hz']):
                if n not in allowed: continue
                a=map_coordinates(d,grid,order=1)
                span=np.ptp(np.percentile(a[m],[.5,99.5]))
                x,y=roughness(a,m)
                rows.append([n,span,x,y,x/span,y/span])
    assert len(rows)==len(allowed)==len(set(x[0] for x in rows))
    with open('noise_profile.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scan','span_hz','x_hz','y_hz','x_ratio','y_ratio'])
        writer.writerows(rows)
    print(len(rows),np.percentile(rows,[10,50,90],axis=0))
