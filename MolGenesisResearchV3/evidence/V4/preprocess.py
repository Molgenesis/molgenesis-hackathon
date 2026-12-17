from pathlib import Path
from scipy.io import netcdf_file
import numpy as np
import csv
root = Path('.')
out = Path('processed')
out.mkdir(exist_ok=True)
rows=[]
for p in sorted(root.glob('Meteorite-*/*Freq.nc')):
    with netcdf_file(p, mmap=False) as f:
        v=f.variables
        field=v['FloatField']
        assert field.unit == b'Hz' and field.shape[:2]==(1,1),p
        dz=float(v['dz'].data)
        a=field.data[0,0].astype(float)*dz
        dx,dy=[float(v[k].data) for k in ('dx','dy')]
        assert np.isfinite(a).all() and dz>0 and a.std()>0,p
    err=abs(np.fft.ifft2(np.fft.fft2(a))-a).max()
    dest=out/p.parent.name
    dest.mkdir(exist_ok=True)
    np.save(dest/(p.stem+'.npy'),a)
    rows.append([str(p),*a.shape,dx,dy,dz,a.min(),a.max(),err])
with open(out/'qc.csv','w') as f:
    w=csv.writer(f)
    w.writerow('file height width dx_A dy_A dz min_Hz max_Hz fft_error_Hz'.split())
    w.writerows(rows)
print(len(rows),max(r[-1] for r in rows))
