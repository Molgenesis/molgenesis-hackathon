"""Training-only registration variants sampled from the original simulated fields."""
import generate as g
import extract as e
import numpy as np
from pathlib import Path
from validate import read
from itertools import groupby

def make():
    samples=read('train')+read('train_relief')
    dx=[-2,2,0,0]
    dy=[0,0,-2,2]
    dz=[0,5,10]
    out=np.empty((len(samples),len(dx),len(dz),28,28),dtype='f4')
    for key,entries in groupby(enumerate(samples),key=lambda p:p[1]['stack']):
        md,xyz,q,fields=e.read(Path('raw')/(key+'.npz'))
        for tip,group in groupby(entries,key=lambda p:int(p[1]['tip'])):
            data,prof,sig=e.blur_noise(fields[tip],key+str(tip))
            # The site sampler expects 16 heights. Reuse its grid and sample just three.
            from engine.site_patches import site_grid
            from scipy.ndimage import map_coordinates
            for i,r in group:
                assert int(r['noise_profile_scan'])==prof and abs(float(r['blur_px'])-sig)<1e-8
                rec={k:float(r[k]) for k in ['row_px','column_px','outward_x','outward_y']}
                grid,valid=site_grid(rec,data.shape)
                assert valid.all()
                vx,vy=rec['outward_x'],rec['outward_y']
                for j,(f,l) in enumerate(zip(dx,dy)):
                    t=grid+np.array([f*vy+l*vx,f*vx-l*vy])[:,None,None]
                    assert t.min()>=0 and t.max()<=data.shape[-1]-1,key
                    for k,h in enumerate(dz):
                        out[i,j,k]=map_coordinates(data[h],t,order=1,prefilter=False)
    assert np.isfinite(out).all()
    np.savez('dataset/train_shifts.npz',sample_id=np.array([r['sample_id'] for r in samples]),noisy_hz=out,
             forward_px=dx,left_px=dy,z_A=e.Z[dz],pitch_A=e.PITCH)
    print(out.shape,flush=True)
if __name__=='__main__':make()
