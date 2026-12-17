"""Run after phase2.py. Uses only recorded acquisition values and integer translations."""
from pathlib import Path
import numpy as np,csv,datetime
from scipy.io import netcdf_file
from scipy.ndimage import gaussian_filter as blur
from scipy.signal import correlate
from PIL import Image,ImageDraw
out=Path('stacks')
out.mkdir(exist_ok=True)
audit={int(r['scan']):r for r in csv.DictReader(open('phase2/audit.csv'))}
def write(name,rows):
    with open(out/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
meta={}
for s,r in audit.items():
    with netcdf_file(Path('Meteorite-'+r['group'])/Path(r['source']).with_suffix('.nc'),mmap=False) as f:
        v=f.variables
        def num(k):return float(v[k].data.item())
        date=datetime.datetime.strptime(v['dateofscan'].data.tobytes().split(b'\0')[0].decode().strip(),'%a %b %d %H:%M:%S %Y')
        meta[s]=dict(scan=s,group=r['group'],date=date.isoformat(),seconds=num('time'),setpoint=num('sranger_mk2_hwi_z_setpoint'),offsetx=num('offsetx'),offsety=num('offsety'),dx_A=num('dx'),dy_A=num('dy'),v2=r['status'],run='',decision='V2 hold' if r['status']=='review' else 'duration or repeated setting review')
# Manually split at acquisition changes, excluded frames and setpoint reversals.
runs={'01a':range(611,630),'02a':range(648,652),'02_mid':[654,656],'02c':range(658,665),'02b_first':[679,680],'02b_late':[684,685,686],'06a':[804,806],'07a':range(824,829)}
for s in (652,683):meta[s]['decision']='very short acquisition'
def ncc(a,b):
    a=a-a.mean()
    b=b-b.mean()
    return (a*b).mean()/(a.std()*b.std())
def register(a,b):
    # Estimate on bandpass, check broader structures separately.
    def band(x):return blur(x,1.5)-blur(x,7)
    d=9
    A=band(a)[d:-d,d:-d]
    A-=A.mean()
    B=band(b)
    def corr(x,y):return correlate(x,y,mode='valid',method='fft')
    ones=np.ones_like(A)
    score=corr(B,A)/np.sqrt(np.maximum(corr(B*B,ones)-corr(B,ones)**2/A.size,1e-14)*(A*A).sum())
    y,x=np.unravel_index(score.argmax(),score.shape)
    dy,dx=d-y,d-x
    left=blur(a,3)[d:-d,d:-d]
    right=blur(b,3)
    before=ncc(left,right[d:-d,d:-d])
    after=ncc(left,right[y:y+A.shape[0],x:x+A.shape[1]])
    good=max(abs(dx),abs(dy))<d and score[y,x]>=.5 and after>=.65 and after>=before-.01
    return int(dy),int(dx),score[y,x],before,after,good
pairs=[]
summary=[]
def save(name,ids,shifts):
    if len(ids)<2:
        meta[ids[0]]['decision']='isolated after screening'
        return
    a=np.stack([np.load(f'phase2/{s}.npy') for s in ids])
    t=np.array(shifts)
    lo=t.max(0)
    hi=t.min(0)+a.shape[1:]
    aligned=np.stack([frame[y:Y,x:X] for frame,(y,x),(Y,X) in zip(a,lo-t,hi-t)])
    z=np.array([meta[s]['setpoint'] for s in ids])
    assert np.all(np.diff(z)>0) and np.isfinite(aligned).all()
    np.savez_compressed(out/(name+'.npz'),scan=ids,setpoint=z,delta_setpoint=z-z[0],shift_yx=t,start_yx=lo-t,Hz=aligned,pitch_yx_A=[meta[ids[0]]['dy_A'],meta[ids[0]]['dx_A']])
    panel=Image.new('RGB',(800,212*((len(ids)+3)//4)),'#102733')
    draw=ImageDraw.Draw(panel)
    for i,(s,b) in enumerate(zip(ids,aligned)):
        meta[s].update(run=name,decision='provisional stack')
        l,h=np.percentile(b,[.5,99.5])
        im=Image.fromarray(np.uint8(np.clip((b-l)*255/(h-l),0,255)))
        im.thumbnail((190,180))
        x,y=i%4*200,i//4*212
        panel.paste(im,(x+(200-im.width)//2,y+5))
        draw.text((x+10,y+187),f'{s}   Z set {z[i]:.2f}',fill='white')
    panel.save(out/(name+'.png'))
    summary.append(dict(run=name,scans=' '.join(map(str,ids)),count=len(ids),height=aligned.shape[1],width=aligned.shape[2],fraction=aligned[0].size/a[0].size))
for name,seq in runs.items():
    cur=[]
    shifts=[]
    for s in seq:
        assert meta[s]['v2']=='candidate'
        if cur:
            p=cur[-1]
            assert all(meta[p][k]==meta[s][k] for k in ('group','offsetx','offsety','dx_A','dy_A'))
            assert meta[s]['date']>meta[p]['date']
            y,x,c,b,a,ok=register(np.load(f'phase2/{p}.npy'),np.load(f'phase2/{s}.npy'))
            trial=a
            if a<=b: y,x,a=0,0,b
            pairs.append(dict(previous=p,scan=s,dy=y,dx=x,band_ncc=c,before=b,trial=trial,after=a,accepted=ok))
            if not ok:
                save(name+'_'+str(cur[0]),cur,shifts)
                cur,shifts=[],[]
        shifts.append(np.add(shifts[-1],[y,x]) if cur else np.array([0,0]))
        cur.append(s)
    save(name+'_'+str(cur[0]),cur,shifts)
write('metadata.csv',list(meta.values()))
write('pairs.csv',pairs)
write('runs.csv',summary)
