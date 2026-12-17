"""Run after preprocess.py on the original 89 scans."""
from pathlib import Path
import numpy as np, csv
from PIL import Image,ImageDraw
out=Path('phase2')
out.mkdir(exist_ok=True)
# Manual inspection of raw contact sheets. Pixel boxes are half open.
boxes={'00':(55,28,246,218),'01':(94,103,251,267),'02':(123,54,292,247),'02b':(28,38,274,282),'06':(200,181,389,367),'07':(26,81,210,229),'08':(24,16,314,200),'09':(92,13,284,184)}
hold={590,591,592,600,601,602,603,604,606,607,645,646,647,657,676,677,678,802,842,845,855,859,860,861,862,863,864,865,866,867,868,593,594,595,596}
def gray(a):
    l,h=np.percentile(a,[.5,99.5])
    return Image.fromarray(np.uint8(np.clip((a-l)*255/(h-l),0,255))).convert('RGB')
def fit(X,a,m):
    m=m.copy()
    for _ in range(5):
        c=np.linalg.lstsq(X[m],a[m],rcond=None)[0]
        r=a-X@c
        m &= abs(r)<max(1e-10,4.5*np.median(abs(r[m])))
    return c
rows=[]
for folder in sorted(Path('processed').glob('Meteorite-*')):
    g=folder.name.split('-')[1]
    prev=None
    for p in sorted(folder.glob('*.npy')):
        s=int(p.stem.split('-')[-4])
        a=np.load(p)
        same='' if prev is None else float((prev==a).mean())
        prev=a
        x0,y0,x1,y1=boxes[g]
        b=a[y0:y1,x0:x1]
        h,w=b.shape
        y,x=np.indices(b.shape)
        X=np.stack([x-(w-1)/2,y-(h-1)/2,np.ones_like(x)],-1)
        edge=(x<.1*w)|(x>=.9*w)|(y<.1*h)|(y>=.9*h)
        # Compare residual MAD on alternating held-out border blocks.
        block=(x//14+y//14)%2
        scores=[]
        for k in (0,1):
            test=edge&(block==k)
            c=fit(X,b,edge&~test)
            def mad(v):return np.median(abs(v-np.median(v)))
            scores.append(mad((b-X@c)[test])/max(mad(b[test]),1e-12))
        c=fit(X,b,edge)
        r=b-X@c
        # Compare the same two pixels within each row before and after a row correction.
        l=np.median(r[:,:12],1)
        right=np.median(r[:,-12:],1)
        def rough(z):return np.median(abs(np.diff(z)))
        ratio=rough(right-l)/max(rough(right),1e-12)
        jump=np.median(abs(np.diff(b,axis=0)),1)
        peak=jump.max()/max(np.median(jump),1e-12)
        status='review' if s in hold or peak>4 or np.any(np.all(b==0,1)) or np.any(np.all(b==0,0)) else 'candidate'
        tilt=max(scores)<.95 and status=='candidate'
        z=r if tilt else b-np.median(b[edge])
        np.save(out/f'{s}.npy',z)
        rows.append([g,s,p.name,status,x0,y0,x1,y1,int(np.all(a==0,1).sum()),float((a==0).mean()),same,peak,ratio,max(scores),int(tilt),*(c if tilt else [0,0,np.median(b[edge])])])
        panel=Image.new('RGB',(800,320),'#132537')
        draw=ImageDraw.Draw(panel)
        full=gray(a)
        ImageDraw.Draw(full).rectangle((x0,y0,x1-1,y1-1),outline='#19eac3',width=3)
        for j,(im,label) in enumerate([(full,'Full scan'),(gray(b),'Selected pixels'),(gray(z),'Tilt removed' if tilt else 'Offset removed')]):
            im.thumbnail((250,250))
            panel.paste(im,(10+j*264+(250-im.width)//2,40+(250-im.height)//2))
            draw.text((10+j*264,294),label,'white')
        draw.text((10,10),f'Meteorite-{g}   /   {s}    {status.upper()}     Independent display ranges',fill='#7fffd4')
        panel.save(out/f'{s}.jpg',quality=92)
with open(out/'audit.csv','w',newline='') as f:
    wr=csv.writer(f)
    wr.writerow('group scan source status x0 y0 x1 y1 zero_rows zero_fraction identical_previous_fraction peak_row_ratio row_trial_ratio worst_plane_ratio tilt_used sx sy offset_Hz'.split())
    wr.writerows(rows)
print(len(rows),sum(r[3]=='candidate' for r in rows),sum(r[14] for r in rows),sum(r[12]<1 for r in rows))
