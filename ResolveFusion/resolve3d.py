"""Field 02. Refit the bare core under each probe condition."""
from hierarchy import graphs, np, Path, json, views, poses, x,y,sample,dump,corr
from rank import disk
from PIL import Image,ImageDraw
manifest=json.loads(Path('probes/manifest.json').read_text())
names=[g['name'] for g in manifest]
labels=list(dict.fromkeys(g['label'] for g in manifest))
groups=[[i for i,g in enumerate(manifest) if g['label']==label] for label in labels]
settings=[(.5,0),(.35,0),(.65,0),(.5,-.05),(.5,.05)]
base=np.array(graphs['pentacene_H']['coords'])[:22,:2]
points=np.column_stack([x,y])
flips=np.array([[1,1],[-1,1],[1,-1],[-1,-1]])
center=base[4]+[0,1.45]
dist=np.linalg.norm(points[None,:,:]-flips[:,None,:]*center,axis=2)
outside=dist.min(0)>2.6
scans=sorted(Path('maps').glob('02_*.npz'))
def bank():
    sims=[]
    for g in manifest:
        n=graphs[g['key']]['side_atoms']
        xy=np.array(g['coords'])[n:n+22,:2]
        u,_,vt=np.linalg.svd(base.T@xy)
        assert np.sqrt(np.mean(((base@u@vt-xy)**2).sum(1)))<.2
        arr=np.load('probes/'+g['name']+'.npy')
        xx,yy=((points*flips[:,None,:])@u@vt).transpose(2,0,1)
        sims.append(np.array([sample(layer,[27.5+yy/.4,27.5+xx/.4]) for layer in arr.reshape(-1,56,56)]))
    return np.array(sims).reshape(len(names),15,5,4,-1)
def render(obs,t,valid,name):
    mask=valid&outside
    def norm(a):return (a-a[mask].mean())/a[mask].std()
    a,b=norm(obs),norm(t)
    strip=Image.new('RGB',(750,250),'white')
    for j,z in enumerate([a,b,a-b]):
        im=np.full((31,31,3),245,dtype=np.uint8)
        v=np.clip(z/3,-1,1)[:,None]
        colors=255*(.5+.5*v)*np.ones(3) if j<2 else 250-abs(v)*np.where(v>0,[15,180,210],[210,140,30])
        im[disk]=np.where(valid[:,None],colors,245)
        pic=Image.fromarray(im).resize((248,248),Image.Resampling.BILINEAR)
        cx,cy=124+center*8/.6
        ImageDraw.Draw(pic).ellipse((cx-35,cy-35,cx+35,cy+35),outline='#00cfa6',width=2)
        strip.paste(pic,(250*j,0))
    strip.save('probes/'+name+'.png')
def run():
    data=[views(np.load(f)) for f in scans]
    templates=bank()
    rows=[]
    for cond in range(15):
        k,q=settings[cond//3]
        pm=50+10*(cond%3)
        bare=templates[0,cond,:,0]
        fits=np.array([np.stack([corr(obs,t,valid&outside) for t in bare],1).reshape(36,125)
                       for obs,_,valid in data])
        angle=fits.max(2).mean(0).argmax()%18  # lock equivalent ends
        assert np.isfinite(fits[:,angle].max(1)).all()
        for side in range(4):
            for j,(obs,_,valid) in enumerate(data):
                offset,h=divmod(fits[j,angle].argmax(),5)
                idx=25*angle+offset
                mask=valid[idx]&(dist[side]<=2.6)
                sims=templates[:,cond,h,side]
                scores=corr(obs[idx],sims,mask)
                assert np.isfinite(scores).all()
                if cond==1 and side==0 and j==0:
                    for name,t in zip(names,sims):render(obs[idx],t,valid[idx],name)
                rows.append(dict(scan=scans[j].stem,pm=pm,k=k,q=q,position=side,angle=10*angle,
                    dy=poses[idx,1],dx=poses[idx,2],height=h,pixels=mask.sum(),**dict(zip(names,scores))))
    dump('scan3d.csv',rows)
    return rows
def summarize(rows):
    vals=np.array([[r[n] for n in names] for r in rows]).reshape(15,4,10,-1)
    avg=np.stack([vals[:,:,:,ids].mean(-1) for ids in groups],-1)
    table=[]
    for i,block in enumerate(avg):
        for s,v in enumerate(block):
            mean=v.mean(0)
            table.append(dict(k=settings[i//3][0],q=settings[i//3][1],pm=50+10*(i%3),position=s,
                leader=labels[mean.argmax()],**dict(zip(labels,mean))))
    dump('settings3d.csv',table)
    # Pair resampling indices across every variant and every condition.
    rng=np.random.default_rng(42)
    draws=rng.integers(10,size=(5000,10))
    result=[]
    for s in range(4):
        v=avg[:,s].mean(0)
        diff=v-v[:,:1]
        boot=diff[draws].mean(1)
        for j,label in enumerate(labels):
            lo,hi=np.percentile(boot[:,j],[2.5,97.5])
            result.append(dict(position=s,group=label,mean=v[:,j].mean(),gain=diff[:,j].mean(),
                 low=lo,high=hi,wins=int((avg[:,s].mean(1).argmax(1)==j).sum())))
    dump('summary3d.csv',result)
    return result,table
if __name__=='__main__':
    rows=run()
    result,table=summarize(rows)
    from dashboard import write
    write(result,table,manifest,graphs)
