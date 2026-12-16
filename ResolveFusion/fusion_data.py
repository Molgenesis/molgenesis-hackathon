"""Generate registered features for synthetic, experimental and blind stacks."""
from benchmark import np, r, templates, gf, ncc, Path, json
from scipy.ndimage import map_coordinates
from functools import lru_cache

CAT=json.loads(Path('catalog.json').read_text())
IDS=[g['id'] for g in CAT]
FAM=np.array([{'hydroxy_pyrene':'pyrene','phenanthrene_alt':'phenanthrene'}.get(g['core'],g['core']) for g in CAT])
CORES=sorted(set(FAM))
GROUP=np.array([('OH+' if g['core']=='hydroxy_pyrene' else '')+g['group'].split('_')[0] for g in CAT])
CAL={'anthracene','fluorene','chrysene','carbazole','terphenyl'}
TEST={'pentacene','biphenyl','naphthalene','pyrene','tetracene','dibenzofuran','PTCDA','H2Pc'}
TRAIN=set(CORES)-CAL-TEST
assert len(CORES)==19 and CAL.isdisjoint(TEST) and len(TRAIN)==6
CACHE=Path('fusion_cache')
CACHE.mkdir(exist_ok=True)
N=len(IDS)
def split(j):return 'train' if FAM[j] in TRAIN else 'cal' if FAM[j] in CAL else 'test'

@lru_cache(None)
def bank():
    t,h=templates(CAT)
    # Peripheral mask around the added atoms or aromatic edge hydrogens.
    masks=[]
    for g in CAT:
        coords=np.array(g['coords'])[:,:2]
        n=g['side_atoms']
        points=coords[:n] if n else coords[np.array(g['elements'])=='H']
        if not len(points):points=coords
        d=((points[:,0,None]-r.x)**2+(points[:,1,None]-r.y)**2).min(0)
        masks.append(d<2.6**2)
    return t,h,np.array(masks)

@lru_cache(None)
def textures():
    # Keep reference and field 02 scans out of style estimation.
    paths=[sorted(Path('maps').glob(f'{k}_*.npz'))[0] for k in ('00','01','03','04','05','06','07','09','10','11')]
    out=[]
    for path in paths:
        with np.load(path) as q:
            a=q['Hz']; v=q['valid']
            a=np.where(v,a,np.median(a[v]))
            high=a-gf(a,.55/float(q['pitch']))
            # Estimate normalized power, discard phase and spatial identities.
            f=np.fft.fftshift(np.abs(np.fft.fft2(high*np.outer(np.hanning(len(a)),np.hanning(a.shape[1])))))
            yy,xx=np.meshgrid(*([np.fft.fftshift(np.fft.fftfreq(64,.4))]*2),indexing='ij')
            amp=map_coordinates(gf(f,1),[len(a)//2+yy*len(a)*q['pitch'],a.shape[1]//2+xx*a.shape[1]*q['pitch']],order=1,mode='nearest')
            out.append(np.fft.ifftshift(amp)/amp.mean())
    return np.array(out)

def generate(j,rep,adapt=False):
    rng=np.random.default_rng(20270401+j*137+rep)
    hard=rep%2
    sim=np.load('library/'+IDS[j]+'.npy')[rng.choice([0,2])]
    angle=rng.uniform(-np.pi,np.pi)
    c,s=np.cos(angle),np.sin(angle)
    shift=rng.uniform(-.95,.95,2)
    shear=rng.uniform(-1,1)*(.08 if hard else .025)
    scale=rng.uniform(.96,1.04)
    style=np.random.default_rng(20280501+j*137+rep)
    qs=[]
    for level in range(3):
        z=level*1.35+rng.uniform(.08,.94)
        k=int(z)
        a=(1-z+k)*sim[k]+(z-k)*sim[k+1]
        y,x=(np.indices((64,64))-31.5)*.4*scale
        dy,dx=shift+rng.uniform(-.38,.38,2)
        y-=dy
        x+=y*shear-dx
        b=r.sample(a,[27.5+(y*c+x*s)/.4,27.5+(x*c-y*s)/.4])
        b=gf(b,1.1 if hard else .5)
        sd=b.std()
        noise=rng.normal(size=b.shape)
        stripe=rng.normal(size=(64,1))
        if adapt:
            amp=textures()[style.integers(len(textures()))]
            texture=np.fft.ifft2(np.fft.fft2(style.normal(size=b.shape))*amp).real
            noise=(noise+texture/texture.std())/np.sqrt(2)
        b+=sd*(noise*(.5 if hard else .15)+stripe*(.18 if hard else .05))
        mask=np.ones(b.shape,bool)
        if hard:
            row=rng.integers(10,50)
            mask[row:row+4]=False
        qs.append(dict(Hz=b,valid=mask,pitch=.4,center_yx=(31.5,31.5)))
    return qs

def frame(q):
    t,h,_=bank()
    v=q['valid']; a=q['Hz']; d=float(q['pitch'])
    if v.dtype!=bool or a.shape!=v.shape or not np.isfinite(a[v]).all() or not (d>0 and v.any() and a[v].std()>0):
        raise ValueError('Invalid Hz map, coverage or pixel pitch')
    cy,cx=q['center_yx']
    coords=[cy+(r.y*np.cos(r.theta)+r.x*np.sin(r.theta)+r.poses[:,1,None])/d,
            cx+(r.x*np.cos(r.theta)-r.y*np.sin(r.theta)+r.poses[:,2,None])/d]
    m=map_coordinates(v.astype(float),coords,order=1,mode='constant')>.99
    good=m.mean(1)>=.70
    if not good.any():raise ValueError('Less than 70% coverage at every pose')
    def smooth(img,sig):
        low,high=np.percentile(img[v],[.2,99.8])
        return gf(np.where(v,np.clip(img,low,high),0),sig/d)/np.maximum(gf(v.astype(float),sig/d),1e-8)
    def get(img):
        u=r.sample(smooth(img,.27),coords)
        return r.unit(np.where(m,u-(u*m).sum(1,keepdims=True)/np.maximum(m.sum(1,keepdims=True),1),0))
    f=get(a); fine=get(a-smooth(a,1.15))
    def score(b,u):
        return b@u.T if m.all() else ncc(b,u,m)
    scores=(.60*score(t,f)+.35*score(h,fine))/.95
    scores[:,~good]=-2
    table=scores.reshape(N,5,36,25).transpose(0,2,1,3).reshape(N,36,125)
    return table.max(2),table.argmax(2),f,fine,m

def features(qs):
    t,h,side=bank()
    frames=[frame(q) for q in qs]
    scores=np.stack([a[0] for a in frames])
    angles=scores.mean(0).argmax(1)
    j=np.arange(N)
    stats=[]
    for table,k,f,fine,m in frames:
        z,offset=divmod(k[j,angles],25)
        pose=25*angles+offset
        mask=m[pose]
        def compare(a,b,v):
            v=v.astype('f')
            def norm(u):return r.unit((u-(v*u).sum(1,keepdims=True)/np.maximum(1,v.sum(1,keepdims=True)))*v)
            return (norm(a)*norm(b)).sum(1)
        pred=t[5*j+z]; obs=f[pose]; target=h[5*j+z]; high=fine[pose]
        local=mask&side
        local=np.where((local.sum(1)>=15)[:,None],local,mask)
        broad=compare(pred,obs,mask); detail=compare(target,high,mask)
        edge=compare(pred,obs,local); edge_detail=compare(target,high,local)
        stats.append(np.stack([table[j,angles],broad,detail,edge,edge_detail,z,
                               r.poses[pose,1],r.poses[pose,2],mask.mean(1)],axis=1))
    return scores.max(2),np.array(stats,dtype='f'),angles

def task(item):
    j,rep,style=item
    key=f'{j:03d}_{rep}_{int(style)}'
    path=CACHE/(key+'.npz')
    if not path.exists():
        a,b,c=features(generate(j,rep,style))
        np.savez_compressed(path,free=a,aligned=b,angles=c)
    return key

def tasks():
    for j in range(N):
        for rep in range(2):
            yield j,rep,False
            if split(j)=='train':yield j,rep,True

def build(workers=2):
    from multiprocessing import Pool
    items=list(tasks())
    with Pool(workers) as pool:
        for i,k in enumerate(pool.imap(task,items)):
            if i%20==0:print(i,len(items),k,flush=True)
if __name__=='__main__':build()
