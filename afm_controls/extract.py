"""Build focused, context and withheld packs. All images in Hz. No model is fitted here."""
import generate as g
import csv, io, json, hashlib, sys, time
from pathlib import Path
import numpy as np
from rdkit import Chem
from scipy.ndimage import gaussian_filter
from engine.sites import substituent_class
from engine.simulation.complex_batch import build_graph
from engine.simulation.pilot import GROUPS
from engine.site_patches import extract_patch
from noise_profile import roughness

OUT=Path('dataset')
OUT.mkdir(exist_ok=True)
PITCH=.18
Z=np.round(np.arange(16)*.1+6.8,2)
CLASSES=['H','CH3','CH2CH3','OH','NH2','CHO','COOH','OCH3','halogen','C=O']
noise=np.loadtxt('noise_profile.csv',delimiter=',',skiprows=1)
def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def graph(md):
    if md['split']=='control':
        m=Chem.MolFromSmiles(md['smiles'])
        # Canonical SMILES can reorder atoms. Use the original extxyz ordering.
        src=Path(md['input'].replace('\\','/'))
        smi=g.re.search(r'smiles=("[^"]*"|\S+)',src.read_text().splitlines()[1])[1].strip('"')
        m=Chem.MolFromSmiles(smi)
    else:
        case=g.Comparison('site',md['name'],md['core'],((md['focus'],md['group']),)+tuple(md['others']),0,0,0)
        m,_=build_graph(case)
    assert Chem.MolToSmiles(m)==md['smiles']
    m=Chem.AddHs(m)
    assert [a.GetSymbol() for a in m.GetAtoms()]==md['symbols']
    assert {(min(i,j),max(i,j)) for i,j,_ in md['bonds']}=={tuple(sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()])) for b in m.GetBonds()}
    return m

def targets(m,xyz):
    for a in m.GetAtoms():
        if not a.IsInRing() or a.GetSymbol()!='C': continue
        i=a.GetIdx()
        ring=[x.GetIdx() for x in a.GetNeighbors() if m.GetBondBetweenAtoms(i,x.GetIdx()).IsInRing()]
        exo=[x for x in a.GetNeighbors() if x.GetIdx() not in ring]
        if len(ring)!=2 or len(exo)!=1: continue
        b=exo[0]
        j=b.GetIdx()
        lab=substituent_class(m,a,b)
        heavy=[x for x in b.GetNeighbors() if x.GetIdx()!=i and x.GetAtomicNum()>1]
        if lab is None and b.GetSymbol()=='C' and b.GetTotalNumHs(True)==2 and len(heavy)==1 and heavy[0].GetSymbol()=='C' and heavy[0].GetTotalNumHs(True)==3:
            lab='CH2CH3'
        if lab not in CLASSES:continue
        if lab=='C=O': assert b.GetSymbol()=='O' and m.GetBondBetweenAtoms(i,j).GetBondTypeAsDouble()==2
        if lab=='halogen': assert b.GetSymbol() in ('F','Cl','Br')
        if lab=='H': assert b.GetSymbol()=='H'
        nbr=xyz[ring]-xyz[i]
        v=-(nbr[:,:2]/np.linalg.norm(nbr[:,:2],axis=1)[:,None]).sum(0)
        if np.linalg.norm(v)<.2: continue
        v/=np.linalg.norm(v)
        normal=np.cross(*nbr)
        normal/=np.linalg.norm(normal)
        plane=abs((xyz[j]-xyz[i])@normal)
        yield i,j,lab,v,float(plane)
def blur_noise(data,key):
    # Draw once per stack independently of label. Row offsets are shared along each scan line.
    r=np.random.default_rng(g.seed('profile'+key))
    p=noise[r.integers(len(noise))]
    sig=r.uniform(.42,.85)
    a=gaussian_filter(data,sigma=(0,sig,sig))
    span=np.maximum(np.ptp(np.percentile(a,[.5,99.5],axis=(1,2)),axis=0),.3)
    x,y=p[4:6]
    line_sd=np.sqrt(max(0,y*y-x*x))
    dev=r.normal(size=data.shape)*x+r.normal(size=(*data.shape[:2],1))*line_sd
    return (a+dev*span[:,None,None]).astype('f4'),int(p[0]),sig

def patch(stack,xy,uv,offset=0):
    col,row=(stack.shape[-1]-1)*.5+xy/PITCH+offset*uv
    a,valid=extract_patch(stack,dict(row_px=row,column_px=col,outward_x=uv[0],outward_y=uv[1]))
    assert valid.all()
    return a
def read(p):
    with np.load(p,allow_pickle=False) as a:
        return json.loads(str(a['metadata'])),a['coords_A'],a['charges'],a['df_hz']
def extract(p,frame):
    md,xyz,q,data=read(p)
    uid=md['uid']; m=graph(md)
    assert md['pixels']==data.shape[-1] and np.isfinite(data).all() and abs(q.sum()-Chem.GetFormalCharge(m))<.003
    ringz=np.mean([xyz[a.GetIdx(),2] for a in m.GetAtoms() if a.IsInRing()])
    target=list(targets(m,xyz))
    if md['split']!='control':
        lab=next(t[2] for t in target if t[0]==md['focus'])
        assert lab==('halogen' if md['group'] in ('F','Br','Cl') else md['group']),(uid,lab)
    # Pick one extra carbonyl per panel member. Keep other valid sites as context.
    carbon=[i for i,j,l,v,o in target if l=='C=O']
    keep_oxo=carbon[g.seed(uid+'oxo')%len(carbon)] if carbon else -1
    for tip,d in enumerate(data):
        key=uid+str(tip)
        obs,prof,sig=blur_noise(d,key)
        for i,j,lab,v,plane in target:
            focus=(md['focus']==i)
            xy=xyz[i,:2]
            if md['split']!='control' and not md['panel'].startswith('R') and i in frame:
                mid,v=frame[i]
            else: mid=xy
            ident='a'+hashlib.sha256((key+'_'+str(i)).encode()).hexdigest()[:16]
            row=dict(sample_id=ident,split=md['split'],stack=uid,core=md['name'],panel=md['panel'],
                site_index=i,neighbor_index=j,label=lab,element=md['symbols'][j],role='target' if focus else ('carbonyl' if i==keep_oxo else 'context'),
                mol_id=hashlib.sha256(md['smiles'].encode()).hexdigest()[:20],smiles=md['smiles'],geom=md['geom'],surface=md['substrate'],
                tilt_deg=md.get('tilt',''),tip=tip,klat=md['klat'][tip],amplitude_pm=md['amplitude_pm'][tip],
                frame_pixels=md['pixels'],row_px=(len(d[0])-1)*.5+mid[1]/PITCH,column_px=(len(d[0])-1)*.5+mid[0]/PITCH,
                outward_x=v[0],outward_y=v[1],anchor_shift_A=np.linalg.norm(mid-xy),site_z_A=xyz[i,2],
                neighbor_z_A=xyz[j,2],neighbor_z_vs_ring_mean_A=xyz[j,2]-ringz,
                neighbor_local_plane_distance_A=plane,delta_z_bond_A=xyz[j,2]-xyz[i,2],q_sum_e=q.sum(),
                noise_profile_scan=prof,blur_px=sig)
            a=patch(obs,mid,v)
            clean=patch(d,mid,v)
            row['clean_sd0_hz']=float(clean[0].std())
            row['patch_sha256']=hashlib.sha256(clean.tobytes()).hexdigest()
            stress=None
            if tip==0 and md['split'] in ('test','control'):
                x=patch(obs,mid,v,-2)[[0,5,10]]
                y=patch(obs,mid,v,2)[[0,5,10]]
                stress=(x,y)
            yield row,clean,a,stress
def masks(rows,valid):
    """Rectangles in patch space to test mixed height detection. Setpoint is 6.8 A."""
    mixed=[]; zmap=[]
    for r,a in zip(rows,valid):
        rng=np.random.default_rng(g.seed('mask'+r['sample_id']))
        keep=np.ones((28,28),bool)
        if rng.random()<.75:
            keep[:rng.integers(3,23)]=False
            keep=np.rot90(keep,int(rng.integers(4)))
        mixed.append(np.where(keep,a[0],a[10]))
        zmap.append(np.where(keep,Z[0],Z[10]))
    return np.array(mixed),np.asarray(zmap,dtype='f4')
def pack(split,paths,suffix=''):
    records=[];clean=[];obs=[];stress=[];checks=[]
    frame={}
    last=None
    for k,path in enumerate(paths):
        md,xyz,q,d=read(path)
        if md['split']!='control' and md['panel']!=last:
            assert md['group']=='H'
            frame={i:(xyz[i,:2],v) for i,j,lab,v,plane in targets(graph(md),xyz)}
            last=md['panel']
        for r,c,n,st in extract(path,frame):
            if st is not None:
                checks.append(len(records))
                stress.append(st)
            records.append(r); clean.append(c); obs.append(n)
    ids=np.array([r['sample_id'] for r in records])
    assert len(set(ids))==len(ids)
    assert all(r['split']==split for r in records)
    for r in records:
        if split!='control' and r['role']=='target':
            assert r['anchor_shift_A']<.9,(r['stack'],r['anchor_shift_A'])
    tag=split+suffix
    write(OUT/(tag+'.csv'),records)
    def export(name,ix):
        np.savez(OUT/(name+'.npz'),sample_id=ids[ix],noisy_hz=np.stack([obs[i] for i in ix]),
                 clean_hz=np.stack([clean[i] for i in ix]),z_A=Z,pitch_A=np.array(.18))
    export(tag,list(range(len(records))))
    if split!='control':
        ix=[i for i,r in enumerate(records) if r['role']!='context']
        export('focus_'+tag,ix)
        write(OUT/('focus_'+tag+'.csv'),[records[i] for i in ix])
    if stress:
        sub=[records[i] for i in checks]
        mixed,z=masks(sub,[obs[i] for i in checks])
        np.savez(OUT/('stress_'+tag+'.npz'),sample_id=ids[checks],inward2_hz=np.stack([v[0] for v in stress]),
                 outward2_hz=np.stack([v[1] for v in stress]),z_A=Z[[0,5,10]],pitch_A=np.array(.18),
                 mixed_hz=mixed,z_map_A=z,nominal_A=np.float32(Z[0]),valid=np.isclose(z,Z[0]))
    print(tag,len(paths),len(ids),'sites',g.time.ctime(),flush=True)
if __name__=='__main__':
    jobs=list(g.plan())+list(g.holds())
    for split in (sys.argv[1:] or ['train','val','test','control','relief']):
        if split=='relief':
            from relief import jobs as extra
            for subset in ('train','val','test'):
                pack(subset,[Path('raw')/(j['uid']+'.npz') for j in extra() if j['split']==subset],'_relief')
            continue
        probe=split=='pilot'
        if probe: split='train'
        files=[Path('raw')/(j['uid']+'.npz') for j in jobs if j['split']==split]
        if probe: files=files[:22]
        assert all(p.exists() for p in files),[p.name for p in files if not p.exists()]
        pack(split,files,'_pilot' if probe else '')
