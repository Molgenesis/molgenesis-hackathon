"""Independent AFM controls. Run in this directory with the team's molgenesis environment."""
from pathlib import Path
import os, sys, json, time, hashlib, re, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace, asdict
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
(ROOT/'tmp').mkdir(exist_ok=True)
(ROOT/'raw').mkdir(exist_ok=True)
os.environ.update(TEMP=str(ROOT/'tmp'),TMP=str(ROOT/'tmp'),OMP_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
from engine.simulation.complex_batch import Comparison,prepare,batch_config,_reference_xy
from engine.simulation.molecule import lj_reference_height,AdsorbedMolecule
from engine.simulation.afm_engine import run_ppafm_scans
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import numpy as np
from scipy.spatial.transform import Rotation

# Split by parent before enumeration. Carbonyl labels require an actual exocyclic double bond.
parents=[
('train','naphthoquinone14','O=C1C=CC(=O)c2ccccc21'),
('train','fluorenone','O=C1c2ccccc2-c2ccccc21'),
('train','xanthone','O=c1c2ccccc2oc2ccccc12'),
('train','phthalimide','O=C1NC(=O)c2ccccc21'),
('train','anthraquinone','O=C1c2ccccc2C(=O)c2ccccc21'),
('train','indanone','O=C1CCc2ccccc21'),
('train','coumarin','O=c1ccc2ccccc2o1'),
('train','benzofuran','c1ccc2occc2c1'),
('train','phenazine','c1ccc2nc3ccccc3nc2c1'),
('train','anthracene','c1ccc2cc3ccccc3cc2c1'),
('train','benzimidazolone','O=c1[nH]c2ccccc2[nH]1'),
('train','acenaphthenequinone','O=C1C(=O)c2cccc3cccc1c23'),
('val','phthalic_anhydride','O=C1OC(=O)c2ccccc21'),
('val','acridone','O=c1c2ccccc2[nH]c2ccccc12'),
('val','carbazole','c1ccc2[nH]c3ccccc3c2c1'),
('test','phenanthrenequinone','O=C1C(=O)c2ccccc2-c2ccccc21'),
('test','isatin','O=C1Nc2ccccc2C1=O'),
('test','dibenzofuran','c1ccc2oc3ccccc3c2c1'),
('test','chromone','O=c1ccoc2ccccc12')]
groups=['H','CH3','CH2CH3','OH','NH2','CHO','COOH','OCH3','F','Cl','Br']
def seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:7],16)
def plan():
    for k,(split,name,s) in enumerate(parents):
        m=Chem.MolFromSmiles(s)
        assert m is not None, name
        xy=_reference_xy(s)
        sites=[a.GetIdx() for a in m.GetAtoms() if a.GetSymbol()=='C' and a.GetIsAromatic() and a.GetTotalNumHs()==1]
        a=max(sites,key=lambda i:np.linalg.norm(xy[i]))
        b=max(sites,key=lambda i:np.linalg.norm(xy[i]-xy[a]))
        for panel,idx in enumerate([a,b]):
            pid=f'P{k:02d}{panel}'
            spectator=() if panel==0 else ((a,'CH3'),)
            for g in groups:
                yield dict(name=name,split=split,core=s,panel=pid,focus=idx,group=g,
                           others=spectator,tilt=(-1 if panel==0 else 1)*[0,6,9,7][(k+panel)%4],
                           angle=seed(pid)%360,uid=pid+'_'+g)
def synthetic(job):
    key=job['uid']
    case=Comparison('site',job['name'],job['core'],((job['focus'],job['group']),)+tuple(job['others']),
                    seed(key),job['angle'],job['tilt'])
    mol,ads,meta=prepare(case,min_atom_z=-9.8 if job['panel'].startswith('R') else -4.8)
    job.update(geom='MMFF94',seed=case.seed,smiles=meta['smiles'],substrate='none')
    return mol,ads
def relaxed(job):
    p=Path(job['input'])
    lines=p.read_text().splitlines()
    info=dict(re.findall(r'(\w+)=("[^"]*"|\S+)',lines[1]))
    assert info['converged']=='T' and info['bonds_broken']==info['bonds_formed']=='0' and info.get('desorbed','F')=='F'
    smi=info['smiles'].strip('"')
    m=Chem.AddHs(Chem.MolFromSmiles(smi))
    rows=[s.split() for s in lines[2:] if s.strip()]
    syms=[r[0] for r in rows]
    assert len(rows)==int(lines[0]) and [a.GetSymbol() for a in m.GetAtoms()]==syms
    xyz=np.array([r[1:4] for r in rows],float)
    q=np.array([r[4] for r in rows],float)
    ring=[a.GetIdx() for a in m.GetAtoms() if a.IsInRing()]
    xyz-=xyz[ring].mean(axis=0)
    if info['arm']=='gas':
        _,_,axes=np.linalg.svd(xyz[ring],full_matrices=False)
        axes[2]=np.cross(axes[0],axes[1])
        xyz=xyz@axes.T
        if job['face']=='B': xyz[:,1:]*=-1
    xyz[:,:2]-=.5*(xyz[:,:2].max(0)+xyz[:,:2].min(0))
    xyz[:,2]-=lj_reference_height(xyz,syms)
    job.update(geom=info['calc']+'_'+info['arm'],substrate=info['substrate'] if info['arm']=='surface' else 'none',
               smiles=Chem.MolToSmiles(Chem.RemoveHs(m)),input_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return m,AdsorbedMolecule(smi,syms,xyz.round(4),q.round(5))
def holds():
    for p in sorted(Path('inputs').glob('*/*.extxyz')):
        name=p.name.split('__')[0]
        if p.parent.name=='gas' and name not in ['PP-TI108','TOAT','TOAT-Cl-2Br','PTCDA','PP-TI160']: continue
        if 'converged=T' not in p.read_text().splitlines()[1]: continue
        for f in (['A','B'] if p.parent.name=='gas' and name.startswith('PP-') else [p.stem[-1] if p.parent.name=='surface' else 'A']):
            uid=p.parent.name+'_'+p.stem+'_'+f
            yield dict(name=name,split='control',input=str(p),uid=uid,panel=uid,face=f,focus=-1)
def configs(job,xyz):
    edge=np.abs(xyz[:,:2]).max()+4.9
    n=max(128,16*int(np.ceil((edge/.18+.5)/8)))
    half=round(.09*(n-1),5)
    side=int(np.ceil(half+1.6))
    base=replace(batch_config(True),grid_origin=(-side,-side,1.),grid_a=(2.*side,0.,0.),grid_b=(0.,2.*side,0.),
                 scan_min=(-half,-half,6.8),scan_max=(half,half,8.3))
    if job['panel'].startswith('R') and xyz[:,2].min() < -4.8:
        zlow=float(np.floor(xyz[:,2].min()-.5))
        base=replace(base,grid_origin=(-side,-side,zlow),grid_c=(0.,0.,7.-zlow))
    alt=[(.25,60),(.50,60),(.34,50),(.34,70)][seed(job['panel'])%4]
    return [base,replace(base,klat=alt[0],amplitude=alt[1]/50)],n
def compute(job):
    uid=job['uid']
    path=Path('raw')/(uid+'.npz')
    if path.exists(): return 'cached'
    mol,ads=relaxed(job) if job['split']=='control' else synthetic(job)
    xyz=ads.coords
    assert abs(sum(ads.charges))<.003
    bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.GetBondTypeAsDouble()) for b in mol.GetBonds()]
    lengths=np.array([np.linalg.norm(xyz[i]-xyz[j]) for i,j,_ in bonds])
    assert lengths.min()>.78 and lengths.max()<2.3,(lengths.min(),lengths.max())
    cfgs,n=configs(job,xyz)
    job.update(symbols=ads.symbols,bonds=bonds,formula=rdMolDescriptors.CalcMolFormula(mol),
               explicit_smiles=Chem.MolToSmiles(mol,canonical=False),pixels=n,
               amplitude_pm=[round(c.amplitude*50) for c in cfgs],klat=[c.klat for c in cfgs])
    # Explicit graph in original order for unambiguous site indices
    job['molblock']=Chem.MolToMolBlock(mol,includeStereo=False,kekulize=True) if job['split']!='control' else ''
    data=np.stack(run_ppafm_scans(ads,cfgs,'site'))
    assert data.shape==(2,16,n,n),data.shape
    assert np.isfinite(data).all() and np.std(data,axis=(-1,-2)).min()>1e-4
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as fh:
        np.savez(fh,df_hz=data,coords_A=xyz,charges=ads.charges,metadata=json.dumps(job))
    tmp.replace(path)
    return 'ok'
def run(job):
    try: return compute(job)
    except Exception: return traceback.format_exc()
if __name__=='__main__':
    jobs=list(plan())+list(holds())
    print('planned',len(jobs),flush=True)
    if '--pilot' in sys.argv:
        jobs=[jobs[0],jobs[10],next(j for j in jobs if j['name']=='PP-TI108'),next(j for j in jobs if j['name']=='TOAT-Cl-2Br' and 'surface' in j.get('input',''))]
    clock=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        future={pool.submit(run,j):j for j in jobs}
        for k,f in enumerate(as_completed(future),1):
            status=f.result()
            if status not in ['ok','cached'] or k%12==0 or k==len(jobs) or '--pilot' in sys.argv:
                print(k,round(time.monotonic()-clock,1),future[f]['uid'],status,flush=True)
