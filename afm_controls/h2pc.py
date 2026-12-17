"""Re-simulate archived trans-H2Pc poses under a different charge model."""
import generate as g
import csv, io, json, zipfile, time, hashlib
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.ndimage import gaussian_filter
from engine.site_patches import extract_patch
from engine.simulation.afm_engine import run_ppafm_scan
from functools import lru_cache
SOURCE=Path('../molgenesis-hackathon/data/MolGenesis_site_run')
DEST=Path('h2pc')
DEST.mkdir(exist_ok=True)
@lru_cache(maxsize=3)
def archive(name):
    return zipfile.ZipFile(SOURCE/name)
def old_noise(stack,cfg,seed):
    # Same settings and RNG order as the archived simulator.
    rng=np.random.default_rng(seed)
    noisy=np.empty_like(stack)
    for k,img in enumerate(stack):
        a=gaussian_filter(img,sigma=cfg.psf_sigma_px)
        span=max(float(np.percentile(a,99.5)-np.percentile(a,.5)),.3)
        row=gaussian_filter(rng.normal(0,cfg.row_flicker_ratio*span,(len(img),1)),sigma=1.)
        noisy[k]=a+row+rng.normal(0,cfg.detector_noise_ratio*span,a.shape)
    return noisy
def redo(row):
    uid=row['sample_id']
    out=DEST/(uid+'.npz')
    if out.exists(): return 'cached'
    z=archive(row['archive'])
    prefix=Path(row['archive']).stem+'/'+uid+'/'
    meta=json.loads(z.read(prefix+'metadata.json'))
    block=z.read(prefix+'structure.sdf').decode()
    m=Chem.MolFromMolBlock(block,removeHs=False)
    assert m and Chem.GetFormalCharge(m)==0
    assert [a.GetSymbol() for a in m.GetAtoms()]==meta['symbols']
    assert Chem.MolToSmiles(Chem.RemoveHs(m))==Chem.MolToSmiles(Chem.MolFromSmiles(meta['smiles']))
    xyz=np.array(meta['coords_A'])
    assert np.allclose(m.GetConformer().GetPositions(),xyz,atol=.00011)
    # Verify opposite inner NH positions in every molecule, ignoring peripheral amino groups.
    nh=[a.GetIdx() for a in m.GetAtoms() if a.IsInRing() and a.GetSymbol()=='N' and a.GetTotalNumHs(True)==1]
    assert len(nh)==2 and Chem.GetDistanceMatrix(m)[tuple(nh)]==8
    q0=np.array(meta['charges_mmff94_e'])
    assert abs(q0.sum()+6)<.003
    AllChem.ComputeGasteigerCharges(m,throwOnParamFailure=True)
    q=np.round([a.GetDoubleProp('_GasteigerCharge') for a in m.GetAtoms()],5)
    assert np.isfinite(q).all() and abs(q.sum())<.001
    cfg=g.replace(g.batch_config(True),klat=meta['klat_N_m'],amplitude=meta['amplitude_pm']/50)
    assert meta['scan']['shape']==[16,128,128] and list(cfg.scan_min)==meta['scan']['origin_xyz_A']
    def simulate(charges):
        return run_ppafm_scan(g.AdsorbedMolecule(meta['smiles'],meta['symbols'],xyz,charges),cfg,tag='trans')
    old=np.load(io.BytesIO(z.read(prefix+'df_clean.npy')))
    old_exp=np.load(io.BytesIO(z.read(prefix+'df_exp.npy')))
    olddiff=float(abs(old_noise(old,cfg,meta['noise_seed'])-old_exp).max())
    assert olddiff<1e-4,olddiff
    replay=-1
    if row['variant']=='base' and row['site_group']=='H' and row['panel_id'].endswith('p00'):
        replay=float(abs(simulate(q0)-old).max())
        assert replay<1e-4,replay
    new=simulate(q)
    assert new.shape==old.shape and np.isfinite(new).all()
    patch,valid=extract_patch(old_exp,row)
    updated,_=extract_patch(old_noise(new,cfg,meta['noise_seed']),row)
    assert valid.all()
    tmp=out.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,df_hz=new,coords_A=xyz,charges=q,old_charges=q0,original_patch=patch,
                 new_patch=updated,old_noise_maxdiff=olddiff,replay_maxdiff=replay,
                 symbols=meta['symbols'],old_to_new_rms=np.sqrt(np.mean((old-new)**2)))
    tmp.replace(out)
    return 'ok'
def run(row):
    try:return redo(row)
    except Exception:return g.traceback.format_exc()
if __name__=='__main__':
    with (SOURCE/'catalog.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['core']=='H2Pc' and int(r['batch']) in (116,170,224)]
    assert len(rows)==len(set(r['sample_id'] for r in rows))==300
    with (DEST/'source_index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    rows.sort(key=lambda r:(r['site_group'] not in ['H','OH','NH2'],r['sample_id']))
    if '--pilot' in g.sys.argv:
        rows=[next(r for r in rows if r['panel_id']=='b116p00' and r['variant']=='base' and r['site_group']==k) for k in ('H','OH','NH2')]
    start=time.monotonic()
    with g.ProcessPoolExecutor(max_workers=3) as pool:
        for i,(r,result) in enumerate(zip(rows,pool.map(run,rows)),1):
            if i%10==0 or len(rows)<5 or result not in ('ok','cached'):
                print(i,round(time.monotonic()-start,1),r['sample_id'],result,flush=True)
