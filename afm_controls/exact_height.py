"""Recompute the equal-ring-height views directly in PPAFM, plus one unseen probe.

Collect only the registered target and bare-site crops. All inputs are in the GitHub handoff.
"""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import generate as g
import numpy as np
from scipy.ndimage import map_coordinates
from engine.site_patches import site_grid
from height_match import OUT, DATA, SPLITS, table, check

CACHE = Path('tmp') / 'direct_ring'
Z_IDS = [0,2,4]


def cases(tag):
    import csv
    check(tag)
    fields = {m['uid']:m for m in map(json.loads,(DATA/'fields.jsonl').read_text().splitlines()) if m['split']==tag}
    index = {r['sample_id']:r for r in table(tag)}
    with (OUT/f'{tag}.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(OUT/f'{tag}.npz') as data:
        z=data['source_z_A']
    lookup={(r['panel'],r['arm'],r['tip']):i for i,r in enumerate(rows)}
    for i,r in enumerate(rows):
        if r['tip']!='0':
            continue
        j=lookup[r['panel'],r['arm'],'1']
        assert np.allclose(z[i],z[j])
        target=index[r['sample_id']]
        background=index[r['background_id']]
        assert target['stack']==background['stack']==index[rows[j]['sample_id']]['stack']
        yield fields[target['stack']],target,background,float(z[i,0]),i,j


def crop(view,row):
    kw={k:float(row[k]) for k in ['row_px','column_px','outward_x','outward_y']}
    grid,valid=site_grid(kw,view.shape)
    if not valid.all():
        raise ValueError('Clipped crop')
    return np.stack([map_coordinates(frame,grid,order=1,prefilter=False) for frame in view])


def simulate(job):
    md,target,back,start,i,j=job
    path=CACHE/(md['uid']+'.npz')
    if path.exists():
        with np.load(path) as a:
            assert a['z0']==start and str(a['parent_sha256'])==md['sha256']
        return
    xyz=np.asarray(md['coords_A'])
    ads=g.AdsorbedMolecule(md['smiles'],md['symbols'],xyz,np.asarray(md['charges']))
    settings,n=g.configs(md,xyz)
    assert n==md['pixels'] and [c.klat for c in settings]==md['klat']
    assert [round(c.amplitude*50) for c in settings]==md['amplitude_pm']
    settings.append(replace(settings[0],klat=.42,amplitude=1.30))
    configs=[replace(c,scan_min=(*c.scan_min[:2],start),scan_max=(*c.scan_max[:2],start+.4)) for c in settings]
    fields=g.run_ppafm_scans(ads,configs,'direct')
    assert all(x.shape==(5,n,n) and np.isfinite(x).all() for x in fields)
    patches=np.stack([[crop(x,target),crop(x,back)] for x in fields])
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,crops=patches,z0=start,parent_sha256=md['sha256'])
    tmp.replace(path)


def pack(tag,jobs):
    count=2*len(jobs)
    both=np.empty((count,2,5,28,28),dtype='f4')
    unseen=np.empty((len(jobs),2,5,28,28),dtype='f4')
    for t,(md,_,_,_,i,j) in enumerate(jobs):
        with np.load(CACHE/(md['uid']+'.npz')) as file:
            both[i],both[j],unseen[t]=file['crops']
    ix=[job[-2] for job in jobs]
    assert np.isfinite(both).all() and np.isfinite(unseen).all()
    with np.load(OUT/f'{tag}.npz') as a:
        ids=a['sample_id']
        z=a['ring_z_A'][:,0,None]+np.arange(5)*.1
        assert np.allclose(z[:,Z_IDS],a['ring_z_A'])
        np.savez(OUT/f'direct_{tag}.npz',sample_id=ids,unseen_parent_id=ids[ix],
                 ring_z_A=z,area=['target','background'],pitch_A=.18,clean_hz=both,
                 unseen_clean_hz=unseen,unseen_klat=.42,unseen_amplitude_pm=65)
        print(tag,both.shape,unseen.shape,flush=True)


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    pilot='--pilot' in sys.argv
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag in SPLITS:
            tasks=list(cases(tag))
            if pilot:
                tasks=tasks[:2]
            for i,_ in enumerate(pool.map(simulate,tasks)):
                if (i+1)%25==0:print('FINISHED',tag,i+1,flush=True)
            if not pilot:
                pack(tag,tasks)
            else:
                print('Pilot',tag,'ok',flush=True)
