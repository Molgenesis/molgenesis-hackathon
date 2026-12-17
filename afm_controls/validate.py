"""Consistency checks on data products plus an example of a safe join."""
import csv, json, hashlib, sys, os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
D=Path(__file__).resolve().parent/'dataset'
def read(tag):
    with (D/(tag+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def compare(name,subset):
    with np.load(D/(name+'.npz'),allow_pickle=False) as a:
        assert a['sample_id'].tolist()==[r['sample_id'] for r in subset]
        assert a['pitch_A']==.18 and np.allclose(a['z_A'],np.arange(16)*.1+6.8)
        x=a['noisy_hz']
        assert x.shape==(len(subset),16,28,28) and x.dtype==np.float32 and np.isfinite(x).all()
        assert np.min(x.std(axis=(1,2,3)))>0
        clean=a['clean_hz']
        assert clean.shape==x.shape and np.isfinite(clean).all()
        assert all(hashlib.sha256(c.tobytes()).hexdigest()==r['patch_sha256'] for r,c in zip(subset,clean))
    return x
def validate():
    groups=defaultdict(list)
    result={}; summaries=[]
    for split in ('train','val','test','control','toat_probe'):
        for suffix in (['','_relief'] if split not in ('control','toat_probe') else ['']):
            name=split+suffix
            rows=read(name)
            assert all(r['split']==split and abs(float(r['q_sum_e']))<.003 for r in rows)
            assert all(abs(float(r['outward_x'])**2+float(r['outward_y'])**2-1)<1e-6 for r in rows)
            assert all((r['element']=='H')==(r['label']=='H') for r in rows)
            groups[split]+=rows
            if split!='control':
                sub=read('focus_'+name)
                assert [r for r in rows if r['role']!='context']==sub
                assert len(set(r['label'] for r in sub))==10 or suffix
                panels=defaultdict(list)
                for r in sub:
                    if r['role']=='target':
                        panels[(r['panel'],r['tip'])].append(r)
                for p,l in panels.items():
                    assert len(l)==11 and len(set(x['site_index'] for x in l))==1
                    assert Counter(x['label'] for x in l)==Counter(['H','OH','NH2','CH3','CH2CH3','CHO','COOH','OCH3']+['halogen']*3)
                    assert sorted(x['element'] for x in l if x['label']=='halogen')==['Br','Cl','F']
                    if not suffix:
                        # The scan origin moves by 8 px when we expand a centered field by 16 px.
                        pose=np.array([[float(x[k])-(int(x['frame_pixels'])-1)/2 for k in ('row_px','column_px')]
                              +[float(x[k]) for k in ('outward_x','outward_y')] for x in l])
                        assert np.allclose(pose,pose[0],rtol=0,atol=1e-10),p
                fx=compare('focus_'+name,sub)
            x=compare(name,rows)
            if split!='control':
                assert np.array_equal(fx,x[[j for j,r in enumerate(rows) if r['role']!='context']])
                del fx
            if split in ['test','control']:
                with np.load(D/('stress_'+name+'.npz')) as s:
                    idx=[i for i,r in enumerate(rows) if r['tip']=='0']
                    assert s['sample_id'].tolist()==[rows[i]['sample_id'] for i in idx]
                    assert np.array_equal(s['valid'],np.isclose(s['z_map_A'],s['nominal_A']))
                    v=s['valid']
                    assert v.any() and (~v).any()
                    assert np.array_equal(s['mixed_hz'],np.where(v,x[idx,0],x[idx,10]))
                    for k in ('inward2_hz','outward2_hz'):
                        assert s[k].shape==(len(idx),3,28,28) and np.isfinite(s[k]).all()
                        assert not np.array_equal(s[k],x[idx][:,[0,5,10]])
                    result['stress_'+name]=dict(n=len(idx),mixed=int((~v).any((1,2)).sum()))
            del x
    for field in ('mol_id','smiles','core','sample_id','patch_sha256','panel'):
        seen={}
        for split,rows in groups.items():
            for r in rows:
                prior=seen.setdefault(r[field],split)
                assert prior==split or (field in ('mol_id','smiles') and prior=='control' and split=='toat_probe'),(field,r[field])
    probe=groups['toat_probe']
    assert len(set(r['smiles'] for r in probe) & set(r['smiles'] for r in groups['control']))==2
    assert set(Counter((r['stack'],r['tip']) for r in probe if r['label']=='C=O').values())=={3}
    assert sum(r['label']=='C=O' for r in probe)==44*2*3
    with np.load(D/'train_shifts.npz') as data:
        assert data['sample_id'].tolist()==[r['sample_id'] for r in groups['train']]
        assert list(data['forward_px'])==[-2,2,0,0] and list(data['left_px'])==[0,0,-2,2]
        assert np.allclose(data['z_A'],[6.8,7.3,7.8])
        a=data['noisy_hz']
        assert a.shape==(5060,4,3,28,28) and np.isfinite(a).all()
        # A two-pixel shift moves the overlapping interior by exactly two samples.
        n=0
        for tag in ('train','train_relief'):
            with np.load(D/(tag+'.npz')) as orig:
                c=orig['noisy_hz'][:,[0,5,10]]
            b=a[n:n+len(c)]
            assert np.allclose(c[...,:-2],b[:,0,...,2:],atol=2e-5)
            assert np.allclose(c[...,2:],b[:,1,...,:-2],atol=2e-5)
            assert np.allclose(c[:,:,:-2,:],b[:,2,:,2:,:],atol=2e-5)
            assert np.allclose(c[:,:,2:,:],b[:,3,:,:-2,:],atol=2e-5)
            n+=len(c)
        del a,b,c
    allrows=sum(groups.values(),[])
    assert len({r['sample_id'] for r in allrows})==len(allrows)
    for split,rows in groups.items():
        bylabel=Counter(r['label'] for r in rows)
        focus=Counter(r['label'] for r in rows if r['role']!='context')
        assert len(bylabel)==10 or split=='control'
        num=lambda key:len({r[key] for r in rows})
        assert num('stack')*2==len({(r['stack'],r['tip']) for r in rows})
        result[split]=dict(geometries=num('stack'),stacks=2*num('stack'),cores=num('core'),graphs=num('mol_id'),sites=len(rows),
            unique_clean=num('patch_sha256'),classes=bylabel,focus=focus,
            hydrogen_above_ring_mean_05=sum(r['label']=='H' and float(r['neighbor_z_vs_ring_mean_A'])>.5 for r in rows),
            hydrogen_below_ring_mean_05=sum(r['label']=='H' and float(r['neighbor_z_vs_ring_mean_A'])<-.5 for r in rows),
            hydrogen_local_plane_05=sum(r['label']=='H' and float(r['neighbor_local_plane_distance_A'])>.5 for r in rows),
            hydrogen_bond_up_05=sum(r['label']=='H' and float(r['delta_z_bond_A'])>.5 for r in rows),
            shift_max=max(float(r['anchor_shift_A']) for r in rows))
        print(split,result[split],flush=True)
    assert sum(result[k]['geometries'] for k in groups)==580
    print('Stress:',{k:v for k,v in result.items() if k.startswith('stress')})
    if (D/'h2pc_sensitivity.npz').exists():
        with np.load(D/'h2pc_sensitivity.npz') as data:
            rows=read('h2pc_sensitivity')
            assert len(rows)==len(set(data['sample_id']))==300
            assert data['sample_id'].tolist()==[r['sample_id'] for r in rows]
            assert data['noisy_hz'].shape==data['original_noisy_hz'].shape==(300,16,28,28)
            assert np.isfinite(data['noisy_hz']).all() and np.isfinite(data['original_noisy_hz']).all()
            assert all(abs(float(r['replacement_charge']))<.001 for r in rows)
            assert all(abs(float(r['original_charge'])+6)<.003 for r in rows)
            result['h2pc_sensitivity']=dict(pairs=len(rows),graphs=len(set(r['mol_id'] for r in rows)))
    else:
        raise FileNotFoundError('h2pc_sensitivity.npz')
    (D/'counts.json').write_text(json.dumps(result,indent=2))
    print('Validation passed')
if __name__=='__main__':validate()
