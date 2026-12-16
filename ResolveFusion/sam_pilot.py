"""Read Samuel's pilot ZIP in memory. Put this script in ResolveMulti."""
from pathlib import Path
import sys, csv, io, zipfile, json
from multiprocessing import Pool
from functools import lru_cache
from fusion import predict
from fusion_data import np,features

def index(archive):
    with zipfile.ZipFile(archive) as z:
        paths=[s for s in z.namelist() if s.endswith('manifest.csv') and not s.startswith('__MACOSX')]
        if len(paths)!=1:raise ValueError('Expected one manifest')
        file=paths[0]
        rows=list(csv.DictReader(io.StringIO(z.read(file).decode('utf-8-sig'))))
        assert len(set(r['sample_id'] for r in rows))==len(rows)>0
        return file[:-len('manifest.csv')], rows

def load(z,prefix,row):
    p=prefix+row['sample_id']+'/'
    meta=json.loads(z.read(p+'metadata.json'))
    for k in ['sample_id','mol_id','variant','core','group','smiles','formula']:
        if meta[k]!=row[k]:raise ValueError(k)
    scan=meta['scan']
    a=np.load(io.BytesIO(z.read(p+'df_clean.npy')),allow_pickle=False)
    assert a.dtype==np.float32 and list(a.shape)==scan['shape'] and np.isfinite(a).all()
    assert a.ndim==3 and np.all(a.std(axis=(1,2))>0)
    assert scan['axes']==['height (+z)','row (+y)','column (+x)'] and scan['units']=='Hz'
    x,y,z0=scan['origin_xyz_A']
    dx,dy,dz=scan['step_xyz_A']
    assert np.isclose(dx,dy) and min(dx,dy,dz)>0
    assert np.allclose(scan['z_closest_A'],z0+dz*np.arange(len(a)))
    cy,cx=-y/dy,-x/dx
    assert 0<=cy<a.shape[1] and 0<=cx<a.shape[2]
    qs=[dict(Hz=im.astype(float),pitch=dx,valid=np.isfinite(im),center_yx=(cy,cx)) for im in a]
    return a,meta,qs

def run(item):
    archive,prefix,row=item
    with zipfile.ZipFile(archive) as z:
        a,meta,qs=load(z,prefix,row)
    model=json.loads(Path('fusion_results/model.json').read_text())
    summary,ranks=predict(row['sample_id'],*features(qs),model)
    print(row['sample_id'],len(a),summary['leader'],flush=True)
    return dict(sample_id=row['sample_id'],mol_id=row['mol_id'],layers=len(a),formula=row['formula'],
                family=summary['family'],leader=summary['leader'],margin=summary['margin'],
                ranked_ids='|'.join(r['candidate'] for r in ranks))
if __name__=='__main__':
    archive=Path(sys.argv[1]).resolve()
    prefix,rows=index(archive)
    with Pool(2) as pool:
        results=pool.map(run,[(archive,prefix,r) for r in rows],chunksize=1)
    with open('sam_predictions.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
