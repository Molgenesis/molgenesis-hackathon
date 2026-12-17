"""Conservative known-site loader. Unknown schemas fail closed. No H differences."""
import io
import numpy as np
from inspect_sites import read_sites
from pathlib import Path
import audit

def strings(a):
    if a.ndim!=1 or a.dtype.kind not in 'US': raise ValueError('Need a 1D non-object sample ID array')
    return [v.decode('utf-8') if isinstance(v,bytes) else str(v) for v in a.tolist()]

def array_data(data,ids,signal):
    key={'clean':'clean_hz','noisy':'noisy_hz'}[signal]
    with np.load(io.BytesIO(data),allow_pickle=False) as p:
        if set(p.files)!={'sample_id','clean_hz','noisy_hz','valid'}:raise ValueError('Different NPZ schema: '+str(p.files))
        order=strings(p['sample_id'])
        if len(order)!=len(ids) or set(order)!=set(ids):raise ValueError('Failed ID join')
        valid=p['valid']
        if valid.shape!=(len(ids),28,28) or valid.dtype!=np.bool_ or not valid.all():raise ValueError('Invalid mask or incomplete patch')
        a=p[key]
        if a.shape!=(len(ids),16,28,28) or a.dtype!=np.float32:raise ValueError(f'Wrong shape/dtype: {a.shape}, {a.dtype}')
        if not np.isfinite(a).all() or np.any(a.std(axis=(2,3),dtype='d')<=0):raise ValueError('Non-finite or constant data')
        return dict(zip(order,a)),key

def fetch(root,b,rows,signal):
    path=audit.one(root,'MolGenesis_sites_'+b['batch']+'.zip')
    data,ids,scope=read_sites(path,b,rows)
    samples,key=array_data(data,ids,signal)
    print(b['batch'],scope,'verified,',len(samples),'sites using',key,next(iter(samples.values())).shape)
    return samples

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches'
    t=audit.load(root)
    b=next(b for b in t['batches'] if b['batch']=='232')
    fetch(root,b,t['catalog'],sys.argv[2] if len(sys.argv)>2 else 'noisy')
