"""Exercise the ID join and archive integrity checks with generated data."""
from pathlib import Path
import io, sys, tempfile, zipfile, hashlib
import numpy as np
import audit, patch_data
from inspect_sites import read_sites

root=Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches'
t=audit.load(root)
b=next(b.copy() for b in t['batches'] if b['batch']=='232')
rows=t['catalog']
ids=[v['sample_id'] for v in rows if v['batch']=='232']
def generate(ids):
    buf=io.BytesIO()
    ramp=np.arange(100,dtype='f')[:,None,None,None]+np.linspace(0,1,16*28*28,dtype='f').reshape(1,16,28,28)
    np.savez_compressed(buf,sample_id=ids[::-1],noisy_hz=ramp[::-1],clean_hz=ramp[::-1]*2,valid=np.ones((100,28,28),bool))
    return buf.getvalue()

with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'MolGenesis_sites_232.zip'
    data=generate(ids)
    with zipfile.ZipFile(audit.one(root,'MolGenesis_SF_index.zip')) as index,zipfile.ZipFile(p,'w') as archive:
        prefix='index/MolGenesis_complex_232/'
        for table in ('site_labels','manifest','signals'):
            archive.writestr(prefix+table+'.csv',index.read(prefix+table+'.csv'))
        archive.writestr(prefix+'patches.npz',data)
    for digest in [audit.sha(p),hashlib.sha256(data).hexdigest()]:
        b['patches_sha256']=digest
        a=patch_data.fetch(Path(d),b,rows,'noisy')
        assert all(a[k][0,0,0]==i for i,k in enumerate(ids))
    b['patches_sha256']='bad'
    try: read_sites(p,b,rows)
    except ValueError: pass
    else: raise AssertionError('Accepted changed digest')
    try: patch_data.array_data(generate(ids[:-1]+[ids[0]]),ids,'clean')
    except ValueError: pass
    else: raise AssertionError('Accepted duplicate ID')
print('PASS. Generated fixture only. Row order, checksums and duplicate IDs checked.')
