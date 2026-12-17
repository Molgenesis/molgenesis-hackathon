"""Verify the locally retained simulated fields and store portable simulation metadata."""
import json, csv, hashlib
import numpy as np
from pathlib import Path
from validate import read,digest,D
def build():
    root=D.parent
    files=sorted((root/'raw').glob('*.npz'))+sorted((root/'h2pc').glob('*.npz'))
    expected={r['stack'] for tag in ['train','val','test','train_relief','val_relief','test_relief','control','toat_probe'] for r in read(tag)}
    assert len(expected)==580
    diag={r['sample_id']:r for r in csv.DictReader(open(root/'h2pc/source_index.csv'))}
    assert len(files)==len(expected)+len(diag)==880
    records=[]
    for p in files:
        with np.load(p,allow_pickle=False) as data:
            if p.parent.name=='raw':
                md=json.loads(str(data['metadata']))
                assert md['uid']==p.stem
                expected.remove(p.stem)
                n=md['pixels']
                shape=(2,16,n,n)
                md.pop('molblock',None)
                if md['split']=='control':
                    assert md['input_sha256']==digest(root/md['input'].replace('\\','/'))
            else:
                r=diag.pop(p.stem)
                md=dict(uid=p.stem,split='h2pc_sensitivity',smiles=r['smiles'],symbols=data['symbols'].tolist(),
                    pixels=128,klat=[float(r['klat_N_m'])],amplitude_pm=[int(r['amplitude_pm'])],
                    charge_model='Gasteiger',source_archive=r['archive'],old_charges=data['old_charges'].tolist())
                shape=(16,128,128)
            x=data['df_hz']
            assert x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all()
            assert x.std((-1,-2)).min()>1e-4
            xyz=data['coords_A']
            q=data['charges']
            assert xyz.shape==(len(q),3) and np.isfinite(xyz).all() and abs(q.sum())<.003
            assert len(q)==len(md['symbols'])
            md.update(coords_A=xyz.tolist(),charges=q.tolist(),df_range_hz=[float(x.min()),float(x.max())],
                      df_shape=list(x.shape),sha256=digest(p),path=p.relative_to(root).as_posix())
            records.append(md)
    assert not expected and not diag
    with (D/'fields.jsonl').open('w',encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    print('Fields validated',len(records),'records',sum(len(r['klat']) for r in records),'stacks')
if __name__=='__main__':build()
