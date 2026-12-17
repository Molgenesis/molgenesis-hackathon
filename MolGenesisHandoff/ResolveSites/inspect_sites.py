"""Inspect a site batch without installing NumPy, extracting files or unpickling."""
from pathlib import Path
import ast, csv, hashlib, io, sys, zipfile
import audit

def read_sites(path,b,rows):
    n=b["batch"]
    prefix='index/MolGenesis_complex_'+n+'/'
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist()))!=len(z.namelist()):raise ValueError("Duplicate members")
        if sum(v.file_size for v in z.infolist())>128*2**20:raise ValueError('Unexpected archive size')
        data=z.read(prefix+'patches.npz')
        expected=b['patches_sha256']
        if hashlib.sha256(data).hexdigest()==expected:scope='patches.npz'
        elif audit.sha(path)==expected:scope='whole ZIP'
        else:raise ValueError('SHA-256 mismatch for both patches.npz and the full ZIP. Check index version.')
        ids=[]
        cat={r['sample_id']:r for r in rows if r['batch']==n}
        for name in ['site_labels','manifest','signals']:
            table=list(csv.DictReader(io.StringIO(z.read(prefix+name+'.csv').decode('utf-8-sig'))))
            keys=[v['sample_id'] for v in table]
            if len(keys)!=len(cat) or set(keys)!=set(cat):raise ValueError('Wrong IDs in '+name)
            for v in table:
                ref=cat[v['sample_id']]
                if any(k not in ref or val!=ref[k] for k,val in v.items()):raise ValueError('Incorrect '+name+' for '+v['sample_id'])
            if name=='site_labels':ids=keys
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.namelist())!=len(set(z.namelist())) or sum(v.file_size for v in z.infolist())>256*2**20: raise ValueError('Unexpected NPZ contents')
    return data,ids,scope

def inspect(root,n):
    t=audit.load(root)
    b=next(v for v in t['batches'] if v['batch']==n)
    path=audit.one(root,'MolGenesis_sites_'+n+'.zip')
    data,ids,scope=read_sites(path,b,t['catalog'])
    print('SHA-256 verified for',scope,'|',len(ids),'catalog IDs verified |',b['core'],b['split'])
    with zipfile.ZipFile(io.BytesIO(data)) as inner:
        for name in inner.namelist():
            with inner.open(name) as f:
                if f.read(6)!=b'\x93NUMPY':raise ValueError('Expected .npy data')
                version=f.read(2)
                size=int.from_bytes(f.read(2 if version[0]==1 else 4),'little')
                if size>65536:raise ValueError('Oversize header')
                info=ast.literal_eval(f.read(size).decode('latin1').strip())
                print(name,info['shape'],info['descr'])
if __name__=='__main__':
    inspect(Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches',sys.argv[2] if len(sys.argv)>2 else '232')
