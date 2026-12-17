"""Audit Sam's 232–236 index and verify any local archives. Python 3 standard library."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv, io, zipfile, hashlib, json, sys

def one(root, suffix, required=True):
    paths=list(root.glob('*'+suffix))
    if not paths and not required: return None
    if len(paths)!=1: raise ValueError(f'Expected one {suffix} in {root}, found {len(paths)}')
    return paths[0]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''): h.update(buf)
    return h.hexdigest()

def check(ok,why):
    if not ok: raise ValueError(why)

def load(root):
    path=one(root,'MolGenesis_SF_index.zip')
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'damaged index')
        def table(s):
            return list(csv.DictReader(io.StringIO(z.read(s+'.csv').decode('utf-8-sig'))))
        tables={s:table(s) for s in ('catalog','batches','matched_pairs','depth_pairs','swap_pairs')}
        rows=tables['catalog']
        by={r['sample_id']:r for r in rows}
        check(len(by)==len(rows)==500,'Expected 500 unique rows')
        check(len({r[k] for r in rows for k in ('raw_sha256','exp_sha256')})==1000,'Duplicate signal digest')
        splits={'232':'train','233':'train','234':'val','235':'test','236':'train'}
        check({r['batch']:r['split'] for r in tables['batches']}==splits,'Unexpected splits')
        graphs=defaultdict(set)
        for b,s in splits.items():
            f='index/MolGenesis_complex_'+b+'/'
            ids={r['sample_id'] for r in rows if r['batch']==b}
            check(len(ids)==100,'Wrong batch size')
            for name in ('manifest','signals','site_labels'):
                sub=table(f+name)
                check(len(sub)==100 and {r['sample_id'] for r in sub}==ids,'Bad ID join '+name)
                for r in sub:
                    check(all(by[r['sample_id']][k]==v for k,v in r.items()),'Conflicting metadata '+name)
        for r in rows:
            h,base=by[r['h_control']],by[r['base_id']]
            check(h['site_group']=='H' and h['variant']=='base' and all(h[k]==r[k] for k in ('panel_id','site_index','row_px','column_px','outward_x','outward_y')),'Bad H anchor')
            check(base['variant']=='base' and base['smiles']==r['smiles'] and base['site_group']==r['site_group'],'Bad variant link')
            check(r['split']==splits[r['batch']],'Wrong split')
            graphs[r['smiles']].add(r['split'])
        check(all(len(x)==1 for x in graphs.values()),'Graph leakage')
        for name,ka,kb in [('matched_pairs','target_id','alternative_id'),('depth_pairs','lower_id','higher_id'),('swap_pairs','first_id','second_id')]:
            for p in tables[name]:
                a,b=by[p[ka]],by[p[kb]]
                check(a['split']==b['split']==p['split'] and a['batch']==b['batch']==p['batch'],'Pair crossing')
                if name=='matched_pairs': check(a['panel_id']==b['panel_id']==p['panel_id'] and a['site_group']==p['target'] and b['site_group']==p['alternative'],'Pair mismatch')
                if name=='depth_pairs': check(a['smiles']==b['smiles'] and float(p['difference_A'])>0,'Invalid depth contrast')
                if name=='swap_pairs': check(a['smiles']!=b['smiles'] and a['formula']==b['formula']==p['formula'],'Invalid swap')
    return tables

def report(tables):
    rows=tables['catalog']
    for b in tables['batches']:
        s=[r for r in rows if r['batch']==b['batch']]
        print(b['batch'],b['core'],b['split'],len({r['smiles'] for r in s}),'graphs, pilot overlap',sum('pilot' in r['prior_batches'] for r in s))
    print('Target    Base  Variants  Total  Distinct graphs')
    for g in sorted({r['site_group'] for r in rows}):
        s=[r for r in rows if r['site_group']==g]
        n=sum(r['variant']=='base' for r in s)
        print(f"{g:8} {n:5} {len(s)-n:9} {len(s):6} {len({r['smiles'] for r in s}):15}")
    print('Multi-label graphs by queried site',sum(len({r['site_group'] for r in rows if r['smiles']==m})>1 for m in {r['smiles'] for r in rows}))
    print('Train median full RMS in Hz')
    contrasts=defaultdict(list)
    for p in tables['matched_pairs']:
        if p['split']=='train':contrasts[p['target'],p['alternative']].append(float(p['full_rms_Hz']))
    for k,v in contrasts.items():print(*k,len(v),round(median(v),4))

if __name__=='__main__':
    root=Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches'
    report(load(root))
