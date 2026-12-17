import csv,json,sys
from pathlib import Path
import numpy as np
from score import compare, product, digest

def rows(path):
    with open(path/'folds.csv') as f: return list(csv.DictReader(f))

def verify(out,baseline):
    a=rows(out);b=rows(baseline)
    r=json.loads((out/'run.json').read_text())
    ref=json.loads((baseline/'run.json').read_text())
    assert r['pair']==ref['pair'] and r['manifest']==ref['manifest']
    assert len(a)==len(b)==240
    keys=['series','scan','pm','fit_half','mode']
    assert [[v[k] for k in keys] for v in a]==[[v[k] for k in keys] for v in b]
    diff=max(abs(float(v[k])-float(w[k])) for v,w in zip(a,b) for k in ['gas_ncc','alt_ncc','delta'])
    print('Maximum absolute difference against CPU baseline',diff)
    assert diff<1e-4, 'Check for near-tied poses or backend differences before pooling results'
    for v in a:
        assert int(v['points'])>=100
        assert abs(float(v['alt_ncc'])-float(v['gas_ncc'])-float(v['delta']))<1e-6
        if v['mode']=='shared':
            assert all(v['gas_'+k]==v['alt_'+k] for k in ['angle','dx','dy','layer'])
    print('PASS. Scores, shared pose, shared layer and input hashes match the benchmark.')

def controls():
    from score import projections,observations,correlations
    import torch
    torch.set_num_threads(2)
    a=np.load('control/pair.npz')['maps']
    def go(maps,chunk):
        x,y,p,t,g=projections(maps,'cpu',chunk)
        f,m=observations(Path('scans/H2Pc_82.npz'),x,y)
        r=correlations(t,g,np.stack([f,f]),m).reshape(2,1,2,3,11,900)
        # Compare one computed masked correlation with a separate NumPy calculation.
        s=torch.nn.functional.grid_sample(t,g[0][None],align_corners=True)[0,3,0].numpy()
        assert abs(r[0,0,0,0,3,0]-np.corrcoef(s[m[0]],f[m[0]])[0,1])<1e-5
        return np.array([v['delta'] for v in compare(r,p,'test',['82'],m[None])])
    x=go(a,32);y=go(a[::-1].copy(),48);z=go(a[[0,0]],32)
    assert np.max(abs(x+y))<1e-5 and np.max(abs(z))<1e-6
    print('PASS. Null pair, reversed pair, independent masked NCC and chunk-size checks.')

if __name__=='__main__':
    if len(sys.argv)==1: controls()
    else: verify(Path(sys.argv[1]),Path('baseline'))
