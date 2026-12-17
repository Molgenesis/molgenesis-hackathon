"""NumPy-only reader for the labeled site arrays. Select dataset by name, never random split."""
from pathlib import Path
import csv
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent/'dataset'
def read_tag(tag,key='noisy_hz',layers=(0,5,10)):
    with (D/(tag+'.csv')).open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    with np.load(D/(tag+'.npz'),allow_pickle=False) as data:
        if data['sample_id'].tolist()!=[r['sample_id'] for r in rows]:
            raise ValueError(f'ID order mismatch for {tag}')
        x=data[key]
        if layers is not None:
            x=x[:,list(layers)].copy()
    return x,rows

def load(split='train',*,focus=False,layers=(0,5,10),clean=False):
    """Return signed Hz, string labels and rows. Includes _relief examples. Controls excluded."""
    if split not in ('train','val','test'):
        raise ValueError('Use read_tag explicitly for diagnostics.')
    tag=('focus_' if focus else '')+split
    key='clean_hz' if clean else 'noisy_hz'
    a,r=read_tag(tag,key,layers)
    b,s=read_tag(tag+'_relief',key,layers)
    rows=r+s
    return np.concatenate([a,b]),np.array([row['label'] for row in rows]),rows

def shift_training(x,rows,seed):
    """For the complete noisy three-height train split, choose one of five positions per site."""
    with np.load(D/'train_shifts.npz',allow_pickle=False) as data:
        if data['sample_id'].tolist()!=[r['sample_id'] for r in rows] or x.shape!=(len(rows),3,28,28):
            raise ValueError('Expected load("train") in its original order, default three heights')
        rng=np.random.default_rng(seed)
        choice=rng.integers(0,5,len(x))
        take=choice>0
        out=x.copy()
        out[take]=data['noisy_hz'][take,choice[take]-1]
    return out,choice
if __name__=='__main__':
    x,y,rows=load()
    print(x.shape,Counter(y))
    aug,pos=shift_training(x,rows,seed=123)
    assert np.array_equal(aug[pos==0],x[pos==0]) and np.isfinite(aug).all()
    print('Shifted',int((pos>0).sum()),'of',len(y))
    print('Focused validation',load('val',focus=True)[0].shape)
