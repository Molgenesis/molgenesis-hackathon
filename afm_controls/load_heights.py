"""NumPy-only reader for paired and directly simulated ring-height crops. All units are Hz and Å."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'ring_heights'


def load(split='train', view='direct', area='target', clean=True):
    """Return images, heights above ring mean, target labels, and parent metadata.

    The named site in the background image is always H. Returned labels are for the remote
    changed site and enable the negative control. The new probe is reserved for diagnostics.
    """
    if split not in ('train','val','test','toat_probe') or area not in ('target','background'):
        raise ValueError('Unknown partition or area')
    if view not in ('envelope','approx','direct','new_probe'):
        raise ValueError('Unknown height convention')
    if view == 'new_probe' and split=='train':
        raise ValueError('Keep the additional probe outside training')
    with (ROOT/f'{split}.csv').open() as f:
        rows=list(csv.DictReader(f))
    if view in ('direct','new_probe'):
        if not clean:
            raise ValueError('Direct packs contain signed clean Hz. See evaluate_direct.py for noise generation.')
        extra=view=='new_probe'
        if extra:
            rows=[r for r in rows if r['tip']=='0']
        with np.load(ROOT/f'direct_{split}.npz',allow_pickle=False) as a:
            ids=a['unseen_parent_id' if extra else 'sample_id']
            x=a['unseen_clean_hz' if extra else 'clean_hz'][:,list(a['area']).index(area)]
            z=a['ring_z_A']
            if extra:
                index={v:i for i,v in enumerate(a['sample_id'])}
                z=z[[index[v] for v in ids]]
    else:
        with np.load(ROOT/f'{split}.npz',allow_pickle=False) as a:
            ids=a['sample_id']
            prefix=area + ('_ring' if view=='approx' else '_envelope')
            x=a[prefix + ('_clean_hz' if clean else '_hz')]
            z=a['ring_z_A'] if view=='approx' else a['envelope_z_A'][None,:] + np.array(
                [float(r['z_offset_A']) for r in rows])[:,None]
    if ids.tolist()!=[r['sample_id'] for r in rows]:
        raise ValueError('Parent ID order mismatch')
    if x.shape!=(*z.shape,28,28) or not np.isfinite(x).all():
        raise ValueError('Invalid array')
    return x,z,np.array([r['arm'] for r in rows]),rows


if __name__=='__main__':
    for split in ['train','val','test','toat_probe']:
        a,za,y,_=load(split,'approx')
        b,zb,t,_=load(split,'direct')
        np.testing.assert_array_equal(y,t)
        np.testing.assert_allclose(za,zb[:,[0,2,4]])
        for view in ['envelope','approx','direct']+(['new_probe'] if split!='train' else []):
            for area in ['target','background']:
                x,z,_,_=load(split,view,area)
                assert np.all(np.diff(z,axis=1)>0)
            print(split,view,x.shape)
