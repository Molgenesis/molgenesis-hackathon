"""Independent check using genuine force scans at the requested ring heights and an extra tip.

A sample is one pose at one probe setting. No real images or element priors enter these fits.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
import json
import csv
import hashlib

from height_match import OUT, DATA, ARMS, ROOT, SPLITS, check
from evaluate_height import features


def seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12],16)


def transfer(tag):
    """Match the blur and the additive noise of the interpolated reference for a paired comparison."""
    check(tag)
    with (OUT / f'{tag}.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(OUT / f'{tag}.npz') as data, np.load(OUT/f'direct_{tag}.npz') as direct:
        assert data['sample_id'].tolist()==direct['sample_id'].tolist()
        assert np.allclose(data['ring_z_A'],direct['ring_z_A'][:,[0,2,4]])
        assert direct['area'].tolist()==['target','background']
        assert np.isclose(direct['unseen_klat'],.42) and direct['unseen_amplitude_pm']==65
        actual=direct['clean_hz'][:,0][:,[0,2,4]]
        assert actual.shape==(len(rows),3,28,28) and np.isfinite(actual).all()
        alt=direct['unseen_clean_hz'][:,0][:,[0,2,4]]
        ix=np.flatnonzero([r['tip']=='0' for r in rows])
        assert data['sample_id'][ix].tolist()==direct['unseen_parent_id'].tolist()
        assert alt.shape==(len(ix),3,28,28) and np.isfinite(alt).all()
        approx=data['target_ring_clean_hz']
        relative=np.sqrt(np.mean((actual-approx)**2,axis=(1,2,3)))/(actual.std(axis=(1,2,3))+1e-8)
        def blurred(v):
            return np.stack([gaussian_filter(a,(0,float(r['blur_px']),float(r['blur_px']))) for a,r in zip(v,rows)])
        noise=data['target_ring_hz']-blurred(approx)
        # Compare the same nominal images under independent detector noise for the third tip.
        unseen=[]
        profiles=np.loadtxt(ROOT/'noise_profile.csv',delimiter=',',skiprows=1)
        for k,idx in enumerate(ix):
            r=rows[idx]
            rng=np.random.default_rng(seed('extra-'+r['panel']))
            x,y=profiles[rng.integers(len(profiles))][4:6]
            sigma=rng.uniform(.42,.85)
            rng=np.random.default_rng(seed('extra-'+r['sample_id']))
            # A common scale per height and panel avoids accidentally coding the class in the noise.
            start=k//len(ARMS)*len(ARMS)
            block=alt[start:start+len(ARMS)]
            assert all(rows[idx2]['panel']==r['panel'] for idx2 in ix[start:start+len(ARMS)])
            span=np.ptp(np.percentile(block,[.5,99.5],axis=(-2,-1)),axis=0)
            scale=np.maximum(.3,np.median(span,axis=0))[:,None,None]
            dev=scale*(x*rng.normal(size=alt[k].shape)+np.sqrt(max(y*y-x*x,0))*rng.normal(size=(3,28,1)))
            unseen.append(gaussian_filter(alt[k],(0,sigma,sigma))+dev)
        views={'envelope':features(data['target_envelope_hz']),
               'approx':features(data['target_ring_hz']),
               'direct':features(blurred(actual)+noise),
               'new_probe':features(np.array(unseen,dtype='f4'))}
    return rows, views, ix, dict(n=len(relative),median=float(np.median(relative)),
                                 p95=float(np.percentile(relative,95)),maximum=float(relative.max()))


def main():
    dataset={tag:transfer(tag) for tag in SPLITS}
    report={'direct_vs_interpolated_relative_rms':{k:v[-1] for k,v in dataset.items()},'scores':[]}
    print(report)
    tr,train,_,_=dataset['train']
    predictions=[]
    for fit,keys in [('envelope',['envelope']),('direct',['direct']),('mixed',['envelope','direct']),
                     ('matched_budget',['envelope'])]:
        x=np.concatenate([train[k] for k in keys])
        y=np.tile([r['arm'] for r in tr],len(keys))
        if fit=='matched_budget':
            # Give each training molecule one view of each convention. Alternate which
            # convention gets the nominal tip across panels. No duplication of pixels.
            order=sorted({r['panel'] for r in tr},key=lambda p:seed('mix-'+p))
            use_direct=np.array([int(r['tip'])==order.index(r['panel'])%2 for r in tr])
            assert use_direct.sum()*2==len(y)
            x[use_direct]=train['direct'][use_direct]
        model=ExtraTreesClassifier(n_estimators=180,n_jobs=2,random_state=20261218)
        model.fit(x,y)
        for tag in SPLITS[1:]:
            rows,views,ix,_=dataset[tag]
            for view,features_ in views.items():
                selected=rows if view!='new_probe' else [rows[i] for i in ix]
                truth=np.array([r['arm'] for r in selected])
                pred=model.predict(features_)
                by_core={}
                for row,s in zip(selected,pred):
                    pair=by_core.setdefault(row['core'],[0,0])
                    pair[0]+=int(s==row['arm'])
                    pair[1]+=1
                    predictions.append(dict(parent_id=row['sample_id'],core=row['core'],arm=row['arm'],
                                            fit=fit,view=view,split=tag,predicted=s))
                score=dict(fit=fit,view=view,split=tag,n=len(truth),correct=int(sum(pred==truth)),n_fit=len(y),
                           by_core_correct_total=by_core,classes=ARMS,
                           confusion_true_by_pred=confusion_matrix(truth,pred,labels=ARMS).tolist())
                report['scores'].append(score)
                if tag=='test':
                    print(fit,view,score['correct'],'/',len(truth))
    (OUT/'direct_results.json').write_text(json.dumps(report,indent=2))
    with (OUT/'direct_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=predictions[0])
        w.writeheader()
        w.writerows(predictions)


if __name__=='__main__':
    main()
