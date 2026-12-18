"""Fixed-budget height augmentation applied to the project's ten labels, including context.

The training loader needs only NumPy. Its height choices are made once per full image, before
the site crops are classified. All evaluation sets are read without any label-dependent selection.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from load_sites import load, read_tag

ROOT = Path(__file__).resolve().parent
TRAIN_MODES = ('fixed', 'ring_mix', 'random_mix')
WINDOWS = {'close':0,'middle':5,'far':10}


def seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:12],16)


def train_starts(rows, mode, epoch=0):
    """Select one of two tips per geometry for augmentation. Only use on the full training split."""
    if mode not in TRAIN_MODES or not rows or any(r['split']!='train' for r in rows):
        raise ValueError('Expected training rows and a known mode')
    parents = defaultdict(dict)
    for r in rows:
        # The two subtracted terms cancel the neighbor coordinate. The result is minus
        # the mean ring height. The generator provides this value for synthetic training.
        offset=float(r['neighbor_z_vs_ring_mean_A'])-float(r['neighbor_z_A'])
        old=parents[r['panel']].setdefault(r['stack'],offset)
        if abs(old-offset)>1e-6:
            raise ValueError('Inconsistent ring height')
    if len(parents)!=28 or any(len(m)!=11 for m in parents.values()):
        raise ValueError('Expected all 28 panels and 11 arms per panel')
    if mode=='fixed':
        return np.zeros(len(rows),dtype=int)
    lookup={}
    panels=sorted(parents,key=lambda k:seed('panel-'+k))
    for j,panel in enumerate(panels):
        # Swap the augmented tip between epochs. Keep one near scan per geometry.
        changed_tip=(j+epoch)%2
        offsets=parents[panel]
        # The second-highest offset limits the effect of one very tall conformer.
        # This is approximate alignment. Each stack stays within its measured window.
        level=sorted(offsets.values())[-2]+.05
        for stack,offset in offsets.items():
            first=int(np.clip(np.floor(10*(level-offset)+.5+1e-8),0,11))
            if mode=='random_mix':
                first=seed(f'{epoch}-{stack}-z')%12
            lookup[stack,changed_tip]=first
            lookup[stack,1-changed_tip]=0
    return np.array([lookup[r['stack'],int(r['tip'])] for r in rows])


def select(x, starts):
    """Return one signed three-height stack per view. Inputs have 16 frames at 0.1 Å spacing."""
    s=np.asarray(starts)
    if s.ndim==0:
        s=np.repeat(s,len(x))
    if (x.ndim!=4 or x.shape[1]!=16 or s.shape!=(len(x),) or s.dtype.kind not in 'iu'
        or s.min()<0 or s.max()>11):
        raise ValueError('Invalid height index or stack')
    return x[np.arange(len(x))[:,None], s[:,None]+np.array([0,2,4])]


def training_views(mode='random_mix',epoch=0):
    x,y,rows=load('train',layers=None)
    starts=train_starts(rows,mode,epoch)
    return select(x,starts),y,rows,starts


def score(y,pr,classes):
    from sklearn.metrics import roc_auc_score, confusion_matrix
    call=classes[pr.argmax(axis=1)]
    matrix=confusion_matrix(y,call,labels=classes)
    n=matrix.sum(axis=1)
    sub=y!='H'
    return dict(n=len(y),n_sub=int(sub.sum()),correct=int(sum(y==call)),
                sub_correct=int(sum(y[sub]==call[sub])),
                false_positive=int(sum(call[~sub]!='H')),missed=int(sum(call[sub]=='H')),
                auc=float(roc_auc_score(sub,1-pr[:,list(classes).index('H')])),
                macro_recall=float((np.diag(matrix)[n>0]/n[n>0]).mean()),
                classes=classes.tolist(),confusion_true_by_pred=matrix.tolist())


def main():
    from sklearn.ensemble import ExtraTreesClassifier
    from evaluate import features
    models={}
    results={}
    x,y,rows=load('train',layers=None)
    for mode in TRAIN_MODES:
        starts=train_starts(rows,mode)
        model=ExtraTreesClassifier(n_estimators=180, class_weight='balanced', n_jobs=2,random_state=20261218)
        models[mode]=model.fit(features(select(x,starts)),y)
        results[mode]=dict(training_views=len(y),start_histogram=np.bincount(starts,minlength=12).tolist())
    del x
    for tag in ('val','test','control','toat_probe'):
        if tag in ('val','test'):
            x,y,r=load(tag,layers=None)
        else:
            x,r=read_tag(tag,layers=None)
            y=np.array([row['label'] for row in r])
        for name,idx in WINDOWS.items():
            f=features(select(x,idx))
            for mode,model in models.items():
                res=score(y,model.predict_proba(f),model.classes_)
                results[mode].setdefault(tag,{})[name]=res
                print(tag,name,mode,res['sub_correct'],res['n_sub'],res['false_positive'],
                      round(res['auc'],3),round(res['macro_recall'],3),flush=True)
        del x
    (ROOT/'ring_heights/window_transfer.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
