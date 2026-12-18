"""Can a classifier read the substituent from a distant bare site? Frozen split diagnostic."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from height_match import ARMS, OUT, SPLITS, check


def features(x):
    # Keep absolute contrast for a stringent negative control. Pool 4 by 4 spatially.
    return x.reshape(len(x),3,7,4,7,4).mean(axis=(3,5)).reshape(len(x),-1)


def sample(tag):
    check(tag)
    with (OUT / f'{tag}.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(OUT / f'{tag}.npz',allow_pickle=False) as a:
        x={(area,method):features(a[f'{area}_{method}_hz'])
           for area in ('target','background') for method in ('envelope','ring')}
    return rows,x


def main():
    dataset={tag:sample(tag) for tag in SPLITS}
    parents=[{r['core'] for r in rows} for rows, _ in dataset.values()]
    assert len(set.union(*parents))==sum(map(len,parents))
    result=[]
    calls=[]
    for area in ('target','background'):
        for method in ('envelope','ring','both'):
            def selected(tag,mode):
                rows,xx=dataset[tag]
                keep=np.array([area=='target' or float(r['background_distance_A'])>=4.5 for r in rows])
                y=np.array([r['arm'] for r in rows])[keep]
                assert len(set(Counter(y).values()))==1
                return [r for r,k in zip(rows,keep) if k],xx[area,mode][keep],y
            if method == 'both':
                train,x,y=selected('train','envelope')
                alt,x2,y2=selected('train','ring')
                assert train==alt and np.array_equal(y,y2)
                x=np.concatenate([x,x2])
                y=np.concatenate([y,y2])
            else:
                train,x,y=selected('train',method)
            model=ExtraTreesClassifier(n_estimators=180,random_state=20261218,n_jobs=2)
            model.fit(x,y)
            for tag in ('val','test','toat_probe'):
                for view in ('envelope','ring'):
                    rows,a,b=selected(tag,view)
                    pred=model.predict(a)
                    mat=confusion_matrix(b,pred,labels=ARMS)
                    correct=int(np.sum(b==pred))
                    by_core={}
                    for row,expected,call in zip(rows,b,pred):
                        core=row['core']
                        count=by_core.setdefault(core,[0,0])
                        count[0]+=int(expected==call)
                        count[1]+=1
                        calls.append(dict(split=tag,area=area,fit=method,view=view,sample_id=row['sample_id'],
                                          background_id=row['background_id'],core=core,arm=expected,predicted=call))
                    result.append(dict(area=area,fit=method,view=view,split=tag,n_train=len(train),n_train_views=len(y),n=len(b),
                                       correct=correct,accuracy=float(balanced_accuracy_score(b,pred)),
                                       by_core_correct_total=by_core,classes=ARMS,confusion_true_by_pred=mat.tolist()))
                    if tag=='test':
                        print(area,method,'to',view,correct,'/',len(b),by_core)
    (OUT / 'height_results.json').write_text(json.dumps(result,indent=2))
    with (OUT/'height_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=calls[0])
        w.writeheader()
        w.writerows(calls)


if __name__=='__main__':
    main()
