"""Fixed data sanity checks. No feature uses the true class, backbone, coordinates or ID."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix,roc_auc_score
import csv, json
from collections import Counter
ROOT=Path(__file__).resolve().parent
D=ROOT/'dataset'
def read(tag):
    with (D/(tag+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    with np.load(D/(tag+'.npz'),allow_pickle=False) as data:
        assert data['sample_id'].tolist()==[r['sample_id'] for r in rows]
        return rows,data['noisy_hz']
def features(x):
    # one normalisation per stack, preserving the change between tip heights
    x=(x-x.mean((1,2,3),keepdims=True))/(x.std((1,2,3),keepdims=True)+1e-6)
    return np.clip(x,-5,5).reshape(len(x),x.shape[1],7,4,7,4).mean((3,5)).reshape(len(x),-1)
def truth(rows):return np.array([r['label'] for r in rows])
def paired(split,prefix='focus_'):
    r,a=read(prefix+split)
    s,b=read(prefix+split+'_relief')
    return r+s,np.concatenate([a,b])
def main():
    report={}
    for name,layers in [('single',[0]),('three',[0,5,10]),('context',[0,5,10]),('augmented',[0,5,10])]:
        tr,x=paired('train','' if name in ('context','augmented') else 'focus_')
        x=x[:,layers]
        if name=='augmented':
            with np.load(D/'train_shifts.npz') as aug:
                assert aug['sample_id'].tolist()==[r['sample_id'] for r in tr]
                shifts=aug['noisy_hz']
                assert shifts.shape==(len(tr),4,3,28,28)
                x=np.concatenate([x]+[shifts[:,i] for i in range(4)])
                del shifts
                tr=tr*5
        model=ExtraTreesClassifier(n_estimators=180,class_weight='balanced',n_jobs=2,random_state=20261218)
        model.fit(features(x),truth(tr))
        del x
        assert len(model.classes_)==10
        def score(key,rows,imgs):
            y=truth(rows)
            pr=model.predict_proba(features(imgs))
            call=model.classes_[pr.argmax(1)]
            mat=confusion_matrix(y,call,labels=model.classes_)
            pos=mat.sum(axis=1)>0
            recall=np.diag(mat)[pos]/mat.sum(1)[pos]
            res={'n':len(y),'correct':int((call==y).sum()),'accuracy':float((call==y).mean()),
                'macro_recall':float(recall.mean()),'detection_auc':float(roc_auc_score(y!='H',1-pr[:,list(model.classes_).index('H')])),
                'graphs':len(set(x['mol_id'] for x in rows)), 'classes':model.classes_.tolist(),'confusion_true_by_pred':mat.tolist()}
            report[name+'_'+key]=res
            print(name,key,len(y),round(res['accuracy'],3),round(res['macro_recall'],3),round(res['detection_auc'],3))
        for split in ['val','test']:
            rows,a=paired(split)
            score(split,rows,a[:,layers])
        if name!='single':
            # Compare matched nominal-tip entries only. These are a subset of the full test.
            stress=[]
            for key in ['test','test_relief']:
                with np.load(D/('stress_'+key+'.npz')) as s:
                    stress.extend(zip(s['sample_id'],s['inward2_hz'],s['outward2_hz']))
            ix={sid:(left,right) for sid,left,right in stress}
            keep=[i for i,r in enumerate(rows) if r['tip']=='0']
            sub=[rows[i] for i in keep]
            score('aligned',sub,a[keep][:,layers])
            for j,label in enumerate(['inward2','outward2']):
                score(label,sub,np.stack([ix[r['sample_id']][j] for r in sub]))
        for split in ['val','test']:
            rows,a=paired(split,'')
            score('all_'+split,rows,a[:,layers])
            del rows,a
        ctrl,c=read('control')
        score('simulated_control',ctrl,c[:,layers])
        del ctrl,c
    (D/'sanity_scores.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
