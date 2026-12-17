"""Illustrative all-site training with the H decision separated from group typing. No real-data tuning."""
from load_sites import load,read_tag,D
from evaluate import features,truth
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,roc_curve,confusion_matrix
import numpy as np
import csv,json
def forest():
    return ExtraTreesClassifier(n_estimators=180,class_weight='balanced',n_jobs=2,random_state=20261218)
def main():
    x,y,r=load()
    with np.load(D/'train_shifts.npz') as data:
        assert data['sample_id'].tolist()==[q['sample_id'] for q in r]
        jitter=data['noisy_hz']
    X=np.concatenate([features(x)]+[features(jitter[:,j]) for j in range(4)])
    Y=np.tile(y,5)
    del x,jitter
    binary=forest().fit(X,Y!='H')
    grouped=forest().fit(X[Y!='H'],Y[Y!='H'])
    x,y,r=load('val')
    z=binary.predict_proba(features(x))[:,1]
    f,t,h=roc_curve(y!='H',z)
    thresh=float(h[np.argmax(t-f)])
    print('Validation cutoff',thresh)
    report={'threshold_from_validation':thresh}
    predictions=[]
    def evaluate(key,x,r):
        z=features(x)
        present=binary.predict_proba(z)[:,1]
        type_choice=grouped.predict(z)
        calls=np.where(present>=thresh,type_choice,'H')
        y=truth(r)
        classes=['H']+list(grouped.classes_)
        mat=confusion_matrix(y,calls,labels=classes)
        pos=mat.sum(axis=1)>0
        sub=y!='H'
        item=dict(samples=len(r),auc=float(roc_auc_score(sub,present)),classes=classes,
                  macro_recall=float(np.mean(np.diag(mat)[pos]/mat.sum(1)[pos])),
                  conditional_correct=int((type_choice[sub]==y[sub]).sum()),
                  end_to_end_correct_on_substitutions=int((calls[sub]==y[sub]).sum()),
                  substituted=int(sub.sum()),false_positives=int((calls[~sub]!='H').sum()),
                  missed=int((calls[sub]=='H').sum()),confusion_true_by_pred=mat.tolist())
        report[key]=item
        print(key,round(item['auc'],3),round(item['macro_recall'],3),item['conditional_correct'],item['end_to_end_correct_on_substitutions'],item['substituted'],item['false_positives'],item['missed'])
        for row,score,w,p in zip(r,present,type_choice,calls):
            predictions.append(dict(sample_id=row['sample_id'],set=key,core=row['core'],label=row['label'],
                score_substituted=score,if_substituted=w,final=p))
    evaluate('val',x,r)
    x,y,r=load('test')
    evaluate('test',x,r)
    for k in ['control','toat_probe']:
        x,r=read_tag(k)
        evaluate(k,x,r)
    (D/'two_stage.json').write_text(json.dumps(report,indent=2))
    with (D/'two_stage_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=predictions[0])
        writer.writeheader()
        writer.writerows(predictions)
if __name__=='__main__':main()
