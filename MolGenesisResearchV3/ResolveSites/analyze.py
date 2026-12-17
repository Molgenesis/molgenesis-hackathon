from pathlib import Path
import numpy as np,json,csv,collections,audit
data=audit.load(Path('.'))
cases={v['sample_id']:v for v in data['catalog'] if v['batch']=='235'}
scores=np.load('logits.npy')
labels=json.load(open('run.json'))['labels']
val=json.load(open('validation_stack.json'))
summary=json.load(open('test.json'))
def write(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
raw=list(csv.DictReader(open('test.csv')))
assert len(raw)==100 and {r['sample_id'] for r in raw}==set(cases)
pred={r['sample_id']:r['prediction'] for r in raw}
records=[]
for r,score in zip(raw,scores):
 i=r['sample_id']; c=cases[i]; assert r['truth']==c['site_group'] and r['variant']==c['variant']
 order=[labels[j] for j in np.argsort(-score)]
 assert order[0]==r['prediction']
 records.append(dict(sample_id=i,panel=c['panel_id'],variant=r['variant'],truth=r['truth'],first=order[0],second=order[1],third=order[2],truth_rank=order.index(r['truth'])+1,pilot_overlap=r['pilot_overlap'],base_id=c['base_id'],base_prediction=pred[c['base_id']],stable='' if r['variant']=='base' else int(pred[c['base_id']]==order[0])))
write('ranked.csv',records)
base=[r for r in records if r['variant']=='base']
control=[r for r in records if r['variant']!='base']
for k,v in summary.items():
 if 'top1' not in v:continue
 rows=[r for r in records if r['variant']==k or (k=='base_without_pilot' and r['variant']=='base' and not r['pilot_overlap'])]
 assert len(rows)==v['n'] and all(sum(r['truth_rank']<=n for r in rows)/len(rows)==v['top'+str(n)] for n in (1,3))
groups=[]; matrix=[]
for g in labels:
 r=[v for v in base if v['truth']==g]
 c=collections.Counter(v['first'] for v in r)
 matrix.append(dict(truth=g,**{l:c[l] for l in labels}))
 groups.append(dict(group=g,n=len(r),validation_correct=val['base']['by_group'][g]['correct'],test_correct=c[g],test_top3=sum(v['truth_rank']<=3 for v in r)))
print('matrix',matrix)
write('matrix.csv',matrix);write('groups.csv',groups)
print(groups)
pairs=[]
for tab,l,u in [('swap_pairs','first_id','second_id'),('depth_pairs','lower_id','higher_id'),('matched_pairs','target_id','alternative_id')]:
 for p in data[tab]:
  if p['batch']!='235':continue
  a,b=p[l],p[u];g,h=cases[a]['site_group'],cases[b]['site_group']
  pairs.append(dict(task=tab,a=a,b=b,target1=g,prediction1=pred[a],target2=h,prediction2=pred[b],both_correct=int(g==pred[a] and h==pred[b])))
 assert sum(r['both_correct'] for r in pairs if r['task']==tab)==summary[tab]['both_correct']
write('pairs.csv',pairs)
print('swaps and depth',[(r['target1'],r['prediction1'],r['target2'],r['prediction2']) for r in pairs[:10]])
print('most common',collections.Counter((v['truth'],v['first']) for v in base if v['truth_rank']!=1).most_common(10))
print('controls',len(control),len(set(r['base_id'] for r in control)),len({cases[v['sample_id']]['smiles'] for v in control}),sum(r['stable'] for r in control),sum(r['truth_rank']==1 for r in control))
ctls=[]
for v in ['k025','k050','A50','A70','rot180']:
 r=[x for x in control if x['variant']==v]
 ctls.append(dict(variant=v,n=len(r),stable=sum(x['stable'] for x in r),correct=sum(x['truth_rank']==1 for x in r),top3=sum(x['truth_rank']<=3 for x in r)))
print(ctls)
write('controls.csv',ctls)
print('panels',collections.Counter(v['panel'] for v in base if v['truth_rank']==1))
print('graph total',len(set(cases[v['sample_id']]['smiles'] for v in base)))
