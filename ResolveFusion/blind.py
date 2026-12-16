"""One preselected experimental map per new compound. See VALIDATION.md."""
import hashlib,sys,csv
from pathlib import Path
src=Path(sys.argv[2]).resolve()
from validate import cat,ids,templates,evaluate,np
out=Path('frozen_predictions.csv')
lock=Path('predictions.sha256')
def digest():return hashlib.sha256(out.read_bytes()).hexdigest()
if sys.argv[1]=='predict':
    if out.exists() or lock.exists():raise FileExistsError('Archive prior run in a separate directory first')
    cal=[float(a['missing_margin']) for a in csv.DictReader(open('audit_cases.csv')) if a['split']=='cal']
    limit=np.quantile(cal,.95,method='higher')
    t,h=templates(cat)
    records=[]
    for f in sorted(src.glob('*.npz')):
        with np.load(f) as q:
            v={k:q[k] for k in ['Hz','pitch','valid','center_yx']}
        assert v['valid'].dtype==bool and np.isfinite(v['Hz'][v['valid']]).all() and v['pitch']>0
        score=evaluate(dict(v,current=np.zeros_like(v['Hz'])),t,h)[0].max(1)/.95
        order=np.argsort(-score)
        margin=score[order[0]]-score[order[1]]
        assert np.isfinite(score).all() and score.max()>-2
        records.append([f.stem,ids[order[0]],float(margin),int(margin>limit),hashlib.sha256(f.read_bytes()).hexdigest()])
    if not records:raise ValueError('No NPZ maps found')
    with out.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample','prediction','margin','accept','map_sha256'])
        w.writerows(records)
    lock.write_text(digest())
    print(digest())
elif sys.argv[1]=='score':
    if digest()!=lock.read_text().strip():raise ValueError('Predictions changed')
    rows=list(csv.DictReader(open(out)))
    key=list(csv.DictReader(open(src)))
    truth={a['sample']:a['truth'] for a in key}
    assert len(key)==len(truth) and set(truth)=={r['sample'] for r in rows}
    assert set(truth.values())<=set(ids)|{'OUTSIDE'}
    for outside in [False,True]:
        sub=[r for r in rows if (truth[r['sample']]=='OUTSIDE')==outside]
        print('Outside' if outside else 'Known',len(sub),'correct top 1',sum(r['prediction']==truth[r['sample']] for r in sub),'accepted',sum(int(r['accept']) for r in sub),'false accepts',sum(r['accept']=='1' and r['prediction']!=truth[r['sample']] for r in sub))
else:raise ValueError('Use predict or score')
