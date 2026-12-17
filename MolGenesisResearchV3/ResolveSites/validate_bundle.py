"""Check the supplied reports and the saved checkpoint on CPU."""
from pathlib import Path
import numpy as np
import csv,json,torch
from local_model import LABELS,net
def records(path):
    with open(path) as f:return list(csv.DictReader(f))
common=None
for d in ['pilot_cpu','pilot_cpu_2027','pilot_cpu_2028','ridge_cpu']:
    prefix='ridge' if d=='ridge_cpu' else 'pilot'
    vals=records(Path(d)/(prefix+'_predictions.csv'))
    stats=json.loads((Path(d)/(prefix+'_summary.json')).read_text())
    ids={(r['sample_id'],r['fold'],r['truth']) for r in vals}
    assert len(ids)==len(vals)==80 and (common is None or ids==common)
    common=ids
    for m in ['closest','stack']:
        assert all((r[m]==r['truth'])==(int(r[m+'_rank'])==1) for r in vals)
        assert sum(r[m]==r['truth'] for r in vals)==stats[m]['top1']
        assert sum(int(r[m+'_rank'])<=3 for r in vals)==stats[m]['top3']
v=records('perylene/controls.csv')
assert len(v)==20 and sum(r['truth']==r['control_prediction'] for r in v)==7
assert sum(r['base_prediction']==r['control_prediction'] for r in v)==16
w=torch.load('perylene/perylene.pt',map_location='cpu',weights_only=True)
assert w['labels']==LABELS and w['spatial']==(28,28)
model=net(16);model.load_state_dict(w['state']);model.eval()
assert model(torch.zeros((1,16,28,28))).shape==(1,9)
print('Verified fold and prediction counts, controls and saved weights.')
