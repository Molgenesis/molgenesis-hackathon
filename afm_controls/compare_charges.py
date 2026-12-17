"""Frozen, paired sensitivity check with noisy eight-group examples."""
from pathlib import Path
import numpy as np
import csv, json, sys, os
from collections import Counter
import torch
from engine.site_net import load_model, pooled, logits
torch.set_num_threads(2)
out=Path('dataset')
out.mkdir(exist_ok=True)
base=Path('h2pc')
def compare(partial=False):
    with (base/'source_index.csv').open() as f:
        rows=list(csv.DictReader(f))
    if partial: rows=[r for r in rows if (base/(r['sample_id']+'.npz')).exists()]
    old=[];new=[];ids=[];checks=[]
    for r in rows:
        key=r['sample_id']
        with np.load(base/(key+'.npz')) as z:
            assert abs(z['old_charges'].sum()+6)<.003 and abs(z['charges'].sum())<.001
            old.append(z['original_patch']);new.append(z['new_patch']);ids.append(key)
            checks.append(dict(sample_id=key,variant=r['variant'],panel=r['panel_id'],label=r['site_group'],
                               mol_id=r['mol_id'],original_charge=float(z['old_charges'].sum()),
                               replacement_charge=float(z['charges'].sum()),rms_change_hz=float(z['old_to_new_rms']),
                               original_noise_replay_max_abs_hz=float(z['old_noise_maxdiff']),
                               clean_replay_max_abs_hz=float(z['replay_maxdiff'])))
    old,new=np.stack(old),np.stack(new)
    model,meta=load_model('inputs/eight_raw.pt')
    classes=np.array(meta['labels'])
    for k,data in [('original',old),('replacement',new)]:
        scores=logits(model,torch.from_numpy(pooled(data))).numpy()
        for row,v in zip(checks,scores):
            row[k+'_pred']=classes[v.argmax()]
            row[k+'_nh2_minus_oh']=float(v[list(classes).index('NH2')]-v[list(classes).index('OH')])
    stored=Path('../molgenesis-hackathon/data/MolGenesis_motifs/site_net/predictions.csv')
    if stored.exists():
        with stored.open() as f:
            d={r['sample_id']:r['predicted'] for r in csv.DictReader(f) if r['model']=='eight_raw'}
        assert all(r['original_pred']==d[r['sample_id']] for r in checks if r['variant']=='base')
    base_rows=[r for r in checks if r['variant']=='base']
    for label in list(classes)+['all']:
        items=[r for r in base_rows if label=='all' or r['label']==label]
        print(label,len(items),*[sum(r['label']==r[k+'_pred'] for r in items) for k in ['original','replacement']])
    print('Flips on base:',Counter((r['original_pred']==r['label'],r['replacement_pred']==r['label']) for r in base_rows))
    if partial:return
    assert len(base_rows)==240 and len(ids)==len(set(ids))==300
    assert sum(r['clean_replay_max_abs_hz']>=0 for r in checks)==3
    with (out/'h2pc_sensitivity.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=checks[0]);writer.writeheader();writer.writerows(checks)
    np.savez(out/'h2pc_sensitivity.npz',sample_id=np.array(ids),original_noisy_hz=old,noisy_hz=new,
             z_A=np.round(np.arange(16)*.1+6.8,2),pitch_A=np.array(.18))
if __name__=='__main__':compare('--partial' in sys.argv)
