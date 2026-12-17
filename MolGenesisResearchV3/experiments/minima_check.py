"""Descriptive boundary check for Sam's compact perylene controls. No model selection."""
from pathlib import Path
import numpy as np,zipfile,io,sys,csv
with zipfile.ZipFile(sys.argv[1]) as z:
 def read(key):
  names=[n for n in z.namelist() if n.endswith('/'+key)]
  assert len(names)==1
  return z.read(names[0])
 rows=list(csv.DictReader(io.StringIO(read('site_labels.csv').decode('utf-8-sig'))))
 with np.load(io.BytesIO(read('patches.npz')),allow_pickle=False) as p:
  print(rows[0].keys())
  ids={r['sample_id'] for r in rows if r.get('variant')=='base'}
  keep=np.isin(p['sample_id'],list(ids))
  assert keep.sum()==80 and p['valid'][keep].all()
  a,b=[p[k][keep].argmin(axis=1) for k in ('clean_hz','noisy_hz')]
  for i in [a,b]: print(i.size,(i==0).sum(),(i==15).sum(),np.mean((i==0)|(i==15)))
  print('shift > 1 plane',np.mean(abs(a-b)>1))
