"""Count degeneracies and identify which existing errors formula could distinguish."""
from pathlib import Path
from collections import Counter
import csv,json
root=Path(__file__).resolve().parents[1]/'evidence'/'ResolveMulti'
graphs=json.loads((root/'catalog.json').read_text())
formula={g['id']:g['formula'] for g in graphs}
assert len(formula)==192
counts=Counter(formula.values())
print('Distinct formulae',len(counts),'singleton formulae',sum(v==1 for v in counts.values()))
with (root/'fusion_results'/'predictions.csv').open() as f:
 rows=[r for r in csv.DictReader(f) if r['stage']=='Independent' and r['split']=='test']
assert len(rows)==162
wrong=[r for r in rows if r['truth']!=r['prediction']]
print('Errors',len(wrong),'same formula',sum(formula[r['truth']]==formula[r['prediction']] for r in wrong))
with (root/'fusion_results'/'ranks.csv').open() as f:
 for r in csv.DictReader(f):
  if r['field']=='02' and int(r['rank'])<=8:
   print(r['rank'],r['candidate'],r['formula'],counts[r['formula']])
