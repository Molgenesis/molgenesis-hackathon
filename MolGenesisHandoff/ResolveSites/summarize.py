import csv,json
from pathlib import Path
import numpy as np
dirs=['pilot_cpu','pilot_cpu_2027','pilot_cpu_2028']
scores=[json.loads((Path(d)/'pilot_summary.json').read_text()) for d in dirs]
print([x['seed'] for x in scores])
for mode in ['closest','stack']:
    for k in ('top1','top3','macro_recall'):
        a=[s[mode][k] for s in scores]
        print(mode,k,a,np.mean(a)/(1 if k=='macro_recall' else 80))
with open('pilot_groups.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','sites_per_seed','closest_correct_2026','closest_correct_2027','closest_correct_2028','stack_correct_2026','stack_correct_2027','stack_correct_2028','closest_mean_percent','stack_mean_percent'])
    for g,(_,n) in scores[0]['closest']['by_group'].items():
        a=[s[m]['by_group'][g][0] for m in ['closest','stack'] for s in scores]
        w.writerow([g,n,*a,round(np.mean(a[:3])*100/n,2),round(np.mean(a[3:])*100/n,2)])
