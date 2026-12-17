"""Fit an exploratory checkpoint to all 80 perylene base scans and probe repeats."""
import torch, json, csv, sys
from pathlib import Path
import audit,patch_data
from local_model import LABELS,net,fit,normalize

def run(root,out):
    torch.set_num_threads(2)
    t=audit.load(root)
    b=next(v for v in t['batches'] if v['batch']=='232')
    img=patch_data.fetch(root,b,t['catalog'],'noisy')
    base=[v for v in t['catalog'] if v['batch']=='232' and v['variant']=='base']
    controls=[v for v in t['catalog'] if v['batch']=='232' and v['variant']!='base']
    assert len(base)==80 and len(controls)==20
    x=torch.stack([torch.from_numpy(img[r['sample_id']]) for r in base])
    y=torch.tensor([LABELS.index(r['site_group']) for r in base])
    ck=fit((base,x,y),None,'stack',25,2026)
    ck.update(labels=LABELS,source='232 only, exploratory',signal='noisy',patches_sha256=b['patches_sha256'])
    out.mkdir(exist_ok=True,parents=True)
    torch.save(ck,out/'perylene.pt')
    ck=torch.load(out/'perylene.pt',weights_only=True,map_location='cpu')
    model=net(16);model.load_state_dict(ck['state']);model.eval()
    with torch.no_grad():
        data=torch.stack([torch.from_numpy(img[r['sample_id']]) for r in base+controls])
        pred=model(normalize(data,ck['mean'],ck['std'],'stack')).argmax(1).tolist()
    results={r['sample_id']:LABELS[i] for r,i in zip(base+controls,pred)}
    with open(out/'controls.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['sample_id','variant','truth','base_prediction','control_prediction'])
        for r in controls:
            writer.writerow([r['sample_id'],r['variant'],r['site_group'],results[r['base_id']],results[r['sample_id']]])
    print('Repeated-graph controls, not held-out molecules')
    for v in sorted(set(r['variant'] for r in controls)):
        s=[r for r in controls if r['variant']==v]
        print(v,len(s),'unchanged',sum(results[r['base_id']]==results[r['sample_id']] for r in s),'correct',sum(r['site_group']==results[r['sample_id']] for r in s))
if __name__=='__main__':
    run(Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches',Path('perylene'))
