"""Generate experimental features for the frozen reference and the expanded library."""
from sam_features import Path,np,ROOT,IDS,extract
from prepare import targets
def run():
    fields=list(targets)+['repeat']
    results=[]
    for field in fields:
        files=sorted(Path('repeat_maps').glob('*.npz') if field=='repeat' else Path('maps').glob(field+'_*.npz'))
        qs=[]
        for path in files:
            with np.load(path,allow_pickle=False) as q:
                qs.append({key:q[key] for key in ['Hz','pitch','valid','center_yx']})
        X,base,ang=extract(qs)
        results.append((X,base,ang))
        print(field,len(files),flush=True)
    X,base,angles=map(np.stack,zip(*results))
    np.savez_compressed(ROOT/'fields.npz',samples=fields,ids=IDS,X=X,base=base,angles=angles)
if __name__=='__main__':run()
