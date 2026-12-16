"""Exploratory group transfer when the site and pose are given, independent of global retrieval."""
from pathlib import Path
import sys
from sam_train import np,ROOT,json,save,HOLD
from sam_pilot import index,load,zipfile
from rdkit import Chem
from scipy.ndimage import map_coordinates

def patch(a,m,mol):
    # Unit vector from midpoint of the two neighboring core carbons to the anchor.
    # No side-group coordinates or group label enter the descriptor.
    site=m['attachment_index']
    nc=Chem.MolFromSmiles(m['core_smiles']).GetNumAtoms()
    neighbors=[n.GetIdx() for n in mol.GetAtomWithIdx(site).GetNeighbors()
               if n.GetIdx()<nc and n.GetSymbol()=='C']
    if len(neighbors)!=2:raise ValueError('This assay needs a peripheral ring site')
    xy=np.array(m['coords_A'])[:,:2]
    u=xy[site]-xy[neighbors].mean(0)
    u/=np.linalg.norm(u)
    v=np.array([-u[1],u[0]])
    along,across=np.meshgrid(np.linspace(-.8,3,20),np.linspace(-2.0,2.0,21))
    sample=xy[site]+along[:,:,None]*u+across[:,:,None]*v
    scan=m['scan']
    loc=(sample-np.array(scan['origin_xyz_A'][:2]))/np.array(scan['step_xyz_A'][:2])
    stack=np.array([map_coordinates(layer,[loc[:,:,1],loc[:,:,0]],order=1,mode='constant',cval=np.nan) for layer in a])
    if not np.isfinite(stack).all():raise ValueError('Insufficient image coverage for local test')
    stack-=stack.mean((1,2),keepdims=True)
    return stack/np.maximum(np.linalg.norm(stack,axis=(1,2),keepdims=True),1e-10)
def run(path):
    pref,rows=index(path)
    patches={}
    with zipfile.ZipFile(path) as z:
        for r in rows:
            a,m,_=load(z,pref,r)
            mol=Chem.MolFromMolBlock(z.read(pref+r['sample_id']+'/structure.sdf').decode(),removeHs=False)
            patches[r['sample_id']]=patch(a,m,mol)
    refs=[r for r in rows if r['core']=='naphthalene' and r['variant']=='base' and r['attachment_index']=='1']
    assert len(refs)==8
    results=[]
    for r in rows:
        if r['core'] not in HOLD:continue
        obs=patches[r['sample_id']]
        scores={}
        for ref in refs:
            t=patches[ref['sample_id']]
            scores[ref['group']]=max((t*obs).sum(),(t[:,::-1]*obs).sum())/len(t)
        order=sorted(scores,key=scores.get,reverse=True)
        results.append(dict(sample=r['sample_id'],truth=r['group'],predicted=order[0],
                            group_rank=order.index(r['group'])+1,**scores))
    save('local.csv',results)
    np.savez_compressed(ROOT/'prototypes.npz',**{r['group']:patches[r['sample_id']] for r in refs})
if __name__=='__main__':run(Path(sys.argv[1]))
