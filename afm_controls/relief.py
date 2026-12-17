"""Extra matched harder backbones. Optimised in vacuum, not surface-relaxed."""
import generate as g
from rdkit import Chem
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
# Keep related freely twisting biaryls in training only.
parents=[
    ('train','ortho_dimethyl_biphenyl','Cc1ccccc1-c1ccccc1C'),
    ('train','binaphthyl_11','c1ccc2c(-c3cccc4ccccc34)cccc2c1'),
    ('train','ortho_terphenyl','c1ccc(-c2ccccc2-c2ccccc2)cc1'),
    ('train','diphenyl_ether','c1ccc(Oc2ccccc2)cc1'),
    ('val','diphenyl_ketone','O=C(c1ccccc1)c1ccccc1'),
    ('test','diphenyl_methane','c1ccc(Cc2ccccc2)cc1')]
def jobs():
    for k,(split,name,s) in enumerate(parents):
        graph=Chem.MolFromSmiles(s)
        a=[i.GetIdx() for i in graph.GetAtoms() if i.GetIsAromatic() and i.GetTotalNumHs()==1]
        xy=g._reference_xy(s)
        idx=max(a,key=lambda i:np.linalg.norm(xy[i]))
        for label in g.groups:
            yield dict(name=name,split=split,core=s,panel='R'+str(k),focus=idx,group=label,
                       others=(),tilt=0,angle=g.seed(name)%360,uid='R'+str(k)+'_'+label)
if __name__=='__main__':
    items=list(jobs())
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,(job,status) in enumerate(zip(items,pool.map(g.run,items))):
            print(i,job['uid'],status,flush=True)
