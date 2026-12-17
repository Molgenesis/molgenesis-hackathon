"""Separate sensitivity panel using the trione in Julius's controls. Never train on this set."""
import generate as g
import extract as e
import json
from pathlib import Path
from rdkit import Chem
from concurrent.futures import ProcessPoolExecutor
def ref(name):
    p=next(Path('inputs/gas').glob(name+'__*.extxyz'))
    return g.re.search(r'smiles=([^ ]+)',p.read_text().splitlines()[1])[1]
def jobs():
    s=ref('TOAT')
    m=Chem.MolFromSmiles(s)
    n=Chem.MolFromSmiles(ref('TOAT-Cl-2Br'))
    mapping=n.GetSubstructMatch(m)
    outside={i:a.GetSymbol() for i,j in enumerate(mapping) for a in n.GetAtomWithIdx(j).GetNeighbors() if a.GetIdx() not in mapping}
    assert outside=={4:'Cl',11:'Br',18:'Br'}
    for k,(idx,other,tilt) in enumerate([(4,(),0),(3,(),5),(4,((11,'Br'),(18,'Br')),0),(11,((4,'Cl'),(18,'Br')),-5)]):
        pid='T'+str(k)
        for group in g.groups:
            yield dict(name='TOAT_trione',split='toat_probe',core=s,panel=pid,focus=idx,group=group,
                       others=other,tilt=tilt,angle=g.seed(pid)%360,uid=pid+'_'+group)
if __name__=='__main__':
    items=list(jobs())
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,(job,status) in enumerate(zip(items,pool.map(g.run,items))):
            if status not in ('ok','cached'): print(i,job['uid'],status,flush=True)
    files=[Path('raw')/(j['uid']+'.npz') for j in items]
    for key in ['T2_Cl','T3_Br']:
        assert e.read(Path('raw')/(key+'.npz'))[0]['smiles']==Chem.MolToSmiles(Chem.MolFromSmiles(ref('TOAT-Cl-2Br')))
    e.pack('toat_probe',files)
