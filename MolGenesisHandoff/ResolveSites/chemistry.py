from pathlib import Path
import sys
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from audit import load,check
root=Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path.home()/'MolGenesis_batches'
sets={k:set() for k in ('train','val','test')}
for r in load(root)['catalog']:
    m=Chem.MolFromSmiles(r['smiles'])
    check(m is not None and rdMolDescriptors.CalcMolFormula(m)==r['formula'],r['sample_id'])
    sets[r['split']].add(Chem.MolToSmiles(m))
check(sum(map(len,sets.values()))==len(set.union(*sets.values()))==302,'Check graph duplication')
print('Formulas and RDKit graph separation verified', {k:len(v) for k,v in sets.items()})
