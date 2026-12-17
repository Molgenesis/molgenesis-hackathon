"""Read the legacy catalogs. Export a small graph identity audit without experimental scans."""
from pathlib import Path
from functools import lru_cache
import csv, json
from collections import Counter
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from validate import read,D
root=D.parent.parent
team=root/'molgenesis-hackathon/data'
julius=root/'MolGenesis_Branches/julius/structural-relaxation/julius/structural_relaxation/structures/controls.csv'
def rows(f):
    with f.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))
@lru_cache(None)
def key(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))
def properties(s):
    m=Chem.MolFromSmiles(s)
    nh=[a.GetIdx() for a in m.GetAtoms() if a.IsInRing() and a.GetSymbol()=='N' and a.GetTotalNumHs(True)==1]
    return dict(canonical=key(s),formula=rdMolDescriptors.CalcMolFormula(m),
                carbonyl_count=len(m.GetSubstructMatches(Chem.MolFromSmarts('[#6]=O'))),
                ring_oxygen=sum(a.GetSymbol()=='O' and a.IsInRing() for a in m.GetAtoms()),
                nh_graph_distance=int(Chem.GetDistanceMatrix(m)[tuple(nh)]) if len(nh)==2 else None)
if __name__=='__main__':
    data={'reference_comparison':{},'catalog_intersections':{}}
    new={key(r['smiles']):(r['core'],r['split']) for tag in ['train','val','test','train_relief','test_relief','val_relief','control'] for r in read(tag)}
    for t in ['MolGenesis_site_run/catalog','MolGenesis_mixed/catalog','MolGenesis_SF/catalog','train_ai3d/manifest']:
        old=rows(team/(t+'.csv'))
        ss=set(key(r['smiles']) for r in old)
        data['catalog_intersections'][t]=dict(distinct_graphs=len(ss),matched_to_new=[new[s] for s in sorted(ss & new.keys())])
        if 'site_run' in t:
            hits=[r for r in old if r['core']=='TOAT']
            data['legacy_TOAT_rows']=len(hits)
            data['legacy_TOAT_batches']=sorted(set(int(r['batch']) for r in hits))
            pattern=Chem.MolFromSmiles(next(r['smiles'] for r in rows(team/'known_molecules.csv') if r['id']=='TOAT'))
            data['legacy_TOAT_bridge_matches']=sum(Chem.MolFromSmiles(r['smiles']).HasSubstructMatch(pattern) for r in hits)
    for r in rows(team/'known_molecules.csv'):
        ident=r['id'].replace('_','-')
        a=properties(r['smiles'])
        b=properties(next(x['smiles'] for x in rows(julius) if x['id']==ident))
        data['reference_comparison'][ident]=dict(legacy=a,julius=b,same_graph=a['canonical']==b['canonical'])
    (D/'references.json').write_text(json.dumps(data,indent=2))
    print(data['catalog_intersections'],data['legacy_TOAT_bridge_matches'])
