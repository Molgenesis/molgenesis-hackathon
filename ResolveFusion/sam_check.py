"""Optional RDKit check of semantic labels and library overlap."""
from sam_pilot import index,load,np,csv,Path,json,sys,zipfile
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import hashlib
def canon(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
def check(archive):
    prefix,rows=index(archive)
    bygraph={canon(g['smiles']):g['id'] for g in json.loads(Path('catalog.json').read_text())}
    stats=[]
    hashes=set()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for row in rows:
            a,m,qs=load(z,prefix,row)
            p=prefix+row['sample_id']+'/'
            xyz=z.read(p+'structure.xyz').decode().splitlines()
            mol=Chem.MolFromMolBlock(z.read(p+'structure.sdf').decode(),removeHs=False)
            smiles=Chem.MolToSmiles(Chem.RemoveHs(mol))
            assert smiles==canon(m['smiles']) and CalcMolFormula(mol)==m['formula']
            assert len(m['symbols'])==int(xyz[0])==mol.GetNumAtoms()
            assert [atom.GetSymbol() for atom in mol.GetAtoms()]==m['symbols']==[s.split()[0] for s in xyz[2:]]
            coords=np.array(m['coords_A'])
            assert np.allclose(mol.GetConformer().GetPositions(),coords,atol=.00011)
            assert np.allclose(np.array([s.split()[1:4] for s in xyz[2:]],float),coords,atol=.00011)
            group=set(m['group_indices'])
            site=m['attachment_index']
            assert site==int(row['attachment_index']) and site not in group
            assert mol.GetBondBetweenAtoms(site,m['group_indices'][0]) is not None
            assert all(0<=idx<len(coords) for idx in group)
            assert sum(1 for b in mol.GetBonds() if (b.GetBeginAtomIdx() in group)!=(b.GetEndAtomIdx() in group))==1
            q=m['charges_mmff94_e']
            assert len(q)==len(coords) and np.isfinite(q).all() and abs(sum(q))<1e-3
            assert np.allclose([a.min(),a.max()],[float(row['df_min_hz']),float(row['df_max_hz'])])
            sha=hashlib.sha256(a.tobytes()).hexdigest()
            assert sha not in hashes
            hashes.add(sha)
            stats.append(dict(sample=row['sample_id'],graph=smiles,match=bygraph.get(smiles,'OUTSIDE'),
                              max_radius_A=np.linalg.norm(coords[:,:2],axis=1).max(),
                              pitch_A=qs[0]['pitch'],layers=len(qs),min_std=a.std((1,2)).min(),sha256=sha))
    print(len(stats),'stacks',len(set(s['graph'] for s in stats)),'graphs',sum(s['match']!='OUTSIDE' for s in stats),'matched stacks')
    for s in stats:print(s['sample'],s['match'],round(s['max_radius_A'],2))
    if Path('sam_predictions.csv').is_file():
        byid={r['sample_id']:r for r in csv.DictReader(open('sam_predictions.csv'))}
        for s in stats:
            pred=byid[s['sample']]
            ids=pred['ranked_ids'].split('|')
            s.update(prediction=ids[0],rank=ids.index(s['match'])+1 if s['match'] in ids else '')
    with open('sam_checked.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
if __name__=='__main__':check(Path(sys.argv[1]))
