from rdkit import Chem
from rdkit.Chem import AllChem,rdMolDescriptors,Draw
import numpy as np
from pathlib import Path
from ppafm import common as c, HighLevel as hl
import json
out=Path('library')
out.mkdir(exist_ok=True)
cores={'naphthalene':'c1ccc2ccccc2c1','anthracene':'c1ccc2cc3ccccc3cc2c1','phenanthrene':'c1ccc2c(c1)ccc1ccccc12','pyrene':'c1cc2ccc3cccc4ccc(c1)c2c34','fluorene':'c1ccc2c(c1)Cc1ccccc1-2','terphenyl':'c1ccc(-c2ccc(-c3ccccc3)cc2)cc1','biphenyl':'c1ccc(-c2ccccc2)cc1','tetracene':'c1ccc2cc3cc4ccccc4cc3cc2c1','bifluorenyl_model':'c1ccc2c(c1)Cc1ccc(-c3ccc4c(c3)Cc3ccccc3-4)cc1-2','fluorene_biphenyl':'c1ccc2c(c1)Cc1ccc(-c3ccc(-c4ccccc4)cc3)cc1-2','perylene':'c1cc2cccc3c2c(c1)c1cccc2cccc3c12','PTCDA':'c1c5c2c(C(=O)OC5=O)ccc3c2c(c1)c1ccc6c2c(C(=O)OC6=O)ccc3c12'}
cores.update({'carbazole':'c1ccc2c(c1)[nH]c1ccccc1-2','dibenzofuran':'c1ccc2c(c1)oc1ccccc1-2','hydroxy_pyrene':'c1cc2ccc3cc(O)cc4ccc(c1)c2c34','phenanthrene_alt':'c1cc2c(cc1)ccc1ccccc12','branched':'c1ccc(-c2cc(-c3ccccc3)cc(-c3ccccc3)c2)cc1','alkyl':'c1ccc(CCCCCC)cc1','chrysene':'c1ccc2c(c1)ccc1c3ccccc3ccc21','pentacene':'c1ccc2cc3cc4cc5ccccc5cc4cc3cc2c1'})
cores['H2Pc']='C1=CC=C2C(=C1)C3=NC2=NC4=C5C=CC=CC5=C(N4)N=C6C7=CC=CC=C7C(=N6)N=C8C9=CC=CC=C9C(=N3)N8'
def simulate(xyz):
 p=c.PpafmParameters(PBC=False,gridN=[144,144,60],gridA=[30.,0,0],gridB=[0,30.,0],gridC=[0,0,12.],scanMin=[4.,4.,8.7],scanMax=[26.,26.,11.7],scanStep=[.4,.4,.1],probeType='O',klat=.5,krad=20.)
 ff,_,_,lv=hl.computeLJ(str(xyz),None,geometry_format='xyz',parameters=p)
 f=hl.perform_relaxation(lv,ff,parameters=p)[0]
 # force grid has x,y,z axes. Fz2df expects peak-to-peak excursion in angstroms.
 return np.array([c.Fz2df(f,.1,1800.,30000.,amplitude=amp).T[[0,4,8,12,16]] for amp in (1.,1.2,1.4)],dtype='f')
def generate(name,smi,group,side,m=None):
 if m is None:m=Chem.MolFromSmiles(side+smi)
 assert m is not None,name
 h=Chem.AddHs(m)
 ids=AllChem.EmbedMultipleConfs(h,numConfs=4,randomSeed=73)
 e=AllChem.UFFOptimizeMoleculeConfs(h,maxIters=500)
 xyz=h.GetConformer(int(np.argmin([r[1] for r in e]))).GetPositions()
 n=Chem.MolFromSmiles(smi).GetNumAtoms()
 core=xyz[m.GetNumAtoms()-n:m.GetNumAtoms()]
 xyz-=core.mean(0)
 axes=np.linalg.svd(xyz[m.GetNumAtoms()-n:m.GetNumAtoms()],full_matrices=False)[2]
 axes[-1]*=np.linalg.det(axes)
 pos=xyz@axes.T
 key=name+'_'+group
 path=out/(key+'.xyz')
 for j,r in enumerate(pos):h.GetConformer(int(np.argmin([r[1] for r in e]))).SetAtomPosition(j,r.tolist())
 conf=int(np.argmin([r[1] for r in e]))
 Chem.MolToMolFile(h,str(out/(key+'.mol')),confId=conf)
 path.write_text(f'{len(pos)}\nPPAFM cell coordinates in angstroms\n'+''.join(f'{a.GetSymbol()} {x+15:.6f} {y+15:.6f} {z+2:.6f} 0.0\n' for a,(x,y,z) in zip(h.GetAtoms(),pos)))
 Draw.MolToFile(m,str(out/(key+'.png')),size=(390,260))
 info=dict(id=key,core=name,group=group,smiles=Chem.MolToSmiles(m),formula=rdMolDescriptors.CalcMolFormula(m),elements=[a.GetSymbol() for a in h.GetAtoms()],coords=pos.tolist(),bonds=[[b.GetBeginAtomIdx(),b.GetEndAtomIdx(),b.GetBondTypeAsDouble()] for b in h.GetBonds()],side_atoms=m.GetNumAtoms()-n)
 print(key,info['formula'],flush=True)
 if not (out/(key+'.npy')).exists():
  df=simulate(path)
  assert np.isfinite(df).all()
  np.save(out/(key+'.npy'),df)
 return info
def isomers(core,groups):
 from itertools import permutations
 m=Chem.MolFromSmiles(core)
 sites=[a.GetIdx() for a in m.GetAtoms() if a.GetSymbol()=='C' and a.GetIsAromatic() and a.GetTotalNumHs()==1]
 for attach in permutations(sites,len(groups)):
  r=Chem.RWMol(m)
  for site,element in zip(attach,groups):
   j=r.AddAtom(Chem.Atom(element))
   r.AddBond(site,j,Chem.BondType.SINGLE)
  Chem.SanitizeMol(r)
  yield Chem.RenumberAtoms(r,list(range(len(m.GetAtoms()),r.GetNumAtoms()))+list(range(m.GetNumAtoms()))),attach
if __name__=='__main__':
 items=json.loads(Path('base.json').read_text())
 seen={x['smiles'] for x in items}
 for name in ['pentacene','pyrene','anthracene','phenanthrene','fluorene','tetracene','perylene','biphenyl','terphenyl','naphthalene']:
  for code,groups,limit in [('OH','O',2),('Me','C',2),('NH2','N',1),('MeOH','CO',2),('diMe','CC',1)]:
   for mol,sites in isomers(cores[name],groups):
    smi=Chem.MolToSmiles(mol)
    if smi in seen:continue
    seen.add(smi)
    data=generate(name,cores[name],code+'_'+'-'.join(map(str,sites)),'',mol)
    data.update(sites=sites,substituents=list(groups))
    items.append(data)
    limit-=1
    if not limit:break
 Path('catalog.json').write_text(json.dumps(items))
 print('TOTAL',len(items))
