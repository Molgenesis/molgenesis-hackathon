"""Audit graphs and transcribe two BNL TOAT drawings as 2D reference structures."""
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors,rdDepictor

def toat(substituents):
    m=Chem.RWMol()
    def atom(e): return m.AddAtom(Chem.Atom(e))
    def link(i,j,double=False):
        m.AddBond(i,j,Chem.BondType.DOUBLE if double else Chem.BondType.SINGLE)
    n=atom('N')
    rings=[]
    for group in substituents:
        ring=[atom('C') for _ in range(6)]
        rings.append(ring)
        link(n,ring[0])
        for i in range(6): link(ring[i],ring[(i+1)%6],i%2==0)
        if group: link(ring[3],atom(group))
    for j in range(3):
        carbon=atom('C')
        link(carbon,atom('O'),True)
        link(carbon,rings[j][1])
        link(carbon,rings[(j+1)%3][5])
    mol=m.GetMol()
    Chem.SanitizeMol(mol)
    assert len(mol.GetSubstructMatches(Chem.MolFromSmarts('[#6]~[#6X3](=O)~[#6]')))==3
    rdDepictor.Compute2DCoords(mol)
    return mol

if __name__=='__main__':
    root=Path('references')
    for name,key in [('H2Pc','IEQIEDJGQAUEQZ-UHFFFAOYSA-N'),('PTCDA','CLYVDMAATCIVBF-UHFFFAOYSA-N')]:
        m=Chem.MolFromMolFile(str(root/(name+'_ref.mol')))
        assert Chem.MolToInchiKey(m)==key
        if name=='H2Pc':
            a,b=[i.GetIdx() for i in m.GetAtoms() if i.GetSymbol()=='N' and i.GetTotalNumHs()==1]
            ns=[i.GetIdx() for i in m.GetAtoms() if i.GetSymbol()=='N']
            assert len(Chem.GetShortestPath(m,a,b))==max(len(Chem.GetShortestPath(m,a,i)) for i in ns if i!=a)
        print(name,rdMolDescriptors.CalcMolFormula(m),key)
    for name,s,formula in [('TOAT',[None]*3,'C21H9NO3'),('TOAT-Cl-2Br',['Cl','Br','Br'],'C21H6Br2ClNO3')]:
        m=toat(s)
        assert rdMolDescriptors.CalcMolFormula(m)==formula
        Chem.MolToMolFile(m,str(root/(name+'_2D.mol')))
        print(name,formula,Chem.MolToSmiles(m))
