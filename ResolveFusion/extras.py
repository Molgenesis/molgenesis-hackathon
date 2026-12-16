from expand import Chem, cores, generate, json, Path
core=cores['pentacene']
extra=[]
for label,frag in [('NH2','N'),('Et','CC'),('COOH','C(=O)O')]:
    m=Chem.RWMol(Chem.CombineMols(Chem.MolFromSmiles(core),Chem.MolFromSmiles(frag)))
    m.AddBond(4,22,Chem.BondType.SINGLE)
    Chem.SanitizeMol(m)
    m=Chem.RenumberAtoms(m,list(range(22,m.GetNumAtoms()))+list(range(22)))
    extra.append(dict(generate('pentacene',core,label+'_4','',m),sites=[4]))
Path('extra.json').write_text(json.dumps(extra))
