"""Optional native builder. Uses only graph connectivity. No pilot images or poses."""
import sys
from pathlib import Path
src=Path(sys.argv[1]).resolve()
import expand
from expand import Chem,json,cores
import zipfile,csv,io
from sam_pilot import index
expand.out=Path('sam_extension/library')
expand.out.mkdir(exist_ok=True,parents=True)
prefix,rows=index(src)
cat=json.loads(Path('catalog.json').read_text())
known={Chem.MolToSmiles(Chem.MolFromSmiles(g['smiles'])) for g in cat}
extra=[]
with zipfile.ZipFile(src) as z:
    for row in rows:
        meta=json.loads(z.read(prefix+row['sample_id']+'/metadata.json'))
        smi=Chem.MolToSmiles(Chem.MolFromSmiles(meta['smiles']))
        if smi in known:continue
        core=meta['core']
        label={'OCH3':'OMe','CHO':'CHO','COOH':'COOH'}[meta['group']]+'_i'+str(meta['attachment_index'])
        m=Chem.MolFromSmiles(smi)
        match=m.GetSubstructMatch(Chem.MolFromSmiles(cores[core]))
        assert match and len(match)<m.GetNumAtoms()
        order=[a for a in range(m.GetNumAtoms()) if a not in match]+list(match)
        entry=expand.generate(core,cores[core],label,'',Chem.RenumberAtoms(m,order))
        assert entry['smiles']==smi and entry['id'] not in [g['id'] for g in cat+extra]
        extra.append(entry)
        known.add(smi)
Path('sam_extension/extra.json').write_text(json.dumps(extra,indent=2))
