"""Build the internal patch bundle from an explicit list. Verify each archived byte stream."""
import hashlib, json, zipfile, sys
from pathlib import Path
from validate import digest
root=Path(__file__).resolve().parent
archive=root/'MolGenesis_AFM_Sites.zip'
def checksum(stream):
    return hashlib.file_digest(stream,'sha256').hexdigest()
def inputs():
    files=['README.md','DATA_GUIDE.md','preview.png','noise_profile.csv',
           'audit_sources.py','compare_charges.py','evaluate.py','extract.py',
           'field_index.py','generate.py','h2pc.py','jitter.py','load_sites.py','noise_profile.py',
           'package_data.py','preview.py','relief.py','toat.py','two_stage.py','validate.py']
    refs=(json.loads(line) for line in (root/'dataset/fields.jsonl').read_text(encoding='utf8').splitlines())
    used=sorted({Path(r['input'].replace('\\','/')).as_posix() for r in refs if r['split']=='control'})
    assert len(used)==48 and all(k.startswith('inputs/') and k.endswith('.extxyz') and '..' not in k for k in used)
    files+=used
    files+=[f.relative_to(root).as_posix() for f in sorted((root/'engine').rglob('*.py'))]
    files+=[f.relative_to(root).as_posix() for f in sorted((root/'dataset').iterdir()) if f.suffix in {'.json','.jsonl','.csv','.npz'}]
    return files
def verify():
    hashes=(root/'SHA256SUMS').read_text(encoding='ascii').splitlines()
    for entry in hashes:
        value,name=entry.split('  ',1)
        if digest(root/name)!=value:
            raise ValueError(f'Checksum failed for {name}')
    print(f'Verified {len(hashes)} local files')
def build():
    files=inputs()
    hashes={k:digest(root/k) for k in files}
    sums=root/'SHA256SUMS'
    sums.write_text(''.join(f'{v}  {k}\n' for k,v in hashes.items()),encoding='ascii',newline='\n')
    hashes[sums.name]=digest(sums)
    temp=archive.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',allowZip64=True) as z:
        for name in hashes:
            method=zipfile.ZIP_STORED if name.endswith('.npz') else zipfile.ZIP_DEFLATED
            z.write(root/name,name,compress_type=method)
    with zipfile.ZipFile(temp) as z:
        assert set(z.namelist())==set(hashes)
        for k,v in hashes.items():
            with z.open(k) as f:
                if checksum(f)!=v:raise ValueError(k)
    sha=digest(temp)
    temp.replace(archive)
    archive.with_suffix('.zip.sha256').write_text(sha+'  '+archive.name+'\n',encoding='ascii')
    print('Archive verified',len(hashes),'files',archive.stat().st_size,'bytes',sha)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    else:verify()
