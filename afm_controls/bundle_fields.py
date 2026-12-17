"""Package or recover the generated full fields. Keep each experimental input out of the bundles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'full_fields'
INDEX = OUT / 'bundles.csv'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def records():
    with (ROOT / 'dataset' / 'fields.jsonl').open(encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            name = Path(rec['path'])
            if len(name.parts) != 2 or name.parent.name not in ('raw', 'h2pc') or name.suffix != '.npz':
                raise ValueError(name)
            yield rec


def build(source):
    OUT.mkdir(exist_ok=True)
    bundles = {}
    for rec in records():
        path = source / rec['path']
        if sha(path) != rec['sha256']:
            raise ValueError(f'Field checksum mismatch for {path.name}')
        split = rec['split']
        batches = bundles.setdefault(split, [([], 0)])
        entries, size = batches[-1]
        if size + path.stat().st_size > 96_000_000 and entries:
            entries, size = [], 0
            batches.append((entries, size))
        entries.append(rec['path'])
        batches[-1] = (entries, size + path.stat().st_size)
    rows = []
    for split, batches in bundles.items():
        for i, (entries, _) in enumerate(batches):
            archive = OUT / f'{split}_{i:02}.zip'
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for name in entries:
                    z.write(source / name, name)
            rows.append([archive.name, split, len(entries), archive.stat().st_size, sha(archive)])
            print(*rows[-1][:4], flush=True)
    with INDEX.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['archive', 'split', 'n_fields', 'bytes', 'sha256'])
        writer.writerows(rows)


def restore(target=None, split=None):
    known = {r['path']: r for r in records() if not split or r['split'] == split}
    if not known:
        raise ValueError('Unknown partition')
    n = 0
    with INDEX.open(newline='') as f:
        for row in csv.DictReader(f):
            if split and row['split'] != split:
                continue
            path = OUT / row['archive']
            if path.parent != OUT or sha(path) != row['sha256']:
                raise ValueError(f'Check Git LFS download for {path.name}')
            with zipfile.ZipFile(path) as z:
                if len(z.namelist()) != int(row['n_fields']):
                    raise ValueError(path.name)
                for name in z.namelist():
                    rec = known.pop(name)
                    if rec['split'] != row['split'] or hashlib.sha256(z.read(name)).hexdigest() != rec['sha256']:
                        raise ValueError(name)
                    if target is not None:
                        dest = target / name
                        if not dest.resolve().is_relative_to(target.resolve()):
                            raise ValueError(name)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if dest.exists():
                            if sha(dest) != rec['sha256']:
                                raise FileExistsError(dest)
                        else:
                            with z.open(name) as a, dest.open('xb') as b:
                                shutil.copyfileobj(a, b)
                    n += 1
    if known:
        raise ValueError(f'Missing {len(known)} fields')
    print(f'Checked {n} full fields')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-from', type=Path)
    parser.add_argument('--extract-to', type=Path)
    parser.add_argument('--split')
    args = parser.parse_args()
    if args.build_from:
        build(args.build_from)
    restore(args.extract_to, args.split)
