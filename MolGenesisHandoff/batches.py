#!/usr/bin/env python3
"""Mac lists private GitHub release assets. Ubuntu pulls one ZIP directly."""
import argparse, csv, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from urllib import error, parse, request

REPO='Molgenesis/molgenesis-hackathon'
API='https://api.github.com/repos/'+REPO
TAG='afm-sf-232-236'
class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def signed(url):
    u=parse.urlsplit(url)
    return u.scheme=='https' and u.hostname in ('release-assets.githubusercontent.com','objects.githubusercontent.com','github-releases.githubusercontent.com') and not u.username and not u.password

def api(path,token,binary=False):
    headers={'Authorization':'Bearer '+token,'Accept':'application/octet-stream' if binary else 'application/vnd.github+json','User-Agent':'MolGenesis-asset-picker'}
    q=request.Request(API+path,headers=headers)
    try:
        with request.build_opener(NoRedirect).open(q,timeout=40) as res:
            if binary: raise RuntimeError('No signed redirect provided. Stopped without reading the archive.')
            return json.load(res)
    except error.HTTPError as ex:
        u=ex.headers.get('Location','')
        if binary and ex.code in (302,303,307) and signed(u): return u
        raise RuntimeError(f'GitHub HTTP {ex.code}. Check release, repo read permissions and org SSO.') from None

def assets(tag,token):
    r=api('/releases/tags/'+parse.quote(tag,safe=''),token)
    items=[]
    for page in range(1,101):
        batch=api('/releases/%d/assets?per_page=100&page=%d'%(int(r['id']),page),token)
        items.extend(batch)
        if len(batch)<100: break
    return [v for v in items if v['state']=='uploaded']

def inspect_zip(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(set(names))!=len(names): raise ValueError('Duplicate ZIP member names')
        if sum(v.file_size for v in z.infolist())>8*2**30: raise ValueError('Expanded size exceeds 8 GiB safety limit')
        bad=z.testzip()
        if bad: raise ValueError('Invalid member CRC')
        manifests=[n for n in names if n.split('/')[-1]=='manifest.csv' and not n.startswith('__MACOSX/')]
        count=sum(n.split('/')[-1]=='df_clean.npy' for n in names if not n.startswith('__MACOSX/'))
        result={'raw_stacks':count,'pilot_layout':False}
        if len(manifests)==1 and z.getinfo(manifests[0]).file_size<8*2**20:
            rows=list(csv.DictReader(io.StringIO(z.read(manifests[0]).decode('utf-8-sig'))))
            prefix=manifests[0][:-len('manifest.csv')]
            members=set(names)
            ids={r.get('sample_id','') for r in rows}
            result['pilot_layout']=len(rows)==len(ids)==count>0 and '' not in ids and all(prefix+i+'/'+f in members for i in ids for f in ('metadata.json','df_clean.npy'))
            result['manifest_rows']=len(rows)
        return result

def fetch(item,opener=None,root=None):
    os.umask(0o077)
    root=root or Path.home()/'MolGenesis_batches'
    root.mkdir(exist_ok=True,mode=0o700)
    name=item['name']
    if not re.fullmatch(r'[A-Za-z0-9._+() -]+\.[zZ][iI][pP]',name): raise ValueError('Unexpected asset filename')
    dest=root/(str(int(item['id']))+'-'+name)
    expected=item.get('digest') or ''
    size=int(item['size'])
    if size<1 or size>1024**3: raise ValueError('Choose an individual batch under 1 GiB')
    if not signed(item['url']): raise ValueError('Expected a signed GitHub asset URL')
    if dest.exists():
        if expected and dest.stat().st_size==size and 'sha256:'+hashfile(dest)==expected:
            print('Already verified:',dest);return
        raise ValueError('Destination already exists and cannot be verified. No changes.')
    if shutil.disk_usage(root).free<size+64*2**20: raise ValueError('Insufficient free space')
    fd,tmp=tempfile.mkstemp(dir=root,suffix='.part')
    try:
        with os.fdopen(fd,'wb') as out:
            fn=opener or request.build_opener(NoRedirect).open
            with fn(item['url'],timeout=120) as src:
                total=0
                while True:
                    data=src.read(1024**2)
                    if not data: break
                    total+=len(data)
                    if total>size: raise ValueError('Oversized response')
                    out.write(data)
        if total!=size: raise ValueError('Incomplete body')
        got='sha256:'+hashfile(tmp)
        if expected and got!=expected: raise ValueError('Digest mismatch')
        info=inspect_zip(tmp)
        os.link(tmp,dest)
        print('Saved',dest,'size',total,got,'GitHub digest checked' if expected else 'No upstream digest. Size and CRC checked.',info)
        if not info['pilot_layout']: print('Inspect the new format before training.')
    finally:
        Path(tmp).unlink(missing_ok=True)

def hashfile(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''): h.update(chunk)
    return h.hexdigest()

def remote():
    try: fetch(json.load(sys.stdin))
    except (error.URLError,TimeoutError,ConnectionError):
        sys.exit('Asset transfer failed. Check outbound access on TUM, then retry from Mac.')
    except Exception as ex:
        sys.exit('Transfer stopped. '+str(ex) if isinstance(ex,(ValueError,OSError,zipfile.BadZipFile)) else 'Stopped: '+type(ex).__name__)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default=TAG)
    p.add_argument('--tags',action='store_true',help='show release tags')
    action=p.add_mutually_exclusive_group()
    action.add_argument('--asset',help='one exact ZIP filename')
    action.add_argument('--pick',action='store_true',help='choose a ZIP by number')
    action.add_argument('--first',action='store_true',help='first ZIP in sorted order')
    p.add_argument('--ssh',nargs=argparse.REMAINDER,help='last option, followed by SSH flags and destination')
    args=p.parse_args()
    token=os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if not token:
        if not shutil.which('gh'): sys.exit('On Mac run brew install gh and gh auth login --hostname github.com --web')
        token=subprocess.check_output(['gh','auth','token','--hostname','github.com'],text=True).strip()
    if args.tags:
        for page in range(1,101):
            data=api('/releases?per_page=100&page='+str(page),token)
            for r in data: print(r['tag_name'])
            if len(data)<100: break
        return
    items=assets(args.tag,token)
    items.sort(key=lambda i:i['name'])
    if not items: sys.exit('No uploaded assets on this tag.')
    for i,v in enumerate(items,1): print(f"{i:3}   {v['size']/2**20:8.1f} MiB   {v['name']}",flush=True)
    if args.pick:
        answer=input('One ZIP number for TUM, or Enter to cancel: ').strip()
        if not answer: return
        if not answer.isdecimal() or not 1<=int(answer)<=len(items): sys.exit('Invalid choice')
        args.asset=items[int(answer)-1]['name']
    if not args.asset and not args.first: return
    if not args.ssh: p.error('Specify --ssh followed by your SSH destination, including any -J option')
    choices=sorted([v for v in items if v['name'].lower().endswith('.zip') and (args.first or v['name']==args.asset)],key=lambda v:v['name'])
    if not choices: sys.exit('No matching ZIP. Check list above.')
    a=choices[0]
    if a['size']>1024**3: sys.exit('Single archive exceeds 1 GiB. Ask for per-batch release assets.')
    print('Sending one download request to TUM for',a['name'],flush=True)
    msg={k:a.get(k) for k in ['name','size','digest','id']}
    msg['url']=api('/releases/assets/'+str(int(a['id'])),token,True)
    # Only the temporary one-asset URL and metadata travel on stdin.
    # No GitHub token in SSH environment, arguments, script text or files.
    import base64
    code=base64.b64encode(Path(__file__).read_bytes()).decode('ascii')
    command="python3 -c \"import base64;exec(base64.b64decode('"+code+"'))\" --receive"
    env={k:v for k,v in os.environ.items() if k not in ('GH_TOKEN','GITHUB_TOKEN')}
    subprocess.run(['ssh','-T',*args.ssh,command],input=json.dumps(msg).encode(),env=env,check=True)

if __name__=='__main__':
    if sys.argv[1:]==['--receive']: remote()
    else:
        try: main()
        except subprocess.CalledProcessError: sys.exit('Command failed. Check GitHub access and the SSH command.')
        except (RuntimeError,error.URLError) as exc: sys.exit(str(exc))
