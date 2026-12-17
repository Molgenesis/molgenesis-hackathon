"""List or mirror the BNL Box share of the challenge data (Nextcloud public WebDAV).
BNL_SHARE=<share id> python fetch_bnl.py list            -> every file with size
BNL_SHARE=<share id> python fetch_bnl.py get OUT [regex] -> download files whose path matches regex (default: all), skipping existing
The share id is the last part of the data link the organisers sent to the teams (…/index.php/s/<share id>)."""
import sys, re, os, urllib.parse, xml.etree.ElementTree as ET, concurrent.futures as cf
TOKEN = os.environ["BNL_SHARE"]; BASE = f"https://bnlbox.sdcc.bnl.gov/public.php/dav/files/{TOKEN}/"
def http(args):
    import subprocess                                                           # curl: uses the system certificate store
    return subprocess.run(["curl", "-sS", "--fail", "-m", "600", "-u", TOKEN + ":", "-H", "X-Requested-With: XMLHttpRequest"] + args, capture_output=True, check=True).stdout
def ls(path=""):
    root = ET.fromstring(http(["-X", "PROPFIND", "-H", "Depth: 1", BASE + urllib.parse.quote(path)])); out = []
    for r in root.findall("{DAV:}response"):
        p = urllib.parse.unquote(r.find("{DAV:}href").text.split(f"/files/{TOKEN}/", 1)[1])
        if p.rstrip("/") == path.rstrip("/"): continue
        if r.find(".//{DAV:}collection") is not None: out += ls(p)
        else: out.append((p, int(r.find(".//{DAV:}getcontentlength").text)))
    return out
if __name__ == "__main__":
    files = ls()
    if sys.argv[1] == "list":
        for p, n in files: print(f"{n:11d} {p}")
        print(len(files), "files", sum(n for _, n in files) / 1e6, "MB")
    else:
        out = sys.argv[2]; rx = re.compile(sys.argv[3] if len(sys.argv) > 3 else ".")
        todo = [(p, n) for p, n in files if rx.search(p)]
        def get(pn):
            p, n = pn; dst = os.path.join(out, p)
            if os.path.exists(dst) and os.path.getsize(dst) == n: return 0
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            http(["-o", dst + ".part", BASE + urllib.parse.quote(p)])
            os.replace(dst + ".part", dst); return n
        with cf.ThreadPoolExecutor(8) as ex: tot = sum(ex.map(get, todo))
        print("downloaded", tot / 1e6, "MB;", len(todo), "files matched")
