"""Download every compact site pack of release afm-site-v2, keep only the noisy+clean patches as float16, delete the zip.
Usage: python fetch_sites.py OUT_DIR   (needs gh CLI authenticated)"""
import sys, subprocess, zipfile, io, os, numpy as np, hashlib, concurrent.futures as cf
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
REPO = "Molgenesis/molgenesis-hackathon"
def one(b):
    dst = os.path.join(out, f"{b:03d}.npz")
    if os.path.exists(dst): return b, "cached"
    name = f"MolGenesis_sites_{b:03d}.zip"; tmp = os.path.join(out, "tmp_%03d" % b); os.makedirs(tmp, exist_ok=True)
    r = subprocess.run(["gh", "release", "download", "afm-site-v2", "-R", REPO, "-p", name, "-D", tmp, "--clobber"], capture_output=True, text=True)
    zp = os.path.join(tmp, name)
    if r.returncode or not os.path.exists(zp): return b, "missing: " + r.stderr.strip()[:80]
    with zipfile.ZipFile(zp) as z:
        member = [n for n in z.namelist() if n.endswith("patches.npz")]
        if not member: return b, "no patches.npz"
        d = np.load(io.BytesIO(z.read(member[0])), allow_pickle=False)
        np.savez(dst, sample_id=d["sample_id"], clean=d["clean_hz"].astype(np.float16), noisy=d["noisy_hz"].astype(np.float16), valid=d["valid"])
    os.remove(zp); os.rmdir(tmp); return b, "ok"
with cf.ThreadPoolExecutor(6) as ex:
    for b, s in ex.map(one, range(4, 232)):
        if s != "ok" and s != "cached": print(b, s, flush=True)
print("done", len([f for f in os.listdir(out) if f.endswith(".npz")]), "packs")
