"""Inputs for Ghazal's union recipe, rebuilt locally (nothing is downloaded, team folders are only read).

    python prep_inputs.py

1. packs/<batch>.npz  : the legacy site release (afm-site-v2) as her fetch_sites.py stores it, but only the four closest
                        planes of the noisy patches (her site_cnn_union.py uses x[:4]); float16.
2. ai3d_patches.npz   : her code/extract_ai3d.py run unchanged on the team's AI3D stacks.
"""
import sys, pathlib, subprocess, os; sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from common import envfix, paths  # noqa
import numpy as np

OUT = paths.DATA / "team"; (OUT / "packs").mkdir(parents=True, exist_ok=True)
n = 0
for d in sorted((paths.SITE_RUN / "index").iterdir()):
    f = d / "patches.npz"
    if not f.exists(): continue
    b = int(d.name.split("_")[-1]); dst = OUT / "packs" / f"{b:03d}.npz"
    if dst.exists(): n += 1; continue
    with np.load(f, allow_pickle=False) as z:
        np.savez(dst, sample_id=z["sample_id"], noisy=z["noisy_hz"][:, :4].astype(np.float16))
    n += 1
print("packs", n, flush=True)
ai = OUT / "ai3d_patches.npz"
if not ai.exists():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(paths.GHAZAL / "code" / "extract_ai3d.py"), str(paths.AI3D), str(ai), str(paths.JULIUS)], env=env, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
d = np.load(ai); print("ai3d", d["X"].shape, d["X"].dtype, [str(c) for c in d["classes"]])
