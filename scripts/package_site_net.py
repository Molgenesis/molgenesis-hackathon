"""Build the portable inference kit without including source archives or training data."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile

from molgenesis.motifs.library import OUTPUT
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("eight_raw", "eight_jitter", "eight_combined", "eight_sparse", "extended_raw", "extended_combined")


def package(folder):
    models = folder / "site_net"
    final = folder / "MolGenesis_site_net.zip"
    payload = {"site_net.py": (ROOT / "src/molgenesis/motifs/site_net.py").read_bytes(),
               "README.md": (ROOT / "docs/site_net.md").read_bytes(),
               "index.html": (folder / "index.html").read_bytes()}
    for name in MODELS:
        payload[name+".pt"] = (models / (name+".pt")).read_bytes()
    for name in ("scores.csv","groups.csv","robustness.csv","real_controls.csv"):
        if name != "real_controls.csv" or (models / name).is_file():
            payload["site_net/"+name] = (models / name).read_bytes()
    for name in ("scores.csv","groups.csv","tilt_scores.csv","vote_gaps.csv"):
        payload["baseline/"+name] = (folder/"evaluation"/name).read_bytes()
    with np.load(folder / "example_panel.npz") as a:
        buf = io.BytesIO()
        np.savez_compressed(buf, sample_id=a["sample_id"], noisy_hz=a["raw_hz"],
                            delta_hz=a["delta_hz"], z_A=a["z_A"], pitch_A=a["pitch_A"])
        payload["demo.npz"] = buf.getvalue()
        text = io.StringIO(newline="")
        writer = csv.writer(text)
        writer.writerow(["sample_id", "site_group"])
        writer.writerows(zip(a["sample_id"], a["site_group"], strict=True))
        payload["demo_truth.csv"] = text.getvalue().encode()
    payload["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in payload.items()).encode()
    tmp = final.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in payload.items():
            z.writestr(name, data)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid archive")
    tmp.replace(final)
    print(f"{final} ({final.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    package(parser.parse_args().folder)
