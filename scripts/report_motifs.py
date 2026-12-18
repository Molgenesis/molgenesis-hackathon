"""Make a self-contained HTML report and a small handoff archive."""
import argparse
from pathlib import Path
import zipfile

from molgenesis.motifs.library import OUTPUT
from molgenesis.motifs.report import sections

ROOT = Path(__file__).resolve().parents[1]


def main(folder):
    html = (ROOT / "docs" / "motif_report.html.template").read_text(encoding="utf-8")
    for key, value in sections(folder):
        html = html.replace("{{" + key + "}}", value)
    page = folder / "index.html"
    page.write_text(html, encoding="utf-8")
    package = folder / "MolGenesis_motif_review.zip"
    artifacts = [page, folder / "example_panel.npz"]
    artifacts.extend(folder / "evaluation" / (f+".csv") for f in ("scores", "groups", "tilt_scores", "vote_gaps"))
    real = folder / "experimental" / "registration.csv"
    if real.is_file():
        artifacts.append(real)
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in artifacts:
            z.write(path, path.name)
        for name in ("scores.csv", "groups.csv", "robustness.csv", "real_controls.csv"):
            path = folder / "site_net" / name
            if path.is_file():
                z.write(path, "site_net/" + name)
    print(f"{page} and {package.name} ({package.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    main(parser.parse_args().folder)
