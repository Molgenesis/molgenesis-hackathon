"""Absolute locations used by every realsim script. Team folders are READ-ONLY."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # .../MolGenesis_Exotic/realsim
EXOTIC = ROOT.parent                                    # .../MolGenesis_Exotic
HACK = EXOTIC.parent                                    # .../Hack
USER_REPO = HACK / "molgenesis-hackathon"               # the user's working copy (READ-ONLY)
USER_SRC = USER_REPO / "src"
BRANCHES = HACK / "MolGenesis_Branches"                 # one folder per GitHub branch (READ-ONLY)
JULIUS = BRANCHES / "julius" / "structural-relaxation" / "julius"
FUSION = BRANCHES / "feature" / "resolvefusion-ai" / "ResolveFusion"
BNL = EXOTIC / "external" / "bnl_hrafm"                 # organisers' raw scans (downloaded, untrusted input)
DATA = ROOT / "data"
RESULTS = ROOT / "results"
AFM_CONTROLS = HACK / "MolGenesis_AFM_Controls"         # Samuel's new simulated site dataset (READ-ONLY)
GHAZAL = BRANCHES / "ghazal" / "sidegroup-classifier" / "sidegroup_classifier"   # READ-ONLY
SITE_RUN = USER_REPO / "data" / "MolGenesis_site_run"   # legacy site release afm-site-v2 (READ-ONLY)
AI3D = USER_REPO / "data" / "train_ai3d"                # team AI3D stacks (READ-ONLY)
TEAM_EVAL = ROOT / "team_eval"                          # comparisons on the team's real-control benchmark
