#!/usr/bin/env bash
# Run from your Mac once you have a TUM GPU allocation.
set -euo pipefail
cd "$(dirname "$0")"
helper="${BATCH_HELPER:-$HOME/Downloads/batches.py}"
test -f "$helper" || { echo "Missing batches.py in Downloads"; exit 1; }
if python3 -m certifi >/dev/null 2>&1; then export SSL_CERT_FILE="$(python3 -m certifi)"; fi
ssh tum-gpu 'set -e; test -f "$(ls "$HOME"/MolGenesis_batches/*SF_index.zip | head -1)"; test -f "$(ls "$HOME"/MolGenesis_batches/*sites_232.zip | head -1)"; df -h "$HOME"; nvidia-smi --query-gpu=name,memory.free --format=csv'
for batch in 233 236 234; do
    if ssh tum-gpu "test -n \"\$(find ~/MolGenesis_batches -maxdepth 1 -name '*sites_${batch}.zip' -print -quit)\""; then
        echo "Reusing batch $batch. The trainer checks the NPZ digest."
    else
        python3 "$helper" --tag afm-sf-232-236 --asset "MolGenesis_sites_${batch}.zip" --ssh tum-gpu
    fi
done
# Use a dedicated fresh working directory on each run.
run="ResolveSites_$(date +%Y%m%d_%H%M%S)"
ssh tum-gpu "mkdir ~/$run"
scp ./*.py setup.sh "tum-gpu:$run/"
echo "Remote working folder ~/$run"
ssh tum-gpu "cd ~/$run && python3 inspect_sites.py && bash setup.sh && ~/.venvs/molgenesis-geometry/bin/python local_model.py train --out run1 --device cuda"
scp -r "tum-gpu:$run/run1" "./$run"
echo "Local results in $PWD/$run. Test archive 235 has not been used."
