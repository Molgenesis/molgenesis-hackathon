#!/usr/bin/env bash
# Run bench_scoring.py with ppafm/OpenCL noise filtered out; log in bench.out. Extra arguments are passed on.
#   tmux new-session -d -s bench 'bash run_bench.sh --workers 10'
cd "$(dirname "$0")"
PY=${PY:-/root/envs/score/bin/python}
"$PY" -u bench_scoring.py "$@" 2>&1 \
  | grep --line-buffered -v -E 'Warning|RepeatedKernel|cl_program|loadSpecies|Initializing an OpenCL' >> bench.out
