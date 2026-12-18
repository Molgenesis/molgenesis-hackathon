#!/usr/bin/env bash
# usage: bash queue.sh "<tag> <seed> <flags>" ...   runs the jobs one after another: train, then score on the real sites
cd "$(dirname "$0")"; mkdir -p runs logs
for job in "$@"; do
  set -- $job; tag=$1; seed=$2; shift 2
  if [ -f "runs/${tag}_s${seed}.csv" ]; then continue; fi
  OMP_NUM_THREADS=${THREADS:-4} python union_plus.py runs --tag "$tag" --seed "$seed" --threads ${THREADS:-4} "$@" > "logs/${tag}_s${seed}.log" 2>&1 \
    && OMP_NUM_THREADS=2 python real_eval.py score "runs/${tag}_s${seed}.pt" "runs/${tag}_s${seed}.csv" >> "logs/${tag}_s${seed}.log" 2>&1
  echo "$(date +%H:%M:%S) done ${tag}_s${seed} exit=$?" >> logs/queue.log
done
