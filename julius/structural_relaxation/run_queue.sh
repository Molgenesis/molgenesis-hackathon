#!/usr/bin/env bash
# Run relax.py under a watchdog (WSL2 on Windows laptops).
#
# On this laptop the NVIDIA driver occasionally resets the GPU (Windows System log: nvlddmkm, event 153).
# Windows recovers, but the CUDA context inside WSL dies silently: relax.py then spins at 100% CPU
# forever waiting for the GPU. This wrapper restarts relax.py when no output file has changed for
# STALL seconds, or when it exits with an error. Finished structures are skipped on restart, so only
# the relaxation in progress is lost. relax.py also exits on its own ("restart requested") when GPU
# memory has crept above --gpu-mem-restart GB; that restart is immediate and not counted as a failure.
# Extra arguments are passed to relax.py.
#
#   bash run_queue.sh                         # full queue, log in relax.out
#   bash run_queue.sh --sets control decoy
#   STALL=900 bash run_queue.sh               # stall timeout in s (default 600)
set -u
cd "$(dirname "$0")"
PY=${PY:-/root/envs/hrafm/bin/python}
STALL=${STALL:-600}
MAX_RESTARTS=${MAX_RESTARTS:-50}
LOG=relax.out

newest() {   # epoch seconds of the most recent write to the log or any output file
  find "$LOG" outputs/traj outputs/relaxed outputs/slabs -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1
}

restarts=0
while :; do
  echo "[watchdog] $(date '+%F %T') starting relax.py $* (restart $restarts)" >> "$LOG"
  "$PY" -u relax.py "$@" 2>&1 | grep --line-buffered -v -E 'UserWarning|torch.load|cell: Optional\[Tensor\]' >> "$LOG" &
  sleep 2
  pid=$(pgrep -n -f "python -u relax.py" || true)
  stalled=0
  while [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; do
    sleep 30
    last=$(newest); now=$(date +%s)
    if [ -n "$last" ] && [ $((now - last)) -gt "$STALL" ]; then
      echo "[watchdog] $(date '+%F %T') no progress for $((now - last)) s (GPU reset?), killing pid $pid" >> "$LOG"
      kill -9 "$pid" 2>/dev/null
      stalled=1
      break
    fi
  done
  wait 2>/dev/null
  if [ "$stalled" -eq 0 ] && tail -n 3 "$LOG" | grep -q "summary.csv"; then
    echo "[watchdog] $(date '+%F %T') queue finished" >> "$LOG"
    exit 0
  fi
  if [ "$stalled" -eq 0 ] && tail -n 3 "$LOG" | grep -q "restart requested"; then
    sleep 5      # planned restart to clear leaked GPU memory: not a failure, not counted
    continue
  fi
  restarts=$((restarts + 1))
  if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
    echo "[watchdog] giving up after $MAX_RESTARTS restarts" >> "$LOG"
    exit 1
  fi
  sleep 20      # give the driver a moment after a reset
done
