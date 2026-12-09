#!/usr/bin/env bash
# Reruns every CICIDS2017 experiment on the corrected release, split over two workers (one core each).
# Each step is skipped once it has finished (marker file); unfinished steps resume from the model cache.
#   bash scripts/rerun_cicids.sh A    and    bash scripts/rerun_cicids.sh B    (in parallel), then
#   bash scripts/rerun_cicids.sh C    (after both have finished)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=experiments/results/logs
DONE=$LOG/rerun_done
mkdir -p "$LOG" "$DONE"
PY="python3 -W ignore"

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "[skip] $name"; return; fi
  echo "[start] $name $(date -u +%FT%TZ)"
  "$@" >> "$LOG/rerun_$name.log" 2>&1
  touch "$DONE/$name"
  echo "[done] $name $(date -u +%FT%TZ)"
}

wait_for() { while [ ! -f "$DONE/$1" ]; do sleep 60; done; }

case "${1:?worker A, B or C}" in
  A)
    step compute_s0 $PY experiments/cicids_compute.py --seeds 0 --extra
    wait_for compute_s12
    step attacks_cv_f012 $PY experiments/strong_attacks.py --extra --folds 0 1 2 --threads 1
    step compute_temporal $PY experiments/cicids_compute.py --protocol temporal
    step attacks_temporal $PY experiments/strong_attacks.py --protocol temporal --threads 1
    step mia_canary $PY experiments/mia_canary.py
    ;;
  B)
    step compute_s12 $PY experiments/cicids_compute.py --seeds 1 2
    wait_for compute_s0
    step attacks_cv_f34 $PY experiments/strong_attacks.py --extra --folds 3 4 --threads 1
    step extra_controls $PY experiments/extra_controls.py --pool_folds 0 1 2
    ;;
  C)
    for d in mia_canary attacks_cv_f34; do wait_for $d; done
    step exp1 $PY experiments/exp1_cicids_benchmark.py
    step exp5_temporal $PY experiments/exp5_temporal.py
    step robust_checks $PY experiments/robust_checks.py
    step attack_checks $PY experiments/attack_checks.py --threads 1
    step ablation $PY experiments/ablation.py --skip_synthetic
    ;;
esac
