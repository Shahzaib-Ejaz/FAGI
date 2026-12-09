#!/usr/bin/env bash
# Used by .github/workflows/rerun-cicids.yml. "before" records the cache files a job starts with; "after" copies
# the files the job created to ci_new_cache/, so each job uploads only its own work.
set -euo pipefail
cd "$(dirname "$0")/.."
C=experiments/results/cache
mkdir -p "$C"
case "${1:?before or after}" in
  before) ls "$C" | sort > /tmp/ci_cache_before.txt ;;
  after)
    mkdir -p ci_new_cache
    ls "$C" | sort > /tmp/ci_cache_after.txt
    comm -13 /tmp/ci_cache_before.txt /tmp/ci_cache_after.txt | while read -r f; do cp "$C/$f" ci_new_cache/; done
    echo "new cache files: $(ls ci_new_cache | wc -l)" ;;
esac
