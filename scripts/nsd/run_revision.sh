#!/bin/sh
# Revision runs, in priority order. Run from scripts/nsd with the v1v4sd env active:
#   caffeinate -i sh run_revision.sh 2>&1 | tee ../../outputs_nsd/revision_log.txt
set -e
OUT=../../outputs_nsd
# keep the first-grid hierarchy results instead of overwriting them
for d in $OUT/subj0*; do
  if [ -d "$d/stage3a" ] && [ ! -d "$d/stage3a_narrowgrid" ]; then mv "$d/stage3a" "$d/stage3a_narrowgrid"; fi
done
echo "=== 1/3 hierarchy + scaling, extended gamma grid ==="; python 03_hierarchy_and_scaling.py
echo "=== 2/3 statistics ===";                             python 04_stats.py
echo "=== 3/3 MLPs refit on full training set ===";         python 02b_networks_refit.py
echo "=== done: see outputs_nsd/revision_stats.md ==="
