#!/bin/sh
# Final audit fixes. Run from scripts/nsd with the v1v4sd env active:
#   caffeinate -i sh run_final_fixes.sh 2>&1 | tee ../../outputs_nsd/final_fixes_log.txt
echo "=== 1/2 image + V1 with separate penalties (about 1 hour) ==="; python 07b_image_banded.py
echo "=== 2/2 networks with a wider tuning range (several hours) ==="; python 02c_networks_wide.py
echo "=== done: see outputs_nsd/image_banded.md and outputs_nsd/subj0*/stage2c ==="
