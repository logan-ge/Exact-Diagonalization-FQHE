#!/bin/sh
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results cache
python3 -u validate.py >results/validation.txt
cat results/validation.txt
python3 -u sweep.py
python3 -u overlap.py
python3 -u spatial.py axial
python3 -u spatial.py full
python3 -u spatial10.py
python3 verify_results.py >results/direct-checks.txt
python3 statistics_run.py
python3 report.py
