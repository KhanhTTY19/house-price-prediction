#!/bin/bash
# Checks after the one final training (no fit, no tuning). Same thread settings as the final run.
set -uo pipefail
cd ~/house-price-final
grep -q FINAL_DONE logs/run_final.out || { echo "final run not done"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=~/envs/house/bin/python
Q=data/processed/qc
md5sum $Q/ext_overlap_summary.csv $Q/ext_overlap_rows.csv $Q/noise_floor.csv > logs/qc_before_post_checks.md5
date "+%F %T parity on all test rows"; $PY src/model/predictor.py --check 3955 || echo "PARITY_FAILED"
date "+%F %T demo evaluation"; $PY src/model/predictor.py --demo-eval || echo "DEMO_FAILED"
date "+%F %T external overlap"; $PY src/model_check/ext_overlap.py || echo "OVERLAP_FAILED"
date "+%F %T near-copies"; $PY src/model_check/leak_twins.py || echo "TWINS_FAILED"
date "+%F %T noise floor"; $PY src/model_check/noise_floor.py || echo "NOISE_FAILED"
echo "== QC tables rewritten by the checks vs the committed versions"; md5sum -c logs/qc_before_post_checks.md5
sha256sum data/processed/model_final_s2.joblib $Q/s2/final_test/* $Q/s2/leak_twins.csv > logs/final_checksums.sha256
date "+%F %T post checks done"; echo POST_DONE
