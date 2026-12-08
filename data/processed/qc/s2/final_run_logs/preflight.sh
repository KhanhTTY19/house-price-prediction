#!/bin/bash
set -uo pipefail
cd ~/house-price-final
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=~/envs/house/bin/python
date "+%F %T preflight"
echo "== source = commit 5ac6aaa"; sha256sum --quiet -c logs/commit_5ac6aaa.sha256 && echo "OK   all 213 tracked files match the commit" || { echo "FAIL source"; exit 1; }
$PY logs/preflight.py || exit 2
echo "== transfer artifacts"; $PY src/model/predictor.py --verify-artifacts || exit 3
echo "== dev feature parity"; $PY src/model/predictor.py --check-dev 1000 || exit 4
echo "== serving / final tests (synthetic)"; $PY -m unittest discover -s tests -p "test_final.py" 2>&1 | tail -3 | grep -q "^OK" && echo "OK   test_final" || exit 5
date "+%F %T preflight done"; echo PREFLIGHT_ALL_PASSED
