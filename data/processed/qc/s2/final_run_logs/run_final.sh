#!/bin/bash
# Final training of S2 + the one test evaluation (run once). 5 seeds = 5 loky workers x 8 CatBoost threads (40 cores).
# BLAS / OpenMP fixed at 8 threads: the feature build runs in the main process (8 threads), the workers inherit 8.
set -euo pipefail
cd ~/house-price-final
grep -q PREFLIGHT_ALL_PASSED logs/preflight.out || { echo "preflight not passed"; exit 1; }
test ! -e data/processed/qc/s2/final_test && test ! -e data/processed/model_final_s2.joblib
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=~/envs/house/bin/python
$PY - > logs/run_env.json <<PYEOF
import json, os, platform, sys
import numpy, scipy, sklearn, pandas, joblib, catboost, lightgbm, threadpoolctl
from threadpoolctl import threadpool_info
print(json.dumps(dict(host=platform.node(), cpus=os.cpu_count(), python=sys.version.split()[0],
  versions={m.__name__: m.__version__ for m in (numpy, scipy, sklearn, pandas, joblib, catboost, lightgbm, threadpoolctl)},
  env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
  main_process_threadpools=[(i.get("internal_api"), i.get("num_threads")) for i in threadpool_info()],
  run_holdout_args=dict(n_jobs=5, threads_per_fit=8), commit=open("logs/COMMIT").read().strip()), indent=1))
PYEOF
date "+%F %T final training start"
$PY src/model/run_holdout.py --out data/processed/qc/s2/final_test --model-file data/processed/model_final_s2.joblib --n-jobs 5 --threads-per-fit 8
date "+%F %T final training done"
echo FINAL_DONE
