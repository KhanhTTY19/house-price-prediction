# Results on data version 1 (kept for the record)

These files come from the first modelling rounds (29/11/2026) on **data version 1** (23139 listings, no coordinates
from the source, 3466 test listings). They are not comparable with the current results:

- data version 2 (December 2026) re-crawled Nhà Tốt with coordinates, so the table, the dev / test split
  (`qc/model_split.csv`, now 22327 / 3955 listings, grouped by `split_group`) and every number changed;
- every modelling result file directly in `qc/` (`model_*`, `leak_twins.csv`, `ext_overlap_*`, `noise_floor.csv`) is from
  data version 2 (round 3, decisions D95-D108 in `docs/decision_log.md`); the cleaning, EDA and time-analysis files
  there come from the data stage.

| File | What it is (data version 1) |
|---|---|
| `model_holdout_*.csv` (no suffix) | first test scoring, round-1 ensemble (D77: median APE 14.08%) |
| `model_compare_*_extra.*` | the extra models of the first comparison (OLS, LASSO, tree, random forest) |
| `model_check_results.csv` | the data readiness check of the exploration stage (`src/model_check/readiness_check.py`, GBM + location encoding 16.25%); the version-2 numbers in README section 4.2 were not saved to a file in this branch |

The second test scoring on data version 1 (D85: 12.54%) and the full set of version-1 result files are in Git:
commit `845c8af` on branch `model-round2` (`git show 845c8af:data/processed/qc/model_holdout_results_r3.csv`).
