
## run_compare 2026-12-07 12:35 

args: `{'models': None, 'n_iter': 12, 'inner': 3, 'outer': 5, 'seeds': [0, 1, 2], 'n_jobs': 5, 'threads_per_fit': 4, 'quick': False, 'skip_variants': False, 'tag': ''}`

winner: **cat_te** medAPE 15.75% (mean of seeds [0, 1, 2])

| model   | variant   |   medAPE |   medAPE_sd |   within20 |                       R2 |    bias |   n_seeds |
|:--------|:----------|---------:|------------:|-----------:|-------------------------:|--------:|----------:|
| cat_te  | nested    |   0.1574 |    nan      |     0.6000 |                   0.8589 |  0.0754 |         1 |
| cat_te  | gbest     |   0.1575 |      0.0010 |     0.6000 |                   0.8594 | -0.2984 |         3 |
| cat     | nested    |   0.1575 |    nan      |     0.5989 |                   0.8599 | -0.0961 |         1 |
| xgb     | gbest     |   0.1576 |      0.0013 |     0.5981 |                   0.8534 | -0.0446 |         3 |
| cat     | gbest     |   0.1578 |      0.0003 |     0.6006 |                   0.8602 | -0.0543 |         3 |
| hgb     | gbest     |   0.1587 |      0.0010 |     0.5967 |                   0.8544 | -0.2939 |         3 |
| hgb     | nested    |   0.1588 |    nan      |     0.5956 |                   0.8532 | -0.1713 |         1 |
| lgbm    | gbest     |   0.1588 |      0.0015 |     0.5955 |                   0.8540 | -0.1319 |         3 |
| xgb     | nested    |   0.1594 |    nan      |     0.5985 |                   0.8528 | -0.3308 |         1 |
| lgbm    | nested    |   0.1611 |    nan      |     0.5905 |                   0.8523 | -0.1803 |         1 |
| lgbm    | default   |   0.1614 |    nan      |     0.5878 |                   0.8509 | -0.2135 |         1 |
| rf      | nested    |   0.1616 |    nan      |     0.5844 |                   0.8366 | -0.5718 |         1 |
| xgb     | default   |   0.1618 |    nan      |     0.5880 |                   0.8496 | -0.5030 |         1 |
| hgb     | default   |   0.1619 |    nan      |     0.5876 |                   0.8501 | -0.3340 |         1 |
| rf      | gbest     |   0.1624 |      0.0013 |     0.5832 |                   0.8371 | -0.6940 |         3 |
| cat_te  | default   |   0.1626 |    nan      |     0.5920 |                   0.8539 | -0.4177 |         1 |
| rf      | default   |   0.1638 |    nan      |     0.5832 |                   0.8352 | -0.5872 |         1 |
| cat     | default   |   0.1640 |    nan      |     0.5824 |                   0.8523 | -0.0232 |         1 |
| lasso   | gbest     |   0.1921 |      0.0007 |     0.5165 |                   0.8041 | -0.8633 |         3 |
| lasso   | default   |   0.1921 |    nan      |     0.5151 |                   0.8051 | -0.7521 |         1 |
| lasso   | nested    |   0.1922 |    nan      |     0.5159 |                   0.8041 | -0.8080 |         1 |
| ridge   | default   |   0.1926 |    nan      |     0.5148 |                   0.8070 | -0.6456 |         1 |
| ols     | nested    |   0.1926 |    nan      |     0.5144 | -296964519317470208.0000 | -0.2245 |         1 |
| ols     | default   |   0.1926 |    nan      |     0.5144 | -296964519317470208.0000 | -0.2245 |         1 |
| ridge   | nested    |   0.1927 |    nan      |     0.5146 |                   0.8072 | -0.6127 |         1 |
| ols     | gbest     |   0.1929 |      0.0004 |     0.5140 | -100041147707651712.0000 | -0.2667 |         3 |
| ridge   | gbest     |   0.1930 |      0.0005 |     0.5145 |                   0.8076 | -0.5189 |         3 |
| dtree   | gbest     |   0.2019 |      0.0007 |     0.4963 |                   0.7668 | -0.4754 |         3 |
| dtree   | default   |   0.2027 |    nan      |     0.4955 |                   0.7664 | -0.4961 |         1 |
| dtree   | nested    |   0.2037 |    nan      |     0.4927 |                   0.7630 | -0.5776 |         1 |
| base    | fixed     |   0.2644 |      0.0002 |     0.3907 |                   0.6633 |  0.6521 |         3 |

## run_post 2026-12-07 12:50 parts=['drift', 'importance', 'intervals', 'regions', 'segments', 'weights'] model=cat_te

see model_run_post.log and model_*.csv

## run_improve 2026-12-07 13:46 steps=['combo', 'ensemble', 'final', 'street', 'target', 'text', 'tune']

reference cat_te: 15.75% | gains: {"street_in_ward_m30": 0.12, "street_in_district_m30": 0.1, "street_both_m30": 0.2, "street_in_ward_m10": 0.08, "text_ridge": 0.65, "text_ridge_svd20": 0.68, "target_ppm2": 0.02}

final: ['cat_te', 'xgb', 'hgb', 'cat'] medAPE 14.56% | features {'te_levels': ['province', 'district', 'ward', 'street', 'street_d'], 'te_smooth': {'default': 10.0, 'street': 30.0, 'street_d': 30.0}, 'text': 'ridge_svd', 'target': 'price', 'native': False}

## run_holdout_r3 2026-12-07 23:36 config=model_round2_final.json

```
                                            setting  n_test  medAPE   MAPE  MAE_trieu  MedAE_trieu  RMSE_trieu  within10  within20     R2  RMSE_log  bias_med_pct  bias_mean_pct  coverage  width_med_rel
                  PRIMARY ensemble (models x seeds)    3955  0.1269 0.1941  1974.2091     693.5087   9726.6947    0.4013    0.6882 0.8984    0.2664       -0.7043        -0.1934       NaN            NaN
                           single cat_te (seed avg)    3955  0.1269 0.1941  1974.2091     693.5087   9726.6947    0.4013    0.6882 0.8984    0.2664       -0.7043        -0.1934       NaN            NaN
                  SECONDARY tail-weighted alpha=2.0    3955  0.1300 0.1962  1983.7657     712.4204   9832.1736    0.3957    0.6867 0.8967    0.2687       -0.8397        -0.2625       NaN            NaN
                           interval 80% raw q10/q90    3955     NaN    NaN        NaN          NaN         NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.5846         0.4171
                 interval 80% CQR (qhat=0.1491 log)    3955     NaN    NaN        NaN          NaN         NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8394         0.9097
interval 80% CQR binned by predicted price (5 bins)    3955     NaN    NaN        NaN          NaN         NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8372         0.8662
```
