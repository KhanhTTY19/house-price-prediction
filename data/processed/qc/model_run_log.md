
## run_compare 2026-11-29 02:42 _smoke

args: `{'models': ['base', 'hgb'], 'n_iter': 2, 'inner': 2, 'outer': 5, 'seeds': [0], 'n_jobs': 5, 'threads_per_fit': 4, 'quick': True, 'skip_variants': False, 'tag': '_smoke'}`

winner: **hgb** medAPE 16.40% (mean of seeds [0])

```
model variant   medAPE  medAPE_sd  within20       R2      bias  n_seeds
  hgb default 0.163791        NaN  0.580034 0.850467 -0.490412        1
  hgb   gbest 0.163960        NaN  0.581660 0.849871 -0.575803        1
  hgb  nested 0.163960        NaN  0.581660 0.849871 -0.575803        1
 base   fixed 0.269614        NaN  0.386723 0.666608  0.163207        1
```

## run_compare 2026-11-29 03:12 

args: `{'models': None, 'n_iter': 12, 'inner': 3, 'outer': 5, 'seeds': [0, 1, 2], 'n_jobs': 5, 'threads_per_fit': 4, 'quick': False, 'skip_variants': False, 'tag': ''}`

winner: **xgb** medAPE 15.70% (mean of seeds [0, 1, 2])

```
 model variant   medAPE  medAPE_sd  within20       R2      bias  n_seeds
   xgb   gbest 0.156977   0.000185  0.597757 0.853882 -0.343683        3
cat_te   gbest 0.157148   0.000658  0.599044 0.858978 -0.351520        3
   xgb  nested 0.157301        NaN  0.597113 0.853674 -0.332483        1
cat_te  nested 0.157532        NaN  0.599553 0.858213 -0.578538        1
   cat   gbest 0.159199   0.000851  0.594673 0.859450 -0.046512        3
   hgb   gbest 0.159661   0.000459  0.591166 0.854674 -0.481899        3
   hgb  nested 0.159757        NaN  0.592233 0.853553 -0.497473        1
   cat  nested 0.159800        NaN  0.591166 0.858591  0.014436        1
cat_te default 0.161248        NaN  0.587252 0.853381 -0.521722        1
  lgbm   gbest 0.162060   0.000857  0.588048 0.854471 -0.540137        3
  lgbm  nested 0.162160        NaN  0.586896 0.851990 -0.512543        1
   xgb default 0.163208        NaN  0.585218 0.850326 -0.463660        1
   hgb default 0.163791        NaN  0.580034 0.850467 -0.490412        1
  lgbm default 0.163903        NaN  0.581355 0.850716 -0.636136        1
   cat default 0.165722        NaN  0.575408 0.851415 -0.033206        1
 ridge  nested 0.194692        NaN  0.511361 0.808044 -0.706082        1
 ridge   gbest 0.194845   0.000311  0.510564 0.808119 -0.686003        3
 ridge default 0.194911        NaN  0.509937 0.808166 -0.762939        1
  base   fixed 0.268734   0.000766  0.386265 0.666830  0.154932        3
```

## run_post 2026-11-29 03:19 parts=['drift', 'importance', 'intervals', 'regions', 'segments', 'weights'] model=xgb

see model_run_post.log and model_*.csv

## run_improve 2026-11-29 03:43 steps=['combo', 'ensemble', 'final', 'street', 'target', 'text', 'tune']

reference xgb: 15.70% | gains: {"street_in_ward_m30": 0.01, "street_in_district_m30": -0.07, "street_both_m30": 0.02, "street_in_ward_m10": 0.02, "text_ridge": 0.41, "text_ridge_svd20": 0.47, "target_ppm2": -0.03}

final: ['xgb', 'cat_te', 'hgb', 'cat'] medAPE 14.76% | features {'te_levels': ['province', 'district', 'ward'], 'te_smooth': 10.0, 'text': 'ridge_svd', 'target': 'price', 'native': False}

## run_improve 2026-11-29 04:10 steps=['final', 'tune']

reference xgb: 15.70% | gains: {}

final: ['xgb', 'cat_te', 'hgb', 'cat'] medAPE 14.68% | features {'te_levels': ['province', 'district', 'ward'], 'te_smooth': 10.0, 'text': 'ridge_svd', 'target': 'price', 'native': False}

## run_holdout 2026-11-29 04:15

```
                                            setting  n_test  medAPE   MAPE  within10  within20     R2  RMSE_log  bias_med_pct  bias_mean_pct  coverage  width_med_rel
                  PRIMARY ensemble (models x seeds)    3466  0.1408 0.2091    0.3814    0.6509 0.8981    0.2778        0.4431         1.0129       NaN            NaN
                              single xgb (seed avg)    3466  0.1403 0.2128    0.3777    0.6466 0.8939    0.2836        0.0926         0.9067       NaN            NaN
                           single cat_te (seed avg)    3466  0.1406 0.2127    0.3722    0.6440 0.8952    0.2818        0.0260         0.9052       NaN            NaN
                              single hgb (seed avg)    3466  0.1467 0.2212    0.3566    0.6218 0.8883    0.2909        0.4796         1.0764       NaN            NaN
                              single cat (seed avg)    3466  0.1402 0.2127    0.3765    0.6440 0.8953    0.2816        0.6717         1.1636       NaN            NaN
                           interval 80% raw q10/q90    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.7017         0.6114
                 interval 80% CQR (qhat=0.0712 log)    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8165         0.8580
interval 80% CQR binned by predicted price (5 bins)    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8156         0.8760
```

## run_holdout_r3 2026-11-29 16:51 config=model_round2_final.json

```
                                            setting  n_test  medAPE   MAPE  within10  within20     R2  RMSE_log  bias_med_pct  bias_mean_pct  coverage  width_med_rel
                  PRIMARY ensemble (models x seeds)    3466  0.1254 0.1919    0.4048    0.6795 0.9116    0.2588       -0.3539         0.5313       NaN            NaN
                              single xgb (seed avg)    3466  0.1297 0.1943    0.4031    0.6806 0.9092    0.2623       -0.1435         0.5638       NaN            NaN
                           single cat_te (seed avg)    3466  0.1286 0.1940    0.4010    0.6774 0.9099    0.2613       -0.4706         0.3995       NaN            NaN
                              single cat (seed avg)    3466  0.1292 0.1932    0.4100    0.6696 0.9108    0.2600       -0.2209         0.6309       NaN            NaN
                           interval 80% raw q10/q90    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.6050         0.4384
                 interval 80% CQR (qhat=0.1140 log)    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8229         0.8067
interval 80% CQR binned by predicted price (5 bins)    3466     NaN    NaN       NaN       NaN    NaN       NaN           NaN            NaN    0.8217         0.8027
```
