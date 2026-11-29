# Kết quả mô hình hóa

Sinh tự động bởi `src/model/report.py` từ `data/processed/qc/model_*.csv`.


## Giai đoạn 1 - so sánh mô hình (dev, GroupKFold(5), 3 seed)

![](figures/model_compare.png)

| model                          | variant   |   medAPE |       sd |   within20 |     R2 |    bias |
|:-------------------------------|:----------|---------:|---------:|-----------:|-------:|--------:|
| XGBoost                        | gbest     |   0.1570 |   0.0002 |     0.5978 | 0.8539 | -0.3437 |
| CatBoost + TE                  | gbest     |   0.1571 |   0.0007 |     0.5990 | 0.8590 | -0.3515 |
| XGBoost                        | nested    |   0.1573 | nan      |     0.5971 | 0.8537 | -0.3325 |
| CatBoost + TE                  | nested    |   0.1575 | nan      |     0.5996 | 0.8582 | -0.5785 |
| CatBoost (cat gốc)             | gbest     |   0.1592 |   0.0009 |     0.5947 | 0.8594 | -0.0465 |
| HistGradientBoosting           | gbest     |   0.1597 |   0.0005 |     0.5912 | 0.8547 | -0.4819 |
| HistGradientBoosting           | nested    |   0.1598 | nan      |     0.5922 | 0.8536 | -0.4975 |
| CatBoost (cat gốc)             | nested    |   0.1598 | nan      |     0.5912 | 0.8586 |  0.0144 |
| CatBoost + TE                  | default   |   0.1612 | nan      |     0.5873 | 0.8534 | -0.5217 |
| LightGBM                       | gbest     |   0.1621 |   0.0009 |     0.5880 | 0.8545 | -0.5401 |
| LightGBM                       | nested    |   0.1622 | nan      |     0.5869 | 0.8520 | -0.5125 |
| XGBoost                        | default   |   0.1632 | nan      |     0.5852 | 0.8503 | -0.4637 |
| HistGradientBoosting           | default   |   0.1638 | nan      |     0.5800 | 0.8505 | -0.4904 |
| LightGBM                       | default   |   0.1639 | nan      |     0.5814 | 0.8507 | -0.6361 |
| CatBoost (cat gốc)             | default   |   0.1657 | nan      |     0.5754 | 0.8514 | -0.0332 |
| Ridge + TE vị trí              | nested    |   0.1947 | nan      |     0.5114 | 0.8080 | -0.7061 |
| Ridge + TE vị trí              | gbest     |   0.1948 |   0.0003 |     0.5106 | 0.8081 | -0.6860 |
| Ridge + TE vị trí              | default   |   0.1949 | nan      |     0.5099 | 0.8082 | -0.7629 |
| Mốc: trung vị giá/m² quận × DT | fixed     |   0.2687 |   0.0008 |     0.3863 | 0.6668 |  0.1549 |

### Biến thể đặc trưng (A3 chọn cờ trên train, C1 cấp mã hoá vị trí)

| model   | variant           |   medAPE |     sd | note                      |
|:--------|:------------------|---------:|-------:|:--------------------------|
| xgb     | A3_txt_train      |   0.1585 | 0.0001 | n_features=59 txt_kept=18 |
| xgb     | C1a_ward_type     |   0.1575 | 0.0008 | n_features=65 txt_kept=23 |
| xgb     | C1b_no_ward       |   0.1650 | 0.0012 | n_features=63 txt_kept=23 |
| xgb     | C1c_district_type |   0.1573 | 0.0006 | n_features=65 txt_kept=23 |

### Kiểm tra tỉnh táo

| model   | variant            |   medAPE |      R2 | note                       |
|:--------|:-------------------|---------:|--------:|:---------------------------|
| xgb     | sanity_permuted    |   0.4834 | -0.0781 | labels shuffled            |
| xgb     | sanity_randomsplit |   0.1547 |  0.8551 | rows split ignoring groups |

## Giai đoạn 2 - trọng số mẫu hai đầu giá (B1)

|   alpha |   medAPE |   within20 |   bias_D1 |   bias_D10 |   medAPE_D1 |   medAPE_D10 |
|--------:|---------:|-----------:|----------:|-----------:|------------:|-------------:|
|  0.0000 |   0.1570 |     0.5978 |   19.1588 |   -15.7186 |      0.2447 |       0.2412 |
|  0.5000 |   0.1587 |     0.5930 |   17.1496 |   -14.9723 |      0.2292 |       0.2363 |
|  1.0000 |   0.1616 |     0.5897 |   17.2451 |   -14.6250 |      0.2292 |       0.2333 |
|  2.0000 |   0.1626 |     0.5854 |   16.6152 |   -14.5245 |      0.2264 |       0.2304 |
![](figures/model_bias_by_decile.png)


## Giai đoạn 2 - loss quantile và khoảng dự đoán 80 % (B2)

| item                 |   seed |   medAPE |     MAPE |   within20 |       R2 |     bias |   coverage |   width_med_rel |   qhat_mean |
|:---------------------|-------:|---------:|---------:|-----------:|---------:|---------:|-----------:|----------------:|------------:|
| point_q50            |      0 |   0.1579 |   0.2579 |     0.5910 |   0.8441 |  -0.0787 |   nan      |        nan      |    nan      |
| point_squared        |      0 |   0.1568 |   0.2479 |     0.5978 |   0.8533 |  -0.2671 |   nan      |        nan      |    nan      |
| interval_raw_q10_q90 |      0 | nan      | nan      |   nan      | nan      | nan      |     0.6859 |          0.7097 |    nan      |
| point_q50            |      1 |   0.1597 |   0.2560 |     0.5919 |   0.8459 |  -0.2755 |   nan      |        nan      |    nan      |
| point_squared        |      1 |   0.1572 |   0.2476 |     0.5962 |   0.8543 |  -0.3205 |   nan      |        nan      |    nan      |
| interval_raw_q10_q90 |      1 | nan      | nan      |   nan      | nan      | nan      |     0.6881 |          0.7100 |    nan      |
| point_q50            |      2 |   0.1587 |   0.2567 |     0.5911 |   0.8447 |  -0.0270 |   nan      |        nan      |    nan      |
| point_squared        |      2 |   0.1569 |   0.2466 |     0.5992 |   0.8540 |  -0.4434 |   nan      |        nan      |    nan      |
| interval_raw_q10_q90 |      2 | nan      | nan      |   nan      | nan      | nan      |     0.6873 |          0.7126 |    nan      |
| interval_cqr         |      0 | nan      | nan      |   nan      | nan      | nan      |     0.8067 |          1.0183 |      0.0830 |
![](figures/model_interval_coverage.png)


## Giai đoạn 3 - phân khúc giá (A2)

| method               | cuts              |   seed |   accuracy |   macro_f1 |   f1_low |   f1_mid |   f1_high |   adjacent_acc |
|:---------------------|:------------------|-------:|-----------:|-----------:|---------:|---------:|----------:|---------------:|
| from_predicted_price | fixed             |      0 |     0.8536 |     0.8360 |   0.8159 |   0.8797 |    0.8124 |         0.9988 |
| from_predicted_price | fixed             |      1 |     0.8559 |     0.8389 |   0.8185 |   0.8811 |    0.8172 |         0.9990 |
| from_predicted_price | fixed             |      2 |     0.8569 |     0.8399 |   0.8184 |   0.8821 |    0.8192 |         0.9989 |
| direct_classifier    | fixed             |      0 |     0.8584 |     0.8412 |   0.8196 |   0.8838 |    0.8203 |         0.9983 |
| direct_classifier    | fixed             |      1 |     0.8568 |     0.8399 |   0.8222 |   0.8822 |    0.8153 |         0.9983 |
| direct_classifier    | fixed             |      2 |     0.8545 |     0.8372 |   0.8196 |   0.8806 |    0.8112 |         0.9980 |
| from_predicted_price | terciles          |      0 |     0.8098 |     0.8106 |   0.8522 |   0.7296 |    0.8499 |         0.9934 |
| relative_to_district | relative_district |      0 |     0.6373 |     0.6412 |   0.6940 |   0.5361 |    0.6934 |         0.9696 |

Ma trận nhầm lẫn (hàng = thật, cột = dự đoán):

| setting          | true       |   pred_thấp |   pred_trung bình |   pred_cao |
|:-----------------|:-----------|------------:|------------------:|-----------:|
| fixed_pred_s0    | thấp       |        2857 |               798 |         12 |
| fixed_pred_s0    | trung bình |         468 |             10442 |        667 |
| fixed_pred_s0    | cao        |          11 |               924 |       3494 |
| fixed_pred_s1    | thấp       |        2878 |               778 |         11 |
| fixed_pred_s1    | trung bình |         479 |             10433 |        665 |
| fixed_pred_s1    | cao        |           8 |               894 |       3527 |
| fixed_pred_s2    | thấp       |        2885 |               769 |         13 |
| fixed_pred_s2    | trung bình |         489 |             10446 |        642 |
| fixed_pred_s2    | cao        |           9 |               893 |       3527 |
| fixed_clf_s0     | thấp       |        2888 |               762 |         17 |
| fixed_clf_s0     | trung bình |         476 |             10467 |        634 |
| fixed_clf_s0     | cao        |          16 |               881 |       3532 |
| fixed_clf_s1     | thấp       |        2918 |               732 |         17 |
| fixed_clf_s1     | trung bình |         497 |             10431 |        649 |
| fixed_clf_s1     | cao        |          16 |               907 |       3506 |
| fixed_clf_s2     | thấp       |        2910 |               732 |         25 |
| fixed_clf_s2     | trung bình |         510 |             10417 |        650 |
| fixed_clf_s2     | cao        |          14 |               932 |       3483 |
| terciles_pred_s0 | thấp       |        5546 |               928 |         69 |
| terciles_pred_s0 | trung bình |         866 |              4873 |        807 |
| terciles_pred_s0 | cao        |          60 |              1011 |       5513 |
| relative_pred_s0 | thấp       |        4405 |              1958 |        306 |
| relative_pred_s0 | trung bình |        1328 |              3778 |       1243 |
| relative_pred_s0 | cao        |         292 |              2009 |       4354 |

## Giai đoạn 3 - Hà Nội, tỉnh nhỏ, mô hình riêng TP.HCM (B3)

| setting             | group       |     n |   medAPE |   within20 |
|:--------------------|:------------|------:|---------:|-----------:|
| HCM_only_model      | Hồ Chí Minh | 14260 |   0.1436 |     0.6391 |
| global_model_on_HCM | Hồ Chí Minh | 14260 |   0.1436 |     0.6387 |
| smooth=10 (default) | Hà Nội      |  1768 |   0.1931 |     0.5098 |
| smooth=10 (default) | Hồ Chí Minh | 14260 |   0.1436 |     0.6387 |
| smooth=10 (default) | Tỉnh khác   |  2334 |   0.2354 |     0.4422 |
| smooth=10 (default) | Đà Nẵng     |  1311 |   0.1751 |     0.5484 |
| smooth=100          | Hà Nội      |  1768 |   0.1992 |     0.5013 |
| smooth=100          | Hồ Chí Minh | 14260 |   0.1509 |     0.6191 |
| smooth=100          | Tỉnh khác   |  2334 |   0.2473 |     0.4243 |
| smooth=100          | Đà Nẵng     |  1311 |   0.1819 |     0.5421 |
| smooth=30           | Hà Nội      |  1768 |   0.1955 |     0.5100 |
| smooth=30           | Hồ Chí Minh | 14260 |   0.1455 |     0.6359 |
| smooth=30           | Tỉnh khác   |  2334 |   0.2415 |     0.4297 |
| smooth=30           | Đà Nẵng     |  1311 |   0.1773 |     0.5507 |

## Giai đoạn 3 - tầm quan trọng theo nhóm đặc trưng (C3)

![](figures/model_group_importance.png)

| group                                                 |   mean |    std |
|:------------------------------------------------------|-------:|-------:|
| Vị trí chi tiết (TE quận/phường | district_old, ward) | 0.4507 | 0.0064 |
| Diện tích & kích thước                                | 0.3923 | 0.0128 |
| Số tầng/phòng/WC                                      | 0.1166 | 0.0029 |
| Loại nhà                                              | 0.0428 | 0.0042 |
| Cờ từ mô tả (txt_*)                                   | 0.0309 | 0.0012 |
| Pháp lý                                               | 0.0250 | 0.0024 |
| Tỉnh + loại đơn vị                                    | 0.0197 | 0.0035 |
| Đường trước nhà                                       | 0.0078 | 0.0012 |
| Thu nhập cho thuê                                     | 0.0060 | 0.0007 |
| Ô cấu trúc (has_*, hẻm xe hơi…)                       | 0.0054 | 0.0009 |
| Hướng & nội thất                                      | 0.0030 | 0.0011 |
| Nguồn (source)                                        | 0.0018 | 0.0007 |

## Giai đoạn 3 - hiệu chỉnh trôi giá (D1), ví dụ căn trung vị 5,85 tỷ

| city        | target_month   |   months_ahead |   slope_log_per_month |   price_at_ref_ty |   price_adjusted_ty |   change_pct |
|:------------|:---------------|---------------:|----------------------:|------------------:|--------------------:|-------------:|
| Hà Nội      | 2026-12        |              1 |                 0.016 |             5.850 |               5.943 |        1.600 |
| Hà Nội      | 2027-01        |              2 |                 0.016 |             5.850 |               6.037 |        3.200 |
| Hà Nội      | 2027-03        |              4 |                 0.016 |             5.850 |               6.229 |        6.500 |
| Hà Nội      | 2027-06        |              7 |                 0.016 |             5.850 |               6.530 |       11.600 |
| Hồ Chí Minh | 2026-12        |              1 |                 0.004 |             5.850 |               5.875 |        0.400 |
| Hồ Chí Minh | 2027-01        |              2 |                 0.004 |             5.850 |               5.899 |        0.800 |
| Hồ Chí Minh | 2027-03        |              4 |                 0.004 |             5.850 |               5.949 |        1.700 |
| Hồ Chí Minh | 2027-06        |              7 |                 0.004 |             5.850 |               6.025 |        3.000 |

## Giai đoạn 4 - hạ medAPE (ensemble, mã hoá đường, văn bản, target, tinh chỉnh)

![](figures/model_improve.png)

| step     | setting                |   medAPE |       sd |   within20 |     R2 | note                       |
|:---------|:-----------------------|---------:|---------:|-----------:|-------:|:---------------------------|
| final    | ens_best_seedavg       |   0.1448 | nan      |     0.6361 | 0.8832 | xgb,cat_te,hgb,cat x seeds |
| final    | ens_best_seedavg_r2    |   0.1449 | nan      |     0.6349 | 0.8834 | xgb,cat_te,hgb,cat x seeds |
| final    | ens_top4_r2            |   0.1468 |   0.0002 |     0.6303 | 0.8806 | xgb,cat_te,hgb,cat         |
| final    | ens_top4               |   0.1476 |   0.0004 |     0.6288 | 0.8803 | xgb,cat_te,hgb,cat         |
| final    | ens_top2_r2            |   0.1478 |   0.0001 |     0.6266 | 0.8781 | xgb,cat_te                 |
| final    | ens_top5_r2            |   0.1479 |   0.0004 |     0.6281 | 0.8797 | xgb,cat_te,hgb,cat,lgbm    |
| final    | ens_top5               |   0.1481 |   0.0004 |     0.6276 | 0.8794 | xgb,cat_te,hgb,cat,lgbm    |
| final    | ens_top3_r2            |   0.1482 |   0.0001 |     0.6273 | 0.8777 | xgb,cat_te,hgb             |
| final    | ens_top2               |   0.1484 |   0.0006 |     0.6274 | 0.8774 | xgb,cat_te                 |
| final    | final_xgb_r2           |   0.1487 |   0.0012 |     0.6232 | 0.8757 | n_features=64              |
| final    | ens_top1_r2            |   0.1487 |   0.0012 |     0.6232 | 0.8757 | xgb                        |
| tune     | tuned_combo_r2         |   0.1487 |   0.0012 |     0.6232 | 0.8757 | n_features=64              |
| final    | ens_top3               |   0.1488 |   0.0002 |     0.6250 | 0.8770 | xgb,cat_te,hgb             |
| tune     | stage1params_combo_r2  |   0.1502 |   0.0001 |     0.6195 | 0.8730 | n_features=64              |
| final    | final_xgb              |   0.1502 |   0.0001 |     0.6195 | 0.8730 | n_features=64              |
| final    | ens_top1               |   0.1502 |   0.0001 |     0.6195 | 0.8730 | xgb                        |
| tune     | tuned_combo            |   0.1502 |   0.0001 |     0.6195 | 0.8730 | n_features=64              |
| combo    | combo                  |   0.1523 |   0.0011 |     0.6134 | 0.8694 | n_features=64              |
| tune     | stage1params_combo     |   0.1523 |   0.0011 |     0.6134 | 0.8694 | n_features=64              |
| text     | text_ridge_svd20       |   0.1523 |   0.0011 |     0.6134 | 0.8694 | n_features=64              |
| ensemble | mean_top3              |   0.1525 |   0.0006 |     0.6118 | 0.8671 | xgb,cat_te,cat             |
| ensemble | seedavg_xgb            |   0.1525 | nan      |     0.6090 | 0.8603 | mean over seeds            |
| text     | text_ridge             |   0.1529 |   0.0003 |     0.6147 | 0.8669 | n_features=64              |
| ensemble | mean_all_gbm           |   0.1533 |   0.0007 |     0.6089 | 0.8655 | hgb,lgbm,xgb,cat,cat_te    |
| final    | final_cat_te           |   0.1535 |   0.0007 |     0.6115 | 0.8730 | n_features=64              |
| final    | final_cat_te_r2        |   0.1535 |   0.0007 |     0.6115 | 0.8730 | n_features=64              |
| ensemble | mean_top2              |   0.1537 |   0.0002 |     0.6080 | 0.8620 | xgb,cat_te                 |
| final    | final_hgb_r2           |   0.1541 |   0.0009 |     0.6070 | 0.8702 | n_features=64              |
| final    | final_hgb              |   0.1541 |   0.0009 |     0.6070 | 0.8702 | n_features=64              |
| ensemble | seedavg_cat_te         |   0.1546 | nan      |     0.6108 | 0.8645 | mean over seeds            |
| ensemble | seedavg_cat            |   0.1550 | nan      |     0.6052 | 0.8656 | mean over seeds            |
| final    | final_cat_r2           |   0.1557 |   0.0007 |     0.6038 | 0.8724 | n_features=62              |
| final    | final_cat              |   0.1557 |   0.0007 |     0.6038 | 0.8724 | n_features=62              |
| ensemble | seedavg_hgb            |   0.1563 | nan      |     0.6001 | 0.8593 | mean over seeds            |
| street   | street_in_ward_m10     |   0.1567 |   0.0011 |     0.5998 | 0.8545 | n_features=65              |
| street   | street_both_m30        |   0.1567 |   0.0007 |     0.5981 | 0.8546 | n_features=66              |
| final    | final_lgbm_r2          |   0.1568 |   0.0003 |     0.6016 | 0.8687 | n_features=64              |
| final    | final_lgbm             |   0.1568 |   0.0003 |     0.6016 | 0.8687 | n_features=64              |
| street   | street_in_ward_m30     |   0.1568 |   0.0005 |     0.5978 | 0.8535 | n_features=65              |
| target   | target_ppm2            |   0.1572 |   0.0005 |     0.5969 | 0.8509 | n_features=64              |
| street   | street_in_district_m30 |   0.1577 |   0.0009 |     0.5980 | 0.8538 | n_features=65              |
| ensemble | seedavg_lgbm           |   0.1591 | nan      |     0.5962 | 0.8591 | mean over seeds            |

Cấu hình cuối:
```json
{
 "models": [
  "xgb",
  "cat_te",
  "hgb",
  "cat"
 ],
 "params": {
  "xgb": {
   "subsample": 0.7,
   "reg_lambda": 1.0,
   "n_estimators": 1500,
   "min_child_weight": 20,
   "max_depth": 10,
   "learning_rate": 0.01,
   "gamma": 0.05,
   "colsample_bytree": 0.7
  },
  "cat_te": {
   "learning_rate": 0.1,
   "l2_leaf_reg": 1.0,
   "iterations": 1000,
   "depth": 8
  },
  "hgb": {
   "min_samples_leaf": 20,
   "max_leaf_nodes": 63,
   "max_iter": 600,
   "learning_rate": 0.03,
   "l2_regularization": 3.0
  },
  "cat": {
   "learning_rate": 0.1,
   "l2_leaf_reg": 1.0,
   "iterations": 1000,
   "depth": 8
  }
 },
 "feature_cfg": {
  "te_levels": [
   "province",
   "district",
   "ward"
  ],
  "te_smooth": 10.0,
  "text": "ridge_svd",
  "target": "price",
  "native": false
 },
 "medAPE_oof_mean_over_seeds": 0.14684466817606615,
 "medAPE_oof_seedavg": 0.14492154483753078,
 "reference_single": 0.15697678244861346,
 "tuned_model": "xgb",
 "round": "r2"
}
```


## Giai đoạn 5 - tập test giữ lại (15 % nhóm căn, chấm một lần)

| setting                                             |   n_test |   medAPE |     MAPE |   within10 |   within20 |       R2 |   RMSE_log |   bias_med_pct |   bias_mean_pct |   coverage |   width_med_rel |
|:----------------------------------------------------|---------:|---------:|---------:|-----------:|-----------:|---------:|-----------:|---------------:|----------------:|-----------:|----------------:|
| PRIMARY ensemble (models x seeds)                   |     3466 |   0.1408 |   0.2091 |     0.3814 |     0.6509 |   0.8981 |     0.2778 |         0.4431 |          1.0129 |   nan      |        nan      |
| single xgb (seed avg)                               |     3466 |   0.1403 |   0.2128 |     0.3777 |     0.6466 |   0.8939 |     0.2836 |         0.0926 |          0.9067 |   nan      |        nan      |
| single cat_te (seed avg)                            |     3466 |   0.1406 |   0.2127 |     0.3722 |     0.6440 |   0.8952 |     0.2818 |         0.0260 |          0.9052 |   nan      |        nan      |
| single hgb (seed avg)                               |     3466 |   0.1467 |   0.2212 |     0.3566 |     0.6218 |   0.8883 |     0.2909 |         0.4796 |          1.0764 |   nan      |        nan      |
| single cat (seed avg)                               |     3466 |   0.1402 |   0.2127 |     0.3765 |     0.6440 |   0.8953 |     0.2816 |         0.6717 |          1.1636 |   nan      |        nan      |
| interval 80% raw q10/q90                            |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.7017 |          0.6114 |
| interval 80% CQR (qhat=0.0712 log)                  |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.8165 |          0.8580 |
| interval 80% CQR binned by predicted price (5 bins) |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.8156 |          0.8760 |

Phân rã sai số trên test:

| dimension      | group                 |    n |   price_med_ty |   medAPE |   within20 |   bias_med_pct |
|:---------------|:----------------------|-----:|---------------:|---------:|-----------:|---------------:|
| price_decile   | D3                    |  342 |         3.5500 |   0.1373 |     0.6871 |         5.4444 |
| price_decile   | D10                   |  347 |        24.8900 |   0.2169 |     0.4640 |       -10.8617 |
| price_decile   | D6                    |  343 |         6.1500 |   0.0957 |     0.7784 |        -2.7423 |
| price_decile   | D9                    |  346 |        12.8000 |   0.1807 |     0.5491 |        -8.4927 |
| price_decile   | D4                    |  353 |         4.4800 |   0.1220 |     0.7167 |         3.4273 |
| price_decile   | D7                    |  335 |         7.3000 |   0.1145 |     0.7522 |        -2.2367 |
| price_decile   | D8                    |  347 |         8.6000 |   0.1395 |     0.6916 |        -2.0899 |
| price_decile   | D5                    |  355 |         5.2000 |   0.1164 |     0.7437 |         0.9829 |
| price_decile   | D1                    |  353 |         1.3600 |   0.1772 |     0.5382 |        11.3503 |
| price_decile   | D2                    |  345 |         2.5500 |   0.1560 |     0.5913 |         7.1300 |
| province_group | Hồ Chí Minh           | 2486 |         5.6000 |   0.1265 |     0.6887 |         0.3958 |
| province_group | Đà Nẵng               |  250 |         7.6900 |   0.1660 |     0.6200 |         2.8080 |
| province_group | Hà Nội                |  310 |        10.9950 |   0.1715 |     0.5613 |        -1.9221 |
| province_group | Tỉnh khác             |  420 |         2.9250 |   0.1889 |     0.5119 |         0.4231 |
| source         | alonhadat             |  270 |        10.5000 |   0.1699 |     0.5889 |        -0.2278 |
| source         | nhatot                | 3196 |         5.5000 |   0.1386 |     0.6561 |         0.5117 |
| property_type  | Nhà ngõ, hẻm          | 2044 |         4.9000 |   0.1222 |     0.7148 |         0.2990 |
| property_type  | Nhà mặt phố, mặt tiền | 1154 |         8.0000 |   0.1764 |     0.5485 |         0.4067 |
| property_type  | Biệt thự, nhà liền kề |  268 |         6.5000 |   0.1565 |     0.6045 |         1.8104 |

Phân khúc trên test:

| method               | cuts    |   accuracy |   macro_f1 |   f1_low |   f1_mid |   f1_high |   adjacent_acc |
|:---------------------|:--------|-----------:|-----------:|---------:|---------:|----------:|---------------:|
| from_predicted_price | 3/10 ty |     0.8791 |     0.8631 |   0.8522 |   0.9016 |    0.8356 |         0.9997 |

## Vòng 2 - nguồn thông tin mới (giá ngoài theo đường, tọa độ, embedding, trọng số đăng lại)

Tham chiếu = cấu hình cuối giai đoạn 4 (TF-IDF) với XGBoost đã tinh chỉnh, cùng GroupKFold(5) × 3 seed trên dev. Giá ngoài: tinixai 1,22 triệu tin nhà 06/2025-03/2026 (bảng tra theo tỉnh|quận|đường, không dùng giá của mình). Tọa độ: tâm đường từ Nominatim + OSM Vietnam, fallback tâm phường; láng giềng ngoài: 12,7 nghìn tin TP.HCM có lat/lng.

![](figures/model_round2.png)

| step   | setting                                |   medAPE |       sd |   within20 |     R2 | note                    |
|:-------|:---------------------------------------|---------:|---------:|-----------:|-------:|:------------------------|
| final  | ens_best_seedavg                       |   0.1328 | nan      |     0.6694 | 0.8963 | xgb,cat_te,cat x seeds  |
| final  | ens_top3                               |   0.1359 |   0.0006 |     0.6615 | 0.8940 | xgb,cat_te,cat          |
| final  | ens_top4                               |   0.1362 |   0.0010 |     0.6604 | 0.8935 | xgb,cat_te,cat,hgb      |
| final  | ens_top2                               |   0.1363 |   0.0009 |     0.6607 | 0.8934 | xgb,cat_te              |
| final  | ens_top5                               |   0.1366 |   0.0006 |     0.6585 | 0.8933 | xgb,cat_te,cat,hgb,lgbm |
| tune   | gộp + tinh chỉnh lại                   |   0.1376 |   0.0014 |     0.6558 | 0.8913 | n_features=120          |
| final  | final_xgb                              |   0.1376 |   0.0014 |     0.6558 | 0.8913 | n_features=120          |
| final  | ens_top1                               |   0.1376 |   0.0014 |     0.6558 | 0.8913 | xgb                     |
| tune   | gộp + tham số giai đoạn 4              |   0.1387 |   0.0015 |     0.6535 | 0.8905 | n_features=120          |
| combo  | gộp giá ngoài + tọa độ                 |   0.1387 |   0.0015 |     0.6535 | 0.8905 | n_features=120          |
| ext    | giá ngoài + mô hình chuyển giao        |   0.1403 |   0.0010 |     0.6470 | 0.8885 | n_features=106          |
| combo  | gộp, bỏ tọa độ                         |   0.1403 |   0.0010 |     0.6470 | 0.8885 | n_features=106          |
| final  | final_cat_te                           |   0.1405 |   0.0003 |     0.6486 | 0.8894 | n_features=120          |
| final  | final_cat                              |   0.1408 |   0.0014 |     0.6469 | 0.8895 | n_features=118          |
| combo  | gộp, bỏ giá ngoài                      |   0.1424 |   0.0007 |     0.6423 | 0.8851 | n_features=99           |
| geo    | tọa độ + láng giềng + láng giềng ngoài |   0.1424 |   0.0007 |     0.6423 | 0.8851 | n_features=99           |
| final  | final_hgb                              |   0.1424 |   0.0006 |     0.6427 | 0.8863 | n_features=120          |
| geo    | tọa độ + k láng giềng                  |   0.1426 |   0.0005 |     0.6429 | 0.8849 | n_features=95           |
| ext    | giá ngoài theo đường (đủ cột)          |   0.1427 |   0.0007 |     0.6406 | 0.8859 | n_features=104          |
| final  | final_lgbm                             |   0.1430 |   0.0006 |     0.6382 | 0.8877 | n_features=120          |
| geo    | tọa độ + khoảng cách trung tâm         |   0.1432 |   0.0004 |     0.6394 | 0.8834 | n_features=91           |
| ext    | giá ngoài theo đường (5 cột)           |   0.1443 |   0.0003 |     0.6370 | 0.8849 | n_features=90           |
| ref    | tham chiếu giai đoạn 4 (TF-IDF)        |   0.1487 |   0.0012 |     0.6232 | 0.8757 | n_features=85           |
| emb    | PhoBERT (ridge)                        |   0.1487 |   0.0011 |     0.6231 | 0.8758 | n_features=86           |
| emb    | PhoBERT (ridge + PCA)                  |   0.1490 |   0.0008 |     0.6215 | 0.8748 | n_features=102          |
| emb    | multilingual-e5 (ridge + PCA)          |   0.1490 |   0.0006 |     0.6233 | 0.8753 | n_features=102          |
| weight | trọng số 1/√n đăng lại                 |   0.1494 |   0.0005 |     0.6224 | 0.8754 | n_features=85           |
| weight | trọng số 1/n đăng lại                  |   0.1504 |   0.0009 |     0.6192 | 0.8750 | n_features=85           |

Cấu hình cuối vòng 2:
```json
{
 "models": [
  "xgb",
  "cat_te",
  "cat"
 ],
 "params": {
  "xgb": {
   "subsample": 0.8,
   "reg_lambda": 3.0,
   "n_estimators": 2500,
   "min_child_weight": 10,
   "max_depth": 10,
   "learning_rate": 0.02,
   "gamma": 0.05,
   "colsample_bytree": 0.5
  },
  "cat_te": {
   "learning_rate": 0.1,
   "l2_leaf_reg": 1.0,
   "iterations": 1000,
   "depth": 8
  },
  "cat": {
   "learning_rate": 0.1,
   "l2_leaf_reg": 1.0,
   "iterations": 1000,
   "depth": 8
  }
 },
 "feature_cfg": {
  "te_levels": [
   "province",
   "district",
   "ward"
  ],
  "te_smooth": 10.0,
  "text": "ridge_svd",
  "target": "price",
  "native": false,
  "ext": "all_model",
  "geo": true,
  "knn": [
   10,
   30
  ],
  "extknn": true
 },
 "medAPE_oof_mean_over_seeds": 0.13590032916657308,
 "medAPE_oof_seedavg": 0.132789088571449,
 "reference_stage4_single": 0.14865005145639462,
 "reference_stage4_ensemble": 0.14684466817606615,
 "tuned_model": "xgb",
 "stacking": {
  "order": [
   "xgb",
   "cat_te",
   "cat",
   "hgb",
   "lgbm"
  ],
  "weights": [
   0.4257498836762094,
   0.2479072357922342,
   0.26467523657362235,
   0.0,
   0.06166764395793398
  ],
  "medAPE_other_seeds": 0.13562474304480437,
  "used": false
 },
 "round": "r3"
}
```


## Vòng 2 - tập test giữ lại, **lần chấm thứ hai** (cùng 3 466 tin; lần một ở trên)

| setting                                             |   n_test |   medAPE |     MAPE |   within10 |   within20 |       R2 |   RMSE_log |   bias_med_pct |   bias_mean_pct |   coverage |   width_med_rel |
|:----------------------------------------------------|---------:|---------:|---------:|-----------:|-----------:|---------:|-----------:|---------------:|----------------:|-----------:|----------------:|
| PRIMARY ensemble (models x seeds)                   |     3466 |   0.1254 |   0.1919 |     0.4048 |     0.6795 |   0.9116 |     0.2588 |        -0.3539 |          0.5313 |   nan      |        nan      |
| single xgb (seed avg)                               |     3466 |   0.1297 |   0.1943 |     0.4031 |     0.6806 |   0.9092 |     0.2623 |        -0.1435 |          0.5638 |   nan      |        nan      |
| single cat_te (seed avg)                            |     3466 |   0.1286 |   0.1940 |     0.4010 |     0.6774 |   0.9099 |     0.2613 |        -0.4706 |          0.3995 |   nan      |        nan      |
| single cat (seed avg)                               |     3466 |   0.1292 |   0.1932 |     0.4100 |     0.6696 |   0.9108 |     0.2600 |        -0.2209 |          0.6309 |   nan      |        nan      |
| interval 80% raw q10/q90                            |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.6050 |          0.4384 |
| interval 80% CQR (qhat=0.1140 log)                  |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.8229 |          0.8067 |
| interval 80% CQR binned by predicted price (5 bins) |     3466 | nan      | nan      |   nan      |   nan      | nan      |   nan      |       nan      |        nan      |     0.8217 |          0.8027 |

Phân rã sai số trên test (vòng 2):

| dimension      | group                 |    n |   price_med_ty |   medAPE |   within20 |   bias_med_pct |
|:---------------|:----------------------|-----:|---------------:|---------:|-----------:|---------------:|
| price_decile   | D3                    |  342 |         3.5500 |   0.1260 |     0.6901 |         3.8625 |
| price_decile   | D10                   |  347 |        24.8900 |   0.1842 |     0.5418 |        -9.7772 |
| price_decile   | D6                    |  343 |         6.1500 |   0.0977 |     0.7668 |        -2.2528 |
| price_decile   | D9                    |  346 |        12.8000 |   0.1587 |     0.6040 |        -6.6882 |
| price_decile   | D4                    |  353 |         4.4800 |   0.1074 |     0.7394 |         2.1988 |
| price_decile   | D7                    |  335 |         7.3000 |   0.1016 |     0.7612 |        -3.2756 |
| price_decile   | D8                    |  347 |         8.6000 |   0.1187 |     0.7147 |        -2.2037 |
| price_decile   | D5                    |  355 |         5.2000 |   0.1067 |     0.8000 |        -0.8656 |
| price_decile   | D1                    |  353 |         1.3600 |   0.1814 |     0.5524 |        12.4969 |
| price_decile   | D2                    |  345 |         2.5500 |   0.1465 |     0.6261 |         5.0723 |
| province_group | Hồ Chí Minh           | 2486 |         5.6000 |   0.1186 |     0.7112 |        -0.1464 |
| province_group | Đà Nẵng               |  250 |         7.6900 |   0.1265 |     0.6960 |         3.2330 |
| province_group | Hà Nội                |  310 |        10.9950 |   0.1655 |     0.5742 |        -3.6899 |
| province_group | Tỉnh khác             |  420 |         2.9250 |   0.1750 |     0.5595 |        -1.2422 |
| source         | alonhadat             |  270 |        10.5000 |   0.1220 |     0.6889 |        -1.1571 |
| source         | nhatot                | 3196 |         5.5000 |   0.1257 |     0.6787 |        -0.2321 |
| property_type  | Nhà ngõ, hẻm          | 2044 |         4.9000 |   0.1155 |     0.7270 |        -0.6585 |
| property_type  | Nhà mặt phố, mặt tiền | 1154 |         8.0000 |   0.1535 |     0.6014 |         0.5055 |
| property_type  | Biệt thự, nhà liền kề |  268 |         6.5000 |   0.1378 |     0.6530 |         0.1723 |

Phân khúc trên test (vòng 2):

| method               | cuts    |   accuracy |   macro_f1 |   f1_low |   f1_mid |   f1_high |   adjacent_acc |
|:---------------------|:--------|-----------:|-----------:|---------:|---------:|----------:|---------------:|
| from_predicted_price | 3/10 ty |     0.8875 |     0.8733 |   0.8523 |   0.9075 |    0.8600 |         1.0000 |

Độ phủ khoảng 80 % theo thập phân vị giá (vòng 2):

| decile   |   raw |   cqr |   cqr_binned |
|:---------|------:|------:|-------------:|
| D1       | 0.479 | 0.691 |        0.742 |
| D2       | 0.612 | 0.829 |        0.846 |
| D3       | 0.693 | 0.860 |        0.836 |
| D4       | 0.671 | 0.873 |        0.853 |
| D5       | 0.665 | 0.893 |        0.870 |
| D6       | 0.647 | 0.869 |        0.831 |
| D7       | 0.666 | 0.893 |        0.869 |
| D8       | 0.617 | 0.882 |        0.836 |
| D9       | 0.569 | 0.801 |        0.801 |
| D10      | 0.435 | 0.643 |        0.735 |