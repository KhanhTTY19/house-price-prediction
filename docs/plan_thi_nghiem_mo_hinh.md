# Kế hoạch thí nghiệm mô hình (chạy tự động một lượt)

> Trạng thái: **ĐÃ CHẠY 29/11/2026** trên rack (tmux `house`). Kết quả: `docs/model_results.md`, quyết định D64–D77 (vòng 1) và D78–D85 (vòng 2, mục 11) trong `docs/so_tay_quyet_dinh.md`, nhật ký `data/processed/qc/model_run_log.md`.
> **Khác với plan:** (i) thêm giai đoạn 4 mở rộng `run_improve.py` theo yêu cầu "hạ medAPE thấp nhất có thể": ensemble 4 GBM × seed, mã hoá đường, TF-IDF, đổi target, tinh chỉnh lại 2 vòng (vòng 2 lưới rộng vì vòng 1 chạm biên); (ii) ngưỡng phân khúc đổi từ tam phân vị sang 3/10 tỷ (D71); (iii) holdout dùng 5 seed thay vì 3 và thêm CQR theo bin giá; (iv) `report.py` chạy trên rack vì máy cá nhân thiếu pyarrow; (v) toàn bộ chạy xong trong ≈ 1,5 giờ máy thay vì 3 giờ ước tính.
> Mục tiêu: từ dữ liệu sạch `data/processed/housing_merged.csv` (23 139 tin × 68 cột) đi tới bảng mô hình chính thức, phân khúc giá, khoảng dự đoán, và phân tích sai số, rồi cập nhật README / sổ tay quyết định. Người thực hiện tự phân tích kết quả, tự quyết định bước tiếp theo theo các quy tắc ở mục 7.

---

## 0. Ràng buộc môi trường và nguyên tắc

**Máy chạy: server `rack`** (SSH host đã có trong `~/.ssh/config`, key `id_ed25519_rack`): 40 CPU, 125 GB RAM, 2× RTX 2080 Ti, Python hệ thống 3.8 **chưa có sklearn**, có conda ở `/opt/anaconda`. Máy cá nhân (4 CPU, 7 GB) chỉ dùng để viết code và đọc kết quả, không chạy thí nghiệm.

Thiết lập trên rack (một lần):
```bash
conda create -y -p ~/envs/house python=3.10
~/envs/house/bin/pip install pandas==2.1.4 numpy==1.24.3 scipy scikit-learn==1.3.2 pyarrow matplotlib joblib catboost lightgbm xgboost
mkdir -p ~/house-price
```
Đồng bộ code và dữ liệu bằng `rsync` (không cần token GitHub), **loại trừ** `data/raw`, `data/chrome_profile`, `*.log`, `.git`:
```bash
rsync -az --exclude data/raw --exclude data/chrome_profile --exclude '*.log' --exclude .git \
  capstone_progress/ rack:~/house-price/
```
Kết quả (`data/processed/qc/model_*`, `docs/figures/model_*`, `data/processed/model_final.joblib`) rsync ngược về máy cá nhân sau mỗi giai đoạn. Chạy nền bằng `tmux` trên rack. GPU không cần cho dữ liệu 23 nghìn dòng; nếu CatBoost dùng được `task_type=GPU` thì thử, không bắt buộc.

**Song song hoá (ngân sách 20 lõi, để lại 20 cho người khác trên máy chung):**
- *Cấp 1, trong một lần fit:* mỗi fit GBM dùng **4 thread** (`n_jobs=4` / `thread_count=4` / `OMP_NUM_THREADS=4`). Không để thư viện tự lấy hết 40 lõi, vì khi chạy nhiều fit cùng lúc sẽ tranh nhau (oversubscription) và chậm hơn chạy tuần tự.
- *Cấp 2, giữa các cấu hình random search và các outer fold:* `joblib.Parallel(n_jobs=5)` → 5 fit × 4 thread = 20 lõi. Mỗi mô hình: 5 outer × 12 cấu hình × 3 inner = 180 fit, chia 5 luồng → ≈ 36 fit tuần tự mỗi luồng.
- *Cấp 3, giữa các mô hình:* **không** chạy 5 mô hình cùng lúc (sẽ vượt 20 lõi). Chạy tuần tự từng mô hình trong `run_compare.py`, mỗi mô hình đã song song ở cấp 2. Ngoại lệ: Ridge và B0 rất nhẹ, chạy trước, bỏ qua ngân sách.
- *Giữa các giai đoạn:* giai đoạn 2 (B1/B2) và 3 (A2/B3/C3) chỉ cần OOF và cấu hình thắng của giai đoạn 1, độc lập với nhau → chạy **hai tmux window song song**, mỗi cái 10 lõi. Giai đoạn 4 (TF-IDF) chạy song song với giai đoạn 3 nếu RAM cho phép (có, 125 GB).
- Mỗi script nhận tham số `--n-jobs` và `--threads-per-fit` để chỉnh nhanh nếu máy đang bận (kiểm tra `nproc` và `uptime` trước khi chạy; nếu load > 20 thì giảm xuống 10 lõi).
- **Nhường tài nguyên cho project khác của chủ dự án:** mọi script chạy qua `nice -n 10 python ...` để hệ điều hành ưu tiên tiến trình khác khi tranh CPU; không dùng GPU. Rack ngày 29/11/2026 có 40 lõi (load ≈ 4), 125 GB RAM (dùng 22), 6 GPU (1 đang bận) → sau khi lấy 20 lõi vẫn còn ≈ 16 lõi, 100 GB, 5 GPU cho việc khác. Nếu project kia cần > 16 lõi CPU thì hạ xuống `--n-jobs 3 --threads-per-fit 4` (12 lõi), giai đoạn 1 kéo lên ≈ 2 giờ.

**Quy tắc git (yêu cầu của chủ dự án, 29/11/2026):**
- Không sửa trực tiếp branch `hanh`. Tạo branch mới `model-experiments` từ `hanh`, mọi thay đổi commit trên đó.
- Identity: `khanhtty19 <khanhtty19@users.noreply.github.com>` (đã cấu hình sẵn trong repo). **Không** thêm trailer `Co-Authored-By` hay bất kỳ dấu hiệu AI nào vào commit.
- Commit message theo convention đang dùng trong repo (`add: eda`): `type: subject`, viết thường, tiếng Anh ngắn gọn, không chấm cuối. Type dùng: `add`, `update`, `fix`, `docs`, `refactor`, `chore`. Ví dụ: `add: model comparison pipeline`, `docs: model experiment plan`, `update: readme with final model results`. Mỗi giai đoạn một commit, không gộp tất cả vào một.
- Remote là HTTPS, push cần token → **chỉ commit cục bộ, không push**. Chủ dự án tự push.

**Nguyên tắc chống rò rỉ** (kế thừa sổ tay quyết định, mục "quy tắc chống rò rỉ"):
- Target: `log(price_vnd)`. Cấm feature: `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`, `title`, `description` nguyên văn, mọi id, `posted_date`, `url`.
- Mọi tham số học được (target encoding, chọn cờ, ngưỡng phân khúc, median để điền, scaler, TF-IDF vocab, conformal quantile) chỉ học trên phần train của fold đang xét.
- Chia theo `house_group_id` ở mọi cấp (holdout, outer, inner).
- Tập test giữ lại chạm **đúng một lần**, ở giai đoạn 5.

**Không đụng vào:** notebooks 01–05, `src/model_check/readiness_check.py` (giữ làm bằng chứng giai đoạn thăm dò), dữ liệu trong `data/processed/*.csv`. Code mới nằm ở `src/model/`. Kết quả mới vào `data/processed/qc/model_*.csv` và `docs/figures/model_*.png`. Không commit git trừ khi được bảo.

**Ghi log:** mọi lần chạy ghi `data/processed/qc/model_run_log.md` (giờ bắt đầu/kết thúc, cấu hình, kết quả tóm tắt, quyết định rút ra). Đây là chỗ đọc lại nhanh nhất.

---

## 1. Cấu trúc code sẽ tạo

```
src/model/
├── data.py        load + lọc dòng + holdout split (cố định seed 2025) + folds theo nhóm
├── features.py    build_features(df, train_idx, apply_idx, cfg) → X_train, X_apply, tên cột
│                  gồm: số/log, cờ thiếu, mã hoá phân loại, TE phân cấp (OOF trong train),
│                  chọn cờ txt_* trên train (A3), tuỳ chọn cấp TE (C1), tuỳ chọn TF-IDF (C2)
├── models.py      factory: baseline, ridge, hgb, lightgbm, xgboost, catboost + lưới tham số
├── evaluate.py    metrics (medAPE, within10/20, R² log, bias), theo decile/tỉnh/nguồn/loại nhà
├── run_compare.py Giai đoạn 1–2: nested CV, so sánh, lưu OOF
├── run_post.py    Giai đoạn 3: phân khúc, khoảng dự đoán, group importance, HN/tỉnh nhỏ
├── run_holdout.py Giai đoạn 5: fit trên toàn bộ dev với cấu hình thắng, chấm test 1 lần
└── report.py      vẽ hình + bảng markdown để dán vào README/báo cáo
```

Logic TE phân cấp và cờ thiếu **chép từ** `readiness_check.py` (đã kiểm chứng), chỉ bọc lại thành hàm nhận chỉ số train/apply.

---

## 2. Giai đoạn 0 — Chuẩn bị và smoke test (≈ 30 phút)

1. `git checkout -b model-experiments` từ `hanh`. Commit file plan này: `docs: model experiment plan`.
2. Tạo conda env trên rack, rsync code và dữ liệu lên (lệnh ở mục 0). Kiểm tra import catboost, lightgbm, xgboost trên rack.
3. Tạo khung code mục 1.
4. Chia **holdout**: `GroupShuffleSplit(test_size=0.15, random_state=2025)` theo `house_group_id` → ~3 470 tin test, ~19 670 tin dev. Lưu `data/processed/qc/model_split.csv` (listing_uid, split). Kiểm tra phân bố tỉnh/loại nhà/nguồn hai bên gần nhau (lệch < 2 điểm %).
5. Smoke test: chạy HGB mặc định trên **1 outer fold** của dev, so với readiness_check (phải ra medAPE ≈ 16–17 %). Sai lệch > 1 điểm → dừng, tìm bug trước khi chạy đủ.

---

## 3. Giai đoạn 1 — So sánh mô hình với tinh chỉnh (A1 + A3 + C1) (≈ 2–3 giờ)

**Khung:** dev → `GroupKFold(5)` outer. Trong mỗi outer-train, tinh chỉnh bằng `GroupKFold(3)` inner với **random search 12 cấu hình** (không grid đầy đủ, máy yếu). Chọn theo medAPE inner. Fit lại trên outer-train với cấu hình thắng, dự đoán outer-test. Lưu OOF. Tinh chỉnh dùng seed 0; sau đó **chạy lại cấu hình thắng của từng mô hình với seed 1, 2** (không tinh chỉnh lại) để có độ lệch chuẩn.

**Mô hình và lưới:**

| Mã | Mô hình | Tinh chỉnh |
|---|---|---|
| B0 | Trung vị giá/m² quận cũ × diện tích | không |
| R1 | Ridge + one-hot + TE vị trí | alpha ∈ {1, 3, 10, 30, 100} |
| H1 | HistGradientBoosting + TE | lr {0.03, 0.05, 0.1}, max_leaf_nodes {15, 31, 63}, min_samples_leaf {10, 20, 50}, l2 {0, 1, 3}, max_iter {300, 600} với early stopping |
| L1 | LightGBM + TE | tương tự H1 + num_leaves, feature_fraction {0.7, 0.9}, bagging |
| X1 | XGBoost + TE | tương tự, max_depth {4, 6, 8}, subsample, colsample |
| C1 | CatBoost với **cat_features = tỉnh, quận cũ, phường, loại nhà, pháp lý…** (TE có thứ tự tích hợp, **không** dùng TE tự viết) | depth {4, 6, 8}, lr {0.03, 0.05, 0.1}, l2 {1, 3, 10}, iterations 1000 với early stopping |
| C2 | CatBoost + TE tự viết (để so với C1) | như C1 |

**Biến thể feature (chạy trên mô hình thắng ở trên, không tinh chỉnh lại):**

- A3: chọn cờ txt_* trên train bằng Ridge phần dư log(giá/m²), giữ cờ có |t| ≥ 4 (đúng quy tắc D41). So với dùng cả 32 cờ và dùng 23 cờ cố định.
- C1a: TE thêm cấp phường × loại nhà. C1b: TE bỏ cấp phường (chỉ tỉnh, quận). C1c: TE thêm quận × loại nhà.

**Đầu ra:** `model_compare_results.csv` (mỗi dòng = mô hình × seed), `model_compare_best_params.json`, `model_oof_predictions.parquet` (listing_uid, y, pred từng mô hình), hình `model_compare.png`.

**Kỳ vọng:** mô hình GBM tốt nhất đạt 14,5–15,5 % medAPE; 4 GBM lệch nhau < 1 điểm; A3 làm tệ đi ≤ 0,5 điểm; C1 biến thể ± 0,5 điểm.

---

## 4. Giai đoạn 2 — Hai đầu giá và khoảng dự đoán (B1 + B2) (≈ 1 giờ)

Trên mô hình thắng của giai đoạn 1 (giả định HGB hoặc LightGBM; nếu CatBoost thắng thì dùng CatBoost, nó cũng hỗ trợ sample_weight và loss Quantile).

**B1 trọng số mẫu:** `w = 1 + α·|log(giá) − trung vị_train|`, α ∈ {0, 0.5, 1, 2}. Đo: medAPE chung, bias theo decile (D1, D10), within20 theo decile. Vẽ đường Pareto medAPE chung ↔ |bias D1| + |bias D10|.

**B2 loss quantile:**
- q = 0,5 so với loss bình phương: medAPE, MAPE, R².
- q = 0,1 và 0,9 → khoảng dự đoán 80 %. Đo độ phủ thật trên OOF, theo decile và theo tỉnh.
- Nếu độ phủ < 78 %: **conformal** đơn giản — trên outer-train tính phân vị 0,9 của |residual log| (hoặc của điểm chuẩn hoá theo khoảng quantile), nới khoảng trên outer-test. Đo lại độ phủ và độ rộng trung vị.

**Đầu ra:** `model_weights_sweep.csv`, `model_intervals.csv`, hình `model_bias_by_decile.png`, `model_interval_coverage.png`.

**Kỳ vọng:** α ≈ 1 đưa bias D1/D10 về trong ±10 % với medAPE xấu đi ≤ 0,7 điểm; conformal đưa độ phủ về 79–81 %.

---

## 5. Giai đoạn 3 — Hậu xử lý trên OOF (A2 + B3 + C3 + D1) (≈ 1 giờ)

**A2 phân khúc giá.** Ngưỡng **cố định 3 tỷ và 10 tỷ** (đã chốt: tam phân vị lệ thuộc cơ cấu mẫu 72 % TP.HCM và không có nghĩa với người dùng; GMM 3 cụm trên log giá cho tâm 2,1 / 5,9 / 15,2 tỷ, tỷ trọng 20/58/22, khớp ngưỡng tròn này). Hai cách:
1. Phân ngưỡng giá dự đoán OOF của mô hình thắng.
2. Classifier trực tiếp (HGB classifier hoặc CatBoostClassifier) cùng feature, cùng fold.
Đo accuracy, macro-F1, F1 từng lớp, ma trận nhầm lẫn, "accuracy cho phép lệch một lớp". Chạy thêm tam phân vị trong fold để có số đối chiếu với progress report. **Thêm một bảng phụ:** phân khúc tương đối theo quận (giá/m² dự đoán so với tam phân vị giá/m² của quận trong train) — chỉ báo cáo, không tối ưu.

**B3 Hà Nội và tỉnh nhỏ.** (i) Mô hình riêng chỉ TP.HCM, đánh giá trên TP.HCM, so với mô hình chung chấm trên TP.HCM. (ii) Smoothing TE m ∈ {10, 30, 100} chấm riêng Hà Nội và "tỉnh khác". Kết luận dạng "thiếu dữ liệu hay thiếu mô hình".

**C3 group importance** của mô hình thắng, xáo trộn theo nhóm feature trên **cả 5 outer fold**, 8 lần/nhóm. Bảng + hình.

**D1 hiệu chỉnh trôi giá.** Không thí nghiệm được (không có test tương lai). Viết hàm `adjust_for_month(pred_log, city, target_month)` dùng slope từ `time_forward_test.csv` (Hà Nội 0,0157 log/tháng, TP.HCM 0,0042) với mốc tháng 11/2026, cộng vào dự đoán. Ghi một đoạn quy trình vào báo cáo và một ví dụ số.

---

## 6. Giai đoạn 4 — TF-IDF mô tả (C2) (≈ 1,5 giờ, **tuỳ kết quả**)

Chỉ làm khi giai đoạn 1–3 xong và không có lỗi cần sửa. Các bước:
1. Che số tiền trong title + description bằng regex (`\d+[.,]?\d*\s*(tỷ|ty|tr|triệu|billion|million)`, `giá\s*[:\-]?\s*\S+`), che số điện thoại (đã che), che diện tích (vì đã có cột).
2. TF-IDF word 1–2-gram, min_df = 5, max_features 30 000, fit **trên train của fold**.
3. Hai cách đưa vào GBM: (a) TruncatedSVD 30 thành phần; (b) Ridge trên TF-IDF dự đoán phần dư log(giá/m²) sau TE, lấy dự đoán OOF làm 1 feature (stacking).
4. So với mô hình thắng không có văn bản. **Kiểm tra rò rỉ bắt buộc:** in 30 n-gram có trọng số lớn nhất của Ridge; nếu thấy số tiền hay từ liên quan giá → che chưa đủ, sửa rồi chạy lại.

**Kỳ vọng:** cải thiện 0,3–1 điểm. Nếu < 0,2 điểm → không đưa vào mô hình cuối (tốn công, khó giải thích), chỉ ghi kết quả.

---

## 7. Quy tắc tự quyết định khi kết quả lệch kỳ vọng

| Tình huống | Hành động |
|---|---|
| Smoke test lệch > 1 điểm so với 16,25 % | Dừng. So từng bước với readiness_check (cùng fold, cùng tham số) đến khi khớp. |
| Chia ngẫu nhiên từng tin tốt hơn chia theo nhóm > 1 điểm, hoặc xáo trộn nhãn cho R² > 0,05 | Có rò rỉ. Dừng chạy tiếp, tìm cột rò rỉ (in importance), sửa, chạy lại giai đoạn 1. |
| Tinh chỉnh chỉ hơn mặc định < 0,3 điểm | Giữ tham số mặc định của readiness_check làm "mô hình cuối" (đơn giản hơn), ghi rõ. |
| Một GBM hơn các GBM khác > 1,5 điểm | Nghi ngờ. Kiểm tra lại fold, early stopping có nhìn vào test không, TE của CatBoost có dùng nhãn test không. Chỉ chấp nhận khi lặp lại ở cả 3 seed. |
| Trọng số mẫu làm medAPE xấu > 1 điểm ở mọi α | Không dùng trọng số trong mô hình cuối; báo cáo đánh đổi; thử thay bằng mô hình quantile q=0,5. |
| Conformal vẫn < 78 % độ phủ | Kiểm tra residual theo decile; thử conformal **theo decile dự đoán** (khoảng rộng hơn ở hai đầu). |
| A2 accuracy < 60 % | Xem ma trận nhầm lẫn: nếu nhầm chủ yếu kề lớp → bình thường, báo cáo thêm "lệch một lớp". Nếu nhầm thấp↔cao nhiều → có bug ở mapping. |
| TF-IDF cải thiện > 2 điểm | Quá tốt để tin. Kiểm tra lại che giá, in top n-gram, kiểm tra OOF của Ridge có đúng fold không. |
| Mỗi lần chạy > 4 giờ hoặc RAM > 6 GB | Giảm random search xuống 8 cấu hình, inner 3 → 2 fold, CatBoost iterations 1000 → 500; ghi lại. |
| Cài catboost/lightgbm thất bại | Bỏ thư viện đó, giữ xgboost + HGB, ghi vào log và báo cáo. |

Mọi quyết định ghi thành **D64, D65, …** vào `docs/so_tay_quyet_dinh.md` theo đúng mẫu "chọn A, không chọn B, vì sao, bằng chứng".

---

## 8. Giai đoạn 5 — Test giữ lại và viết kết quả (≈ 1 giờ)

1. Chọn **cấu hình cuối**: mô hình thắng giai đoạn 1, kèm (hoặc không kèm) trọng số B1 theo Pareto, kèm bộ feature A3/C1 tốt nhất, kèm TF-IDF nếu đạt ngưỡng mục 6. Nguyên tắc chọn: medAPE OOF thấp nhất **trong số cấu hình có |bias D1|, |bias D10| ≤ 15 %**; hòa thì chọn đơn giản hơn.
2. Fit trên toàn bộ dev (3 seed, trung bình dự đoán). Chấm test **một lần**: medAPE, within20, R², bias theo decile, theo tỉnh, phân khúc accuracy/F1, độ phủ khoảng 80 %.
3. Lưu mô hình `data/processed/model_final.joblib` (kèm bảng TE, danh sách cờ, ngưỡng conformal) và `model_holdout_results.csv`.
4. Cập nhật:
   - `README.md` mục 3.2 → "Mô hình chính thức", mục 4.2 bảng mới, mục 6 bỏ các mục đã làm, thêm kết quả phân khúc và khoảng dự đoán.
   - `docs/so_tay_quyet_dinh.md` D64+ và mục "bộ câu hỏi bảo vệ" thêm: vì sao ngưỡng 3/10 tỷ, vì sao không mô hình theo phân khúc, vì sao CatBoost/LightGBM, trọng số mẫu đánh đổi gì.
   - `requirements.txt` thêm catboost, lightgbm.
   - `docs/plan_thi_nghiem_mo_hinh.md` (file này) đổi trạng thái và ghi "điều đã làm khác plan".

---

## 9. Ngân sách thời gian và thứ tự chạy

Ước tính với song song hoá ở mục 0 (20 lõi trên rack); cột "tuần tự" là nếu phải chạy một luồng:

| Giai đoạn | Song song (rack) | Tuần tự | Có thể bỏ khi thiếu thời gian? |
|---|---|---|---|
| 0 Branch, env rack, rsync, smoke test | 30 phút | 30 phút | Không |
| 1 So sánh + tinh chỉnh (5 luồng × 4 thread) | 40–60 phút | 2–3 giờ | Không (có thể thu lưới) |
| 2 Trọng số, quantile, conformal | 20 phút | 1 giờ | Không |
| 3 Hậu xử lý A2, B3, C3, D1 (chạy cùng lúc với 2) | 20 phút | 1 giờ | B3 có thể bỏ |
| 4 TF-IDF (chạy cùng lúc với 3) | 40 phút | 1,5 giờ | Có |
| 5 Holdout + viết | 1 giờ (viết là chính) | 1 giờ | Không |
| **Tổng** | **≈ 3 giờ**, trong đó ≈ 2 giờ máy chạy | ≈ 6–8 giờ | |

Thứ tự chạy trên rack (tmux session `house`):
```
window 0: run_compare.py --n-jobs 5 --threads-per-fit 4     # giai đoạn 1, chờ xong
window 0: run_post.py --part weights,intervals --n-jobs 2 --threads-per-fit 4   # giai đoạn 2
window 1: run_post.py --part segments,regions,importance --n-jobs 2 --threads-per-fit 4   # giai đoạn 3, song song với 2
window 2: run_text.py --n-jobs 2 --threads-per-fit 4         # giai đoạn 4, song song với 3
window 0: run_holdout.py                                      # giai đoạn 5, sau khi tất cả xong
```
Mỗi script ghi log riêng `data/processed/qc/model_run_<tên>.log` và một dòng tóm tắt vào `model_run_log.md` khi kết thúc.

---

## 10. Những gì KHÔNG làm trong lượt này (đã cân nhắc, lý do ở hội thoại 29/11/2026)

- Không trộn dữ liệu ngoài 2023–2026 vào mô hình chính (khác nguồn, khác địa chỉ, lẫn năm với nguồn — D55).
- Không thêm biến vĩ mô (lãi suất, CPI): dữ liệu 7 tuần, biến là hằng số.
- Không mô hình riêng theo phân khúc giá (vòng lặp gà–trứng lúc dự đoán; B1/B2 giải quyết cùng vấn đề).
- Không mạng nơ-ron, không k-NN.
- Không tọa độ (C4) trong lượt này: dữ liệu khác, để hướng phát triển.
- Không crawl thêm.

---

## 11. Vòng 2 (29/11/2026, sau khi có kết quả test 14,1 %) — nguồn thông tin mới — **ĐÃ CHẠY**, kết quả D78–D85 trong sổ tay

Người dùng yêu cầu hạ medAPE thấp nhất có thể, không ràng buộc chi phí tính toán. Sàn nhiễu đo được từ cùng một căn
đăng nhiều lần là 5,9 % (tính cả bản sao cùng giá) đến 11,1 % (bỏ bản sao), nên dư địa còn lại nằm ở **thông tin
mới**, không phải thuật toán. Mục 10 ở trên bị nới: dùng dữ liệu ngoài và tọa độ, nhưng chỉ ở phía đầu vào; tập test
3 466 tin giữ nguyên để so được với 14,1 %. Code: `src/model/{ext_prior,geocode,osm_streets,geo_from_external,
embed_text,extra,run_round2}.py`; chấm test lần hai bằng `run_holdout.py --final model_round2_final.json --tag _r3`.

| Bước | Nguồn | Cách đưa vào mô hình | Kỳ vọng |
|---|---|---|---|
| `ext` | tinixai 1,22 triệu tin nhà (06/2025–03/2026), khóa tỉnh\|quận\|đường | trung vị log giá/m² theo đường và quận (đã dịch về 03/2026 theo slope trôi giá), số tin, khoảng tứ phân vị, premium đường so với quận; bảng tra, không dùng giá của mình → không rò rỉ | 0,3–1,0 điểm; phủ 74 % tin ở mức đường, trung vị 413 tin/đường |
| `geo` | tọa độ tâm đường: Nominatim (1 yêu cầu/giây, chậm ~5 s/truy vấn nên chạy phường trước), OSM Vietnam offline (Geofabrik .pbf, khớp tên đường trong bán kính 4 km quanh tâm phường), tâm đường từ 17 nghìn tin TP.HCM có lat/lng; fallback tâm phường | lat, lon, khoảng cách tới trung tâm, mức độ tin cậy tọa độ, giá k láng giềng (OOF trong train), giá k láng giềng ngoài (TP.HCM, 12,7 nghìn tin 11–12/2025) | 0,3–1,0 điểm |
| `emb` | PhoBERT-base-v2 và multilingual-e5-base trên tiêu đề + mô tả đã che giá (GPU rack) | ridge OOF trên phần dư vị trí + 16 thành phần PCA | 0–0,3 điểm so với TF-IDF |
| `weight` | — | trọng số 1/n hoặc 1/√n theo số tin của căn trong train | ≤ 0,3 điểm |
| combo / tune / final | — | như giai đoạn 4: giữ bước ≥ 0,1 điểm, ablation từng mảnh, tìm lại siêu tham số (xgb_wide), ensemble 5 GBM × 3 seed, thử stacking NNLS chấm trên seed khác | — |

Quy tắc giữ nguyên: mọi so sánh trên dev với cùng GroupKFold(5) × 3 seed; chỉ chấm test một lần nữa khi dev tốt
hơn ensemble 14,68 % ít nhất 0,3 điểm, và ghi rõ đó là lần chấm test thứ hai. Dữ liệu ngoài không được dùng để
chọn tin test hay sửa nhãn test.
