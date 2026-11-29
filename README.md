# Dự đoán giá nhà rao bán tại Việt Nam

**Môn học:** Nhập môn Khoa học dữ liệu (IT4142E), Đại học Bách khoa Hà Nội

---

## Tóm tắt

Dự án xây dựng quy trình khoa học dữ liệu để **dự đoán giá rao bán của nhà ở Việt Nam** từ thông tin trong tin đăng. Dữ liệu được thu thập từ hai trang rao vặt bất động sản (Alonhadat, Nhà Tốt), làm sạch và hợp nhất thành bảng **23 139 tin × 68 cột**, sau đó khám phá để trả lời các câu hỏi quyết định cách mô hình hóa, rồi xây dựng **mô hình dự đoán chính thức** (so sánh 5 họ gradient boosting và Ridge, tinh chỉnh lồng trong GroupKFold, đặc trưng văn bản từ mô tả, ensemble) và đánh giá **một lần trên tập test giữ lại**. Các kết quả chính:

1. **Vị trí là yếu tố chi phối giá:** giải thích khoảng 70 % phương sai log(giá/m²) ngoài mẫu; kế đến là quy mô công trình (số tầng, diện tích) và tình trạng pháp lý.
2. **Mô hình chính thức** trên **tập test giữ lại** (3 466 tin, 15 % nhóm căn, chưa từng dùng khi chọn mô hình). Vòng 1 (trung bình 4 mô hình gradient boosting × 5 seed, mã hóa vị trí tỉnh → quận cũ → phường, đặc trưng văn bản từ mô tả): **sai số phần trăm trung vị 14,1 %**, 65 % tin đúng trong ±20 %, R² = 0,90 trên log giá; so với 26,9 % của mốc "trung vị giá/m² theo quận" và 16,25 % của mô hình thăm dò. Vòng 2 thêm hai nguồn thông tin mà mô hình chưa thấy — **mặt bằng giá từng con đường học từ 1,2 triệu tin rao ngoài** (bảng tra + mô hình chuyển giao, không trộn dòng) và **tọa độ tâm đường** (OpenStreetMap) với giá của các tin gần nhất — đưa test xuống **12,5 %**, 68 % đúng trong ±20 %, R² = 0,91 (lần chấm test thứ hai, cấu hình chốt trên dev; D85). Phân khúc thấp / trung bình / cao (dưới 3 tỷ, 3–10 tỷ, trên 10 tỷ) suy từ giá dự đoán đúng 88,7 %. Khoảng dự đoán 80 % sau hiệu chuẩn conformal phủ 82,3 %. Sàn nhiễu của giá rao (cùng một căn đăng nhiều lần với giá khác) đo được 6–11 %, nên 12,5 % đã gần giới hạn của loại dữ liệu này. Kiểm tra xáo trộn nhãn và chia ngẫu nhiên so với chia theo nhóm không thấy rò rỉ.
3. **Yếu tố thời gian** (khảo sát thăm dò trên thêm khoảng 1,6 triệu tin của các năm 2023–2026): giá đã kiểm soát khu vực tăng rõ ở Hà Nội (+14,1 % trong 9 tháng), yếu hơn ở TP.HCM (+4,9 %). Đưa thời gian vào chỉ giúp **bỏ độ lệch hệ thống** trong kiểm tra theo thời gian, không làm dự đoán từng căn chính xác hơn.

Báo cáo đầy đủ: [`docs/BaoCao_DuDoanGiaNha.docx`](docs/BaoCao_DuDoanGiaNha.docx) (50 trang, chưa cập nhật phần mô hình). Nhật ký 85 quyết định kỹ thuật kèm lý do: [`docs/so_tay_quyet_dinh.md`](docs/so_tay_quyet_dinh.md).

---

## 1. Giới thiệu bài toán

**Phát biểu.** Cho một tin đăng bán nhà ở với các thuộc tính (tỉnh, phường, đường, loại nhà, diện tích đất, kích thước, số tầng, số phòng, độ rộng đường, pháp lý, mô tả…), dự đoán **giá rao bán (VND)**.

| Yếu tố | Nội dung |
|---|---|
| Loại bài toán | Học có giám sát, **hồi quy**; biến mục tiêu dùng ở dạng `log(giá)` |
| Đơn vị phân tích | **Một tin đăng** (không phải một giao dịch, cũng không phải một căn nhà); một căn có thể có nhiều tin |
| Phạm vi | Nhà ở riêng lẻ (nhà hẻm/ngõ, mặt phố, biệt thự/nhà liền kề); không gồm căn hộ, đất nền, văn phòng |
| Thước đo | Sai số phần trăm tuyệt đối trung vị (median APE), tỷ lệ đúng ±20 %, R² trên log giá |

Giá nhà trải từ dưới 1 tỷ đến hàng trăm tỷ nên sai số phần trăm phản ánh chất lượng tốt hơn sai số tuyệt đối.

**Câu hỏi nghiên cứu và giả thuyết.**

| Câu hỏi | Giả thuyết | Kết quả |
|---|---|---|
| RQ1. Vị trí quyết định bao nhiêu phần của giá? | H1. Vị trí giải thích phần lớn (> 50 %) phương sai log(giá/m²) ngoài mẫu | ≈ 70 %: ủng hộ |
| RQ2. Quy mô, pháp lý ảnh hưởng thế nào khi đã cố định vị trí? | H2. Giá tăng theo diện tích nhưng kém tỷ lệ. H3. Nhiều tầng, đường rộng, pháp lý rõ làm giá cao hơn. H4. Hướng nhà không đáng kể | Độ co giãn ≈ 0,52; số tầng 1 → 6+: −32 % → +70 %; hướng ≈ 0: ủng hộ cả ba |
| RQ3. Mô hình nào dự đoán tốt? | H5. Gradient boosting + target encoding đạt median APE < 20 % | 14,1 % trên tập test giữ lại (ensemble 4 GBM + văn bản): ủng hộ; bốn thư viện GBM lệch nhau < 0,6 điểm |
| RQ4. Thời gian có ảnh hưởng đến giá? | H6. Trong 7 tuần dữ liệu tự crawl, giá không đổi theo ngày đăng. H7. Trong nguồn dài hơn có xu hướng rõ. H8. Hiệu chỉnh thời gian làm dự đoán từng căn chính xác hơn | H6, H7 ủng hộ (H7 rõ ở Hà Nội, yếu ở TP.HCM). H8 **không ủng hộ** về độ chính xác, chỉ bỏ độ lệch |

Việc kiểm chứng dùng cùng dữ liệu khám phá nên đây là bằng chứng thăm dò, chưa phải kiểm định độc lập.

---

## 2. Dữ liệu

### 2.1 Nguồn và thu thập
- **Alonhadat** (alonhadat.com.vn): thu thập qua HTML (Selenium và requests).
- **Nhà Tốt / Chợ Tốt** (nhatot.com): dùng endpoint công khai `gateway.chotot.com/v1/public/ad-listing`, nghỉ ≥ 3 giây giữa các yêu cầu, không lấy định danh người bán.

Thu thập được 2 149 tin Alonhadat và 21 673 tin Nhà Tốt (thô). Tin đăng tập trung vào 10–11/2026 (99 % tin Nhà Tốt nằm trong 29/09–20/11/2026).

### 2.2 Làm sạch và hợp nhất
Sau làm sạch còn 2 046 và 21 194 tin; sau hợp nhất và loại 101 tin trùng giữa hai nguồn còn **23 139 tin × 68 cột** (Nhà Tốt 21 194, Alonhadat 1 945), phủ 27 tỉnh/thành, 655 phường/xã, **72 % thuộc TP.HCM**. Các nguyên tắc chính:

- **Tên cột tiếng Anh có đơn vị** (`price_vnd`, `land_area_m2`…); **giá trị phân loại giữ tiếng Việt** như trên trang nguồn.
- Giá chuyển thành số VND (tỷ, triệu, triệu/m², lỗi gõ "tỷ/m²"); thêm giá/m² tính cùng công thức cho hai nguồn.
- Địa chỉ tách thành tỉnh, quận cũ, phường, đường; chuẩn hóa Unicode và dấu thanh.
- **Ô trống khác 0:** ô "check" chưa tích là trống, không phải 0; pháp lý không rõ để trống.
- Loại căn hộ, đất, văn phòng, tin cho thuê/sang nhượng; ngưỡng cứng (giá ≥ 100 triệu, diện tích 10–5000 m², giá/m² 1 triệu – 2 tỷ). Ngoại lai **gắn cờ, không xóa**.
- Trích thông tin từ mô tả bằng quy tắc: 23 cờ `txt_*` (gần chợ, ô tô vào nhà, nhà góc…), thu nhập cho thuê, điền thiếu từ văn bản. Chỉ giữ các cờ có tín hiệu thật (kiểm tra bằng phân tích phần dư).
- Tin cùng một căn được gắn `house_group_id` (19 016 nhóm) để chia dữ liệu không rò rỉ.

Từ điển dữ liệu: [`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv).

### 2.3 Quyền riêng tư
Mô tả gốc có số điện thoại người bán nên **dữ liệu thô không đưa lên Git**; dữ liệu đã làm sạch đã che số điện thoại, nhưng mô tả tin vẫn là văn bản của người đăng nên nên để kho mã ở chế độ riêng tư.

### 2.4 Dữ liệu ngoài cho phân tích thời gian
Dữ liệu tự crawl chỉ trải ~7 tuần, nên để khảo sát yếu tố thời gian nhóm bổ sung các nguồn có sẵn (được giảng viên cho phép dùng thêm dữ liệu có sẵn để hỗ trợ):

| Nguồn | Thời gian | Quy mô sau làm sạch |
|---|---|---:|
| `tinixai/vietnam-real-estates` (Hugging Face) | 06/2025 – 03/2026, liên tục | 1 330 800 |
| `MikeGreen2710/s1` (Hugging Face) | 02/2023 – 04/2024 | 226 309 |
| Kaggle *Vietnam Housing Dataset 2024* | 2024, không rõ tháng | 30 223 |
| `crawl_data.csv` (TP.HCM) | 09/2022 – 12/2023 | 5 850 |
| `HousePricingHCM.csv` | chuỗi ngày 2017 – 06/2022, Quận 1–9 | chỉ dùng làm chỉ số tham khảo |

Dữ liệu ngoài **không trộn thành dòng huấn luyện** của mô hình chính vì khác nguồn, lệch thời gian, thiếu nửa số cột và lớn gấp 53 lần (năm sẽ lẫn với nguồn và khu vực; cây quyết định không ngoại suy theo thời gian). Ở vòng 2 của mô hình, bộ `tinixai` được dùng theo cách khác: **bảng tra mặt bằng giá theo từng con đường** và một mô hình phụ huấn luyện riêng trên dữ liệu ngoài, làm đặc trưng đầu vào cho tin của mình (mục 3.3, D79). Hai khoảng **05/2024–05/2025** và **04–10/2026** không có dữ liệu từng tin trong các nguồn công khai đã tìm.

### 2.5 Địa chỉ cũ và mới
Từ 07/2025 Việt Nam sáp nhập 63 tỉnh thành 34 và bỏ cấp huyện (Nghị quyết 202/2025/QH15). Dữ liệu tự crawl có **tỉnh và phường mới** nhưng vẫn giữ **quận cũ**; các nguồn ngoài (kể cả tin sau 07/2025) đều dùng địa chỉ **cũ**. Khóa không gian chung là **tỉnh mới | quận cũ chuẩn hóa**, với bảng ánh xạ 63→34 và việc gộp Quận 2, Quận 9, Thủ Đức thành "Thủ Đức" (hợp nhất từ 2021). Khóa khớp 98,7–100 % giữa các nguồn. **Phường không dùng xuyên thời kỳ** vì ánh xạ phường cũ → mới là nhiều–nhiều. Chi tiết: [`docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md`](docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md).

---

## 3. Phương pháp

### 3.1 Kiểm tra chất lượng và khám phá dữ liệu
Sau hợp nhất, dữ liệu được kiểm tra thiếu theo nguồn, ô "không tích" so với mô tả, giá/m² giữa hai nguồn, đuôi phân phối và trùng lặp (notebook 04). Notebook 05 trả lời 9 câu hỏi: phân phối giá, giá–diện tích, vị trí, đặc điểm nhà, cờ từ mô tả, tương quan, ô trống, thời gian và chọn họ mô hình.

### 3.2 Mô hình thăm dò và cách đánh giá
Phần này dùng để kiểm tra dữ liệu đã đủ tốt để mô hình hóa hay chưa, **không phải giai đoạn mô hình chính thức**.
- **Biến mục tiêu:** `log(giá)`.
- **Vị trí:** mã hóa mục tiêu làm mượt (target encoding) theo phường → quận cũ → tỉnh, tính **trong từng fold** (với phần dư ngoài-fold bên trong tập huấn luyện); không one-hot, không mã hóa cấp đường (overfit).
- **Mô hình:** mốc "trung vị giá/m² theo quận cũ × diện tích", Ridge, và gradient boosting (`HistGradientBoostingRegressor`) với giá trị thiếu để nguyên.
- **Đánh giá:** `GroupKFold(5)` theo `house_group_id` (cùng một căn không nằm ở cả train và test), lặp 3 hạt giống; mọi tham số tiền xử lý chỉ học trên tập huấn luyện.
- **Cột bị cấm đưa vào đặc trưng:** `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`, `title`/`description` nguyên văn, các định danh.

### 3.3 Mô hình chính thức
Mã: `src/model/` (kế hoạch và sai khác so với kế hoạch: [`docs/plan_thi_nghiem_mo_hinh.md`](docs/plan_thi_nghiem_mo_hinh.md); quyết định D64–D77 (vòng 1) và D78–D85 (vòng 2) trong sổ tay; kết quả đầy đủ: [`docs/model_results.md`](docs/model_results.md)).
- **Tập test giữ lại:** 15 % nhóm căn (`GroupShuffleSplit`, seed 2025) tách ra trước mọi lựa chọn; mọi so sánh, tinh chỉnh, chọn đặc trưng, ngưỡng phân khúc và hiệu chuẩn khoảng chỉ dùng 85 % còn lại (dev) với `GroupKFold(5)` theo `house_group_id`, 3 seed.
- **Tinh chỉnh lồng nhau:** random search (12 cấu hình, 3 fold trong) bên trong từng fold ngoài; kết quả "nested" và "global best" được báo cạnh nhau để thấy việc chọn tham số không làm đẹp số.
- **Mô hình so sánh:** mốc trung vị giá/m² quận cũ × diện tích; Ridge; HistGradientBoosting, LightGBM, XGBoost, CatBoost (biến phân loại gốc) và CatBoost + target encoding.
- **Đặc trưng thêm ở giai đoạn cải thiện:** TF-IDF 1–2-gram trên tiêu đề + mô tả **đã che mọi cụm tiền**, Ridge dự đoán phần dư log(giá/m²) sau mã hóa phường, học ngoài-fold trong tập train → một đặc trưng `txt_ridge` + 20 thành phần SVD. Đã thử và bỏ: mã hóa cấp đường, đổi mục tiêu sang giá/m², trọng số mẫu hai đầu giá, chọn lại cờ `txt_*` trong fold (xem D67–D73).
- **Mô hình cuối vòng 1:** trung bình log giá của XGBoost (tinh chỉnh lại trên lưới rộng), CatBoost + TE, HistGradientBoosting và CatBoost, mỗi mô hình 5 seed. **Khoảng dự đoán 80 %** từ hai mô hình quantile q10/q90, hiệu chuẩn conformal (CQR) trên dev. **Phân khúc** thấp / trung bình / cao với ngưỡng cố định 3 và 10 tỷ, suy từ giá dự đoán (lý do chọn ngưỡng: D71).
- **Vòng 2 — nguồn thông tin mới** (D78–D85; mã `src/model/ext_prior.py`, `ext_model.py`, `geocode.py`, `osm_streets.py`, `geo_from_external.py`, `extra.py`, `run_round2.py`). Xuất phát từ việc đo **sàn nhiễu của giá rao**: cùng một căn đăng nhiều lần, đoán mỗi tin bằng trung vị các tin còn lại của chính căn đó vẫn sai 5,9 % (tính cả bản sao cùng giá) đến 11,1 % (bỏ bản sao), nên mô hình 14,1 % đã gần sàn và dư địa nằm ở thông tin mới, không ở thuật toán. Hai nguồn được thêm, **chỉ ở phía đầu vào**, test giữ nguyên: (i) **giá ngoài theo đường**: với mỗi tin, tra trong 1,22 triệu tin nhà của `tinixai` (06/2025–03/2026, dịch về cùng tháng theo chỉ số trôi giá) trung vị, tứ phân vị, số tin của giá/m² trên cùng con đường (khóa tỉnh mới | quận cũ | tên đường chuẩn hóa) và cùng quận, cộng một LightGBM huấn luyện riêng trên 1,22 triệu tin ngoài để đoán giá/m² từ diện tích, tầng, phòng, mặt tiền, đường — bảng tra và mô hình phụ chỉ đọc giá của tin ngoài nên không rò rỉ; (ii) **tọa độ tâm đường**: Nominatim cho 655 phường mới và các đường nhiều tin nhất, khớp tên đường trong bản đồ OpenStreetMap Việt Nam offline (bán kính 4 km quanh tâm phường) cho phần còn lại, fallback tâm phường; từ đó có vĩ độ, kinh độ, khoảng cách tới trung tâm thành phố, giá/m² trung vị của 10 và 30 tin train gần nhất (học ngoài-fold) và của các tin ngoài có tọa độ ở TP.HCM. Đã thử và bỏ: embedding PhoBERT và multilingual-e5 của mô tả (không hơn TF-IDF), trọng số chống tin đăng lại, stacking NNLS thay trung bình. **Mô hình cuối vòng 2:** trung bình log giá của XGBoost (tinh chỉnh lại), CatBoost + TE và CatBoost, 5 seed; khoảng dự đoán và phân khúc như vòng 1.

### 3.4 Phân tích thời gian
- **Chỉ số giá hedonic theo tháng:** hồi quy `log(giá/m²)` trên hiệu ứng quận, log diện tích, vị trí trong phố, loại nhà và biến giả theo tháng; cố định cơ cấu tin đăng nên tách được xu hướng giá khỏi sự thay đổi loại tin.
- **Kiểm tra theo thời gian** (huấn luyện 06–12/2025, kiểm tra 01–03/2026): so mô hình không dùng thời gian (S0), mô hình trừ xu hướng khớp từ quá khứ (S1) và mô hình dùng chỉ số thật (S2, chặn trên).

---

## 4. Kết quả

### 4.1 Khám phá dữ liệu

| Phát hiện | Số liệu |
|---|---|
| Giá lệch phải rất mạnh | skewness 15,0 → 0,30 sau log; trung vị 5,85 tỷ |
| Vị trí là yếu tố số 1 | giải thích ≈ 70 % phương sai log(giá/m²) ngoài mẫu; quận cũ ≈ phường |
| Diện tích | độ co giãn giá–diện tích ≈ 0,52 (0,38 / 0,41 / 0,80 theo loại nhà) |
| Số tầng | 1 → 6+ tầng: −32 % → +70 % giá (đã cố định tỉnh, loại nhà, diện tích) |
| Pháp lý | "Sổ chung / công chứng vi bằng" thấp hơn 63 % so với sổ hồng/đỏ |
| Hướng nhà | tác động ≈ 0 |
| Chênh lệch hai nguồn | giá/m² Alonhadat cao hơn Nhà Tốt 1,41 lần (gộp), còn 1,15 lần khi so cùng phường × loại nhà |

### 4.2 Kiểm tra mức sẵn sàng của dữ liệu bằng mô hình thăm dò
`GroupKFold(5)` theo nhóm "cùng một căn", 3 hạt giống, **chưa tinh chỉnh siêu tham số**. Các con số dưới đây cho biết dữ liệu mang tín hiệu thật và không rò rỉ, không phải kết quả cuối của dự án; mô hình chính thức cần làm riêng (mục 6):

| Mô hình | median APE | Đúng ±20 % | R² (log) |
|---|---:|---:|---:|
| Mốc: trung vị giá/m² quận cũ × diện tích | 26,7 % | 38,9 % | 0,671 |
| Ridge + mã hóa vị trí | 19,4 % | 51,3 % | 0,812 |
| GBM không mã hóa vị trí (chỉ tỉnh) | 21,0 % | 48,0 % | 0,783 |
| **GBM + mã hóa vị trí** | **16,25 %** | **58,7 %** | **0,856** |
| GBM + vị trí, bỏ các cờ rút từ mô tả | 16,7 % | 57,5 % | 0,847 |

Các kiểm tra tỉnh táo: xáo trộn nhãn cho R² = −0,003; chia ngẫu nhiên từng tin cho kết quả gần như chia theo nhóm (16,17 % so với 16,25 %), nên không thấy dấu hiệu rò rỉ. Dùng 25 % dữ liệu cho sai số 18,0 %, 100 % cho 16,25 %: thêm tin cùng loại giúp ít dần. Mã nguồn: [`src/model_check/readiness_check.py`](src/model_check/readiness_check.py).

**Phân tích sai số.**
- Nhà dưới 2 tỷ: sai 23,6 % và bị đoán cao; nhà trên 20 tỷ: sai 25,2 % và bị đoán thấp (hiện tượng co về trung bình).
- TP.HCM sai 14,7 %, Hà Nội 20,0 %, các tỉnh khác 20,7 % (ít dữ liệu hơn).
- Khoảng dự đoán 80 % (phân vị 10–90) mới phủ 72,9 % nên cần hiệu chuẩn trước khi dùng.
- Cùng một căn đăng nhiều lần chênh giá trung vị ≈ 8,8 %, giữa hai nguồn ≈ 17,9 %; đây là mức nhiễu vốn có của giá rao.

### 4.3 Mô hình chính thức

**So sánh trên dev** (`GroupKFold(5)` theo căn, 3 seed, tham số tốt nhất sau random search lồng nhau; hình `docs/figures/model_compare.png`):

| Mô hình | median APE | Đúng ±20 % | R² (log) |
|---|---:|---:|---:|
| Mốc: trung vị giá/m² quận cũ × diện tích | 26,9 % | 38,6 % | 0,667 |
| Ridge + mã hóa vị trí | 19,5 % | 51,1 % | 0,808 |
| LightGBM | 16,2 % | 58,8 % | 0,854 |
| HistGradientBoosting | 16,0 % | 59,1 % | 0,855 |
| CatBoost (biến phân loại gốc) | 15,9 % | 59,5 % | 0,859 |
| CatBoost + mã hóa vị trí | 15,7 % | 59,9 % | 0,859 |
| XGBoost | 15,7 % | 59,8 % | 0,854 |
| XGBoost + đặc trưng văn bản, tinh chỉnh lại | 14,9 % | 62,3 % | 0,876 |
| **Ensemble 4 GBM + văn bản** (mỗi seed / trung bình seed) | **14,7 % / 14,5 %** | 63,0 % / 63,5 % | 0,881 / 0,883 |

Tinh chỉnh giúp 0,4–0,6 điểm so với tham số đặt tay; bốn thư viện GBM lệch nhau dưới 0,6 điểm; đặc trưng văn bản là bước đơn lẻ hiệu quả nhất (+0,5 điểm); ensemble thêm 0,3–0,5 điểm. Mã hóa cấp đường, đổi mục tiêu sang giá/m², trọng số mẫu hai đầu giá và làm mượt mạnh hơn cho vùng ít dữ liệu đều không giúp (D68, D69, D73, D75).

**Vòng 2 trên dev** (cùng cách đo; XGBoost đơn đã tinh chỉnh, tham chiếu = cấu hình cuối vòng 1 với TF-IDF; hình `docs/figures/model_round2.png`):

| Thêm vào tham chiếu 14,87 % | median APE | Thay đổi |
|---|---:|---:|
| Trọng số chống tin đăng lại 1/n, 1/√n | 15,04 % / 14,95 % | xấu hơn, loại |
| Embedding PhoBERT / multilingual-e5 (ridge + PCA) | 14,90 % / 14,90 % | không đổi, loại |
| Giá ngoài theo đường, 5 cột / đủ cột | 14,43 % / 14,27 % | −0,43 / −0,59 |
| Giá ngoài đủ cột + mô hình chuyển giao | 14,04 % | −0,83 |
| Tọa độ + khoảng cách trung tâm | 14,32 % | −0,55 |
| Tọa độ + giá 10/30 tin gần nhất (+ tin ngoài TP.HCM) | 14,27 % / 14,24 % | −0,60 / −0,63 |
| **Gộp giá ngoài + tọa độ** (bỏ giá ngoài: 14,23 %; bỏ tọa độ: 14,03 %) | **13,87 %** | −1,00 |
| Gộp + tinh chỉnh lại (12 cấu hình lưới rộng) | 13,76 % | −1,11 |
| **Ensemble XGBoost + CatBoost + TE + CatBoost** (mỗi seed / trung bình seed) | **13,59 % / 13,28 %** | so 14,68 % / 14,49 % vòng 1 |

Mỗi mô hình đơn giảm ≈ 1 điểm khi thêm hai nguồn mới (XGBoost 13,76 %, CatBoost 13,92 %, CatBoost + TE 14,05 %, HGB 14,25 %, LightGBM 14,29 %); HGB và LightGBM không còn giúp ensemble nên bị bỏ; stacking NNLS (13,56 %) không hơn trung bình đơn giản (D83, D84).

**Tập test giữ lại** (3 466 tin, mô hình fit trên toàn bộ dev, 5 seed). Vòng 1 là lần chấm thứ nhất; vòng 2 là **lần chấm thứ hai** trên cùng tập test với cấu hình chốt hoàn toàn trên dev — báo cáo cả hai (D77, D85):

| | Vòng 1 | **Vòng 2** |
|---|---:|---:|
| median APE | 14,1 % | **12,5 %** |
| Đúng ±20 % / ±10 % | 65,1 % / 38,1 % | **68,0 %** / 40,5 % |
| R² (log giá) | 0,898 | **0,912** |
| Thiên lệch trung vị | +0,4 % | −0,4 % |
| Mô hình đơn tốt nhất | 14,0 % | 12,9 % |
| Phân khúc 3 / 10 tỷ: accuracy, macro-F1 | 87,9 %, 0,863 | **88,7 %**, 0,873 |
| Khoảng dự đoán 80 %: độ phủ thô → sau CQR | 70,2 % → 81,7 % | 60,5 % → **82,3 %** |
| median APE TP.HCM / Đà Nẵng / Hà Nội / tỉnh khác | ≈ 12 / 14 / 19–24 % | 11,9 / 12,6 / **16,6** / 17,5 % |
| Thiên lệch D1 (rẻ nhất) / D10 (đắt nhất) | +11 % / −11 % | +12 % / −10 % |

Ở vòng 1 ensemble chỉ hơn mô hình đơn tốt nhất trong nhiễu; ở vòng 2 hơn 0,3 điểm. Hai nguồn thông tin mới giúp **nhiều nhất ở Hà Nội và tỉnh nhỏ**, nơi dữ liệu của mình thưa và bảng giá ngoài bù vào — đúng cơ chế kỳ vọng.

**Phân tích sai số trên test.** Thiên lệch theo thập phân vị giá (D1 +12 %, D10 −10 %) **không đổi giữa hai vòng**: nguồn thông tin mới không chữa hiện tượng co về trung bình; trọng số mẫu cũng không (D69). Độ phủ khoảng dự đoán ở hai đầu giá vẫn thiếu (D1 74 %, D10 73 %) dù đã hiệu chuẩn. Tầm quan trọng theo nhóm đặc trưng (vòng 1, xáo trộn, 5 fold): vị trí chi tiết > diện tích & kích thước > số tầng/phòng > loại nhà > cờ từ mô tả > pháp lý (hình `docs/figures/model_group_importance.png`). **Sàn nhiễu**: đoán mỗi tin bằng trung vị các tin còn lại của *chính căn đó* sai 5,9–11,1 %, nên phần còn lại giữa 12,5 % và sàn chủ yếu là nhiễu của giá rao (người bán tự đặt giá, hai sàn chênh nhau, đăng lại đổi giá) chứ không phải mô hình.

### 4.4 Yếu tố thời gian (khảo sát thăm dò)
Chỉ số giá lấy từ dữ liệu ngoài; kiểm tra theo thời gian dùng một mô hình cây đơn giản, chưa tinh chỉnh, trên nguồn `tinixai`.


| | Hà Nội | TP.HCM |
|---|---|---|
| Chỉ số giá đã kiểm soát, `tinixai` 06/2025 → 03/2026 | **+14,1 %** (≈ +1,5 %/tháng) | **+4,9 %** (≈ +0,5 %/tháng) |
| Trung vị giá/m² thô (chưa kiểm soát) | +15,5 % | −0,8 % |
| Mô hình không dùng thời gian: độ lệch trên tháng kiểm tra | −7,1 % | −4,5 % |
| Sau hiệu chỉnh xu hướng | +0,7 % | −2,5 % |
| median APE: không dùng thời gian → hiệu chỉnh | 18,45 % → 18,30 % | 17,24 % → 17,08 % |

Nhận xét: trung vị thô của TP.HCM che mất mức tăng thật vì cơ cấu tin đăng thay đổi, nên cần chỉ số có kiểm soát. Hiệu chỉnh thời gian sửa độ lệch hệ thống nhưng không cải thiện đáng kể độ chính xác từng căn, vì nhiễu giữa các căn lớn hơn nhiều so với mức trôi giá 1–2 %/tháng. Thời gian vì vậy nên dùng như **hiệu chỉnh trôi giá**, không phải đặc trưng thô.

---

## 5. Thảo luận và hạn chế

- **Giá rao bán, không phải giá giao dịch** (chào cao, thương lượng xuống).
- **Dữ liệu ngắn và lệch:** ~7 tuần, 72 % TP.HCM; Hà Nội và các tỉnh nhỏ ít tin nên kém tin cậy hơn.
- **Hai nguồn không cùng mặt bằng giá**; số tầng chỉ khớp 77 % ở các cặp cùng căn. Mô hình giữ cột `source`.
- **Không so được mức giá giữa các cửa sổ thời gian khác nguồn:** chênh lệch nguồn ít nhất khoảng ±10 % (đo bằng hai nguồn độc lập cùng tháng ở TP.HCM) lẫn với biến động giá thật. Hai khoảng trống 05/2024–05/2025 và 04–10/2026 không có dữ liệu.
- **Biến vĩ mô** (lãi suất, dịch bệnh, cung cầu) chưa dùng được làm đặc trưng vì chỉ có vài cửa sổ rời nhau; chỉ dùng để giải thích định tính.
- **`posted_date` của Nhà Tốt là lần làm mới gần nhất**, không phải ngày đăng đầu (19,5 % tin làm mới sau lần đăng đầu hơn 7 ngày). Không dùng tuổi tin hay cờ "đã giảm giá" làm đặc trưng vì đó là thông tin sau khi đăng.
- **Rò rỉ nhẹ còn lại:** chọn 23 cờ từ mô tả và ngưỡng loại ngoại lai dùng toàn bộ dữ liệu, nên các con số ở mục 4.2 có thể đẹp hơn thực tế một chút.
- Trích xuất từ mô tả bằng quy tắc có sai số; dữ liệu ngoài `s1` chỉ giữ ≈ 40 % dòng; chưa kiểm tra giấy phép từng bộ dữ liệu ngoài; chưa tinh chỉnh siêu tham số, chưa có khoảng tin cậy cho chỉ số giá.

---

## 6. Hướng phát triển

1. **Hai đầu giá** vẫn lệch ±10–12 % trên test ở cả hai vòng và khoảng dự đoán ở đó phủ thiếu; trọng số mẫu, loss quantile và nguồn thông tin mới đều không sửa được (D69, D70, D85). Hướng còn lại: thêm dữ liệu nhà rất rẻ / rất đắt, hoặc mô hình riêng theo khoảng diện tích × loại nhà (quan sát được lúc dự đoán, không phải theo giá).
2. **Hà Nội và tỉnh nhỏ** đã giảm từ 19–24 % xuống 16,6–17,5 % nhờ bảng giá ngoài, nhưng vẫn cao hơn TP.HCM 5 điểm: cần crawl thêm ở các tỉnh này.
3. **API dự đoán độc lập** cho demo: `model_final_r3.joblib` lưu các estimator đã fit, bảng tra giá ngoài và tọa độ là CSV, nhưng việc dựng lại ma trận đặc trưng cho một tin mới (mã hóa vị trí, TF-IDF, tra bảng, k láng giềng) chưa đóng gói thành hàm `predict(tin)`. Mọi thành phần đều chạy được trên laptop, không cần GPU hay mạng.
4. **Tọa độ chính xác hơn:** hiện là tâm đường (84 % tin) hoặc tâm phường; 1 418 tên đường không có trong OpenStreetMap. Số nhà hoặc tọa độ của chính tin (Nhà Tốt có cung cấp nhưng nhóm cố ý không thu, D-ghi chú về quyền riêng tư) sẽ cho vị trí thật.
5. **Ứng dụng demo:** nhập tỉnh, quận, phường, đường, loại nhà, diện tích, số tầng, mô tả; trả về giá, khoảng giá, phân khúc và tin tương tự; nhận địa chỉ mới qua bảng phường mới → quận cũ (93 % trong 655 phường chỉ ứng với một quận cũ, có thể học từ dữ liệu).
6. **Giải thích mô hình** (SHAP/PDP) và kiểm tra ổn định theo nguồn, theo vùng.
7. **Mở rộng theo thời gian:** thu thập định kỳ để có nhiều tháng, thêm ngày đăng đầu từ `orig_list_time`, giữ bản mới nhất khi loại trùng.

---

## 7. Cấu trúc dự án và cách chạy lại

```
.
├── data/
│   ├── raw/                  dữ liệu crawl gốc (không có trên Git: chứa số điện thoại)
│   ├── processed/            dữ liệu sạch, bảng hợp nhất, từ điển dữ liệu, bảng bằng chứng (qc/)
│   └── external/             dữ liệu ngoài (hf/ không có trên Git, tải bằng download_hf.py)
├── notebooks/                01 làm sạch Alonhadat · 02 làm sạch Nhà Tốt · 03 hợp nhất ·
│                             04 kiểm tra chất lượng · 05 EDA và mô hình thăm dò
├── src/
│   ├── collect/              crawler
│   ├── clean/                hàm parse/chuẩn hóa/trích xuất dùng chung
│   ├── external/             địa chỉ cũ/mới, bảng dữ liệu ngoài, chỉ số giá, kiểm tra theo thời gian
│   ├── model_check/          kiểm tra mức sẵn sàng của dữ liệu (giai đoạn thăm dò)
│   └── model/                mô hình chính thức: data · features · text_model · models · evaluate ·
│                             run_compare (so sánh, tinh chỉnh) · run_post (trọng số, khoảng, phân khúc, vùng, importance) ·
│                             run_improve (văn bản, ensemble, tinh chỉnh lại) · run_holdout (test một lần) · report · drift
│                             vòng 2: ext_prior · ext_model · geocode · osm_streets · geo_from_external · embed_text · extra · run_round2
└── docs/                     báo cáo Word, sổ tay quyết định, tài liệu dữ liệu ngoài, kế hoạch và kết quả mô hình, hình
```

**Cài đặt** (Python 3.10):
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Chạy lại** (chạy từ thư mục gốc dự án):

| Bước | Lệnh / file | Ghi chú |
|---|---|---|
| Làm sạch | `notebooks/01`, `02` | cần dữ liệu thô (không có trên Git) |
| Hợp nhất, kiểm tra, EDA | `notebooks/03` → `04` → `05` | chạy từ dữ liệu sạch có sẵn; notebook 05 mất 2–3 phút |
| Tải dữ liệu ngoài | `python src/external/download_hf.py` | khoảng 2 GB; bỏ qua nếu dùng sẵn `external_listings.parquet` |
| Dữ liệu ngoài và thời gian | `python src/external/build_external.py` → `time_index.py` → `time_forward_test.py` → `plot_time.py` | |
| Kiểm tra mức sẵn sàng (thăm dò) | `python src/model_check/readiness_check.py` | khoảng 10 phút |
| Mô hình chính thức, vòng 1 | `python src/model/run_compare.py` → `run_post.py` → `run_improve.py` → `run_improve.py --steps tune,final --space xgb_wide --round r2` → `run_holdout.py --seeds 0 1 2 3 4` → `report.py` | tổng ≈ 1,5 giờ trên máy 40 lõi với `--n-jobs 5 --threads-per-fit 4`; máy 4 lõi dùng `--n-jobs 1` và tính vài giờ. Tạo `model_final.joblib` (125 MB, không có trên Git) |
| Mô hình chính thức, vòng 2 | `python src/model/ext_prior.py` → `ext_model.py` → `geocode.py` (Nominatim, 1 yêu cầu/giây, có thể dừng sớm) → tải `vietnam-latest.osm.pbf` của Geofabrik vào `data/external/osm/` → `osm_streets.py` → `geo_from_external.py` → `run_round2.py` → `run_holdout.py --final data/processed/qc/model_round2_final.json --tag _r3 --seeds 0 1 2 3 4` → `report.py` | cần `data/external/hf/` (download_hf.py); bảng tra đã sinh sẵn (`ext_prior.csv`, `ext_model.csv`, `geocode_*.csv`, `osm_streets.csv`) có trên Git nên có thể chạy thẳng `run_round2.py`; ≈ 6 giờ trên máy 40 lõi đang chia sẻ. `embed_text.py` (GPU) chỉ để tái lập thí nghiệm đã bỏ |
| Crawl lại | `python src/collect/crawl_nhatot.py --max-pages 1000 --max-items 50000 [--resume]`; `python src/collect/crawl_alonhadat.py --headless --resume` | Alonhadat dùng Selenium + Chrome, có thể yêu cầu xác minh |

Nếu khi chạy lại notebook thấy giá trị tiếng Anh hoặc số có `.0`, hãy khởi động lại kernel rồi chạy từ đầu.

---

## 8. Tài liệu và nguồn tham khảo

**Tài liệu trong dự án**
- [`docs/BaoCao_DuDoanGiaNha.docx`](docs/BaoCao_DuDoanGiaNha.docx): báo cáo đầy đủ, gồm vấn đề, phương pháp, kết quả, khó khăn và cách giải quyết, phụ lục.
- [`docs/so_tay_quyet_dinh.md`](docs/so_tay_quyet_dinh.md): 63 quyết định (chọn A, không chọn B, lý do), quy tắc chống rò rỉ, bộ câu hỏi bảo vệ.
- [`docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md`](docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md): dữ liệu ngoài, địa chỉ cũ/mới, phân tích thời gian.
- [`docs/report_clean_merge.md`](docs/report_clean_merge.md): báo cáo giai đoạn làm sạch và hợp nhất.
- [`docs/plan_thi_nghiem_mo_hinh.md`](docs/plan_thi_nghiem_mo_hinh.md): kế hoạch thí nghiệm mô hình, quy tắc tự quyết định và sai khác so với kế hoạch.
- [`docs/model_results.md`](docs/model_results.md): mọi bảng và hình của giai đoạn mô hình (sinh tự động từ `data/processed/qc/model_*.csv`).

**Nguồn dữ liệu.** Alonhadat; Nhà Tốt/Chợ Tốt (API công khai); Hugging Face: `tinixai/vietnam-real-estates`, `MikeGreen2710/s1`, `QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data`; Kaggle: *Vietnam Housing Dataset 2024*, *House Pricing Ho Chi Minh City*. Chưa kiểm tra giấy phép từng bộ; dữ liệu chỉ dùng cho mục đích học tập.

**Thư viện.** pandas, numpy, scipy, scikit-learn, pyarrow, matplotlib, requests, BeautifulSoup4, Selenium, nbclient/nbformat/ipykernel (xem `requirements.txt`). Mã làm sạch, hợp nhất và phân tích do nhóm tự viết.

