# Dữ liệu ngoài, xử lý địa chỉ cũ/mới và phân tích yếu tố thời gian

> Tài liệu này ghi lại **mọi thứ đã làm, vì sao chọn cách đó thay vì cách khác, kết quả đo được và hạn chế**, để trả lời được câu hỏi "tại sao A mà không phải B?".
> Mã nguồn: `src/external/` (4 file). Dữ liệu: `data/external/` (đầu vào), `data/processed/external_listings.parquet` (bảng chung), `data/processed/qc/time_*.csv` (kết quả).
> Mã quyết định tiếp nối `so_tay_quyet_dinh.md` (D01–D54): ở đây là **D55–D63**.

---

## 0. Tóm tắt

1. **Thầy cho phép dùng thêm dữ liệu có sẵn để hỗ trợ.** Mình gom 5 nguồn ngoài (tổng ≈ 1,6 triệu tin nhà sau làm sạch) + dữ liệu tự crawl, ghép thành ba cửa sổ thời gian: **2023–04/2024**, **06/2025–03/2026**, **10–11/2026**. Khoảng trống **05/2024–05/2025** và **04–10/2026** không có dữ liệu từng tin ở đâu cả (đã tìm trên Hugging Face, Kaggle, GitHub).
2. **Địa chỉ:** dữ liệu cũ (và cả `tinixai` sau 01/07/2025) dùng *tỉnh/quận/phường cũ*; dữ liệu tự crawl có *phường mới* nhưng vẫn giữ *quận cũ* (`district_old`). Khóa không gian chung là **tỉnh mới | quận cũ chuẩn hóa**; phường **không** dùng xuyên thời kỳ vì ánh xạ phường cũ→mới là nhiều–nhiều. Độ phủ khóa sau xử lý: 98,7–100 %.
3. **Thời gian có ảnh hưởng đến giá, nhưng nên dùng như "hiệu chỉnh trôi giá", không phải một đặc trưng thô.** Trong một nguồn duy nhất (`tinixai`, 10 tháng liên tục) giá đã kiểm soát khu vực/diện tích/vị trí **tăng +14,1 % ở Hà Nội, +4,9 % ở TP.HCM** (06/2025→03/2026). Kiểm tra theo thời gian: không dùng thời gian làm mô hình **lệch −7,1 % (Hà Nội)**; hiệu chỉnh xu hướng đưa độ lệch về **+0,7 %**, còn sai số trung vị chỉ giảm 18,45 %→18,30 % (độ chính xác gần như không đổi, vì nhiễu giữa các căn nhà lớn hơn nhiều so với trôi giá).
4. **Không nối được chỉ số giá giữa các cửa sổ khác nguồn:** bước nhảy giữa các cửa sổ lẫn chênh lệch nguồn (không tách được). Chỉ diễn giải xu hướng *trong từng cửa sổ*.

---

## 1. Bối cảnh

Tin nhắn thầy (Thân Quang Khoát): nhóm nên chú ý yếu tố thời gian; nhóm hỏi ba hướng — (a) kết hợp dữ liệu tự crawl với bộ có sẵn 2020–2026, (b) chỉ dùng dữ liệu tháng 11/2026 rồi đối chiếu xu hướng với báo cáo thị trường, (c) khác; thầy trả lời: *"em có thể dùng thêm dữ liệu đã có để hỗ trợ"*.

Hiểu và quyết định: dùng **cả hai** — dữ liệu ngoài để *đo* xu hướng thời gian, mô hình chính vẫn huấn luyện trên dữ liệu đồng nhất của mình. Lý do ở D55.

Vì sao không "gộp tất cả thành một bảng huấn luyện rồi thêm biến thời gian": (i) nguồn khác nhau, cột `năm` sẽ lẫn với `nguồn` và `khu vực`; (ii) cây quyết định không ngoại suy được theo thời gian; (iii) các biến vĩ mô (lãi suất, dịch bệnh) là hằng số trong từng tháng nên với dữ liệu ~7 tuần chúng không mang thông tin.

---

## 2. Các nguồn dữ liệu

| Nguồn | Dòng gốc | Thời gian thật | Dùng thế nào | Ghi chú / lý do |
|---|---:|---|---|---|
| **tinixai/vietnam-real-estates** (Hugging Face, lấy bằng parquet API) | 3 500 744 (giữ 1 905 178 nhà, biệt thự, shophouse) | 01/06/2025 – 30/03/2026, **liên tục từng tháng** | Cửa sổ chính để đo xu hướng | Cột đủ: tỉnh/quận/phường/đường, giá, diện tích, tầng, mặt tiền, đường vào, ngày đăng. Bỏ căn hộ và đất vì khác bài toán. |
| **MikeGreen2710/s1** (Hugging Face) | 800 000 | 02/2023 – 04/2024 | Cửa sổ cũ | Không có cột loại hình/giá/diện tích dạng số: chỉ có văn bản và danh sách thực thể → phải trích bằng quy tắc (mục 4.2). |
| **crawl_data.csv** (bạn đưa) | 9 988 | 09/2022 – 12/2023, chỉ TP.HCM | Cửa sổ nhỏ, dùng để kiểm tra lệch nguồn | Lẫn quảng cáo cửa/dịch vụ; giá lẫn đơn vị (tỷ/triệu/VND/"TT"). |
| **vietnam_housing_dataset.csv** (Kaggle 2024) | 30 229 | 2024, **không có cột ngày** | Một khối "2024 không rõ tháng" | Giá theo tỷ; địa chỉ dạng cũ. |
| **HousePricingHCM.csv** | 1 363 ngày | 01/2017 – 06/2022, Quận 1–9 | Chuỗi tham khảo dài hạn | Đơn vị **chưa xác minh** → chỉ dùng như *chỉ số* quy về 2017Q1 = 100, không so mức với nguồn khác. |
| **QuangHoDev/removed_outliers_data** và **go-vap-data** | 12 667 và 4 359 | 11–12/2025, TP.HCM | **Chưa dùng cho thời gian**; giữ cho thí nghiệm tọa độ | Có `lat/lng` và khoảng cách tới trung tâm/sân bay. |
| **house_data_hcm.csv** | 40 000 | không có ngày | **Loại** | `Land_Value = Area × Land_Price/1000` đúng 99,9 % → cột dẫn xuất; `Frontage` lặp giá trị (4.0 xuất hiện 5 077 lần), lẫn chung cư; không thể xác minh nguồn → nghi dữ liệu tổng hợp/làm giàu. |
| **House_data.xlsx** | 4 386 | không có ngày | **Loại** | Chỉ TP.HCM, không ngày, ít dòng, không bổ sung gì cho trục thời gian. |
| **Dữ liệu tự crawl** (Nhà Tốt + Alonhadat) | 23 139 | 10–11/2026 (99 % tin trong 29/09–20/11/2026) | Cửa sổ mới nhất | Quyết định đã có ở D53: không dùng biến thời gian trong mô hình chính. |

Độ phủ thời gian cuối cùng:

```
2017──2022 (chuỗi chỉ số HCM) │ 2023-02──2024-04 (s1) │ ░ trống 05/2024–05/2025 ░ │ 2025-06──2026-03 (tinixai) │ ░ trống 04–10/2026 ░ │ 2026-10──11 (dữ liệu của mình)
```

Đã tìm kiếm: Hugging Face, Kaggle, GitHub (API tìm kiếm repo), các bản crawl Apify (chỉ lấy tin hiện tại, và có thể vi phạm điều khoản trang nguồn → không dùng). Không có nguồn nào phủ hai khoảng trống. Giữ trung thực: **báo cáo phải nói rõ hạn chế này**.

---

## 3. Xử lý địa chỉ cũ / mới (câu hỏi của bạn)

### 3.1 Bối cảnh hành chính
- **Nghị quyết 202/2025/QH15**: 63 tỉnh/thành → **34** (có hiệu lực 12/06/2025); từ **01/07/2025** bỏ cấp huyện (chính quyền 2 cấp); phường/xã sáp nhập (nhiều phường cũ → một phường mới; vài phường cũ bị tách).
- Trước đó, **01/01/2021**: Quận 2, Quận 9, Quận Thủ Đức (TP.HCM) hợp nhất thành **Thành phố Thủ Đức**.

### 3.2 Mỗi nguồn đang dùng địa chỉ nào (đã đo, không đoán)
| Nguồn | Tỉnh | Quận | Phường |
|---|---|---|---|
| Dữ liệu tự crawl | **mới** (34) | **cũ** (`district_old`, ví dụ "Quận Tân Bình") | **mới** ("Phường Bảy Hiền") |
| tinixai (cả sau 07/2025) | **cũ** (63 tỉnh: "Bình Dương", "Bà Rịa - Vũng Tàu"…) | cũ ("Thủ Đức", "12", "8") | cũ ("Phúc Diễn", "5") |
| s1, Kaggle 2024, crawl_data | cũ | cũ | cũ |

Kiểm tra then chốt: trong `tinixai`, tỷ lệ phường ghi bằng số (ví dụ "Phường 5" kiểu cũ) **không giảm** sau 07/2025 (20,8 % → 24,1 %) và có đủ 63 tỉnh → các trang nguồn vẫn dùng cấu trúc cũ đến 03/2026. Vì vậy **không thể dùng "ngày đăng" để đoán một tin dùng địa chỉ cũ hay mới**.

### 3.3 Quyết định: khóa không gian chung (D56)

```
spatial_key = TỈNH MỚI | QUẬN CŨ chuẩn hóa
```
- **Tỉnh:** ánh xạ cũ→mới là *hàm xác định* (mỗi tỉnh cũ thuộc đúng một tỉnh mới) → áp dụng chính xác bằng bảng 63→34 (`NEW_TO_OLD` trong `address.py`, có `assert` đúng 34 tỉnh và 63 tỉnh cũ). Ví dụ Bình Dương và Bà Rịa - Vũng Tàu → Hồ Chí Minh; Hà Nam, Nam Định → Ninh Bình.
- **Quận:** tên quận **không đổi** trong dữ liệu (kể cả tự crawl vẫn giữ quận cũ) → chỉ cần chuẩn hóa chữ: bỏ tiền tố (Quận/Huyện/Thị xã/Thành phố/Q./H./TP.), bỏ dấu để so khớp, "Quận 12"/"12"/"Q.12" → `12`.
- **Phường:** **không dùng xuyên thời kỳ** (D56). Lý do: phường cũ→mới là nhiều–nhiều (sáp nhập và tách), và không có bảng tra cứu chính thức dạng máy đọc trong dự án; suy đoán sẽ gán sai vị trí. Phường chỉ dùng *trong cùng một thời kỳ* (ví dụ dữ liệu tự crawl).

### 3.4 Vì sao chọn khóa này mà không chọn cách khác

| Phương án | Vấn đề | Kết luận |
|---|---|---|
| Chuyển tất cả sang địa chỉ **mới** (tỉnh + phường mới) | Cần bảng phường cũ→mới đầy đủ (nhiều–nhiều); dữ liệu cũ không có phường mới → gán ngẫu nhiên hoặc mất dòng | Không |
| Chuyển tất cả sang địa chỉ **cũ** (tỉnh + quận + phường cũ) | Dữ liệu tự crawl chỉ có phường *mới*; không khôi phục được phường cũ | Không |
| Chỉ dùng **tỉnh** | Quá thô: trong cùng thành phố, khu vực giải thích ≈70 % phương sai giá/m² (kết quả EDA) | Không |
| **Tỉnh mới + quận cũ** (chọn) | Cả hai nhóm dữ liệu đều có; khớp 98,7–100 % | **Chọn** |

### 3.5 Quy tắc tách địa chỉ từ chuỗi (s1, Kaggle 2024)
- s1: `"Đ.Cát Linh, P.Cát Linh, Q.Đống Đa, Hà Nội"` → tỉnh = phần cuối; quận = phần bắt đầu bằng Quận/Q./Huyện/H./Thị xã/TX./Thành phố/TP.; phường = phần bắt đầu bằng Phường/P./Xã/Thị trấn. Có hai dạng ngoại lệ đã gặp và xử lý: (a) quận viết **không tiền tố** ("Phường Trung Hòa, Cầu Giấy, Hà Nội") → lấy phần ngay sau phường; (b) dấu chấm thừa (".Quận 1") → cắt dấu chấm đầu/cuối. Trước khi sửa, 23 % dòng s1 mất quận; sau khi sửa còn dưới 1 %.
- Kaggle 2024: `"..., <phường>, <quận>, <tỉnh>"` (quận không tiền tố) → lấy ba phần cuối; bỏ dấu chấm thừa ("Hà Nội.").

### 3.6 Thay đổi địa giới 2021 — Thủ Đức (D58)
Phát hiện nhờ kiểm tra tỷ lệ khớp: s1 và crawl_data còn ghi "Quận 2", "Quận 9", "TP. Thủ Đức - Quận 2", còn Nhà Tốt (dữ liệu của mình) ghi "Thành phố Thủ Đức". Trước khi sửa, khoảng 1 700 dòng của s1 và crawl_data (chủ yếu "Quận 9" 758+304, "Quận 2" 405+76, "TP. Thủ Đức - Quận 2/9" ~160) không khớp. Quy tắc: trong HCM, `2`, `9`, `thủ đức` đều → khóa `Hồ Chí Minh|thu duc`. Sau sửa: s1 khớp 99,2 %, crawl_data 100 %.

### 3.7 Độ phủ khóa (đo thật)
Tỷ lệ dòng có khóa khớp với một quận xuất hiện trong dữ liệu tự crawl: crawl_data 100 %, s1 99,2 %, Kaggle 2024 98,7 %, tinixai 97,6 % (phần không khớp chủ yếu là quận chưa có tin nào trong dữ liệu tự crawl hoặc ghi sai tiền tố như "Tx.Sa Pa"). Đây là **độ phủ**, không phải độ chính xác: không có nhãn đúng để đo độ chính xác gán quận.

### 3.8 Khi người dùng nhập địa chỉ *mới* vào ứng dụng demo
Dữ liệu tự crawl có đồng thời *phường mới* và *quận cũ*, nên có thể **học bảng phường mới → quận cũ** từ chính dữ liệu: trong 655 phường mới, **610 (93,1 %)** chỉ ứng với **một** quận cũ; tính theo số tin: 85,8 % số tin nằm ở phường đơn nghĩa, 97,4 % số tin thuộc phường mà một quận chiếm ≥ 90 %. Phường nhập nhằng thường là phường mới ghép từ nhiều quận cũ (ví dụ Phường Gia Định: 3 quận). → Bảng này chỉ phủ 27 tỉnh có trong dữ liệu. Chưa làm; ghi vào danh sách việc tiếp theo.

---

## 4. Làm sạch và hợp nhất (một bảng chung)

Mã: `src/external/build_external.py` → `data/processed/external_listings.parquet` (log: `qc/external_build_log.csv`).

### 4.1 Lược đồ chung
`source, window, posted_date, province_raw, province_new, district_raw, district_key, property_group, frontage_type, price_vnd, area_m2, ppm2_vnd, floors, bedrooms, bathrooms, frontage_m, road_width_m`. Cột chỉ có ở một số nguồn để trống (không điền 0).

### 4.2 Các bước và vì sao (phễu số dòng)
Ngưỡng chung (giữ đúng như làm sạch bảng chính để so sánh được): giá ≥ 100 triệu, diện tích ∈ [10; 5000] m², giá/m² ∈ [1 triệu; 2 tỷ].

| Nguồn | Bước | Trước → Sau | Lý do |
|---|---|---:|---|
| tinixai | có ngày đăng | 1 905 178 → 1 894 780 | Không có ngày thì không đặt được lên trục thời gian |
| tinixai | **bỏ tin đăng lại** (khóa: tỉnh, quận, phường, đường, giá, diện tích, tầng, phòng ngủ; giữ lần đầu) | → 1 417 118 (−25 %) | Cùng một nhà được đăng lại nhiều lần; nếu giữ hết, nhà lâu bán bị tính nhiều lần và chỉ số bị lệch về nhà khó bán |
| tinixai | ngưỡng giá/diện tích | → 1 330 800 | Như bảng chính |
| s1 | bỏ căn hộ/đất/cho thuê theo **đầu văn bản** | 800 000 → 678 972 | Không có cột loại hình, nên phải đoán từ 200 ký tự đầu (heuristic; có thể sót hoặc nhầm một ít) |
| s1 | có ngày đăng dùng được | → 629 272 | Ngày thật `dd/mm/yyyy`; "Hôm nay" = ngày cập nhật, "Hôm qua" = ngày cập nhật − 1; nhãn lẫn như "Sổ hồng" bị loại |
| s1 | giá **và** diện tích không mơ hồ | → 251 379 | Chỉ nhận khi danh sách thực thể có đúng một giá trị hợp lệ (giá theo m² hoặc theo tháng bị loại; hai giá mâu thuẫn >5 % bị loại; hai diện tích khác nhau bị loại). Chấp nhận mất 60 % dòng để **không phải đoán** (D63) |
| s1 | bỏ tin đăng lại (địa chỉ, giá, diện tích) | → 227 235 → 226 309 sau ngưỡng | như trên |
| crawl_data | giữ tiêu đề giống nhà | 9 988 → 7 430 | File lẫn quảng cáo cửa/dịch vụ |
| crawl_data | bỏ tin đăng lại → ngưỡng | → 6 954 → 5 850 | |
| Kaggle 2024 | ngưỡng | 30 229 → 30 223 | |
| Tự crawl | — | 23 139 | Đã làm sạch ở các notebook 01–03 |

Vì sao **giá crawl_data** dùng quy tắc theo độ lớn: cột lẫn đơn vị. 0,3–500 → tỷ; 500–500 000 → triệu; ≥ 1 e8 → VND; còn lại (gồm "TT" = thỏa thuận) → bỏ. Rủi ro: một số giá "500–1000" có thể là triệu hoặc tỷ; đã chấp nhận vì sau đó ngưỡng giá/m² loại phần lớn trường hợp vô lý.

### 4.3 Cờ "vị trí trong phố" (`frontage_type`)
Có mặt ở mọi nguồn qua **tiêu đề**: "hẻm/ngõ" (hẻm, ngõ, kiệt, ngách, hxh) ưu tiên trước "mặt phố" (mặt phố/mặt tiền/mặt đường/mt); còn lại để trống. Dùng thay cho loại hình vì s1 không có cột loại hình. Hạn chế: tiêu đề không nói gì thì để trống (khoảng một nửa số tin).

---

## 5. Phương pháp phân tích thời gian

### 5.1 Chỉ số giá hedonic theo tháng (D60)
Mã: `src/external/time_index.py`. Với mỗi thành phố (Hà Nội, TP.HCM):

```
log(giá/m²) = hiệu ứng quận (FE) + b1·log(diện tích) + b2·log(diện tích)² + hẻm/ngõ + mặt phố + biệt thự/shophouse + hiệu ứng tháng
```
Hệ số tháng → `exp − 1` = % thay đổi giá **ở cùng khu vực, cùng cỡ nhà, cùng vị trí** so với tháng gốc (06/2025). Giải bằng bình phương tối thiểu thưa (`scipy lsqr`); mỗi tháng cần ≥ 300 tin trong thành phố; mỗi quận ≥ 30 tin. Khoảng tin cậy 95 % là **xấp xỉ** (σ_residual/√n, bỏ qua sai số của các hiệu ứng quận) nên hẹp hơn thực tế.

**Vì sao không dùng trung vị giá/m² thô?** Trung vị thô lẫn *cơ cấu*: tháng nào nhiều tin ở quận đắt hơn thì trung vị tăng dù giá không đổi. Đo thật trên tinixai: TP.HCM trung vị thô −0,8 % nhưng chỉ số đã kiểm soát +4,9 % (Hình 2). Ở Hà Nội thô +15,5 %, kiểm soát +14,1 %. Bài học đã gặp trước đó với chênh lệch giá giữa hai nguồn crawl (lệch do cơ cấu).

**Vì sao hedonic dummy mà không phải "repeat sales"?** Dữ liệu không theo dõi cùng một căn nhà qua nhiều thời điểm (và mình cố ý bỏ tin đăng lại). Dummy theo tháng là cách chuẩn khi chỉ có các lát cắt.

### 5.2 Kiểm tra theo thời gian: thời gian có giúp dự đoán không? (D61)
Mã: `src/external/time_forward_test.py`. Trên **tinixai** (cùng nguồn; Hà Nội + TP.HCM): huấn luyện 06–12/2025, kiểm tra 01–03/2026 (hoàn toàn sau). Mô hình: HistGradientBoosting (quận là biến phân loại; log diện tích, tầng, phòng ngủ, phòng tắm, mặt tiền, đường vào, hẻm/mặt phố, biệt thự).
- **S0:** không có thông tin thời gian.
- **S1:** trừ xu hướng khỏi mục tiêu; xu hướng = đường thẳng khớp với chỉ số hedonic **chỉ trên các tháng huấn luyện**, ngoại suy sang tháng kiểm tra (cách làm khả thi trong thực tế).
- **S2 (oracle):** dùng chỉ số thật của tháng kiểm tra — chặn trên, không dùng được thật.

Vì sao **không** thêm "tháng" làm đặc trưng số cho cây: cây không ngoại suy; tháng kiểm tra nằm ngoài miền huấn luyện nên dự đoán bị "đóng băng" ở mức cuối. Vì vậy dùng cách *trừ xu hướng*.

---

## 6. Kết quả

### 6.1 Chỉ số giá theo tháng (Hình 1: `docs/figures/time_index.png`)
Trong **cùng một nguồn** (đáng tin):

| Cửa sổ | Hà Nội | TP.HCM |
|---|---|---|
| tinixai, 06/2025 → 03/2026 (9 tháng) | **+14,1 %** (≈ +1,5 %/tháng, tăng khá đều; đỉnh +15,2 % tháng 2) | **+4,9 %** (≈ +0,5 %/tháng; đỉnh +10,2 % tháng 2 rồi hạ) |
| s1, 02/2023 → 04/2024 (14 tháng) | −44,1 % → −32,1 % so với 06/2025, tức **+21,5 %** | rất nhiễu: −10,8 % … −29,6 % … −14,1 %, dao động 10–15 điểm giữa các tháng liền kề nên **không đáng tin theo tháng** (khối lượng thay đổi mạnh theo đợt crawl) |
| Tự crawl, 10 → 11/2026 | +1,5 % → −0,9 % (n=381, 1 695; khoảng tin cậy rộng) | −2,8 % → −2,7 % |

Chuỗi `HousePricingHCM` (chỉ số, quy 2017Q1 = 100; đơn vị chưa rõ): trung vị 9 quận **≈ 212 vào 2022Q1** (tăng khoảng 2,1 lần trong 5 năm), Quận 1 ≈ 249, Quận 7 ≈ 289; tăng nhanh 2017–2019, đi ngang từ 2020. Chỉ dùng để mô tả hình dạng dài hạn.

**Không diễn giải được:** bước nhảy giữa các cửa sổ (ví dụ Hà Nội −32,1 % tháng 04/2024 → 0 % tháng 06/2025, hoặc tinixai +14,1 % tháng 03/2026 → tự crawl −0,9 % tháng 11/2026), vì đó là *giá thật thay đổi + khác biệt nguồn*, hai thứ này không tách được với dữ liệu có sẵn.

Phép thử độ lệch nguồn: TP.HCM, hai nguồn độc lập cùng tháng (s1 và crawl_data, 11/2022–12/2023): chênh lệch trung vị chỉ **−2,8 %** nhưng từng tháng dao động từ −11 % đến +26 % → mức chênh lệch nguồn **không được ước lượng chính xác, thận trọng cho rằng ít nhất ±10 %**. Điều này cũng phù hợp với chênh lệch 1,15–1,46 lần đã đo giữa Nhà Tốt và Alonhadat trong dữ liệu tự crawl.

Đối chiếu bên ngoài (chưa tự kiểm chứng số gốc): Batdongsan công bố giá chào bán Hà Nội tăng khoảng 39 % năm 2024 và 13 % năm 2025 ([The Star](https://www.thestar.com.my/business/business-news/2025/10/10/property-market-remains-resilient)). Mức tăng +14,1 % trong 9 tháng của tinixai **cùng cỡ** với con số 13 % năm 2025, không mâu thuẫn; nhưng khác nguồn và khác phương pháp, nên chỉ coi là kiểm tra hợp lý, không phải xác nhận.

### 6.2 Kiểm tra theo thời gian (bảng `qc/time_forward_test.csv`)

| Thành phố | Mô hình | Sai số % trung vị | Tỷ lệ trong ±20 % | Độ lệch trung vị (log) |
|---|---|---:|---:|---:|
| Hà Nội | S0 không dùng thời gian | 18,45 % | 53,4 % | **−7,1 %** (đánh giá thấp) |
| Hà Nội | S1 xu hướng ngoại suy | 18,30 % | 53,8 % | **+0,7 %** |
| Hà Nội | S2 oracle | 18,23 % | 53,9 % | +0,6 % |
| TP.HCM | S0 | 17,24 % | 56,2 % | −4,5 % |
| TP.HCM | S1 | 17,08 % | 56,4 % | −2,5 % |
| TP.HCM | S2 oracle | 17,11 % | 56,4 % | −0,6 % |

Đọc kết quả: (1) khi giá đang tăng, mô hình không biết thời gian **luôn đoán thấp** (Hà Nội 7 %); hiệu chỉnh xu hướng sửa độ lệch gần như hoàn toàn; (2) **độ chính xác từng căn gần như không đổi** (giảm 0,15 điểm %): nhiễu giữa các căn nhà (cùng quận, cùng diện tích vẫn chênh nhiều) lớn hơn nhiều so với trôi giá 1–2 %/tháng; (3) S1 gần S2 ở Hà Nội → xu hướng tuyến tính tính từ quá khứ đủ tốt trong 3 tháng; ở TP.HCM xu hướng thật không tuyến tính (đỉnh rồi hạ) nên S1 còn lệch −2,5 %.

Kiểm tra phụ: huấn luyện trên tinixai rồi dự đoán **tin tự crawl 10–11/2026**: sai số trung vị Hà Nội 21,4 % và TP.HCM 18,0 %, dự đoán cao hơn thực tế 4,4 % và 2,8 %. Phép thử này **trộn hai nguồn thay đổi** (khác nguồn + cách nhau 8 tháng) nên không dùng để kết luận về riêng thời gian.

Lưu ý so sánh: sai số ở đây (17–18 %) cao hơn mô hình thử nghiệm trên dữ liệu tự crawl (16,1 %) vì tinixai thiếu các cột pháp lý, hướng, và đặc trưng trích từ mô tả.

### 6.3 Kết luận cho câu hỏi "có nên đưa thời gian vào mô hình?"
- **Có, theo dạng hiệu chỉnh trôi giá**: mô hình chính dự đoán "giá tại thời điểm crawl"; khi áp dụng ở thời điểm khác, nhân với tỷ lệ chỉ số tháng (ví dụ Hà Nội ≈ +1,5 %/tháng, TP.HCM ≈ +0,5 %/tháng theo dữ liệu 2025–2026). Mức này **chỉ đáng tin trong biên 1–3 tháng và phải kèm khoảng bất định**.
- **Không đưa tháng vào làm đặc trưng thô** (cây không ngoại suy; dữ liệu chính chỉ 7 tuần).
- **Không hứa giảm sai số từng căn nhà**: lợi ích là bỏ độ lệch hệ thống, không phải độ chính xác.
- Biến vĩ mô (lãi suất, dịch bệnh, cung cầu) vẫn **chưa dùng được** như đặc trưng: chỉ có 3 cửa sổ rời nhau, mỗi cửa sổ một giá trị → không tách được tác động. Dùng ở mức *giải thích định tính* trong báo cáo, kèm đối chiếu với báo cáo thị trường.

---

## 7. Hạn chế (viết thẳng vào báo cáo)

1. **Hai khoảng trống** 05/2024–05/2025 và 04–10/2026 không có dữ liệu từng tin.
2. **Khác biệt nguồn không tách được** khỏi biến động giá thật khi so sánh giữa các cửa sổ; chỉ số chỉ đáng tin *trong* từng cửa sổ.
3. **s1** phải trích giá/diện tích từ văn bản bằng quy tắc, chỉ giữ 40 % dòng có thông tin không mơ hồ; lọc loại hình bằng 200 ký tự đầu nên có thể sót căn hộ/đất; chỉ số theo tháng nhiễu.
4. **Khóa không gian chỉ đến cấp quận cũ**: chưa dùng phường xuyên thời kỳ; chưa có bảng phường mới→quận cũ chính thức (có thể học từ dữ liệu tự crawl, 93 % phường đơn nghĩa, chỉ 27 tỉnh).
5. **Khoảng tin cậy xấp xỉ**, hẹp hơn thực tế; chưa bootstrap.
6. **Giá rao bán**, không phải giá giao dịch; đang dùng giá lần đăng đầu (tin đăng lại đã bỏ, giảm giá về sau không phản ánh).
7. `HousePricingHCM` chưa rõ đơn vị và nguồn gốc.
8. Mô hình kiểm tra theo thời gian chưa tinh chỉnh siêu tham số, một hạt giống ngẫu nhiên.
9. Số tin đăng lại bị bỏ (−25 % tinixai) phụ thuộc khóa nhận diện (tỉnh, quận, phường, đường, giá, diện tích, tầng, phòng ngủ). Chưa thử các khóa khác. Đã đo tác động của việc *có/không* bỏ tin đăng lại lên chỉ số 06/2025→03/2026: Hà Nội +13,4 % (không bỏ) so với +14,1 % (bỏ); TP.HCM +6,3 % so với +4,9 %. Kết luận về xu hướng không đổi, nhưng TP.HCM nhạy hơn (1,4 điểm %).

---

## 8. Quyết định

| Mã | Quyết định | Lý do ngắn |
|---|---|---|
| D55 | Dữ liệu ngoài **không** trộn thành dòng huấn luyện của mô hình chính; dùng để phân tích thời gian riêng | Khác nguồn → năm lẫn với nguồn; cây không ngoại suy |
| D56 | Khóa không gian chung = tỉnh mới \| quận cũ chuẩn hóa; không dùng phường xuyên thời kỳ | Cả hai nhóm dữ liệu đều có; phường là nhiều–nhiều |
| D57 | Ánh xạ tỉnh cũ→mới theo bảng 63→34 (NQ 202/2025/QH15) | Hàm xác định, chính xác |
| D58 | Gộp Quận 2, Quận 9, Thủ Đức → "Thủ Đức" | Hợp nhất 01/01/2021; dữ liệu cũ/mới ghi khác nhau |
| D59 | Bỏ tin đăng lại, giữ lần đầu | Tránh tính một nhà nhiều lần, chỉ số theo giá rao đầu |
| D60 | Chỉ số giá = hedonic dummy tháng theo thành phố, không dùng trung vị thô | Kiểm soát cơ cấu (đo: TP.HCM thô −0,8 % vs hiệu chỉnh +4,9 %) |
| D61 | Không nối chỉ số giữa cửa sổ khác nguồn; thời gian dùng như hiệu chỉnh trôi giá, không phải đặc trưng thô | Chênh lệch nguồn ≥ ±10 %; cây không ngoại suy |
| D62 | Loại `house_data_hcm.csv` và `House_data.xlsx` | Cột dẫn xuất/nghi tổng hợp; không có ngày |
| D63 | s1: chỉ giữ dòng có giá và diện tích không mơ hồ | Thà mất dòng còn hơn đoán |

---

## 9. Câu hỏi có thể gặp

**Hỏi: Sao không quy hết về địa chỉ mới (34 tỉnh, phường mới)?** Dữ liệu cũ (2023–2026 từ các nguồn ngoài) không có phường mới, và bảng phường cũ→mới là nhiều–nhiều. Muốn làm phải có bảng tra chính thức; nếu suy đoán sẽ gán sai vị trí. Tỉnh mới + quận cũ phủ 98,7–100 % và đủ để kiểm soát khu vực (khu vực giải thích ≈70 % phương sai).

**Hỏi: Tin sau 01/07/2025 trong tinixai có dùng địa chỉ mới không?** Không: tỷ lệ phường đánh số (kiểu cũ) không giảm sau 07/2025 và vẫn đủ 63 tỉnh. Đã đo, không phải giả định.

**Hỏi: Sao chỉ số HCM của s1 nhảy loạn mà Hà Nội mượt?** Khối lượng s1 ở TP.HCM thay đổi mạnh theo tháng (ví dụ 11 979 tin tháng 9 và 1 241 tin tháng 12/2023). Nguyên nhân chưa được kiểm chứng; khả năng là cơ cấu tin (loại hình, cách viết văn bản) thay đổi theo đợt crawl, và khoảng tin cậy xấp xỉ không phản ánh sai số này. Vì vậy chỉ dùng s1 để nói xu hướng chung (Hà Nội +21,5 % trong 14 tháng), không dùng từng tháng.

**Hỏi: Sao giá tự crawl 11/2026 thấp hơn tinixai 03/2026?** Có hai khả năng không tách được: giá giảm từ đầu 2026 hoặc nguồn Nhà Tốt thấp hơn nguồn của tinixai. Chưa có dữ liệu chung hai nguồn trong cùng thời điểm để phân biệt.

**Hỏi: Thêm thời gian có làm mô hình chính xác hơn không?** Không đáng kể (sai số trung vị giảm 0,15 điểm %), nhưng loại bỏ độ lệch hệ thống −7,1 % (Hà Nội) khi giá đang tăng.

**Hỏi: Sao không dùng lãi suất, dịch bệnh làm biến?** Chỉ có 3 cửa sổ rời nhau, mỗi cửa sổ một giá trị biến vĩ mô → mô hình không tách được; ngoài ra các biến vĩ mô tương quan với xu hướng. Chỉ dùng để giải thích định tính.

---

## 10. File và cách chạy

```
src/external/address.py          bảng 63→34, chuẩn hóa tỉnh/quận, tách địa chỉ, khóa không gian
src/external/build_external.py   dựng bảng chung (phễu số dòng trong qc/external_build_log.csv)
src/external/time_index.py       chỉ số hedonic theo tháng, độ lệch nguồn, chuỗi HousePricingHCM
src/external/time_forward_test.py kiểm tra theo thời gian S0/S1/S2
src/external/plot_time.py        hình docs/figures/time_index.png, time_raw_vs_adjusted.png
data/processed/external_listings.parquet   bảng chung
data/processed/qc/time_index_hanoi.csv, time_index_hcm.csv, time_raw_vs_adjusted.csv,
                  time_source_bias.csv, time_hcm_official_series.csv, time_forward_test.csv
```
Chạy theo thứ tự: `build_external.py` → `time_index.py` → `time_forward_test.py` → `plot_time.py`. Cần dữ liệu trong `data/external/hf/` (tải bằng API parquet của Hugging Face). Thư viện dùng lại: pandas, numpy, scipy (lsqr), scikit-learn (HistGradientBoostingRegressor), matplotlib, pyarrow.
