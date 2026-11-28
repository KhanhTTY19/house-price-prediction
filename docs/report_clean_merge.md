# Báo cáo: Thu thập, làm sạch và hợp nhất dữ liệu giá nhà từ Alonhadat và Nhà Tốt

> Môn Nhập môn Khoa học dữ liệu (IT4142E) · Bài toán: **dự đoán giá nhà rao bán**
> Phạm vi báo cáo: từ **thu thập dữ liệu → làm sạch → hợp nhất → kiểm tra chất lượng sau hợp nhất**. EDA chính thức và mô hình là bước tiếp theo.
> **Tài liệu giải thích "vì sao chọn A thay vì B" cho từng quyết định: `so_tay_quyet_dinh.md`.**
> Mã nguồn: `src/collect/` (crawl), `src/clean/` (hàm dùng chung), `notebooks/01…04`. Bằng chứng số liệu: `data/processed/qc/*.csv`, hình: `docs/figures/*.png`.

---

## 0. Tóm tắt

| | Alonhadat | Nhà Tốt | Gộp |
|---|---:|---:|---:|
| Tin thu thập (raw) | 2 149 | 21 673 | 23 822 |
| Tin sau làm sạch | 2 046 | 21 194 | |
| Tin trong bảng hợp nhất (sau loại 101 tin trùng chéo nguồn) | 1 945 | 21 194 | **23 139** |
| Số cột bảng hợp nhất | | | **68** |

**Ba thông điệp chính**

1. **Mỗi bước làm sạch đều gắn với một phát hiện từ dữ liệu**, không làm theo thói quen. Ví dụ: ô "không tích" của Alonhadat *không* có nghĩa là "không có" (7–18 % tin không tích vẫn nhắc tiện ích đó trong mô tả) nên được để rỗng thay vì gán 0; các tin giá/m² > 2 tỷ bị loại là lỗi nhập (vd. "599,999 tỷ" thay vì 59,9 tỷ), không phải nhà đắt thật.
2. **Hai nguồn có thể ghép được nhưng không đồng nhất.** Chênh lệch giá/m² trung vị giữa Alonhadat và Nhà Tốt (≈ 1,4×) **không** do khác cơ cấu loại nhà; nó co lại còn ≈ 1,15× khi so cùng *phường × loại nhà* → nguyên nhân chính là Alonhadat tập trung ở các phường đắt hơn. Vị trí chi tiết là yếu tố then chốt.
3. **Dữ liệu sẵn sàng cho EDA/mô hình nhưng có ràng buộc**: lệch mạnh về TP.HCM (72 %) và về Nhà Tốt (92 %); nhiều trường thiếu theo cấu trúc (không phải ngẫu nhiên); một căn có thể xuất hiện nhiều lần → phải chia train/test theo nhóm (`house_group_id`).

---

## 1. Vị trí của bước này trong quy trình

Theo sơ đồ *insight-driven DS methodology* của môn học, khối **Data cleaning – Data pre-processing – Data integrating** nằm giữa *Data collection* và *Data exploration & visualization*, nhưng các mũi tên **quay ngược** cho thấy các bước là một **vòng lặp**: khám phá dữ liệu làm lộ ra vấn đề cần làm sạch, làm sạch xong lại phải khám phá để kiểm tra.

Vì vậy báo cáo này tổ chức theo *phát hiện → quyết định → kiểm chứng* thay vì liệt kê thao tác. Với mỗi hiện tượng bất thường (ô trống, giá lạ, tin trùng) nhóm tự hỏi: *nó đến từ cách thu thập/nhập liệu hay từ đặc điểm thật của bất động sản?* — câu trả lời quyết định cách xử lý.

Khung kỹ thuật bám bài giảng L3: trích trường → chuẩn hóa → sửa lỗi mức giá trị → sửa lỗi mức bản ghi (trùng, vô lý) → xử lý thiếu/nhiễu/không nhất quán → tích hợp nhiều nguồn (xử lý khác biệt lược đồ, đơn vị, cách biểu diễn cùng một thực thể).

---

## 2. Thu thập dữ liệu

### 2.1 Nguồn và phương pháp

| | Alonhadat | Nhà Tốt |
|---|---|---|
| Loại nguồn | Trang web tin rao bán nhà, HTML | API công khai của danh sách tin (`gateway.chotot.com/v1/public/ad-listing`) |
| Cách thu thập | `crawl_alonhadat.py` (Selenium/Chrome), `crawl_alonhadat_requests.py` (requests + BeautifulSoup); lấy trang danh sách → trang chi tiết; giá, diện tích, địa chỉ nằm trong khối tóm tắt cuối mô tả nên được tách bằng `split_description` | `crawl_nhatot.py`: ≤ 50 tin/lần gọi, ≥ 3 giây giữa các lần, có checkpoint (sqlite) để chạy tiếp |
| Quyền riêng tư | — | Loại toàn bộ trường định danh người bán/tài khoản, ảnh, tọa độ |
| Giá trị lưu | Chuỗi như hiển thị (`"11,5 tỷ"`, `"125 m²"`, `---` = rỗng) | **Giá trị API gốc**: phân loại là **mã số** (`house_type = 1…4`…), danh sách/đối tượng lồng nhau là JSON |
| Quy mô | 2 149 tin × 22 cột | 21 673 tin × 37 cột |
| Khoảng thời gian đăng | 03/12/2025 – 25/11/2026 (2 137/2 149 tin trong 11/2026) | 22/09/2026 – 20/11/2026 |

### 2.2 Hệ quả của cách thu thập lên bước làm sạch

* Hai nguồn **khác lược đồ và khác kiểu giá trị** (chuỗi tiếng Việt ↔ mã số) → cần bảng đổi tên + giải mã + chuẩn hóa chung (mục 5, 7).
* Alonhadat dùng `---` và `_` thay cho ô rỗng → `isna()` báo thiếu = 0 là **sai**; phải đếm cả ký hiệu thay thế.
* Nhà Tốt giữ nguyên giá trị API nên có thể **giải mã chính xác bằng chính dữ liệu** (xem `feature_params`, mục 6.2).

### 2.3 Hạn chế vốn có của dữ liệu thu thập (không thể sửa bằng làm sạch)

* **Giá rao bán, không phải giá giao dịch.** Mô hình sẽ ước lượng giá rao.
* **Một ảnh chụp** (khoảng 2 tháng, chủ yếu tháng 11/2026): chưa đủ dài để học xu hướng theo thời gian.
* **Chỉ tin còn hiển thị** tại thời điểm crawl (thiên lệch sống sót) và **lệch địa lý**: TP.HCM chiếm 72 % tổng số tin.
* **Hai nguồn khác cỡ mẫu** (Nhà Tốt gấp ≈ 10 lần Alonhadat).

---

## 3. Khảo sát dữ liệu thô: bảng kiểm tra sau import

Mục tiêu: phân biệt **lỗi import/đọc** với **dữ liệu vốn thiếu từ nguồn**. (Notebook 04, mục A; `qc/A_import_check.csv`.)

| Chỉ tiêu | Alonhadat | Nhà Tốt |
|---|---:|---:|
| Số dòng | 2 149 | 21 673 |
| Mã tin trùng / URL trùng | 0 / 0 | 0 / 0 |
| Giá đọc được thành số | 2 147 | 21 673 |
| &nbsp;&nbsp;trong đó giá theo m² (cần nhân diện tích) | 6 | – |
| &nbsp;&nbsp;trong đó "x tỷ / m²" (typo) | 1 | – |
| Giá "Thỏa thuận" | 2 | 0 |
| Giá không đọc được (khác "Thỏa thuận") | 0 | 0 |
| Diện tích không đọc được | 0 | 182 |
| Tin bị nền tảng gắn `is_price_not_valid` | – | 205 |
| Mô tả giống hệt tin khác | 24 | 62 |

**Đọc kết quả.** Không trùng mã tin → crawl không lặp. Vấn đề của dữ liệu không nằm ở import mà ở **nội dung**: dạng giá không đồng nhất ở Alonhadat; giá bị nền tảng nghi sai và diện tích thiếu ở Nhà Tốt; **cùng một mô tả xuất hiện ở nhiều mã tin** (một căn đăng lại nhiều lần – xem mục 9.5).

---

## 4. Nguyên tắc thiết kế quy trình làm sạch

1. **Không sửa file raw**; mọi đầu ra ghi sang `data/processed/`. Giữ truy vết: `source`, `listing_id`, `url`, **`price_raw`** (chuỗi giá gốc, vd. `"5,2 tỷ"`), `filled_from_text` (trường nào được điền từ mô tả).
2. **Thiếu thông tin ≠ giá trị 0.** Ô không khai báo giữ **rỗng**; chỉ gán số khi chắc chắn.
3. **Phân biệt "lỗi" và "ngoại lệ thật".** Lỗi rõ ràng (typo, không phải nhà ở, giá thuê) → loại/để rỗng; ngoại lệ thống kê có thể là thật (nhà mặt phố trung tâm) → **gắn cờ, không xóa**.
4. **Giá trị phân loại giữ chữ như nguồn** (tiếng Việt); chỉ **tên cột** là tiếng Anh. Chỉ gộp từ đồng nghĩa giữa hai nguồn để cùng một ý không bị tách thành hai nhóm.
5. **Một bộ hàm dùng chung** (`src/clean/common.py`, `text_features.py`) cho cả hai nguồn → quy ước giống hệt nhau.
6. **Nhật ký số dòng bị loại** ở từng bước (`*_cleaning_log.csv`) để báo cáo có số liệu cụ thể.
7. **Kiểu dữ liệu đúng bản chất**: cột nguyên (giá, số tầng, số phòng, cờ 0/1) lưu là **số nguyên** (không `.0`); cột thập phân (diện tích 52,5; ngang 4,5) giữ số thực.

---

## 5. Làm sạch theo từng nhóm vấn đề: phát hiện → hành động → bằng chứng

### 5.1 Cấu trúc cột và tên cột

| Phát hiện | Hành động | Bằng chứng |
|---|---|---|
| Hai nguồn khác tên/ngôn ngữ cột | Đổi sang tên tiếng Anh thống nhất, **đơn vị đưa lên tên cột** (`land_area_m2`, `price_vnd`, `width_m`); ô chỉ chứa số | Bảng đổi tên ở notebook 01 mục 2, 02 mục 4 |
| Nhà Tốt có 4 cột hằng số (`category_name`="Nhà ở", `type`="s", `status`="active", `size_unit_string`="m²") | Bỏ | `nunique()=1` |
| `price_million_per_m2`, `original_price`, `price_diff`, `orig_list_time` là dẫn xuất/lịch sử giá | Bỏ; giá/m² tính lại **cùng công thức** cho 2 nguồn | |
| `is_main_street` (Nhà Tốt) thiếu 49 % **và mâu thuẫn** `house_type` (6 933 nhà *ngõ, hẻm* có `True`) | Bỏ | Bảng chéo ở notebook 02 mục 3 |
| `street_number` thiếu 84 %, chứa **số điện thoại** | Bỏ | |
| `chinh_chu` (Alonhadat): 14/2 149 dòng có giá trị (0,7 %) | Bỏ; thay bằng cờ `txt_owner_direct` rồi cuối cùng loại do không có tín hiệu giá | `value_counts` |
| `feature_params` (JSON) | Tách thành 8 cột, **đối chiếu với cột có sẵn (khớp 97–100 %)** → chỉ là bản đóng gói lại; dùng làm **bảng giải mã** mã số → nhãn rồi bỏ | Notebook 02 mục 2.2 |

### 5.2 Giá (biến mục tiêu)

| Phát hiện | Hành động | Bằng chứng |
|---|---|---|
| Alonhadat: 4 dạng giá (`11,5 tỷ`, `900 triệu`, `117 triệu / m²`, `Thỏa thuận`) | Hàm `parse_price_alonhadat`: tỷ/triệu → VND; `triệu / m²` → **nhân diện tích** (6 tin); "Thỏa thuận" → rỗng rồi loại (2 tin, không có nhãn) | Bảng A |
| "2,3 tỷ / m²" cho căn 51 m² | Coi là **giá tổng** (tiêu đề ghi "giá 2,3 tỷ"); đất không bán hàng tỷ/m² | 1 tin |
| Tin cho thuê/sang nhượng ("Sang nhượng quán BBQ… 700 triệu", "Cho thuê đất…") | Loại tin có tiêu đề **bắt đầu bằng** "cho thuê" hoặc chứa "sang nhượng/sang quán" mà không có "bán"; **không** loại tin bán nhà có ghi "đang cho thuê 20tr/tháng" trong tiêu đề (đó là thông tin hữu ích) | 2 tin bị loại (bản đầu tiên loại nhầm 10 tin; đã sửa) |
| Nhà Tốt: `is_price_not_valid = True` | Loại (nền tảng tự đánh dấu giá sai, không dùng làm nhãn) | 205 tin |
| Giá < 100 triệu (vd. Nhà Tốt min 2,29 triệu; "50 triệu" cho 140 m² là tiền thuê/nhập sai) | Loại | 1 tin Alonhadat, 4 tin Nhà Tốt |
| Giá/m² ngoài [1 triệu; 2 tỷ] | Loại. **Đã kiểm tra các tin bị loại**: "599,999 tỷ" (thực là 59,9 tỷ), "830 tỷ" cho căn 19,5 m² ("nhà nhỏ nhắn"), "560 tỷ" cho nhà cấp 4 ở Huế = lỗi nhập; phía thấp là đất vườn 1 000–3 300 m² | 13 tin Nhà Tốt (`qc/D3_threshold_audit.csv`) |
| Giá lệch phải cực mạnh: skewness ≈ **15**, sau log ≈ **0,3** | Giữ nguyên giá; **khuyến nghị dự đoán log(giá)** ở bước mô hình | Hình `fig_price_distribution.png` |

![Phân phối giá và giá/m²](figures/fig_price_distribution.png)

### 5.3 Diện tích, kích thước, số tầng/phòng

| Phát hiện | Hành động | Bằng chứng |
|---|---|---|
| `size` của Nhà Tốt là **diện tích đất**, `living_size` là tổng diện tích sàn | Đặt tên `land_area_m2` / `usable_area_m2`; giá/m² tính trên **diện tích đất** cho cả 2 nguồn | ngang × dài ≈ `size` (tỷ lệ trung vị 1,00); `living_size/size` trung vị ≈ 2 |
| Nhà Tốt thiếu diện tích 182 tin | Loại (không có đặc trưng quan trọng nhất) | |
| Kích thước gõ sai (`10,m`, `4m5m`, `3,5/6m`, `17mm`) | Parse chặt `parse_meters`; chuỗi mơ hồ → **rỗng** (thiếu còn hơn sai) | |
| ngang × dài lệch diện tích đất ngoài [0,5; 1,8] lần | Coi cặp là nhập sai → rỗng cả hai | 40 tin Alonhadat, 295 Nhà Tốt |
| Số tầng 612, 246…; phòng ngủ 345…; `floors = 0` | Số tầng ∉ [1; 20] → rỗng; phòng ngủ > 20 → rỗng; 11–20 gộp thành **11** (Nhà Tốt mã hóa "nhiều hơn 10 PN" = 11) | Alonhadat 3 tầng + 40 phòng ngủ bất thường |
| `living_size` vô lý (min 0; gấp 3 636 lần diện tích đất) | < 10 m² hoặc > 15 × diện tích đất → rỗng | 22 tin |
| Độ rộng đường 0 m hoặc 230 m (Alonhadat) | Ngoài [1; 60] → rỗng | |
| Diện tích đất ngoài [10; 5 000] m² (lô nông nghiệp, 1 m²) | Loại | 17 + 8 tin |

### 5.4 Địa chỉ

* **`_v3` của Nhà Tốt = địa chỉ hành chính mới sau sáp nhập 2025** (bằng chứng: Bình Dương → TP.HCM, Long An → Tây Ninh; 12,1 % tin đổi tỉnh giữa bản cũ và bản v3). Chỉ dùng bản mới: `province`, `ward`, `street`. Alonhadat: `dia_chi` là địa chỉ mới, tách bằng cấu trúc "[số nhà], Đường X, Phường Y, Tỉnh".
* Giữ **`district_old`** (quận/huyện cũ, từ `area_name` / `dia_chi_cu`): có > 600 phường/xã mới nên khá mịn, trong khi quận cũ là mức trung gian hữu ích cho EDA. Có thể bỏ nếu không cần.
* **Chuẩn hóa chữ để hai nguồn khớp nhau** (xem lỗi thực tế đã gặp): ký tự `Ð` (U+00D0) ≠ `Đ` (U+0110); vị trí dấu thanh (`Hoà` ↔ `Hòa`, `Thuý` ↔ `Thúy`, nhưng giữ `Hoàng`, `Huỳnh`, `Quý`); bỏ tiền tố `TP`, `Đường`, số nhà, tiền tố hẻm; tên đường do người dùng nhập (`tô ngọc vân`, `Xa lộ hà nội `) → Title Case; chuỗi số điện thoại không phải tên đường → rỗng.

### 5.5 Giá trị phân loại (giữ tiếng Việt)

| Cột | Alonhadat (gốc) | Nhà Tốt (gốc, sau giải mã) | Giá trị trong bảng hợp nhất |
|---|---|---|---|
| `property_type` | Nhà mặt tiền | Nhà mặt phố, mặt tiền (mã 1) | **Nhà mặt phố, mặt tiền** |
| | Nhà trong hẻm | Nhà ngõ, hẻm (mã 3) | **Nhà ngõ, hẻm** |
| | Biệt thự, nhà liền kề | Nhà biệt thự (2) + Nhà phố liền kề (4) | **Biệt thự, nhà liền kề** |
| `direction` | Đông Nam… | Hướng Đông Nam… | **Đông Nam**… (8 hướng) |
| `legal_status` | Sổ hồng/ Sổ đỏ; Giấy tờ hợp lệ | Đã có sổ; Đang chờ sổ; Sổ chung / công chứng vi bằng; Giấy tờ viết tay; Không có sổ | **Sổ hồng/ Sổ đỏ** (= Đã có sổ); các nhãn còn lại giữ nguyên |
| `furnishing_status` | — | Bàn giao thô < Hoàn thiện cơ bản < Nội thất đầy đủ < Nội thất cao cấp | giữ nguyên (chỉ Nhà Tốt) |

* **Căn hộ, đất, văn phòng, khách sạn, nhà trọ (64 tin Alonhadat) bị loại.** Bằng chứng (notebook 04, B1): các loại này thiếu số lầu/phòng ngủ rất cao (đất: 65–100 %, văn phòng 22 %, căn hộ 18 %) so với nhà phố (5 %) — chúng không có cùng bộ thuộc tính và cơ chế định giá với nhà ở.
* `legal_level` (0–3: Không sổ < Sổ chung/viết tay < Đang chờ sổ/Giấy tờ hợp lệ < Sổ hồng/đỏ) chỉ là cột *dẫn xuất tiện so sánh*; giá trị gốc nằm ở `legal_status`.

### 5.6 Ô trống và ô tích: rỗng không có nghĩa là 0

Đây là quyết định có kiểm chứng bằng dữ liệu (notebook 04, mục C).

| Kiểm chứng | Kết quả |
|---|---|
| Alonhadat: % mô tả nhắc tiện ích, theo ô đã tích / không tích | Gara/chỗ để xe: **24 %** vs **18 %**; bếp: 21 % vs 16 %; sân thượng: 16 % vs **7 %** |
| Pháp lý rỗng: % mô tả vẫn nhắc "sổ hồng/đỏ" | Alonhadat **26 %** (so với 42 % ở nhóm có sổ); Nhà Tốt **32 %** (so với 51 %) |
| Nhà Tốt: tin nhắc "hẻm xe hơi" mà chưa tích ô | 2 025 / 5 443 tin (37 %) |

**Kết luận:** ô không tích/không khai báo là *chưa rõ*, không phải *xác định không có*. **Hành động:** `check` → **1**, `---` → **rỗng** (không phải 0) cho `has_*` (Alonhadat) và các ô đặc điểm của Nhà Tốt (`alley_car_accessible`, …); `legal_status` rỗng giữ rỗng. Khi mô hình hóa mới quyết định điền "Unknown"/thêm cột chỉ báo thiếu. *(Phiên bản đầu của nhóm đã gán 0; đã sửa sau khi kiểm chứng.)*

### 5.7 Thông tin cá nhân

Số điện thoại trong tiêu đề/mô tả (20 tin Alonhadat, 603 tin Nhà Tốt) thay bằng `[PHONE]`; bỏ `street_number` Nhà Tốt.

### 5.8 Nhật ký số dòng bị loại

| Bước | Alonhadat | Nhà Tốt |
|---|---:|---:|
| Giữ loại nhà ở (bỏ căn hộ, đất, văn phòng…) | −64 | – |
| Tin cho thuê / sang nhượng | −2 | – |
| `is_price_not_valid` | – | −205 |
| Thiếu diện tích | – | −182 |
| Trùng trong nguồn (giá + diện tích + phường + mô tả) | −17 | −67 |
| Không có giá ("Thỏa thuận") | −2 | – |
| Giá < 100 triệu | −1 | −4 |
| Diện tích ∉ [10; 5 000] m² | −17 | −8 |
| Giá/m² ∉ [1 triệu; 2 tỷ] | 0 | −13 |
| **Sau làm sạch** | **2 046** (95,2 %) | **21 194** (97,8 %) |

---

## 6. Chuẩn hóa dữ liệu riêng của từng nguồn

### 6.1 Alonhadat
Xử lý ký hiệu thay thế `---`/`_`; parse giá/diện tích/kích thước; tách địa chỉ thành đường–phường–tỉnh; chuyển ô `check`; chuẩn hóa hướng và pháp lý; ngày `dd/mm/yyyy` → ngày. (Notebook `01_clean_alonhadat.ipynb`.)

### 6.2 Nhà Tốt: giải mã bằng chính dữ liệu
`feature_params` chứa nhãn chữ của các mã số. Thay vì gõ tay bảng mã, nhóm **xây bảng giải mã từ dữ liệu** và kiểm tra tính đơn trị (mỗi mã ↔ đúng một nhãn, độ thuần 100 %), tránh sai sót. Trường `pty_characteristics` là danh sách mã (đa nhãn) → tách thành 8 cột 0/1/rỗng (hẻm xe hơi, nở hậu, tóp hậu, dính quy hoạch, chưa hoàn công, nhà nát, đất chưa chuyển thổ, khác). `list_time` (epoch ms) → ngày giờ Việt Nam. (Notebook `02_clean_nhatot.ipynb`.)

---

## 7. Trích xuất thông tin từ mô tả ("gần khu vực nào?")

Mô tả chứa thông tin vị trí tương đối và tình trạng nhà mà các cột cấu trúc không có.

**Phương pháp** (regex, không cần API ngoài), thực hiện **giống hệt cho cả hai nguồn**:

1. Chuẩn hóa văn bản (NFC, thống nhất dấu thanh, chữ thường) và **cắt mô tả tại cụm "một số căn tương tự…"** vì phần sau là thông tin căn khác.
2. **Khai phá cụm "gần/sát/cạnh/đối diện + X"** để xem người bán hay nhắc gì (chợ, trường học, công viên, biển Mỹ Khê, AEON Mall, Phú Mỹ Hưng, sân bay…) → chọn nhóm từ khóa dựa trên dữ liệu thật.
3. Tạo cờ vị trí `txt_near_*`, cờ thuộc tính `txt_*`, số `rental_income_vnd_month` (thu nhập cho thuê/tháng nêu trong mô tả; 345 tin Alonhadat, 1 905 tin Nhà Tốt).
4. **Điền khuyết có kiểm chứng** các trường hay bị bỏ trống (ngang × dài, số phòng ngủ, số WC, độ rộng đường): chỉ điền khi cột gốc rỗng; ngang × dài phải ≈ diện tích đất (0,6–1,6 lần); mọi ô điền được ghi vào `filled_from_text`.

**Chọn cờ bằng đo lường, không phải bằng cảm tính.** Ban đầu có 32 cờ ứng viên. Mô hình tuyến tính log(giá/m²) theo *tỉnh + loại nhà + log(diện tích) + nguồn* có R² = **0,448**; thêm 32 cờ → **0,561**. Với từng cờ, nhóm tính độ lệch của *phần dư* giữa tin có cờ và không có cờ (t-stat) và **loại 9 cờ |t| < 4** (gần bệnh viện, gần sân bay/bến xe/ga, gara, nhà mới, sân vườn, sổ hồng, chính chủ, nhà cũ, quy hoạch). 23 cờ giữ lại cho R² = 0,560 (không mất tín hiệu). Bảng đo ở notebook 03, mục 7.3.

| Nhóm | Cờ giữ lại (23) |
|---|---|
| Vị trí (8) | gần chợ, siêu thị/TTTM, trường, công viên/hồ, sông/biển, quốc lộ/đại lộ, trung tâm, khu công nghiệp |
| Thuộc tính (15) | hẻm xe hơi, căn góc, nội thất, thang máy, hồ bơi, sân thượng, kinh doanh, đang cho thuê, CHDV/nhà trọ, hoàn công, bán gấp, thương lượng, nở hậu, hẻm thông, hỗ trợ vay ngân hàng |

**Giới hạn cần nêu khi báo cáo**
* Cờ chỉ nói "có nhắc", **không đo khoảng cách thật**; regex còn nhiễu nhỏ (vd. "ngay trung tâm Nguyễn Đình Chiểu" là tên đường).
* Một số cờ (sân thượng, thang máy) có thể đang đo "nhà to / nhiều tầng" chứ không phải nguyên nhân trực tiếp trên giá → cần đối chiếu ở EDA.
* Mô tả Nhà Tốt và ô cấu trúc chỉ **giao nhau một phần** (≈ 63 % tin nhắc "hẻm xe hơi" có tích ô) → giữ cả hai nhóm cột.
* **Hướng nâng cấp:** geocoding địa chỉ → tọa độ → khoảng cách tới trung tâm/POI (OSM/Google API); chưa thực hiện vì cần dịch vụ ngoài.

---

## 8. Hợp nhất hai nguồn (data integration)

### 8.1 Hợp nhất lược đồ
49 cột chung giữa hai bảng clean; cột chỉ có ở một nguồn **để rỗng** ở nguồn kia (theo yêu cầu):

* Chỉ Nhà Tốt: `usable_area_m2`, `furnishing_status`, 8 ô đặc điểm (`alley_car_accessible`, `shape_wide_back`, …).
* Chỉ Alonhadat: `has_dining_room`, `has_kitchen`, `has_rooftop`, `has_parking`.

Thêm khóa duy nhất `listing_uid = source_listing_id` (id hai site có thể trùng số).

### 8.2 Hòa giải cách biểu diễn cùng một thực thể

* **Loại đơn vị hành chính:** Alonhadat gọi mọi đơn vị là "Phường" (vd. *Phường Củ Chi*), Nhà Tốt phân biệt *Xã/Phường/Đặc khu* (*Xã Củ Chi*). Loại đơn vị mang thông tin đô thị ↔ nông thôn (liên quan trực tiếp tới giá đất). Nhóm tách `ward_type`, **tra loại đơn vị từ Nhà Tốt** (nguồn có phân loại chính thức) cho 98,9 % tin Alonhadat, đổi 34 tin (vd. Phường → Xã).
* **Chính tả:** `Quy Nhơn`/`Qui Nhơn`.

### 8.3 Loại trùng chéo nguồn
Hai tin là cùng một căn khi trùng đồng thời *tỉnh + phường + đường + giá + diện tích đất* (5 trường, chỉ xét tin có tên đường). **101 cặp** → giữ bản Nhà Tốt (nhiều thuộc tính cấu trúc hơn), bỏ bản Alonhadat.

### 8.4 Nhóm "có thể cùng một căn" (`house_group_id`)
Sau khi loại trùng, vẫn còn các tin cùng đường + diện tích (đăng lại, giá khác). Nhóm không xóa mà gắn **`house_group_id`** (tỉnh + phường + đường + diện tích đất): **19 016 nhóm; 2 409 nhóm có ≥ 2 tin (6 532 tin); nhóm lớn nhất 21 tin**.
Đơn vị phân tích của bảng là *một tin đăng*, không phải một căn nhà. Nếu chia train/test ngẫu nhiên theo từng tin, một căn nằm ở cả hai tập sẽ làm điểm đánh giá **cao ảo** → khi mô hình hóa dùng `GroupKFold`/`GroupShuffleSplit` với `groups = house_group_id`.

### 8.5 Ngoại lai thống kê → cờ
`outlier_price_per_m2` (log₁₀ giá/m² ngoài Q1−3·IQR … Q3+3·IQR, **tính riêng theo tỉnh**, tỉnh < 200 tin gộp nhóm "Other": **118 tin**) và `outlier_land_area` (**71 tin**). Không xóa.

---

## 9. Kiểm tra chất lượng sau hợp nhất (EDA phục vụ làm sạch)

### 9.1 Ô trống là thiếu thật hay không áp dụng? (tỷ lệ thiếu theo nguồn × loại nhà)

![Tỷ lệ thiếu theo nguồn, loại nhà và trường](figures/fig_missing_heatmap.png)

| Phát hiện | Diễn giải | Hành động |
|---|---|---|
| `usable_area_m2`, `furnishing_status`: 100 % rỗng ở Alonhadat | **Nguồn không có trường** (không phải lỗi) | Để rỗng đúng thiết kế |
| `direction` thiếu 70–83 % ở **cả hai** nguồn | Người đăng thường bỏ qua | Không dùng làm đặc trưng chính nếu chưa xử lý riêng |
| Pháp lý thiếu: Alonhadat nhà mặt phố 26 % vs nhà ngõ 11 %; Nhà Tốt 26–34 % | **Khác nhau theo loại tin** → không phải ngẫu nhiên hoàn toàn | Giữ rỗng; khi mô hình hóa thêm cột chỉ báo thiếu |
| Số tầng thiếu 5 % (Alonhadat) vs 28–30 % (Nhà Tốt); WC thiếu 71–78 % (Alonhadat, chỉ từ mô tả) vs 19–33 % (Nhà Tốt) | Hai nguồn **không so sánh trực tiếp** được các trường này | Điền từ mô tả có ghi vết; xem từng nguồn khi phân tích |

### 9.2 Giá/m² của hai nguồn có tương thích không?

![Giá/m² theo nguồn trong cùng tỉnh và loại nhà](figures/fig_ppm2_by_source.png)

| Mức so sánh | Alonhadat / Nhà Tốt (trung vị giá/m²) |
|---|---:|
| Gộp chung | **1,41×** |
| Cùng *tỉnh × loại nhà* (trung bình có trọng số) | **1,46×** (nhà mặt phố 1,4–1,9×; nhà ngõ 1,1–1,2×) |
| Cùng *phường × loại nhà* (115 ô, mỗi nguồn ≥ 5 tin) | **1,15×** (trung vị các ô 1,08×) |

Ví dụ cùng loại nhà mặt phố, trung vị giá/m²: TP.HCM 184 vs 110 triệu; Hà Nội 409 vs 230; Đà Nẵng 117 vs 84. Diện tích đất trung vị: Alonhadat 82 m², Nhà Tốt 62 m².

**Phát hiện then chốt.** Giả thuyết ban đầu "chênh lệch do Alonhadat nhiều nhà mặt tiền hơn" **bị bác bỏ** (chênh lệch vẫn 1,46× khi đã cùng loại nhà). Chênh lệch chỉ co lại khi kiểm soát đến cấp phường → phần lớn do **Alonhadat tập trung ở các phường đắt hơn**, không phải do hai site định giá khác nhau. *Hệ quả:* vị trí chi tiết (phường/đường) là biến then chốt; `source` nên được thử nhưng không phải nguyên nhân chính.

### 9.3 Hai đầu phân phối giá/m² có thật không?
Lấy mẫu 8 tin cao nhất và 8 thấp nhất (`qc/D2_ppm2_tails_sample.csv`):
* Đầu cao: nhà mặt phố Phan Chu Trinh, Nguyễn Huệ, Pasteur, Tây Hồ… 1,5–2 tỷ/m² → **thật**; giữ, gắn cờ.
* Đầu thấp: nhà vườn/đất rộng ở ngoại thành (1–1,3 triệu/m²) → thật nhưng thuộc nhóm "nhà vườn"; gắn cờ, EDA quyết định.

### 9.4 Ô trống không phải số 0
Xem mục 5.6.

### 9.5 Trùng lặp
Xem mục 8.3–8.4.

---

## 10. Bảng dữ liệu cuối cùng

`data/processed/housing_merged.csv` — **23 139 dòng × 68 cột**; từ điển đầy đủ (mô tả, kiểu, % thiếu theo nguồn): `data/processed/data_dictionary.csv`.

| Nhóm | Cột |
|---|---|
| Định danh & truy vết | `listing_uid`, `source`, `listing_id`, `url`, `posted_date`, `title`, `description`, `price_raw`, `filled_from_text`, `house_group_id` |
| **Mục tiêu** | `price_vnd` (số nguyên, VND); `price_per_m2_vnd` (dẫn xuất từ mục tiêu) |
| Số | `land_area_m2`, `usable_area_m2`*, `width_m`, `length_m`, `num_floors`, `num_bedrooms`, `num_toilets`, `road_width_m`, `rental_income_vnd_month` |
| Phân loại (tiếng Việt) | `property_type`, `direction`, `legal_status`, `legal_level` (0–3), `furnishing_status`* |
| Vị trí (địa chỉ mới) | `province`, `ward_type`, `ward`, `street`, + `district_old` (quận/huyện cũ) |
| Ô tích Alonhadat* | `has_dining_room`, `has_kitchen`, `has_rooftop`, `has_parking` (1 / rỗng) |
| Ô đặc điểm Nhà Tốt* | `alley_car_accessible`, `shape_wide_back`, `shape_narrow_back`, `planning_affected`, `no_completion_permit`, `dilapidated`, `land_not_converted`, `other_condition` (1 / rỗng) |
| Cờ từ mô tả | 23 cột `txt_*` (0/1, cả hai nguồn) |
| Cờ chất lượng | `outlier_price_per_m2`, `outlier_land_area` |

\* chỉ một nguồn có → rỗng ở nguồn còn lại.

**Kiểu dữ liệu.** Cột nguyên được ghi không có `.0` (CSV: `price_vnd = 75000000000`, `num_floors = 6`); cột thập phân dùng định dạng gọn (`52.5`, không `100.0`). Khi đọc lại bằng pandas, cột nguyên có ô rỗng sẽ thành `float64` — dùng `pd.read_csv(..., dtype_backend="numpy_nullable")` hoặc `df.convert_dtypes()` để giữ `Int64`.

**Quy mô và phân bố:** trung vị giá 5,85 tỷ; trung bình 9,3 tỷ; tối đa 630 tỷ. TP.HCM 72,4 %, Hà Nội 9,0 %, Đà Nẵng 6,7 %. Nhà Tốt 91,6 %.

---

## 11. Hạn chế và rủi ro

1. **Giá rao ≠ giá giao dịch**; có xu hướng "chào cao, thương lượng xuống" (xem `txt_negotiable`).
2. **Lệch địa lý & nguồn**: 72 % TP.HCM; Alonhadat ít, tập trung vị trí đắt. Kết quả mô hình các tỉnh nhỏ sẽ kém tin cậy.
3. **Thiếu theo cấu trúc**, không ngẫu nhiên (xem 9.1): không nên điền trung bình mù quáng.
4. **Thời gian ngắn** (≈ 2 tháng): không đánh giá được xu hướng giá theo thời gian. Lưu ý: `posted_date` của Nhà Tốt là lần *làm mới gần nhất* (19,5 % tin làm mới > 7 ngày sau lần đăng đầu); kiểm tra theo thời gian (notebook 05, Q9b) cho thấy không trôi giá và thêm biến ngày không giúp → không đưa thời gian vào mô hình (D53).
5. **Rule-based** trích xuất từ mô tả có sai số; chưa đo khoảng cách thật.
6. **Rò rỉ nhãn (leakage)** cần tránh: `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2` được tính từ/ chứa giá → **không được dùng làm đặc trưng** (danh sách đầy đủ: `so_tay_quyet_dinh.md` mục 4). `rental_income_vnd_month` lấy từ mô tả là hợp lệ nhưng thưa (≈ 10 %).
7. **Một căn nhiều tin**: bắt buộc chia theo `house_group_id`.

---

## 12. Khuyến nghị cho bước EDA và mô hình (rút ra từ các phát hiện trên)

1. **Biến mục tiêu:** dự đoán `log(price_vnd)` (skew 15 → 0,3); báo cáo sai số theo %, ví dụ median APE, và theo nhóm tỉnh/loại nhà.
2. **Chia dữ liệu:** `GroupKFold` theo `house_group_id`; kiểm tra thêm chia theo thời gian (`posted_date`) dù khoảng ngắn.
3. **Vị trí:** ưu tiên `province`, `ward`, `street`; dùng target encoding **bên trong vòng CV** để tránh rò rỉ; thử `district_old` như mức trung gian.
4. **Thiếu:** thêm cột chỉ báo thiếu cho `direction`, `legal_status`, `road_width_m`…; với ô tích dùng 1/rỗng→0 chỉ ở bước mô hình và ghi rõ.
5. **Kiểm tra `source`:** thử có/không `source`; huấn luyện riêng theo nguồn để xem chênh lệch (mục 9.2).
6. **Ngoại lai:** so sánh mô hình có/không các tin `outlier_*`; xem lại hai đầu phân phối theo từng tỉnh.
7. **EDA nên trả lời tiếp:** (a) giá/m² theo phường (kèm số tin) trong cùng loại nhà; (b) quan hệ giá – diện tích – số tầng; (c) cờ `txt_*` có còn tín hiệu sau khi kiểm soát số tầng/diện tích (đặc biệt sân thượng, thang máy); (d) hiệu ứng "đang cho thuê" lên giá.

---

## 13. Tái lập

Chạy lần lượt (Python ≥ 3.9; `pandas`, `numpy`, `matplotlib`, `scikit-learn` cho một cell kiểm tra):

| Thứ tự | Notebook | Ghi |
|---|---|---|
| 1 | `01_clean_alonhadat.ipynb` | → `alonhadat_clean.csv`, `alonhadat_cleaning_log.csv` |
| 2 | `02_clean_nhatot.ipynb` | → `nhatot_clean.csv`, `nhatot_cleaning_log.csv` |
| 3 | `03_merge.ipynb` | → `housing_merged.csv`, `data_dictionary.csv`, `merge_log.csv` |
| 4 | `04_quality_checks.ipynb` | → `data/processed/qc/*.csv`, `docs/figures/*.png` |

Mỗi notebook tự nạp lại `src/clean/*` (`importlib.reload`) để tránh kernel giữ bản module cũ. **Nếu thấy giá trị tiếng Anh hoặc `.0`, khởi động lại kernel và chạy lại theo thứ tự trên** (file trên đĩa đã là bản đúng).

---

## Phụ lục A. Nhật ký các quyết định đã thay đổi trong quá trình làm

| Quyết định | Phiên bản đầu | Sửa thành | Lý do (phát hiện) |
|---|---|---|---|
| Giá trị phân loại | Dịch sang tiếng Anh | Giữ tiếng Việt như nguồn | Yêu cầu giữ nguyên giá trị; chỉ đổi tên cột |
| Ô tích chưa tích | 0 | **Rỗng** | 7–18 % tin chưa tích vẫn nhắc tiện ích (mục 5.6) |
| Lọc tin cho thuê | Loại mọi tiêu đề có "cho thuê" mà không có "bán" (loại nhầm 10 tin bán nhà) | Chỉ loại tiêu đề **bắt đầu bằng** "cho thuê" hoặc có "sang nhượng" | Tin bán nhà có ghi "đang cho thuê 20tr/tháng" là thông tin hữu ích |
| Cờ từ mô tả | 32 cờ | **23 cờ** | 9 cờ không có tín hiệu giá (|t| < 4); R² 0,561 → 0,560 |
| Giải thích chênh lệch giá hai nguồn | "Do cơ cấu loại nhà" | "Do Alonhadat tập trung ở phường đắt hơn" | Kiểm tra: vẫn 1,46× khi cùng loại nhà; chỉ còn 1,15× khi cùng phường × loại nhà |
| Kiểu số | `float` (`6.0`) | Số nguyên (`Int64`, CSV không `.0`) cho cột nguyên | Yêu cầu; dữ liệu nguyên bản chất |
| Giữ dữ liệu gốc | Bỏ `price_string` | Giữ thành `price_raw` | Truy vết giá gốc |

## Phụ lục B. Câu hỏi có thể gặp và câu trả lời ngắn

* **Vì sao không điền các ô trống bằng 0/trung bình?** Vì ô trống ở đây là *không khai báo* (mục 5.6, 9.1), điền 0/trung bình sẽ tạo thông tin giả và làm lệch mô hình.
* **Vì sao bỏ căn hộ, đất, văn phòng?** Thuộc tính và cơ chế định giá khác (mục 5.5); mục tiêu là giá nhà.
* **Vì sao không xóa ngoại lệ giá/m²?** Ngoại lệ thống kê có thể là nhà mặt phố thật (mục 9.3); chỉ xóa lỗi rõ ràng (mục 5.2, đã kiểm tra từng ca).
* **Hai nguồn có gộp được không?** Được, sau khi hòa giải biểu diễn đơn vị hành chính và loại trùng; chênh lệch giá chủ yếu do vị trí (mục 9.2).
* **Mô hình có bị rò rỉ không?** Có nguy cơ nếu dùng `price_per_m2_vnd`/`price_raw` làm đặc trưng, hoặc chia train/test theo từng tin thay vì theo `house_group_id` (mục 11–12).
