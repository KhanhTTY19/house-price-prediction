# Sổ tay quyết định: vì sao làm cách A mà không phải cách B

> Mục đích: để bạn **nắm toàn bộ quá trình làm và trả lời được "tại sao làm vậy?"**. Mỗi quyết định có cùng một khuôn:
> **Bối cảnh (dữ liệu cho thấy gì) → Chọn (A) → Không chọn (B, C) → Vì sao → Đánh đổi/rủi ro → Bằng chứng ở đâu → Nếu bị hỏi, trả lời ngắn.**
> Tài liệu đi kèm: `report_clean_merge.md` (báo cáo tiến trình & kết quả), `data/processed/data_dictionary.csv` (từ điển cột), `data/processed/qc/*.csv` (bảng bằng chứng), `notebooks/01…04` (code chạy được).

## Mục lục
1. [Bức tranh tổng thể](#1-bức-tranh-tổng-thể)
2. [Đọc và phản biện bài nhận xét sau lab 2](#2-đọc-và-phản-biện-bài-nhận-xét-sau-lab-2)
3. [Nhật ký quyết định D01–D54](#3-nhật-ký-quyết-định)
4. [Quy tắc chống rò rỉ nhãn khi mô hình hóa](#4-quy-tắc-chống-rò-rỉ-nhãn-khi-mô-hình-hóa)
5. [Đối chiếu với bài giảng](#5-đối-chiếu-với-bài-giảng)
6. [Những chỗ nhóm làm sai lúc đầu và đã sửa](#6-những-chỗ-làm-sai-lúc-đầu-và-đã-sửa)
7. [Bộ câu hỏi bảo vệ và câu trả lời ngắn](#7-bộ-câu-hỏi-bảo-vệ-và-câu-trả-lời-ngắn)
8. [Bản đồ file](#8-bản-đồ-file)

---

## 1. Bức tranh tổng thể

```
crawl (src/collect)           →  data/raw/*.csv            (KHÔNG sửa, coi như bảng staging)
        │
        ▼
01_clean_alonhadat ┐
02_clean_nhatot    ┘  dùng chung src/clean/common.py + text_features.py
        │             → data/processed/{alonhadat,nhatot}_clean.csv  + *_cleaning_log.csv
        ▼
03_merge  (hòa giải tên đơn vị hành chính, loại trùng chéo nguồn, gắn nhóm & cờ ngoại lai)
        │             → housing_merged.csv (23 139 × 68) + data_dictionary.csv + merge_log.csv
        ▼
04_quality_checks   (EDA phục vụ làm sạch: bằng chứng cho từng quyết định)
                      → qc/*.csv  +  docs/figures/*.png
        ▼
(tiếp theo) EDA chính thức → mô hình
```

**Quan hệ giữa các bước là vòng lặp, không phải đường thẳng** (đúng sơ đồ *insight-driven DS methodology* trong slide L3: mũi tên quay ngược từ *exploration* về *cleaning/collection*). Thực tế đã xảy ra nhiều lần: kiểm chứng ở notebook 04 làm nhóm **đổi quyết định đã làm** (mục 6).

**Con số cần nhớ:** 23 822 tin thô → 23 139 tin sau hợp nhất (Alonhadat 1 945, Nhà Tốt 21 194); 68 cột; 72 % TP.HCM; 92 % Nhà Tốt; giá trung vị 5,85 tỷ; skewness giá 15 → 0,3 sau log.

---

## 2. Đọc và phản biện bài nhận xét sau lab 2

Mình đã đọc bài nhận xét, đọc lại notebook lab (`Laboratory_Session_2_Data_Preprocessing.ipynb`) và slide L3/L4. Kết luận: **bài nhận xét đúng ở phần lớn các ý, nhưng có 5 chỗ cần chỉnh khi áp dụng vào bài giá nhà**, và có 2 chỗ nó chạm đúng vào điểm yếu của chính pipeline của nhóm (nên mình ghi thẳng ra).

### 2.1 Những điểm ĐỒNG Ý (và nhóm đã làm hoặc đã đưa vào)

| Ý trong bài nhận xét | Nhóm đã làm thế nào |
|---|---|
| EDA trước để biết cần clean gì, clean xong lại EDA để trả lời câu hỏi giá | Chính là cấu trúc 01-02-03 (clean) → 04 (kiểm tra bằng EDA) → EDA chính thức. Slide L3 vẽ rõ vòng lặp này |
| Bảng kiểm tra ba cột giá – diện tích – khu vực (dtype, giá trị thật, % thiếu, vấn đề) | **Đã thêm**: notebook 04 mục A0 (`qc/A0_key_columns_audit.csv`). Đây là ý hay mà ban đầu nhóm chưa tách thành bảng riêng |
| Một dòng = một **tin đăng**, không phải một căn nhà; biến mục tiêu là **giá chào bán** | Đã gọi đúng ở mọi chỗ (`price_vnd` = giá rao bán). Có `listing_uid`; có `house_group_id` cho phần "một căn nhiều tin" |
| Quy đổi "3,5 tỷ" / "80 m²" thành số, thống nhất đơn vị | Hàm `parse_price_alonhadat`, `parse_area`; đơn vị đưa lên tên cột |
| Giá/m² dùng cho EDA, **không đưa vào X** khi dự đoán tổng giá (rò rỉ) | Đồng ý và mở rộng: mục 4 liệt kê cả những cột *khác* cũng rò rỉ |
| Thiếu/0/ngoài phạm vi: xem loại nhà, khu vực, giá/m² để phân biệt "căn đặc biệt" với "nhập sai" | Đúng cách nhóm đã làm với đuôi phân phối: lấy mẫu hai đầu, mở lại tiêu đề, **không xóa** căn mặt phố trung tâm (D20, D48) |
| Mã hóa thứ tự vs không thứ tự: không gán quận A=0, B=1, C=2 | Đúng; nhưng xem 2.2 (cardinality) |
| Z-score nhạy với KNN/Ridge, cây thì không cần; z-score không sửa phân phối lệch | Đồng ý; thêm: giá lệch (skew 15) nên log trước, rồi mới z-score nếu cần |
| Chia train/test **trước** khi học tham số tiền xử lý (median điền thiếu, danh mục mã hóa, mean/std) | Đồng ý hoàn toàn; nhóm cố ý **chưa** điền thiếu/mã hóa/chuẩn hóa ở bước clean để dành cho bước mô hình (D31, D32) |

### 2.2 Những điểm cần CHỈNH hoặc PHẢN BIỆN khi áp vào dữ liệu của nhóm

**(a) "One-hot cho quận/loại nhà nếu số nhóm vừa phải" — đúng với loại nhà, SAI với vị trí chi tiết.**
Dữ liệu có 3 loại nhà, 27 tỉnh, ≈ 600 phường/xã mới, ≈ 6 300 tên đường. One-hot `ward` cho ra > 600 cột, mỗi cột có vài chục tin, trong khi chỉ có 23 000 dòng → rất thưa, dễ overfit; one-hot `street` là bất khả thi. Lựa chọn thay thế: gộp theo phân cấp (tỉnh → `district_old` → phường), **target encoding bên trong vòng CV**, hoặc mô hình cây xử lý trực tiếp biến phân loại. Ví dụ ở mục 9.2 báo cáo: chênh lệch giá giữa hai nguồn gần như biến mất khi so *cùng phường* → vị trí chi tiết là biến quan trọng nhất, nên không thể xử lý qua loa bằng one-hot hay bỏ.

**(b) "Chuẩn hóa/ mã hóa bằng thống kê rồi áp dụng cho test" — nhưng nhóm đã có hai chỗ dùng toàn bộ dữ liệu.** Đây là phần mình tự phản biện:
1. **Chọn 23/32 cờ `txt_*`** (D41) dùng phân tích phần dư trên *toàn bộ* dữ liệu, kèm cả giá. Đây là *rò rỉ trong chọn đặc trưng* (rất nhỏ: chỉ bỏ 9 cờ nhị phân yếu, R² gần như không đổi 0,561 → 0,560), nhưng về nguyên tắc **nên chạy lại chỉ trên tập train** khi mô hình hóa, hoặc để mô hình có regularization/CV tự chọn.
2. **Cờ ngoại lai theo tỉnh** (`outlier_price_per_m2`, D48) tính ngưỡng IQR trên toàn bộ dữ liệu. Vì chỉ là *cờ* để lọc/phân tích, không đưa vào mô hình, rò rỉ không ảnh hưởng ước lượng — nhưng nếu dùng cờ để *loại dòng khỏi tập test* thì kết quả đánh giá lạc quan hơn thực tế. → Chỉ loại ngoại lai khỏi **train**, giữ test nguyên.
Các ngưỡng cứng (giá ≥ 100 triệu, giá/m² ∈ [1 triệu; 2 tỷ], diện tích ∈ [10; 5 000]) là **luật nghiệp vụ**, không học từ dữ liệu → không rò rỉ.

**(c) "Hai căn cùng diện tích và giá vẫn có thể là hai căn khác nhau" — đúng, và nhóm đã đo.**
Luật ghép trùng chéo nguồn (tỉnh + phường + đường + giá + diện tích) có thể ghép nhầm. Kiểm tra bằng các trường *không dùng trong luật*: ở 118 cặp được ghép, chiều ngang khớp 95,5 %, chiều dài 92,1 % (hai site nhập độc lập) → đa số là cùng một căn. Số tầng/phòng ngủ chỉ khớp 77 %/73 % vì hai site đếm tầng khác nhau (có tính trệt hay không). Không dùng mô tả để kiểm tra vì hai bên viết lại bằng lời khác (độ giống Jaccard trung vị chỉ ≈ 0,27). Còn ≈ 5 % có thể nhầm; chấp nhận. Chi tiết: notebook 04, mục E2.

**(d) "Giá/m² là cột rò rỉ" — còn thiếu các cột rò rỉ khác.**
Nhóm tìm thêm: `price_raw` (chuỗi giá gốc), `outlier_price_per_m2` (tính từ giá/m²), nhóm mã hóa mục tiêu theo phường nếu không làm trong CV. Xem danh sách đầy đủ ở mục 4.

**(e) Với Alonhadat/Nhà Tốt, "tách X, y" chưa đủ: còn bài toán "một căn nhiều tin".** Nếu chia ngẫu nhiên theo tin, một căn nằm ở cả train và test làm điểm đánh giá ảo. Bài nhận xét chỉ nói "chia train/test trước"; thực tế phải chia **theo nhóm** (`house_group_id`). Lab dùng bệnh nhân độc lập nên không gặp vấn đề này.

### 2.3 Nhận xét về chính lab (đối chiếu để biết nên "học" gì và "không bê nguyên" gì)

* Lab dùng `LabelEncoder` cho cột đặc trưng (`BP`, `Cholesterol`). `LabelEncoder` sắp **theo thứ tự bảng chữ cái** (lab cũng ghi chú điều này): `HIGH=0, LOW=1, NORMAL=2` — trái với thứ tự ý nghĩa LOW < NORMAL < HIGH. Với bài giá nhà áp dụng tương tự sẽ sai: `legal_status` mã hóa theo alphabet sẽ cho "Đang chờ sổ" < "Giấy tờ" < "Không có sổ" < "Sổ hồng…", vô nghĩa. Vì vậy nhóm **tự định nghĩa thứ tự** (`legal_level` 0–3) thay vì dùng `LabelEncoder` mù.
* Lab chuẩn hóa z-score trên **toàn bộ** cột (không có train/test) vì mục đích minh họa; đúng như bài nhận xét nói, bài thật phải `fit` trên train rồi `transform` test.
* Lab có dữ liệu sạch sẵn; phần thiếu/trùng chỉ là ví dụ đồ chơi. Bài giá nhà khác ở chỗ: **nhiễu nằm ở ngữ nghĩa** (ô trống không phải 0; "tỷ/m²" là typo; tin cho thuê lẫn tin bán), nên cần kiểm chứng bằng văn bản mô tả chứ không chỉ `describe()`.

---

## 3. Nhật ký quyết định

> Ký hiệu: ✅ = chọn; ❌ = không chọn. "Bằng chứng" trỏ tới file/notebook để mở kiểm tra.

### A. Thu thập và nguyên tắc chung

**D01 · Nhà Tốt: dùng API công khai của danh sách tin, không scrape HTML từng trang**
✅ Gọi `gateway.chotot.com/v1/public/ad-listing` (≤ 50 tin/lần, ≥ 3 giây giữa các lần, checkpoint sqlite). ❌ Scrape trang chi tiết; ❌ gọi endpoint chưa được phép.
*Vì sao:* API trả dữ liệu có cấu trúc (nhanh, ổn định, ít lỗi parse), đúng giới hạn tốc độ nên ít rủi ro bị chặn/ảnh hưởng máy chủ; loại sẵn trường định danh người bán. *Đánh đổi:* chỉ có các trường API cung cấp (không có tọa độ, ảnh vì cố ý loại); phân loại ở dạng mã số. *Nếu bị hỏi:* "dùng đúng nguồn công khai, tôn trọng giới hạn, và tránh dữ liệu cá nhân."

**D02 · Giữ giá trị API gốc trong file raw (mã số), giải mã ở bước clean**
✅ Raw giữ `house_type = 1…4`, `direction = 1…8`…; clean giải mã. ❌ Giải mã ngay lúc crawl.
*Vì sao:* nguyên tắc "raw bất biến, mọi biến đổi có thể tái lập và kiểm tra"; nếu giải mã sai ở lúc crawl thì không sửa lại được mà không crawl lại. *Bằng chứng:* `crawl_nhatot.py` (ghi chú đầu file), notebook 02 mục 2.2.

**D03 · Alonhadat: tách khối tóm tắt (giá, diện tích, địa chỉ) ở cuối mô tả**
✅ `split_description` trong `crawl_alonhadat.py`; thêm bản `requests` song song với bản Selenium. *Vì sao:* Alonhadat đặt các trường quan trọng này trong khối chữ cuối mô tả, không phải thẻ riêng. *Hệ quả:* giá/diện tích/địa chỉ là **chuỗi** nên bước clean phải parse (D15–D16, D34).

**D04 · Không sửa `data/raw`; mọi đầu ra ghi vào `data/processed`**
✅ Raw = bảng staging. ❌ Ghi đè raw. *Vì sao:* truy ngược; chạy lại notebook cho cùng kết quả; so sánh trước/sau.

**D05 · Notebook + module Python dùng chung (`src/clean`)**
✅ Hàm parse/chuẩn hóa nằm trong `common.py`, `text_features.py`; notebook gọi và giải thích. ❌ Viết riêng mỗi notebook một bản; ❌ chỉ có script không giải thích.
*Vì sao:* hai nguồn phải có **quy ước giống hệt nhau** (cùng cách chuẩn hóa dấu, đường, cờ); viết hai lần dễ lệch → lúc merge hai nhóm giá trị giống nhau bị tách đôi. Notebook thì trình bày được từng bước cho báo cáo. *Rủi ro đã gặp:* kernel giữ module cũ → đã thêm `importlib.reload` ở đầu notebook.

**D06 · Tên cột tiếng Anh, đơn vị trong tên cột; giá trị phân loại giữ tiếng Việt**
✅ `land_area_m2`, `price_vnd`, `width_m`; ô chỉ chứa số. Giá trị như "Nhà ngõ, hẻm". ❌ Đơn vị nằm trong ô ("80 m²"); ❌ dịch giá trị sang tiếng Anh.
*Vì sao:* ô chứa số thuần thì tính toán được; đơn vị ở tên cột thay thế được thông tin đó (yêu cầu của bạn + lab nhấn mạnh quy đổi đơn vị). Giữ tiếng Việt vì là **dữ liệu như nguồn**, người đọc báo cáo đối chiếu được trực tiếp với trang web.

**D07 · Kiểu số: nguyên → `Int64` (không `.0`), thập phân giữ `float`**
✅ `tidy_types`: cột float mà mọi giá trị đều nguyên thì đổi sang `Int64` (cho phép rỗng); CSV ghi bằng `float_format="%.10g"`. ❌ Để mọi cột là float (`6.0`); ❌ ép int (mất khả năng rỗng).
*Vì sao:* giá, số tầng, số phòng, cờ 0/1 vốn là số nguyên; `.0` là dấu hiệu của thiếu dữ liệu (pandas ép int thành float khi có NaN), không phải bản chất dữ liệu. Diện tích 52,5 m², ngang 4,5 m là thập phân thật nên giữ. *Lưu ý:* đọc lại bằng pandas, cột nguyên có ô rỗng vẫn hiện float → `convert_dtypes()`.

### B. Cột và cấu trúc

**D08 · Bỏ cột hằng số của Nhà Tốt (`category_name`, `type`, `status`, `size_unit_string`)**
✅ Bỏ. *Vì sao:* `nunique()=1` → không phân biệt được tin nào. (Đúng như nhận xét ban đầu của bạn.)

**D09 · Bỏ `is_main_street`**
✅ Bỏ. ❌ Giữ làm đặc trưng "mặt tiền". *Vì sao:* thiếu 49 % **và mâu thuẫn**: 6 933 tin "Nhà ngõ, hẻm" có `True`. Thông tin mặt tiền đã có sạch ở `house_type`. *Bằng chứng:* bảng chéo ở notebook 02 mục 3.

**D10 · Bỏ `street_number`**
✅ Bỏ. *Vì sao:* thiếu 84 %, và có ô chứa **số điện thoại** (`0372003968-0969988703`) — vừa vô ích vừa là dữ liệu cá nhân.

**D11 · Bỏ `chinh_chu` của Alonhadat**
✅ Bỏ. *Vì sao:* thực ra không rỗng hoàn toàn mà có **14/2 149** dòng `check` (0,7 %) — quá ít để có tín hiệu. Thông tin "chính chủ" nếu cần lấy từ mô tả (đã thử, cờ `txt_owner_direct` không có tín hiệu giá nên cũng bỏ, D41).

**D12 · `feature_params` (JSON): tách để kiểm chứng và làm bảng giải mã, rồi bỏ**
✅ Tách 8 cột, đối chiếu từng khóa với cột có sẵn (khớp 97–100 %), dùng nhãn chữ để xây bảng mã → nhãn. ❌ Giữ JSON; ❌ gõ tay bảng mã; ❌ coi JSON là thông tin mới.
*Vì sao:* JSON chỉ là bản đóng gói lại; xây bảng mã **từ dữ liệu** tránh gõ sai và có thể kiểm tính đơn trị (mỗi mã ↔ đúng một nhãn, độ thuần 100 %). *Bằng chứng:* notebook 02 mục 2.2.

**D13 · Giữ `price_string` thành `price_raw` (chuỗi giá gốc)**
✅ Giữ. ❌ Bỏ vì thừa. *Vì sao:* truy ngược (nguyên tắc "giữ giá trị gốc khi chuẩn hóa"); cho phép kiểm tra lại một ca lạ mà không phải mở raw. *Nhưng:* `price_raw` chứa đáp án → **không được đưa vào X** (mục 4).

**D14 · Bỏ `original_price`, `price_diff`, `orig_list_time`**
✅ Bỏ. ❌ Giữ làm "tín hiệu thương lượng". *Vì sao:* chỉ Nhà Tốt có (không so sánh được hai nguồn) và là thông tin **sau khi đăng** (giảm giá về sau) → dễ rò rỉ khi dự đoán giá chào lúc đăng. *Đánh đổi:* mất một tín hiệu có thể hữu ích để nghiên cứu "giá chào ban đầu so với hiện tại"; nếu EDA cần, có thể đọc lại từ raw.

### C. Giá (biến mục tiêu)

**D15 · "x triệu / m²" → nhân với diện tích**
✅ Giá tổng = đơn giá × diện tích đất (6 tin). ❌ Coi là giá tổng; ❌ bỏ. *Vì sao:* tiêu đề khớp (ví dụ "250tr/m, dt 320 m²" cho 80 tỷ); coi là tổng sẽ cho nhà 250 triệu cho 320 m² mặt phố.

**D16 · "x tỷ / m²" → coi là giá tổng**
✅ (1 tin: "2,3 tỷ / m²", 51 m², tiêu đề ghi "giá 2,3 tỷ"). ❌ Nhân thành 117 tỷ; ❌ bỏ. *Vì sao:* đất không bán hàng tỷ/m² ở mức đó; đối chiếu tiêu đề.

**D17 · "Thỏa thuận" → loại dòng (không điền giá)**
✅ Loại 2 tin. ❌ Điền trung bình/trung vị theo khu vực. *Vì sao:* đây là **biến mục tiêu**; điền giá đồng nghĩa tự bịa nhãn rồi để mô hình "học lại" chính phép điền của mình. Slide L3 nêu "bỏ bản ghi khi thiếu nhãn" là cách chuẩn khi thiếu nhãn.

**D18 · Giá < 100 triệu → loại**
✅ Loại 1 + 4 tin. ❌ Giữ vì "có thể thật". *Vì sao:* các tin dưới mức này mà nhóm quan sát được đều là nhập sai hoặc tiền thuê (Nhà Tốt min 2,29 triệu; "50 triệu" cho 140 m² mặt tiền biển là giá thuê/nhập sai). *Rủi ro:* có thể loại 1–2 căn thật rất rẻ — số lượng nhỏ, đã ghi log.

**D19 · Loại tin Nhà Tốt có `is_price_not_valid = True` (205 tin)**
✅ Loại. ❌ Giữ và gắn cờ. *Vì sao:* nền tảng tự đánh dấu giá không hợp lệ; đây là biến mục tiêu nên chọn **đúng tin giá đáng tin**. Nhóm xem thử 12 tin bị gắn cờ: phần lớn giá nhìn *hợp lý* (ví dụ "Ngộp 8.5 tỷ giảm về 6.8 tỷ", giá vừa đổi); tức cờ này **không hoàn toàn đồng nghĩa với giá sai**. Vẫn chọn loại vì nhãn do nền tảng đánh giá là không đáng tin, và chi phí thấp (0,9 % dữ liệu). *Đánh đổi:* có thể mất một số tin thật; nếu muốn có thể giữ lại và gắn cờ.

**D20 · Ngưỡng cứng giá/m² ∈ [1 triệu; 2 tỷ] thay vì chỉ dùng IQR**
✅ Ngưỡng cứng cho **lỗi rõ ràng**, IQR chỉ để **gắn cờ** (D48). ❌ Loại mọi điểm ngoài IQR.
*Vì sao:* đã **mở từng tin bị loại**: > 2 tỷ/m² gồm "599,999 tỷ" (thực là 59,9 tỷ), "830 tỷ" cho căn 19,5 m² ("nhà nhỏ nhắn"), "560 tỷ" nhà cấp 4 ở Huế → lỗi nhập; < 1 triệu/m² là đất vườn 1 000–3 300 m². Còn các tin 1,5–2 tỷ/m² (Phan Chu Trinh, Nguyễn Huệ, Pasteur) là **thật** → giữ. *Bằng chứng:* `qc/D3_threshold_audit.csv`, `qc/D2_ppm2_tails_sample.csv`.

**D21 · Không biến đổi giá ở bước clean; khuyến nghị dự đoán log(giá)**
✅ Giữ `price_vnd` nguyên. *Vì sao:* skewness 15 → 0,3 sau log (`fig_price_distribution.png`); đổi biến mục tiêu là quyết định của bước **mô hình** (và phải nhớ biến đổi ngược khi báo cáo sai số). Clean không nên áp biến đổi làm mất giá trị gốc.

### D. Diện tích, kích thước, số tầng/phòng

**D22 · `size` Nhà Tốt = diện tích ĐẤT; giá/m² tính trên diện tích đất cho cả hai nguồn**
✅ `land_area_m2`; `usable_area_m2` là `living_size`. ❌ Coi `size` là diện tích sử dụng (như nhãn "Diện tích sử dụng" trong JSON).
*Vì sao:* kiểm chứng bằng dữ liệu: `ngang × dài / size` có trung vị **1,00**; `living_size/size` trung vị ≈ 2 (nhà nhiều tầng). Nhãn của JSON gây nhầm. Alonhadat chỉ có diện tích đất, nên dùng đất để **so sánh được** hai nguồn.

**D23 · Thiếu diện tích đất (182 tin Nhà Tốt) → loại dòng**
✅ Loại. ❌ Điền từ ngang × dài; ❌ điền trung vị. *Vì sao:* diện tích là biến quan trọng nhất và dùng để tính giá/m²; điền từ ngang×dài tạo quan hệ giả. Chỉ 0,8 %.

**D24 · Diện tích ∈ [10; 5 000] m²**
✅ Loại ngoài khoảng (17 + 8 tin). *Vì sao:* dưới 10 m² (có tin 1 m²) là nhập sai; trên 5 000 m² là đất/nông nghiệp, không phải "nhà ở" trong cùng mô hình. Ngưỡng thô, có thể nới nếu muốn giữ biệt thự đất rộng.

**D25 · Parse kích thước chặt: chuỗi mơ hồ → rỗng**
✅ `5m`, `4,5m`, `10,m` đọc được; `4m5m`, `3,5/6m`, `17mm` → rỗng. ❌ Đoán ("4m5m" = 4,5).
*Vì sao:* thiếu còn hơn **sai**: giá trị sai sẽ làm mô hình học nhầm; mất ~6 ô không đáng kể.

**D26 · Kiểm tra chéo ngang × dài so với diện tích đất, lệch ngoài [0,5; 1,8] → rỗng cả cặp**
✅ (40 tin Alonhadat, 295 tin Nhà Tốt). ❌ Chỉ kiểm khoảng của từng chiều. *Vì sao:* mỗi giá trị riêng lẻ có thể hợp lý nhưng cặp không khớp diện tích → ít nhất một trong ba số sai; không biết số nào nên coi cặp là nhiễu. Cho phép lệch lên 1,8× vì lô méo (hình thang) có ngang×dài > diện tích.

**D27 · Số tầng ∉ [1; 20] → rỗng; phòng ngủ > 20 → rỗng; 11–20 gộp thành 11**
✅. *Vì sao:* 612 tầng, 246 tầng, 345 phòng ngủ là typo; Nhà Tốt mã hóa "nhiều hơn 10 PN" bằng 11, nên gộp Alonhadat 11–20 → 11 để **cùng quy ước**. *Lưu ý:* 11 là giá trị **bị chặn** (censored), khi mô hình hóa không nên coi là đúng 11.

**D28 · Giá trị phi lý → để rỗng (NaN), KHÔNG xóa dòng**
✅ Áp dụng cho số tầng, diện tích sàn, kích thước, độ rộng đường. ❌ Xóa cả dòng. *Vì sao:* dòng vẫn có giá, diện tích, vị trí tốt; chỉ một trường nhiễu. Xóa cả dòng mất thông tin hữu ích. *Phân biệt với D17–D24:* đó là lỗi ở **biến mục tiêu/diện tích đất** (không thể thiếu) nên mới loại dòng.

### E. Biến phân loại

**D29 · Giữ giá trị tiếng Việt, chỉ gộp từ đồng nghĩa; gộp "biệt thự" + "liền kề"**
✅ `Nhà mặt tiền` (A) = `Nhà mặt phố, mặt tiền` (N); `Nhà trong hẻm` = `Nhà ngõ, hẻm`; `Biệt thự, nhà liền kề` (A) = `Nhà biệt thự` + `Nhà phố liền kề` (N); `Hướng Đông Nam` = `Đông Nam`; `Đã có sổ` = `Sổ hồng/ Sổ đỏ`. ❌ Giữ nguyên tuyệt đối chữ từng nguồn; ❌ dịch sang tiếng Anh.
*Vì sao:* nếu giữ nguyên tuyệt đối thì cùng một ý ("nhà trong hẻm") thành hai nhóm, mọi phép `groupby` và biểu đồ bị tách đôi, mô hình học hai biến. Gộp từ đồng nghĩa là **tích hợp lược đồ** (slide L3). *Đánh đổi:* Nhà Tốt tách biệt thự và liền kề (1,7 nghìn tin) nhưng Alonhadat chỉ có 1 nhóm (10 tin) → buộc phải gộp để khớp. *Nếu bạn muốn giữ tách riêng* ở Nhà Tốt, có thể, nhưng nhóm Alonhadat sẽ thành nhóm thứ 5.

**D30 · Loại căn hộ, đất, văn phòng, khách sạn, nhà trọ (64 tin Alonhadat)**
✅ Loại. ❌ Giữ làm loại riêng; ❌ giữ hết rồi lọc ở EDA.
*Vì sao:* mục tiêu là giá **nhà ở**. Bằng chứng: các loại này thiếu số lầu/phòng ngủ rất cao (đất 65–100 %, văn phòng 22 %, căn hộ 18 % vs nhà phố 5 %) — chúng không có cùng bộ thuộc tính và cơ chế định giá (đất không có tầng). Giữ chung làm nhiễu `num_floors` và quan hệ giá–diện tích. *Bằng chứng:* `qc/B1_alonhadat_raw_missing_by_type.csv`.

**D31 · Pháp lý rỗng giữ rỗng (không 0); thêm `legal_level` thứ tự 0–3**
✅ `legal_status` nhãn tiếng Việt, rỗng = `NaN`; `legal_level`: 3 = Sổ hồng/đỏ; 2 = Giấy tờ hợp lệ/Đang chờ sổ; 1 = Sổ chung–vi bằng/Giấy viết tay; 0 = Không sổ. ❌ Rỗng = 0 (bạn từng hỏi); ❌ `LabelEncoder` (thứ tự alphabet).
*Vì sao:* rỗng nghĩa là **không khai báo**, không phải **không có sổ**. Kiểm chứng: trong tin pháp lý rỗng, 26 % (Alonhadat) và 32 % (Nhà Tốt) mô tả vẫn nhắc "sổ hồng/đỏ". Gán 0 gộp "chưa biết" với "không sổ" và kéo tín hiệu "không sổ" về phía sai. `legal_level` tự định nghĩa vì `LabelEncoder` sắp theo chữ cái (xem 2.3). Mức 2 của "Giấy tờ hợp lệ" là phỏng đoán nhỏ (20 tin). *Bằng chứng:* `qc/C2_legal_missing_vs_text.csv`.

**D32 · Ô tích: `check` → 1, không tích → rỗng (không 0)**
✅ `has_*` (Alonhadat) và 8 ô đặc điểm Nhà Tốt. ❌ 0 cho ô chưa tích (phiên bản đầu của nhóm).
*Vì sao:* 7–18 % tin **chưa tích** vẫn nhắc gara/bếp/sân thượng trong mô tả (16–24 % ở tin đã tích). Nghĩa là chưa tích ≠ không có. Nhà Tốt: 37 % tin nhắc "hẻm xe hơi" chưa tích ô. Gán 0 = khẳng định "không có" sai. *Hệ quả:* các cột này rỗng 51–100 %; ở mô hình cây (ví dụ `HistGradientBoosting`) có thể để NaN thẳng; với mô hình tuyến tính thì điền 0 *kèm cột chỉ báo thiếu*. *Bằng chứng:* `qc/C1_checkbox_vs_text.csv`.

**D33 · `pty_characteristics` (đa nhãn) → 8 cột nhị phân riêng**
✅ Một cột cho mỗi đặc điểm (hẻm xe hơi, nở hậu, …). ❌ Giữ danh sách `[2, 3]`; ❌ one-hot một cột nhiều giá trị. *Vì sao:* một tin có thể có nhiều đặc điểm cùng lúc nên không phải một biến phân loại đơn; mỗi đặc điểm là một cờ riêng.

### F. Địa chỉ

**D34 · Dùng địa chỉ MỚI (`_v3` / `dia_chi`)**
✅ `province`, `ward`, `street` theo đơn vị hành chính mới. ❌ Dùng địa chỉ cũ; ❌ dùng cả hai.
*Vì sao:* `_v3` = địa chỉ sau sáp nhập 2025 (bằng chứng: Bình Dương → TP.HCM, Long An → Tây Ninh, 12,1 % tin đổi tỉnh). Địa chỉ mới là hiện hành, và **hai nguồn đều có** (Alonhadat `dia_chi`, Nhà Tốt `_v3`) nên so sánh được; dùng cả hai gây trùng lặp thông tin. *Bằng chứng:* notebook 02 mục 2.1.

**D35 · Giữ thêm `district_old` (quận/huyện cũ)**
✅ Giữ như một cột phụ. ❌ Bỏ hoàn toàn (đúng ý ban đầu "chỉ lấy địa chỉ mới").
*Vì sao:* phường mới ≈ 600 giá trị — quá mịn cho nhiều cách mã hóa; quận cũ (≈ 250) là mức trung gian giúp gộp theo phân cấp, và chính là ý nghĩa quen thuộc của người mua nhà. Nó được *giữ có tên rõ là "cũ"* để không lẫn lộn. Bạn quyết định bỏ ở bước EDA nếu thấy không cần.

**D36 · Chuẩn hóa Unicode và vị trí dấu thanh**
✅ NFC; `Ð` (U+00D0) → `Đ` (U+0110); dấu kiểu cũ → mới (`Hoà` → `Hòa`, `Thuý` → `Thúy`), **nhưng giữ** `Hoàng`, `Huỳnh`, `Quý`. ❌ Bỏ dấu hoàn toàn; ❌ không chuẩn hóa.
*Vì sao:* nếu không, "Biên Hoà" (Alonhadat) ≠ "Biên Hòa" (Nhà Tốt) và `Ðiện Biên Phủ` ≠ `Điện Biên Phủ` → cùng một nơi thành hai giá trị, vỡ join/groupby khi merge. Quy tắc chỉ áp dụng ở **cuối từ** và sau `q` không đổi, để không phá "Hoàng", "Huỳnh", "Quý" (đã test). Bỏ dấu hoàn toàn thì mất khả năng đọc và dễ trùng giữa các tên khác nhau.

**D37 · Tên đường: bỏ tiền tố "Đường", số nhà, tiền tố hẻm/ngõ; Title Case; chuỗi toàn số → rỗng**
✅. ❌ Giữ nguyên chuỗi người dùng nhập. *Vì sao:* Nhà Tốt cho người dùng tự gõ nên có `tô ngọc vân`, `Xa lộ hà nội `, `146 an duong vuong`, `Hẻm 284 Đường Long Thuận`, và có ô chứa số điện thoại. Không chuẩn hóa thì cùng một đường thành vài chục biến thể. *Giới hạn:* không sửa được các tên đường không dấu hoặc tên viết tắt; vẫn còn nhiễu (vd. `Gh`).

**D38 · Hòa giải loại đơn vị hành chính (Phường/Xã) ở bước merge**
✅ Tách `ward_type`, **tra từ Nhà Tốt** cho Alonhadat (98,9 % tra được; đổi 34 tin). ❌ Giữ nguyên chữ từng nguồn; ❌ bỏ tiền tố.
*Vì sao:* Alonhadat gọi mọi đơn vị là "Phường" (vd. *Phường Củ Chi*), Nhà Tốt phân biệt *Xã Củ Chi*; nếu giữ nguyên thì cùng một địa điểm không khớp. Bỏ hẳn tiền tố thì mất thông tin **đô thị ↔ nông thôn**, rất liên quan giá đất. Nhà Tốt là chuẩn vì có phân loại chính thức. *Giới hạn:* 7 % tổ hợp (tỉnh, phường) của Alonhadat không có mặt ở Nhà Tốt, đành giữ chữ gốc.

### G. Trích xuất từ mô tả

**D39 · Rule-based (regex) thay vì NLP/mô hình ngôn ngữ hoặc geocoding**
✅ Regex + khai phá cụm "gần/sát/cạnh + X". ❌ Mô hình NLP tiếng Việt (PhoBERT…) hoặc LLM; ❌ geocoding địa chỉ → khoảng cách thật.
*Vì sao:* (i) **giải thích được và kiểm được** từng cờ (mở mẫu xem có đúng không, ví dụ `qc` + `prec.py`); (ii) không cần dịch vụ ngoài/key/chi phí, tái lập hoàn toàn; (iii) bài môn học đặt mục tiêu hiểu quy trình hơn là SOTA NLP. *Đánh đổi:* chỉ biết "có nhắc", không đo khoảng cách; nhiễu nhỏ ("ngay trung tâm Nguyễn Đình Chiểu" là tên đường). *Hướng nâng cấp:* geocoding (OSM/Google) → khoảng cách tới trung tâm/POI — nên làm nếu cần tăng độ chính xác, vì vị trí là biến quan trọng nhất (mục 2.2a).

**D40 · Điền khuyết từ mô tả chỉ khi cột gốc rỗng, có kiểm tra chéo và ghi vết**
✅ Ngang×dài (phải ≈ diện tích), phòng ngủ, WC, độ rộng đường; cột `filled_from_text`. ❌ Không điền; ❌ điền trung bình/trung vị; ❌ ghi đè giá trị gốc.
*Vì sao:* thông tin có thật trong văn bản (người bán viết "4x22m, 3PN") nhưng ô cấu trúc để trống; trích ra tốt hơn imputation thống kê (không "bịa"). Ràng buộc ngang×dài ≈ diện tích loại các cặp trích sai. Luôn **ghi vết** để sau này có thể bỏ/so sánh. Slide L3 liệt kê các cách xử lý thiếu (bỏ bản ghi, điền tay, hằng số toàn cục và các cách thống kê) — nhóm chọn "lấy từ nguồn thông tin khác của chính tin đó" vì đáng tin hơn các cách thống kê. *Rủi ro:* sai số của regex; `filled_from_text` cho phép đo ảnh hưởng.

**D41 · Giữ 23/32 cờ `txt_*`, chọn bằng phân tích phần dư**
✅ Hồi quy log(giá/m²) theo tỉnh + loại nhà + log(diện tích) + nguồn (R² = 0,448); thêm 32 cờ → 0,561; **loại 9 cờ |t| < 4** (gần bệnh viện, gần sân bay/bến xe/ga, gara, nhà mới, sân vườn, sổ hồng, chính chủ, nhà cũ, quy hoạch) → 23 cờ cho R² = 0,560. ❌ Giữ cả 32; ❌ chọn bằng cảm tính; ❌ chỉ giữ vài cờ "hợp lý".
*Vì sao:* bạn yêu cầu "nếu thực sự có ích cho EDA/mô hình thì để" → cần **đo**. Kết quả: 9 cờ không thêm tín hiệu (có cờ rất hiếm như hồ bơi/sân vườn; có cờ bị che bởi biến khác như "sổ hồng" – pháp lý đã có cột riêng). Bỏ chúng giảm nhiễu và số cột mà R² gần như không đổi. *Phản biện ở 2.2b:* phép chọn dùng toàn bộ dữ liệu → rò rỉ rất nhỏ, nên lặp lại trên train khi mô hình hóa. *Lưu ý diễn giải:* `txt_rooftop`, `txt_elevator` có thể là chỉ báo "nhà to nhiều tầng" hơn là nguyên nhân giá. *Bằng chứng:* notebook 03 mục 7.3; `src/clean/text_features.py` (ghi chú).

**D42 · Trích `rental_income_vnd_month`**
✅ Một cột số: thu nhập cho thuê/tháng nêu trong mô tả (345 + 1 905 tin). ❌ Chỉ cờ "đang cho thuê". *Vì sao:* giá nhà đầu tư ≈ thu nhập × hệ số hoàn vốn; số tiền cụ thể mang tín hiệu mạnh hơn cờ nhị phân. Thưa (≈ 10 %), thiếu = *không nêu*, không phải 0. Đã bỏ đơn vị `m` (mét) khỏi regex vì nhầm "5m" thành 5 triệu.

**D43 · Cắt mô tả tại cụm "một số căn tương tự…"**
✅. *Vì sao:* nhiều tin dán thêm danh sách căn khác (giá, diện tích khác); trích từ đó sẽ gán thuộc tính của căn khác cho căn này.

**D44 · Che số điện thoại trong tiêu đề/mô tả bằng `[PHONE]`**
✅ (20 + 603 tin). *Vì sao:* dữ liệu cá nhân, không có giá trị dự đoán, an toàn khi nộp báo cáo/chia sẻ.

### H. Trùng lặp và ngoại lai

**D45 · Loại trùng trong từng nguồn: cùng giá + diện tích + phường + mô tả**
✅ (17 tin Alonhadat, 67 tin Nhà Tốt). ❌ Chỉ theo mã tin (không phát hiện đăng lại); ❌ chỉ theo giá + diện tích (nhầm các căn cùng dự án).
*Vì sao:* mã tin đã duy nhất (kiểm tra ở bảng A) nhưng mô tả giống hệt xuất hiện ở nhiều mã → đăng lại. Thêm mô tả vào khóa để **không xóa nhầm** các căn khác nhau có cùng giá/diện tích (dự án liền kề).

**D46 · Loại trùng chéo nguồn: cùng tỉnh + phường + đường + giá + diện tích → giữ Nhà Tốt**
✅ (101 tin Alonhadat). ❌ Giữ cả hai; ❌ ghép bằng mô tả. *Vì sao:* hai bản của một căn sẽ bị tính hai lần và rơi vào train/test khác nhau (rò rỉ). Không dùng mô tả vì hai bên viết khác nhau (Jaccard trung vị 0,27). Khóa 5 trường là chặt; **đo độ chính xác** bằng ngang/dài (khớp 95,5 %/92,1 %) → ≈ 5 % có thể nhầm, chấp nhận. Giữ Nhà Tốt vì có nhiều thuộc tính cấu trúc hơn. *Bằng chứng:* notebook 04 mục E2.

**D47 · Gắn `house_group_id` thay vì xóa mọi tin "nghi cùng một căn"**
✅ Nhóm = tỉnh + phường + đường + diện tích đất (19 016 nhóm; 2 409 nhóm ≥ 2 tin = 6 532 tin; lớn nhất 21). ❌ Xóa; ❌ bỏ qua.
*Vì sao:* các tin này có thể là cùng căn nhưng cũng có thể là các căn thật sự khác nhau; không đủ chắc để xóa. Nhưng khi **chia train/test** phải giữ cả nhóm cùng một phía (`GroupKFold`), nếu không điểm số ảo. Đây là điểm bài nhận xét chưa nói tới.

**D48 · Ngoại lai thống kê chỉ gắn cờ; theo tỉnh, trên log, 3 × IQR**
✅ `outlier_price_per_m2` (118 tin), `outlier_land_area` (71 tin). ❌ Xóa mọi giá trị ngoài IQR; ❌ z-score; ❌ ngưỡng chung toàn quốc.
*Vì sao:* (i) phân phối lệch phải → làm trên **log** mới đối xứng; z-score trên giá thô bị kéo bởi đuôi; (ii) giá/m² TP.HCM–Hà Nội khác hẳn tỉnh nhỏ → tính **riêng theo tỉnh** (tỉnh < 200 tin gộp "Other"); (iii) k = 3 (ngoại lai cực đoan) thay vì 1,5 vì đuôi cao là nhà mặt phố thật; (iv) chỉ **gắn cờ** để EDA/mô hình quyết định giữ hay loại. *Lưu ý:* cờ này tính từ giá → **không được dùng làm đặc trưng** (mục 4).

### I. Hợp nhất

**D49 · `concat` theo tên cột (union), cột chỉ một nguồn → rỗng ở nguồn kia**
✅. ❌ Inner join/giao các cột chung (mất `usable_area`, `furnishing_status`); ❌ giữ hai bảng riêng. *Vì sao:* đúng yêu cầu "cái gì có ở file này mà file kia không có thì để rỗng"; giữ tối đa thông tin; hai bảng đã cùng schema nên `concat` đúng bản chất (hai tập tin đăng, không phải hai bảng khác thực thể cần join).

**D50 · `price_per_m2_vnd` tự tính lại, không dùng `price_million_per_m2` của Nhà Tốt**
✅ Giá / diện tích đất, làm tròn, cùng công thức cho hai nguồn. ❌ Dùng cột có sẵn. *Vì sao:* hai nguồn phải cùng định nghĩa; cột của Nhà Tốt thiếu khi thiếu diện tích và không có ở Alonhadat.

**D51 · Ngày: `posted_date` là ngày (không giờ)**
✅ Alonhadat `dd/mm/yyyy`; Nhà Tốt epoch ms → giờ Việt Nam (UTC+7) → ngày. *Vì sao:* hai nguồn chỉ có chung mức độ chi tiết là ngày; cộng 7 giờ để tin đăng gần nửa đêm không lệch sang ngày khác. *Lưu ý quan trọng (phát hiện ở notebook 05, Q9b):* với Nhà Tốt, `list_time` là lần **làm mới gần nhất**, không phải lần đăng đầu (`orig_list_time`, đã bỏ ở D14): 19,5 % tin được làm mới > 7 ngày sau lần đăng đầu. Vì vậy `posted_date` của Nhà Tốt = "ngày đăng/làm mới gần nhất". Với cửa sổ ~2 tháng, sai khác nhỏ (trung vị 1 ngày). *Có thể đổi:* giữ thêm `first_posted_date` từ `orig_list_time` nếu cần phân tích tuổi tin. *Hạn chế:* khoảng thời gian ngắn.

**D53 · KHÔNG đưa yếu tố thời gian (ngày đăng) vào mô hình lúc này**
✅ Bỏ `posted_date` khỏi đặc trưng; xử lý rủi ro thời gian bằng kiểm tra theo thời gian và huấn luyện lại định kỳ. ❌ Thêm ngày đăng / tuổi tin làm đặc trưng.
*Vì sao (đã đo, notebook 05 mục Q8–Q9b):* (i) không thấy trôi giá trong cửa sổ: Spearman(ngày đăng, phần dư giá) = 0,008; (ii) huấn luyện trên tin cũ, kiểm tra 20 % tin mới nhất (19–25/11/2026): median APE 16,5 % so với 16,2 % khi chia ngẫu nhiên theo nhóm, thiên lệch chỉ +0,45 %; **thêm biến ngày đăng không giúp** (16,6 %); (iii) mô hình cây **không ngoại suy**: ngày sau ngày huấn luyện cuối bị coi như ngày cuối → biến chỉ "học thuộc" ảnh chụp 2 tháng; (iv) ngày đăng lẫn với nguồn (Alonhadat chủ yếu tháng 11). *Đánh đổi/hạn chế:* cửa sổ test chỉ 7 ngày, dữ liệu ~2 tháng → không kết luận được xu hướng dài hạn hay mùa vụ; khi có ≥ 12 tháng nên xét chỉ số giá theo tháng (thông tin thị trường) thay vì ngày thô. *Đặc trưng thời gian cấm dùng khi định giá tin mới:* tuổi tin, cờ "đã giảm giá", `original_price`/`price_diff` (thông tin sau khi đăng).

**D54 · Tin nghi cùng một căn nhưng khác ngày/khác giá: giữ làm dòng riêng + `house_group_id`, chỉ xóa bản trùng hoàn toàn**
✅ Xóa chỉ khi trùng giá + diện tích + phường + mô tả (hoặc trùng chéo nguồn 5 trường); các tin cùng đường + diện tích nhưng khác giá/ngày giữ lại và gắn nhóm. ❌ Xóa mọi tin trong nhóm trừ tin mới nhất/cũ nhất; ❌ coi giá khác nhau là cùng một căn đổi giá.
*Vì sao (notebook 05, Q9b):* trong 1 704 nhóm có ngày đăng khác nhau và ngang/dài không mâu thuẫn (khả năng cao cùng một căn): giá giống hệt 27,6 %, tin sau đắt hơn 33,3 %, rẻ hơn 39,1 %; khi giá khác nhau, thay đổi trung vị −0,7 % nhưng P10 −26 %, P90 +44 %. Không có quy luật "tin sau rẻ hơn", và khóa nhóm lẫn cả các căn *khác nhau* cùng đường/diện tích (nhà liền kề) → không đủ chắc để xóa. *Đánh đổi:* còn các dòng gần như lặp; giải quyết ở bước chia dữ liệu theo `house_group_id`. *Điểm yếu đã nhận:* khi xóa bản trùng hoàn toàn, nhóm giữ dòng đầu **theo thứ tự file crawl**, không phải theo ngày; vì giá và mô tả giống hệt nên chỉ `posted_date` của dòng giữ lại là tùy ý; nên đổi thành giữ bản mới nhất (giá hiện hành).

### K. Dữ liệu ngoài, địa chỉ cũ/mới và thời gian (chi tiết ở `docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md`)

**D55 · Dữ liệu ngoài không trộn vào bảng huấn luyện của mô hình chính**
✅ Dùng dữ liệu ngoài để đo xu hướng thời gian riêng; mô hình chính vẫn huấn luyện trên dữ liệu tự crawl đồng nhất. ❌ Gộp tất cả thành một bảng rồi thêm biến năm. *Vì sao:* khác nguồn nên biến năm lẫn với nguồn và khu vực (chênh lệch nguồn đo được ≥ ±10 %); cây quyết định không ngoại suy theo thời gian; biến vĩ mô là hằng số trong từng cửa sổ nên không mang thông tin.

**D56 · Khóa không gian chung = tỉnh mới | quận cũ chuẩn hóa; không dùng phường xuyên thời kỳ**
✅ Khóa tỉnh mới + quận cũ (khớp 98,7–100 %). ❌ Quy hết sang địa chỉ mới; ❌ quy hết sang địa chỉ cũ; ❌ chỉ dùng tỉnh. *Vì sao:* dữ liệu tự crawl có phường mới nhưng quận cũ, dữ liệu ngoài toàn địa chỉ cũ (kể cả tin sau 07/2025, đã đo); phường cũ→mới là nhiều–nhiều và không có bảng tra chính thức trong dự án; chỉ dùng tỉnh quá thô (khu vực giải thích ≈ 70 % phương sai).

**D57 · Ánh xạ tỉnh cũ → tỉnh mới bằng bảng 63→34**
✅ Bảng theo Nghị quyết 202/2025/QH15 trong `src/external/address.py` (có kiểm tra đúng 34 tỉnh, 63 tỉnh cũ). ❌ Suy đoán theo tên. *Vì sao:* mỗi tỉnh cũ thuộc đúng một tỉnh mới nên ánh xạ chính xác.

**D58 · Gộp Quận 2, Quận 9, Thủ Đức thành một khóa "Thủ Đức"**
✅ Trong TP.HCM, các khóa 2, 9, thủ đức → thu duc. ❌ Giữ ba quận cũ. *Vì sao:* hợp nhất 01/01/2021; Nhà Tốt ghi "Thành phố Thủ Đức", nguồn cũ ghi ba quận; không gộp thì ≈ 1 700 dòng không khớp.

**D59 · Bỏ tin đăng lại, giữ lần đăng đầu**
✅ Bỏ bản trùng theo (tỉnh, quận, phường, đường, giá, diện tích, tầng, phòng ngủ) trong tinixai (−25 %), tương tự s1 và crawl_data. ❌ Giữ hết; ❌ giữ lần mới nhất. *Vì sao:* tin đăng lại làm nhà lâu bán bị tính nhiều lần; chỉ số theo giá rao đầu. Tác động đã đo: Hà Nội +13,4 % → +14,1 %, TP.HCM +6,3 % → +4,9 %.

**D60 · Chỉ số giá = hedonic dummy theo tháng, theo thành phố**
✅ log(giá/m²) trên hiệu ứng quận + log diện tích (bậc 2) + hẻm/ngõ + mặt phố + biệt thự + tháng. ❌ Trung vị giá/m² thô; ❌ repeat-sales. *Vì sao:* trung vị thô lẫn cơ cấu (TP.HCM thô −0,8 % trong khi chỉ số kiểm soát +4,9 %); không theo dõi được cùng một căn qua thời gian. *Giới hạn:* khoảng tin cậy xấp xỉ, hẹp hơn thực tế.

**D61 · Thời gian dùng như hiệu chỉnh trôi giá; không nối chỉ số giữa cửa sổ khác nguồn**
✅ Trừ xu hướng (khớp từ các tháng huấn luyện) khỏi mục tiêu rồi cộng lại. ❌ Thêm "tháng" làm đặc trưng thô; ❌ nối chỉ số hai nguồn. *Vì sao (đã đo, tinixai):* mô hình không dùng thời gian lệch −7,1 % ở Hà Nội khi giá tăng; hiệu chỉnh đưa về +0,7 %; sai số trung vị chỉ 18,45 % → 18,30 %. Bước nhảy giữa nguồn lẫn chênh lệch nguồn.

**D62 · Loại `house_data_hcm.csv` và `House_data.xlsx`**
✅ Không dùng. ❌ Dùng làm dữ liệu huấn luyện thêm. *Vì sao:* `Land_Value = Area × Land_Price/1000` đúng 99,9 % (cột dẫn xuất), `Frontage` lặp giá trị, lẫn chung cư, nghi tổng hợp; file xlsx không có ngày và chỉ TP.HCM.

**D63 · s1: chỉ giữ dòng có giá và diện tích không mơ hồ**
✅ Nhận khi danh sách thực thể có đúng một giá và một diện tích hợp lệ (40 % dòng còn lại). ❌ Điền bằng suy đoán; ❌ lấy giá trị đầu tiên. *Vì sao:* s1 chỉ có văn bản/thực thể; thà mất dòng còn hơn đoán, vì sai số giá nhân thẳng vào chỉ số.

### L. Mô hình chính thức (29/11/2026; mã `src/model/`, số liệu `data/processed/qc/model_*.csv`, kế hoạch `docs/plan_thi_nghiem_mo_hinh.md`)

Mọi số dưới đây là **median APE trên tập dev** (85 % nhóm căn), `GroupKFold(5)` theo `house_group_id`, trung bình 3 seed, trừ khi ghi khác. Tập test giữ lại chỉ chấm ở D77.

**D64 · Tách 15 % nhóm căn làm tập test giữ lại, chấm đúng một lần**
✅ `GroupShuffleSplit(test_size=0.15, random_state=2025)` → 3 466 tin test, 19 673 tin dev; cơ cấu tỉnh/loại nhà/nguồn hai bên lệch ≤ 0,8 điểm %. ❌ Dùng cả 23 139 tin cho CV như giai đoạn thăm dò. *Vì sao:* mọi lựa chọn (mô hình, tham số, đặc trưng, ngưỡng phân khúc, hiệu chuẩn khoảng) đều học trên dev; số báo cáo cuối cần một tập chưa từng nhìn. *Bằng chứng:* `model_split.csv`, `model_split_balance.csv`.

**D65 · Tinh chỉnh bằng random search lồng trong GroupKFold (12 cấu hình × 3 fold trong × 5 fold ngoài)**
✅ Chọn tham số trong fold; báo cả "nested" (tham số riêng từng fold) và "global best" (một bộ cho cả 3 seed). ❌ Grid search trên toàn bộ dev rồi báo cùng số đó. *Vì sao:* nested ≈ global best (XGBoost 15,73 % so với 15,70 %) → việc chọn tham số không lạc quan hoá kết quả. Tinh chỉnh giúp 0,4–0,6 điểm so với tham số đặt tay của giai đoạn thăm dò (XGBoost 16,32 → 15,70; HGB 16,38 → 15,97; CatBoost 16,57 → 15,92). *Bằng chứng:* `model_compare_results.csv`, `model_compare_inner_scores.csv`.

**D66 · So 5 GBM + Ridge + mốc; XGBoost là mô hình tinh chỉnh chính, CatBoost + TE ngang nhau**
Kết quả: XGBoost 15,70 % · CatBoost + TE 15,71 % · CatBoost (biến phân loại gốc) 15,92 % · HistGradientBoosting 15,97 % · LightGBM 16,21 % · Ridge 19,48 % · mốc trung vị giá/m² quận × diện tích 26,87 %. Bốn GBM lệch nhau < 0,6 điểm → **thư viện không quan trọng bằng đặc trưng**; giữ cả bốn để ensemble (D74). Kiểm tra tỉnh táo trên XGBoost: xáo trộn nhãn R² = −0,08; chia ngẫu nhiên từng tin 15,47 % so với chia theo nhóm 15,68 % (lệch 0,2 điểm, không rò rỉ qua tin đăng lại).

**D67 · Giữ 23 cờ `txt_*` cố định; không chọn lại trong fold**
✅ Dùng cả 23 cờ. ❌ Chọn lại theo |t| ≥ 4 trong fold train (A3). *Vì sao:* chọn trong fold **tệ hơn 0,15 điểm** (15,85 % so với 15,70 %) vì bỏ mất cờ tín hiệu yếu nhưng có ích cho cây; rò rỉ do chọn cờ trên toàn bộ dữ liệu (lo ngại ở D41) đo được là ≤ 0,15 điểm → ghi nhận, chấp nhận.

**D68 · Mã hoá vị trí giữ 3 cấp tỉnh → quận cũ → phường; không thêm phường × loại nhà, không mã hoá đường**
C1a thêm phường × loại nhà 15,75 %; C1c thêm quận × loại nhà 15,73 % (≈ 15,70 %); C1b bỏ phường 16,50 % (tệ rõ). Mã hoá đường (làm mượt m = 10 hoặc 30, trong phường hoặc trong quận) chỉ +0,01–0,02 điểm → không đáng thêm 1–2 cột.

**D69 · Không dùng trọng số mẫu để sửa hai đầu giá**
✅ Báo cáo thiên lệch hai đầu như hạn chế. ❌ Trọng số `1 + α·|log giá − trung vị|`. *Vì sao (B1):* α = 0,5 / 1 / 2 làm medAPE tệ đi 0,2 / 0,5 / 0,6 điểm mà thiên lệch D1 chỉ giảm 19,2 → 16,6 %, D10 từ −15,7 → −14,5 %. Co về trung bình ở hai đầu là do nhiễu nhãn (nhà rất rẻ/rất đắt ít và giá rao tuỳ ý), không phải do mô hình thiếu động lực. *Bằng chứng:* `model_weights_sweep.csv`.

**D70 · Loss quantile 0,5 không thay loss bình phương; khoảng dự đoán 80 % = q10/q90 + hiệu chuẩn conformal (CQR)**
q = 0,5 cho 15,8 % so với 15,7 % (không hơn). Khoảng q10/q90 thô chỉ phủ **68,7 %**; CQR (điểm số `max(lo − y, y − hi)` trên OOF trong fold train, phân vị 0,8) đưa lên **80,7 %** nhưng khoảng rộng (độ rộng tương đối trung vị ≈ 100 % giá) và theo thập phân vị vẫn thiếu ở D1 (61 %) và D10 (60 %) → ở tập test dùng thêm CQR **theo bin giá dự đoán** (5 bin). *Bằng chứng:* `model_intervals.csv`, `model_intervals_coverage.csv`.

**D71 · Phân khúc giá: ngưỡng cố định 3 tỷ và 10 tỷ, suy từ giá dự đoán; không cần classifier riêng**
✅ Ngưỡng 3 / 10 tỷ (thấp 20 % · trung bình 59 % · cao 22 %). ❌ Tam phân vị như progress report. *Vì sao:* (i) tam phân vị phụ thuộc cơ cấu mẫu (72 % TP.HCM): áp vào Hà Nội 67 % tin là "cao", Tây Ninh 85 % là "thấp"; (ii) log giá chỉ có một đỉnh, GMM 3 cụm cho tâm 2,1 / 5,9 / 15,2 tỷ (tỷ trọng 20/58/22) → ranh giới tự nhiên gần 3 và 10 tỷ; (iii) số tròn có nghĩa với người mua. Kết quả (A2): suy từ giá dự đoán **accuracy 85,5 %, macro-F1 0,84**, nhầm thấp↔cao 0,1 %; classifier HGB trực tiếp 85,7 % (≈) → không cần mô hình thứ hai. Tam phân vị (tính trong fold) 81,0 %. Phân khúc tương đối theo quận (giá/m² so với tam phân vị quận) 63,7 %: khó hơn, chỉ báo cáo tham khảo. *Bằng chứng:* `model_segments.csv`, `model_segments_confusion.csv`.

**D72 · Đưa mô tả vào bằng TF-IDF + Ridge dự đoán phần dư (OOF trong fold) + SVD 20 chiều, có che giá**
✅ `src/model/text_model.py`: che mọi cụm tiền (`5,2 tỷ`, `950 triệu`, `9tr5`, `3.500.000.000 đ`, "giá: …") bằng `[MONEY]`, TF-IDF 1–2-gram (min_df 5, 30 000 từ) học trên fold train, Ridge dự đoán `log(giá/m²) − TE phường`, dự đoán OOF làm 1 đặc trưng `txt_ridge` + 20 thành phần SVD. ❌ Đưa TF-IDF thô vào cây (quá thưa) hoặc không che giá. *Kết quả:* **15,70 → 15,22 %** (+0,47 điểm), bước đơn lẻ hiệu quả nhất của giai đoạn 4. *Kiểm tra rò rỉ:* 25 từ trọng số lớn nhất là "nhà mặt", "tầng", "lầu", "sân thượng", "hầm", "thang máy", "khách sạn", "vinhomes", "góc" (+) và "nhà vườn", "đất", "trọ", "nhà cấp", "vi bằng", "sổ chung", "xã" (−): toàn mô tả vật lý/pháp lý, không có token tiền. *Bằng chứng:* `model_improve_results.csv`, `model_improve_text_terms.json`.

**D73 · Không đổi biến mục tiêu sang log(giá/m²)**
Dự đoán log(giá/m²) rồi cộng log diện tích cho 15,73 % so với 15,70 %: không khác. Giữ log(giá) cho dễ giải thích.

**D74 · Mô hình cuối = trung bình log-giá của 4 GBM (XGBoost tinh chỉnh lại trên đặc trưng có văn bản, CatBoost + TE, HGB, CatBoost gốc) × 3 seed**
Trên dev: XGBoost đơn sau tinh chỉnh lại 15,02 % → trung bình 2 mô hình 14,83 % → 4 mô hình **14,76 %** (mỗi seed) và **14,48 %** khi lấy trung bình cả 12 lần fit; thêm LightGBM thành 5 không giúp (14,81 %). So với 16,25 % của giai đoạn thăm dò và 26,9 % của mốc. *Vì sao ensemble:* các GBM sai ở những tin khác nhau; trung bình giảm phương sai mà không thêm giả định. *Đánh đổi:* 12 mô hình thay vì 1, thời gian dự đoán vẫn < 1 giây/tin. *Bằng chứng:* `model_improve_final.json`, `model_improve_results.csv`.

**D75 · Không làm mô hình riêng cho TP.HCM; không tăng làm mượt TE cho vùng ít dữ liệu**
Mô hình chỉ TP.HCM 14,36 % = mô hình chung chấm trên TP.HCM 14,36 %. Làm mượt m = 30 / 100 tệ hơn ở mọi vùng (Hà Nội 19,3 → 19,6 / 19,9 %). Kết luận: Hà Nội và tỉnh nhỏ sai nhiều hơn vì **thiếu dữ liệu**, không phải thiếu mô hình.

**D76 · Hiệu chỉnh trôi giá là bước hậu xử lý tuỳ chọn, không phải đặc trưng**
`src/model/drift.py::adjust_for_month` cộng `k tháng × slope thành phố` (Hà Nội 0,0157, TP.HCM 0,0042 log/tháng từ chỉ số tinixai) vào log dự đoán; ví dụ căn 5,85 tỷ dùng vào 03/2027: Hà Nội +6,5 %, TP.HCM +1,7 %. Là ngoại suy, ghi rõ khi dùng (D61).

**D77 · Số báo cáo cuối lấy từ tập test giữ lại (3 466 tin, chấm một lần, 5 seed)**
Ensemble D74 trên test: **median APE 14,08 %**, đúng ±20 % **65,1 %**, đúng ±10 % 38,1 %, R² (log) **0,898**, thiên lệch trung vị +0,4 %. Từng mô hình đơn (trung bình 5 seed): XGBoost 14,03 %, CatBoost 14,02 %, CatBoost + TE 14,06 %, HGB 14,67 % → trên test, ensemble không thắng mô hình đơn tốt nhất về medAPE (lệch 0,05 điểm, trong nhiễu) nhưng tốt hơn ở đúng ±20 % (65,1 so với 64,4–64,7 %), R² (0,898 so với 0,894–0,895) và RMSE log; giữ ensemble vì ổn định hơn giữa các seed và tập. Thiên lệch theo thập phân vị trên test nhỏ hơn trên dev: D1 +11 %, D10 −11 % (dev +19 / −16 %). Phân khúc 3/10 tỷ: accuracy **87,9 %**, macro-F1 0,863, không có tin nào nhầm thấp↔cao ngoài 1 tin. Khoảng 80 %: thô 70,2 % → CQR **81,7 %** (độ rộng tương đối trung vị 86 %), CQR theo bin 81,6 %, theo thập phân vị D1 74 % và D10 71 % vẫn thiếu. *Đọc:* test tốt hơn dev khoảng 0,4–0,6 điểm, có thể do fit trên nhiều dữ liệu hơn (toàn bộ dev) và trung bình 5 seed; khoảng cách so với mốc quận × diện tích (26,9 %) và giai đoạn thăm dò (16,25 %) là rõ ràng. *Bằng chứng:* `model_holdout_results.csv`, `model_holdout_breakdown.csv`, `model_holdout_segments.csv`, `model_holdout_interval_by_decile.csv`, `model_holdout_predictions.csv`.

### J. Kiểm chứng

**D52 · Notebook 04 riêng cho "EDA phục vụ làm sạch"**
✅ Gom bảng/biểu đồ bằng chứng (A0, A, B, C, D, E) ra một notebook. ❌ Rải rác trong từng notebook clean; ❌ chỉ viết kết luận không có số. *Vì sao:* người đọc kiểm lại được từng quyết định; theo vòng lặp của sơ đồ phương pháp; bảng lưu CSV để trích vào báo cáo.

---

### L2. Vòng 2 — nguồn thông tin mới (29/11/2026; mã `src/model/{ext_prior,ext_model,geocode,osm_streets,geo_from_external,embed_text,extra,run_round2}.py`; kế hoạch mục 11 của `docs/plan_thi_nghiem_mo_hinh.md`)

Mọi số dưới đây là **median APE trên dev**, cùng `GroupKFold(5)` theo `house_group_id` × 3 seed như mục L; mô hình đo là XGBoost đã tinh chỉnh ở D74 trên bộ đặc trưng cuối giai đoạn 4 (tham chiếu **14,87 %**, tái lập đúng bằng code vòng 2). Tập test chỉ chấm lại một lần ở D85.

**D78 · Vòng 2 chỉ thêm nguồn thông tin, không đổi cách đánh giá; nới mục 10 của kế hoạch (dữ liệu ngoài, tọa độ) nhưng chỉ ở phía đầu vào**
✅ Dữ liệu ngoài và tọa độ làm *đặc trưng* cho cả dev và test; test 3 466 tin giữ nguyên để so được với 14,1 %. ❌ Trộn dữ liệu ngoài vào test; ❌ đổi cách chia.
*Vì sao:* sàn nhiễu của giá rao đo trực tiếp từ 2 409 căn đăng ≥ 2 lần: đoán mỗi tin bằng trung vị các tin *còn lại của chính căn đó* cho medAPE **5,9 %** (tính cả 22,6 % bản sao cùng giá) và **11,1 %** khi bỏ bản sao, đúng ±20 % 65,3 % — bằng mô hình (65,1 %). Khóa nhóm là đường + diện tích nên 11,1 % là cận trên của nhiễu. Mô hình 14,1 % đã gần sàn; dư địa còn lại nằm ở **thông tin mô hình chưa thấy**, không ở thuật toán (mọi thử nghiệm thuật toán vòng 1 đều < 0,5 điểm). *Bằng chứng:* tính trong hội thoại 29/11 trên `housing_merged.csv`; giá/m² trong cùng đường + loại nhà vẫn lệch 1,28 lần (P75/P25), đoán bằng trung vị đường sai 14,4 %.

**D79 · Dữ liệu ngoài (tinixai, 1,22 triệu tin nhà 06/2025–03/2026) vào mô hình dưới dạng bảng tra theo đường và một mô hình chuyển giao, không gộp dòng vào train**
✅ `ext_prior.py`: khóa tỉnh mới | quận cũ | tên đường (chuẩn hóa như D37); trung vị, tứ phân vị, số tin của log(giá/m²) đã dịch về 03/2026 theo slope D76, theo đường và theo quận, thêm theo vị trí mặt phố/hẻm từ tiêu đề, trung vị diện tích/tầng/mặt tiền/đường của con đường; `ext_model.py`: LightGBM huấn luyện trên 1,22 triệu tin ngoài (diện tích, tầng, phòng, mặt tiền, đường, mã hóa đường/quận học trên chính dữ liệu ngoài) rồi dự đoán tin của mình → `ext_model_z`. ❌ Gộp 1,2 triệu dòng vào train: lệch 8–17 tháng (Hà Nội +1,5 %/tháng), thiếu mô tả, cờ văn bản, phường mới, nguồn sàn, và gấp 53 lần dữ liệu của mình nên sẽ lấn át (khác Alonhadat: cùng cửa sổ, cùng lược đồ sau hòa giải, chỉ 8 %). ❌ Khớp theo phường: tinixai dùng phường cũ, mình dùng phường mới, không có bảng chuyển (D55).
*Số đo:* phủ 99,6 % tin ở cấp quận, 74 % ở cấp đường (trung vị 413 tin ngoài mỗi đường, so với < 3 tin của mình); corr với log(giá/m²) của mình: trung vị quận 0,819, đường 0,831, đường làm mượt 0,840, **mô hình chuyển giao 0,900** (tự nó đoán tin của mình sai 18,7 % dù chưa thấy tin nào). Trên mô hình: 5 cột gọn **+0,43**, đủ cột **+0,59**, đủ cột + mô hình chuyển giao **+0,83** (14,87 → 14,04 %). *Không rò rỉ:* bảng và mô hình chỉ đọc giá của tin ngoài. *Lưu ý:* giấy phép bộ ngoài chưa kiểm tra, chỉ dùng học tập (đã ghi README).

**D80 · Tọa độ = tâm đường, ba nguồn theo thứ tự ưu tiên, fallback tâm phường; không geocode số nhà**
✅ (1) Nominatim/OSM công khai cho 655 phường mới (649 có tọa độ) và các tổ hợp phường–đường nhiều tin nhất (≈ 300, 95 % trúng cấp đường); (2) OSM Vietnam offline (Geofabrik .pbf, 249 nghìn đoạn đường có tên): khớp tên đường chuẩn hóa trong bán kính 4 km quanh tâm phường (12 km = kém chắc) → 5 354 / 7 097 tổ hợp; (3) tâm đường từ 17 nghìn tin TP.HCM có lat/lng của bộ `QuangHoDev`; còn lại tâm phường. Kết quả: 99,9 % tin có tọa độ, 84 % ở cấp đường, 13 % tâm phường. Đặc trưng: lat, lon, hai trục xoay 45°, khoảng cách tới trung tâm thành phố, mức tin cậy tọa độ, trung vị log(giá/m²) của 10 và 30 tin **train** gần nhất (OOF trong train, D47) và của 10/30 tin **ngoài** gần nhất (12,7 nghìn tin TP.HCM 11–12/2025, chỉ khi cách < 3 km). ❌ Nominatim cho toàn bộ 7 097 tổ hợp: ~5 s/truy vấn ở giới hạn 1 yêu cầu/giây → 10+ giờ; ❌ số nhà: dữ liệu không có và là thông tin riêng tư.
*Vì sao đáng thử:* mã hóa phường là bậc thang (hai nhà cách 200 m khác phường = hai thế giới); mã hóa đường (D68) thất bại vì 4 394 đường quá thưa; tọa độ cho đường ít tin mượn giá hàng xóm. *Số đo:* tọa độ + khoảng cách **+0,55**; + k láng giềng **+0,60**; + láng giềng ngoài **+0,63** (14,87 → 14,24 %). OSM không có 1 418 tên đường của mình (viết tắt, hẻm có tên riêng).

**D81 · Embedding tiền huấn luyện (PhoBERT-base-v2, multilingual-e5-base) không thay được TF-IDF → loại**
Ridge OOF trên phần dư vị trí + 16 thành phần PCA: PhoBERT **−0,03**, PhoBERT không PCA −0,01, e5 −0,03 điểm so với tham chiếu đã có TF-IDF. TF-IDF có che giá đã lấy hết tín hiệu mô tả; embedding còn nặng hơn cho demo (540 MB, cần GPU để tính hàng loạt). Tính trên GPU rack (torch 2.4.1 + cu121 vì driver 535; transformers 4.46).

**D82 · Trọng số chống tin đăng lại (1/n, 1/√n theo số tin của căn trong train) → loại**
−0,17 và −0,08 điểm. GroupKFold đã chặn rò rỉ (D47); trọng số chỉ làm giảm lượng dữ liệu hữu hiệu. Tin đăng lại khác giá tiếp tục giữ làm dòng riêng (D54).

**D83 · Gộp giá ngoài + tọa độ, rồi tinh chỉnh lại: 13,87 % → 13,76 %**
Gộp D79 + D80: **13,87 %** (+1,00 so với tham chiếu). Ablation: bỏ giá ngoài 14,23 % (giá ngoài còn đáng 0,36 khi đã có tọa độ), bỏ tọa độ 14,03 % (tọa độ còn đáng 0,16 khi đã có giá ngoài) → hai nguồn trùng một phần, giữ cả hai. Random search 12 cấu hình `xgb_wide` (inner GroupKFold(3)): tốt nhất 2 500 cây, lr 0,02, depth 10, colsample 0,5, min_child 10, λ 3 → trên fold ngoài **13,76 %** so với 13,87 % tham số cũ → giữ. Không grid search: 8 siêu tham số × 3–5 mức là hàng chục nghìn cấu hình, random search cùng ngân sách phủ tốt hơn (Bergstra & Bengio 2012); lưới rộng 30 cấu hình ở D74 chỉ hơn lưới 12 cấu hình 0,15 điểm.

**D84 · Ensemble vòng 2 = trung bình log giá của XGBoost + CatBoost + TE + CatBoost gốc (3 mô hình), không stacking**
Từng mô hình trên bộ đặc trưng gộp: XGBoost 13,76 %, CatBoost gốc 13,92 %, CatBoost + TE 14,05 %, HGB 14,25 %, LightGBM 14,29 % (mỗi mô hình giảm ≈ 1 điểm so với D74, nhất quán). Ghép dần theo thứ hạng: top-3 **13,59 %** (per-seed) là tốt nhất; thêm HGB 13,52 % ở seed 0 nhưng trung bình 3 seed không hơn, thêm LightGBM xấu đi → bỏ hai mô hình này. Trung bình 3 seed: **13,28 %**. Stacking NNLS (trọng số xgb 0,43 / cat 0,26 / cat_te 0,25, chấm trên seed khác) 13,56 %, không hơn ≥ 0,1 → giữ trung bình đơn giản. So vòng 1: 14,68 % → 13,59 % (**−1,09 điểm** trên dev). *Bằng chứng:* `model_round2_results.csv`, `model_round2_final.json`, `model_run_round2.log`.

**D85 · Lần chấm test thứ hai (cùng 3 466 tin, 5 seed): ensemble vòng 2 đạt median APE 12,54 %**
Ghi rõ đây là **lần chấm thứ hai** trên cùng tập test (lần một D77 = 14,08 %); cấu hình được chốt hoàn toàn trên dev (D78–D84) trước khi chấm, tập test không tham gia bất kỳ lựa chọn nào, nhưng theo nguyên tắc thì mỗi lần chấm thêm làm số test lạc quan hơn một chút, nên báo cáo cả hai lần. Kết quả: medAPE **12,54 %** (−1,54 điểm so với lần một; dev dự báo −1,09), đúng ±20 % **68,0 %** (65,1 %), đúng ±10 % 40,5 % (38,1 %), R² **0,912** (0,898), thiên lệch trung vị −0,4 %. Mô hình đơn 12,86–12,97 %, ensemble hơn mô hình đơn tốt nhất 0,3 điểm (vòng 1 chỉ hơn trong nhiễu). Theo vùng: TP.HCM 11,9 % (vòng 1 ≈ 12 %), Đà Nẵng 12,6 %, **Hà Nội 16,6 %** và tỉnh khác 17,5 % (vòng 1: 19–24 %) → dữ liệu ngoài giúp nhiều nhất ở vùng mình ít tin, đúng cơ chế kỳ vọng ở D79. Hai đầu giá: D1 +12 %, D10 −10 % (vòng 1 +11 / −11 %) — **không đổi**: nguồn thông tin mới không chữa hiện tượng co về trung bình. Phân khúc 3/10 tỷ: accuracy **88,7 %**, macro-F1 0,873 (87,9 % / 0,863), vẫn không có tin nhầm thấp↔cao. Khoảng 80 %: thô 60,5 % → CQR **82,3 %** (độ rộng tương đối trung vị 81 %), CQR theo bin 82,2 %; D1 74 %, D10 73 % vẫn thiếu. Mô hình quantile thô phủ kém hơn vòng 1 (70 %) vì tham số mới sâu hơn, nhưng sau hiệu chuẩn thì bằng. *Bằng chứng:* `model_holdout_results_r3.csv`, `model_holdout_breakdown_r3.csv`, `model_holdout_segments_r3.csv`, `model_holdout_interval_by_decile_r3.csv`, `model_holdout_predictions_r3.csv`; `data/processed/model_final_r3.joblib` (trên máy chạy, không lên Git).

## 4. Quy tắc chống rò rỉ nhãn khi mô hình hóa

**Không được đưa vào X** (chứa hoặc suy ra từ giá):

| Cột | Lý do |
|---|---|
| `price_per_m2_vnd` | = giá / diện tích → nhân lại ra đáp án |
| `price_raw` | chuỗi giá gốc |
| `outlier_price_per_m2` | tính từ giá/m² |
| `title`, `description` (nguyên văn) | thường chứa con số giá; chỉ dùng qua cờ `txt_*` đã lọc |
| `url`, `listing_id`, `listing_uid`, `house_group_id` | định danh, không phải đặc trưng (`house_group_id` dùng cho `groups`) |

**Có thể dùng nhưng phải học trong vòng CV** (tránh rò rỉ gián tiếp): target encoding của `ward`/`street`/`district_old`; thống kê giá theo khu vực; chọn lại cờ `txt_*` (D41).

**Điền thiếu / mã hóa / chuẩn hóa → học trên tập train rồi áp dụng cho test:** median để điền, danh mục one-hot/target encoding, mean/std cho z-score. Với cây tăng gradient có thể để NaN nguyên.

**Cách chia dữ liệu:** `GroupKFold` hoặc `GroupShuffleSplit` với `groups = house_group_id`; thử thêm chia theo `posted_date` dù khoảng ngắn; báo cáo sai số theo nhóm tỉnh/loại nhà (vì lệch 72 % TP.HCM).

---

## 5. Đối chiếu với bài giảng

| Bài giảng (slide) | Nội dung | Nơi nhóm áp dụng |
|---|---|---|
| L3 · *Recall: insight-driven DS methodology* | Vòng lặp cleaning/integration ↔ exploration ↔ collection | Toàn bộ cấu trúc 01–04; mục 6 (đổi quyết định sau kiểm chứng) |
| L3 · *Data quality problems / taxonomy* (value-level, value-set, record, relation, multi-table) | Phân loại lỗi dữ liệu | Value-level: typo `10,m`, `tỷ/m²`; value-set: synonyms `Nhà mặt tiền`/`Nhà mặt phố, mặt tiền`; record: trùng, tin cho thuê; multi-table: hai nguồn khác lược đồ/đơn vị/biểu diễn |
| L3 · *What is data cleaning* (missing, noisy, inconsistent) | Ba nhóm nhiệm vụ | D17–D28 (thiếu/nhiễu), D29–D38 (nhất quán) |
| L3 · *Manage missing data* | Bỏ bản ghi / điền tay / hằng số / trung bình / trung bình theo lớp / xác suất cao nhất | D17, D23 bỏ; D31–D32 rỗng có chủ ý; D40 lấy từ nguồn khác của chính tin; **chưa** impute thống kê (để bước mô hình học trên train) |
| L3 · *Manage noisy data* | Binning, clustering, regression, phát hiện ngoại lai | D20, D48 (ngoại lai bằng IQR theo nhóm, không xóa mù quáng) |
| L3 · *Manage inconsistent data* | Sửa bằng tham chiếu ngoài/ràng buộc hàm | D26 (ràng buộc ngang×dài≈diện tích), D38 (tra loại đơn vị từ nguồn chuẩn) |
| L3 · *Methodology for data cleaning* | Trích trường → chuẩn hóa → sửa mức giá trị → sửa mức quan hệ | Cấu trúc notebook 01/02 |
| L3 · *Data integration* (heterogeneity, mediated schema, wrappers, ETL) | Nhiều nguồn khác lược đồ, đơn vị, biểu diễn | 03: schema chung, hòa giải biểu diễn, loại trùng chéo nguồn; module dùng chung ≈ "wrapper" thống nhất |
| L3 · *Data normalization* (min-max, z-score) | Chuẩn hóa | Chủ ý **chưa** làm ở clean (D21; mục 4) |
| L4 · *EDA is an iterative process / strategy* | Xem từng biến, rồi quan hệ; đồ thị trước, số sau; nhận biết kiểu thuộc tính | Notebook 04 (A0–E); mục "hai đầu phân phối" |
| L4 · Box plot, histogram, skewness | Đồ thị mô tả | `fig_ppm2_by_source.png`, `fig_price_distribution.png`, skewness 15 → 0,3 |
| Lab 2 | `info/describe/unique`, mã hóa, chuẩn hóa, X/y | Bảng A0; D31 (không `LabelEncoder` mù); mục 4 (X/y, train/test) |

---

## 6. Những chỗ làm sai lúc đầu và đã sửa

| # | Sai lúc đầu | Phát hiện nhờ | Sửa |
|---|---|---|---|
| 1 | Ô chưa tích = 0 | Mô tả vẫn nhắc tiện ích ở 7–18 % tin chưa tích (04, mục C) | Rỗng |
| 2 | Loại mọi tin có "cho thuê" trong tiêu đề mà không có "bán" → **loại nhầm 10 tin bán nhà** ("…đang cho thuê 20tr/tháng") | Đọc các tin bị loại | Chỉ loại tiêu đề **bắt đầu bằng** "cho thuê" hoặc có "sang nhượng"; 2 tin bị loại |
| 3 | Giá trị dịch sang tiếng Anh | Yêu cầu của bạn | Giữ tiếng Việt |
| 4 | Kết luận "giá Alonhadat cao hơn do nhiều nhà mặt tiền hơn" | So sánh cùng tỉnh × loại nhà: vẫn 1,46×; cùng phường × loại nhà: 1,15× | Kết luận đúng: do Alonhadat tập trung ở phường đắt hơn |
| 5 | 32 cờ từ mô tả | Phân tích phần dư (R² 0,448 → 0,561; 9 cờ |t| < 4) | 23 cờ |
| 6 | Regex thu nhập cho thuê nhận "5m" (mét) thành 5 triệu | Đọc mẫu | Bỏ đơn vị `m` khỏi regex |
| 7 | `float` (`6.0`) cho cột nguyên | Yêu cầu của bạn | `Int64` + `float_format` |
| 8 | Bỏ `price_string` | Nguyên tắc truy vết | Giữ thành `price_raw` |
| 9 | Bạn vẫn thấy giá trị tiếng Anh dù file đã đúng | Tệp trên đĩa đã là tiếng Việt; kernel/IDE giữ bản cũ | `importlib.reload` ở đầu notebook; restart kernel |

---

## 7. Bộ câu hỏi bảo vệ và câu trả lời ngắn

**Vì sao không điền các ô trống bằng 0 hoặc trung bình?**
Vì ô trống ở đây là "không khai báo", không phải "không có" (D31–D32; 7–18 % tin chưa tích vẫn nhắc trong mô tả). Điền 0/trung bình tạo thông tin giả. Việc điền (nếu cần) để bước mô hình, học trên train.

**Vì sao loại căn hộ, đất, văn phòng?**
Mục tiêu là giá nhà ở; các loại đó thiếu số tầng/phòng ngủ cao bản chất (đất 65–100 %), cơ chế định giá khác (D30).

**Vì sao không xóa ngoại lệ giá/m² theo IQR?**
Đuôi cao là nhà mặt phố trung tâm thật (Phan Chu Trinh, Nguyễn Huệ, Pasteur 1,5–2 tỷ/m²). Chỉ xóa lỗi rõ ràng đã mở từng ca ("599,999 tỷ", "830 tỷ" cho 19,5 m²); còn lại gắn cờ (D20, D48).

**Vì sao giữ giá trị tiếng Việt?**
Là dữ liệu như nguồn, đối chiếu được trực tiếp với trang web; chỉ gộp từ đồng nghĩa giữa hai site để không tách đôi cùng một ý (D29).

**Hai nguồn gộp được không? Chênh lệch giá giữa hai nguồn có đáng lo không?**
Gộp được sau khi hòa giải biểu diễn (D36, D38) và loại trùng (D46). Chênh lệch gộp 1,41× không do cơ cấu loại nhà (vẫn 1,46× cùng tỉnh × loại nhà) mà do vị trí: còn 1,15× khi cùng phường × loại nhà.

**Quy tắc ghép tin trùng giữa hai nguồn có đáng tin không?**
Đã đo: ở các cặp ghép, chiều ngang khớp 95,5 %, chiều dài 92,1 % — hai site nhập độc lập nên rất khó trùng khi là hai căn khác nhau. ≈ 5 % có thể nhầm; chỉ ảnh hưởng 101/23 000 tin (D46).

**Vì sao chọn 23 cờ chứ không 32 hay 10?**
Chọn bằng đo lường: R² 0,448 → 0,561 với 32 cờ, 0,560 với 23 cờ; 9 cờ còn lại |t| < 4 (D41). Có thừa nhận là phép chọn dùng toàn bộ dữ liệu — rò rỉ nhỏ; sẽ lặp lại trên train.

**Vì sao regex mà không dùng mô hình NLP/LLM hoặc geocoding?**
Giải thích và kiểm được từng cờ, không cần dịch vụ ngoài, tái lập hoàn toàn (D39). Hạn chế: chỉ biết "có nhắc". Hướng nâng cấp: geocoding.

**Có đưa yếu tố thời gian (ngày đăng) vào mô hình không?**
Không (D53). Không thấy trôi giá trong ~2 tháng (Spearman 0,008); huấn luyện trên tin cũ rồi dự đoán 20 % tin mới nhất cho median APE 16,5 % (so với 16,2 % khi chia ngẫu nhiên), thiên lệch +0,45 %; thêm ngày đăng không giúp (16,6 %). Mô hình cây không ngoại suy theo ngày nên biến này chỉ học thuộc ảnh chụp 2 tháng. Rủi ro thời gian thật sự (thị trường đổi) xử lý bằng huấn luyện lại định kỳ và kiểm tra theo thời gian.

**Các tin giống nhau nhưng khác ngày đăng hoặc khác giá được xử lý thế nào?**
Chỉ xóa bản trùng hoàn toàn (cùng giá + diện tích + phường + mô tả) hoặc trùng chéo nguồn; các tin cùng đường + diện tích nhưng khác giá/ngày giữ lại và gắn `house_group_id` để chia train/test theo nhóm (D54). Khi đo, giá của các tin sau không giảm một chiều (27,6 % giống hệt, 33,3 % cao hơn, 39,1 % thấp hơn) nên không thể coi là "cùng căn giảm giá".

**`posted_date` có phải ngày đăng đầu tiên không?**
Với Alonhadat là ngày đăng; với Nhà Tốt là lần làm mới gần nhất (`list_time`); 19,5 % tin được làm mới > 7 ngày sau lần đăng đầu (D51). Ảnh hưởng nhỏ trong cửa sổ 2 tháng nhưng phải ghi rõ khi báo cáo.

**Dữ liệu có thiên lệch gì?**
72 % TP.HCM; 92 % từ Nhà Tốt; chỉ khoảng 2 tháng (xu hướng thời gian không học được); giá rao ≠ giá giao dịch; chỉ tin còn hiển thị lúc crawl.

**Làm sao tránh rò rỉ nhãn khi mô hình hóa?**
Không dùng `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`; chia `GroupKFold` theo `house_group_id`; mã hóa/điền/chuẩn hóa học trên train (mục 4).

**Vì sao biến mục tiêu nên là log(giá)?**
Skewness giá thô 15 → 0,3 sau log; sai số theo % phù hợp hơn với thị trường nhiều bậc giá (D21).

**Vì sao mã hóa pháp lý thành `legal_level` tự định nghĩa mà không dùng `LabelEncoder`?**
`LabelEncoder` sắp theo chữ cái, không theo mức pháp lý (như lab đã ghi chú); `legal_level` giữ thứ tự có nghĩa 0–3 và rỗng giữ rỗng (D31).

**Vì sao giữ cột `district_old` trong khi chỉ cần địa chỉ mới?**
Mức trung gian giữa tỉnh và ≈ 600 phường mới, hữu ích cho gộp/mã hóa; cột có tên "cũ" nên không nhầm lẫn; có thể bỏ nếu không cần (D35).

**Vì sao `usable_area_m2` rỗng ở Alonhadat?**
Nguồn không có trường này; giữ rỗng đúng thiết kế (A.B2: 100 % thiếu = thiếu do nguồn, không phải lỗi).

**Số tầng của hai nguồn có so sánh trực tiếp được không?**
Cẩn thận: ở các cặp cùng căn, chỉ khớp 77 % (hai site đếm trệt/lửng khác nhau) — nên dùng `source` hoặc kiểm tra riêng khi phân tích số tầng.

**Vì sao không quy toàn bộ địa chỉ về địa chỉ mới?**
Dữ liệu ngoài (2023–03/2026) chỉ có địa chỉ cũ, kể cả tin sau 01/07/2025 (đã đo: phường đánh số không giảm, vẫn đủ 63 tỉnh); phường cũ→mới là nhiều–nhiều. Dùng khóa tỉnh mới + quận cũ phủ 98,7–100 % và đủ để kiểm soát khu vực (D56).

**Thay đổi địa giới nào đã được xử lý?**
Hai cái: 63→34 tỉnh (bảng xác định, D57) và Quận 2/9/Thủ Đức → TP Thủ Đức năm 2021 (D58). Phường sáp nhập chưa quy đổi.

**Có nên đưa thời gian vào mô hình không?**
Có, nhưng như hiệu chỉnh trôi giá, không phải đặc trưng thô (D61). Trong tinixai giá đã kiểm soát khu vực tăng 14,1 % (Hà Nội) và 4,9 % (TP.HCM) trong 9 tháng; mô hình không dùng thời gian lệch −7,1 % ở Hà Nội; hiệu chỉnh đưa về +0,7 % nhưng sai số từng căn gần như không đổi (18,45 % → 18,30 %).

**Có so được giá giữa 2023, 2025 và 2026 không?**
Không so trực tiếp được: ba cửa sổ khác nguồn, bước nhảy lẫn chênh lệch nguồn (≥ ±10 % ở phép thử TP.HCM). Chỉ diễn giải xu hướng trong từng cửa sổ; hai khoảng 05/2024–05/2025 và 04–10/2026 không có dữ liệu.

**Sao không dùng lãi suất, dịch bệnh, cung cầu làm biến?**
Chỉ có ba cửa sổ rời nhau, mỗi cửa sổ một giá trị biến vĩ mô nên mô hình không tách được tác động; các biến này còn trùng xu hướng chung. Dùng ở mức giải thích định tính.

---

## 8. Bản đồ file

| Đường dẫn | Nội dung |
|---|---|
| `data/raw/alonhadat_raw.csv`, `nhatot_raw.csv` | Dữ liệu crawl (không sửa) |
| `data/processed/alonhadat_clean.csv`, `nhatot_clean.csv` | Dữ liệu sạch từng nguồn |
| `data/processed/housing_merged.csv` | **Bảng hợp nhất (23 139 × 68)** |
| `data/processed/data_dictionary.csv` | Mô tả cột, kiểu, % thiếu theo nguồn |
| `data/processed/*_cleaning_log.csv`, `merge_log.csv` | Số dòng bị loại ở từng bước |
| `data/processed/qc/A0_…E2_*.csv` | Bảng bằng chứng của notebook 04 |
| `docs/report_clean_merge.md` | Báo cáo tiến trình & kết quả |
| `docs/so_tay_quyet_dinh.md` | **Tài liệu này** |
| `docs/figures/*.png` | Biểu đồ dùng trong báo cáo |
| `src/collect/*.py` | Mã crawl |
| `src/clean/common.py`, `text_features.py` | Hàm parse/chuẩn hóa/trích xuất dùng chung |
| `src/external/*.py` | Dữ liệu ngoài: địa chỉ cũ/mới, bảng chung, chỉ số giá theo tháng, kiểm tra theo thời gian |
| `docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md` | Tài liệu dữ liệu ngoài, địa chỉ và thời gian (D55–D63) |
| `notebooks/01–04_*.ipynb` | Notebook chạy được, có giải thích từng bước |

**Thứ tự chạy lại:** 01 → 02 → 03 → 04 (nếu thấy giá trị tiếng Anh hay `.0`, restart kernel và chạy lại theo thứ tự).
