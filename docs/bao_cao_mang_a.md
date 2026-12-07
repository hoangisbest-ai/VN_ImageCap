# Tài liệu Báo cáo Mảng A: Dữ liệu, Đánh giá, RQ4, R4, Phân tích lỗi & Limitations

Tài liệu tổng hợp toàn bộ phần nội dung báo cáo ACL tiếng Việt do Mảng A phụ trách (dựa trên các số liệu đã đo và kiểm chứng trong repo).

---

## 1. Dữ liệu và Quy trình Lọc trùng

*(Số liệu chi tiết nằm ở [data_stats.md](data_stats.md) và [dedup_report.md](dedup_report.md)).*

- **Lọc trùng SSCD (cosine ≥ 0,80):** bảo đảm tách biệt hoàn toàn giữa các tập huấn luyện và kiểm thử:
  - Loại **610** ảnh khỏi `openviic_train` (`9.088 → 8.478` ảnh, `38.288` câu) vì trùng với `openviic_val`, `openviic_test`, hoặc `ktvic_test`.
  - Loại **401** ảnh khỏi `ktvic_test` (`558 → 157` ảnh sạch, `785` câu, khớp mốc tham chiếu ViCLIP-OT ~157 ảnh sạch).
  - Loại **3.851** ảnh khỏi `cocovi_train` (`118.287 → 114.436` ảnh, `572.481` câu), gồm toàn bộ ảnh trùng UIT-ViIC và 4 ảnh trùng `xm3600_test`.
- **Thống kê cốt lõi:** độ dài phân vị p95 của `openviic_train` là **28,0** âm tiết (`openviic_test`: 27,0; `openviic_val`: 32,0), phù hợp với giới hạn giải mã `max_len = 32`. Mọi bộ đều có ít nhất 20 cặp cận biên (`0,75–0,80`) được kiểm tra trực quan để chắc chắn ngưỡng 0,80 không bỏ lọt ảnh trùng thật.

---

## 2. Hệ thống Đánh giá & Giao thức Thực nghiệm

- **Chuẩn hóa văn bản (`src/tokenizers/normalize.py`):** chuyển Unicode về dạng dựng sẵn `NFC`, viết thường, đổi dấu gạch dưới `_` thành khoảng trắng, bỏ dấu câu và thống nhất vị trí đặt dấu thanh kiểu mới (`normalize_tone`).
- **Độ đo sinh chú thích (`src/eval/caption_metrics.py`):** `BLEU-1..4`, `CIDEr` và `ROUGE-L` qua `pycocoevalcap` trên thang `0–100`, chấm theo âm tiết trên chuỗi đã qua `normalize()`, **không** dùng `PTBTokenizer` (vốn thiết kế cho tiếng Anh) và **không** dùng `METEOR` (không có kho từ đồng nghĩa tiếng Việt chuẩn).
  - *Lưu ý về CIDEr & IDF:* `pycocoevalcap` tính IDF trực tiếp từ tập câu tham chiếu của đợt đánh giá hiện tại (không dùng IDF ngoài cố định). Do đó `CIDEr` trên 1 ảnh đơn lẻ luôn bằng `0` vì IDF triệt tiêu, và số CIDEr chỉ so sánh được **trong cùng một split** (không so ngang giá trị tuyệt đối giữa `openviic_test` với `xm3600_test` hay `uitviic_test` — xem thêm [cach_doc_so_test.md](cach_doc_so_test.md)).
- **Độ đo tìm ảnh (`src/eval/retrieval_metrics.py`):** `R@1`, `R@5`, `R@10` cho cả hai chiều câu→ảnh (`t2i`, nhiệm vụ chính) và ảnh→câu (`i2t`), cùng `mean` của 6 chỉ số. Ở chiều `i2t`, một ảnh được tính là đúng nếu bất kỳ câu tham chiếu nào của ảnh nằm trong top-K.
- **Quy tắc val/test & tham số beam search:** tập `openviic_val` chỉ dùng để dừng sớm, chọn checkpoint (`greedy`) và chọn hệ số phạt độ dài **`α = 0,8`** ([chon_alpha.md](chon_alpha.md)); mỗi cấu hình cuối chỉ đánh giá trên tập test đúng một lần bằng `src/evaluate.py`.

---

## 3. Kết quả RQ4 (Tokenizer), R4 (BM25 trong RQ5) và Chiến lược giải mã (Bảng 6)

### 3.1 RQ4 — Âm tiết (`E4`) vs Từ ghép (`E8`) vs BPE (`E9`)

*(Chi tiết tại [rq4_tokenizer.md](rq4_tokenizer.md)).*
- Trên `openviic_test` (`beam3`, α = 0,8): `E4` đạt **55,87 ± 0,51** CIDEr (3 seed), `E8` đạt **56,60** (`BLEU-4: 32,81`), `E9` đạt **57,09** (`BLEU-4: 33,63`). Trên ngoài miền `xm3600_test`: `E4` **29,86 ± 0,56**, `E8` **29,79**, `E9` **30,88**.
- Khoảng cách giữa `E9` và `E8` khá nhỏ (`+0,49` in-domain, `+1,09` XM3600) và một phần đến từ mức trần OOV (`tok_bpe` có **0,00%** `<unk>` so với `tok_word` **1,07%**, làm mức trần điểm toàn tập lệch ~10 CIDEr trên 260 ảnh có từ lạ trong khi cả 3 tokenizer đều cho **249,54** trên 1.741 ảnh sạch OOV).

### 3.2 RQ5 — Baseline R4 (sinh caption `E5` rồi tìm ảnh bằng `BM25`)

Để kiểm chứng xem có thể giải bài toán tìm ảnh bằng cách **sinh caption cho từng ảnh trước rồi truy vấn từ khóa BM25** (`scripts/run_r4.py`, chuẩn hóa `normalize` + `BM25Okapi`) thay vì học không gian nhúng chung `R1–R3` hay không, chúng tôi chạy `R4` trên caption `beam3` của cả 3 seed `E5` (`E5_s1..s3`) và đối chiếu với `R1–R3` trong `report/tables/results.md`:

| Tập kiểm thử | Phương pháp | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `openviic_test` | **`R4` (E5 + BM25, 3 seed)** | **6,21 ± 0,16** | **16,16 ± 0,16** | **22,53 ± 0,71** | **4,98 ± 0,68** | **13,59 ± 1,13** | **20,61 ± 1,03** | **14,01 ± 0,49** |
| | `R1` (OpenCLIP zero-shot) | 24,81 | 45,29 | 55,24 | 41,08 | 65,77 | 75,41 | 51,27 |
| | `R2` (LiT tinh chỉnh) | 28,32 | 50,23 | 60,02 | 39,33 | 65,62 | 76,41 | 53,32 |
| | `R3` (Jina CLIP v2, tham chiếu) | 30,07 | 52,09 | 61,77 | 40,28 | 64,97 | 74,56 | 53,96 |
| `xm3600_test` | **`R4` (E5 + BM25, 3 seed)** | **3,09 ± 0,34** | **9,24 ± 0,80** | **14,00 ± 0,94** | **1,68 ± 0,14** | **6,14 ± 0,49** | **9,90 ± 0,47** | **7,34 ± 0,50** |
| | `R1` (OpenCLIP zero-shot) | 54,05 | 81,17 | 87,73 | 69,03 | 90,47 | 95,56 | 79,67 |
| | `R2` (LiT tinh chỉnh) | 58,59 | 84,44 | 90,99 | 66,89 | 91,28 | 95,67 | 81,31 |
| | `R3` (Jina CLIP v2, tham chiếu) | 63,86 | 87,28 | 92,61 | 70,81 | 92,14 | 96,39 | 83,85 |

- **Nhận xét:** Dù `E5` là mô hình sinh chú thích mạnh nhất trong `E1–E5`, `R4` tụt rất xa (`T2I R@1` chỉ còn **6,21%** trên OpenViIC và **3,09%** trên XM3600, so với **28,32%** và **58,59%** của `R2`). Nguyên nhân là hai nút cổ chai nối tiếp: (1) một câu caption ngắn sinh ra (~14–15 âm tiết) mất hết phần lớn chi tiết nền/đồ vật phụ có thể xuất hiện trong truy vấn của người dùng; (2) `BM25` khớp từ vựng cứng theo âm tiết nên chỉ cần dùng từ đồng nghĩa (vd *"chú chó"* vs *"con chó"*, *"bít tết"* vs *"món ăn"*) là mất toàn bộ điểm tương đồng. Kết quả này khẳng định sự cần thiết của biểu diễn embedding liên phương thức (`R1–R3`).

### 3.3 So sánh chiến lược giải mã (`greedy`, `beam3`, `beam5` — Bảng 6)

Trên tập `openviic_test` (trung bình ± độ lệch chuẩn qua 3 seed mỗi cấu hình `E1–E4`; `beam3` và `beam5` dùng `α = 0,8` chọn trên `openviic_val`, trích từ `report/tables/table6_decoding.tex`):

| Thí nghiệm | Giải mã | BLEU-1 | BLEU-4 | CIDEr | ROUGE-L |
|---|---|---:|---:|---:|---:|
| `E1` (ResNet-50 + LSTM) | `greedy` | 67,14 ± 0,29 | 27,82 ± 0,30 | 45,82 ± 0,73 | 42,66 ± 0,24 |
| | **`beam3`** | **67,16 ± 0,40** | **29,25 ± 0,57** | **48,02 ± 0,89** | **43,55 ± 0,27** |
| | `beam5` | 66,14 ± 0,48 | 28,81 ± 0,57 | 47,78 ± 1,32 | 43,18 ± 0,37 |
| `E2` (ResNet-50 + Trans.) | `greedy` | **66,81 ± 0,52** | 27,15 ± 0,93 | 45,25 ± 0,86 | 42,29 ± 0,72 |
| | **`beam3`** | 66,47 ± 0,08 | **28,08 ± 0,39** | **46,99 ± 0,59** | **42,97 ± 0,20** |
| | `beam5` | 65,69 ± 0,34 | 27,92 ± 0,58 | 46,52 ± 0,76 | 42,69 ± 0,36 |
| `E3` (CLIP B/32 + LSTM) | `greedy` | **69,81 ± 0,24** | 30,29 ± 0,45 | 51,52 ± 0,64 | 44,87 ± 0,34 |
| | **`beam3`** | 69,55 ± 0,23 | **31,37 ± 0,13** | **52,85 ± 0,25** | **45,48 ± 0,12** |
| | `beam5` | 68,89 ± 0,13 | 31,13 ± 0,34 | 52,53 ± 0,31 | 45,12 ± 0,33 |
| `E4` (CLIP B/32 + Trans.) | `greedy` | 70,00 ± 0,57 | 30,37 ± 0,40 | 54,19 ± 0,77 | 44,92 ± 0,17 |
| | **`beam3`** | **70,11 ± 0,50** | **31,96 ± 0,32** | **55,87 ± 0,51** | **45,70 ± 0,16** |
| | `beam5` | 68,99 ± 1,06 | 31,52 ± 0,64 | 54,92 ± 0,14 | 45,14 ± 0,42 |

- **Nhận xét:** Kết quả nhất quán trên cả 4 kiến trúc (`E1–E4`): **`beam3` (`α = 0,8`) dẫn đầu toàn bộ các độ đo chính** (`BLEU-4`, `CIDEr`, `ROUGE-L`) so với `greedy` (`+1,33` đến `+2,20` CIDEr, `+0,93` đến `+1,59` BLEU-4, `+0,61` đến `+0,89` ROUGE-L). Khi mở rộng lên **`beam5`, mọi chỉ số đều giảm đều** so với `beam3` trên cả 4 mô hình (`-0,24` đến `-0,95` CIDEr, giảm mạnh nhất `-0,95` ở `E4`), phản ánh hiện tượng beam quá rộng dễ thiên về câu an toàn/chung chung và khẳng định lựa chọn `beam3` là phù hợp nhất cho đánh giá chuẩn của toàn dự án.

---

## 4. Phân tích Lỗi Định tính trên 150 Ảnh (`error_sheet_150.csv`)

Lấy mẫu ngẫu nhiên cố định (`seed=42`) gồm **100** ảnh `openviic_test` và **50** ảnh `xm3600_test`, dự đoán bằng `E5_s1` (`beam3`, α = 0,8) và kiểm tra trực quan từng ảnh thật đối chiếu với 2 câu tham chiếu ([error_analysis.md](error_analysis.md)):

| Nhãn lỗi | Chung (150 ảnh) | `openviic_test` (100 ảnh) | `xm3600_test` (50 ảnh) |
|---|---:|---:|---:|
| `đúng` | **67 (44,67%)** | **53 (53,0%)** | **14 (28,0%)** |
| `sai vật thể` | **41 (27,33%)** | **18 (18,0%)** | **23 (46,0%)** |
| `sai màu` | **13 (8,67%)** | 11 (11,0%) | 2 (4,0%) |
| `lặp khuôn câu` | **12 (8,00%)** | 7 (7,0%) | 5 (10,0%) |
| `đếm sai` | **9 (6,00%)** | 6 (6,0%) | 3 (6,0%) |
| `khác` | **8 (5,33%)** | 5 (5,0%) | 3 (6,0%) |

- **Khác biệt in-domain và ngoài miền:** Tỉ lệ câu đúng giảm gần một nửa khi ra ngoài miền (**53,0% → 28,0%**), còn lỗi **`sai vật thể` tăng gấp 2,5 lần (18,0% → 46,0%)**. Mô hình có xu hướng áp khuôn mẫu cảnh phố xá và vật thể quen thuộc của OpenViIC lên ảnh XM3600 (gọi tượng bán thân phương Tây là *"mặc áo dài màu vàng"*, chim công xanh là *"con chó màu xanh dương"*, ụ tuyết là *"ngọn núi xanh lá có mây trắng"*, linh cẩu là *"vật thể màu vàng"*).
- **Lặp khuôn & sinh `<unk>` (8,0% và 5,3%):** xuất hiện cụm lặp kiểu *"một chiếc máy bay màu trắng được đặt trước một chiếc máy bay"*, *"ly nước có hai ly nước và một ly nước"*, hoặc sinh `<unk>` với các danh từ hiếm ít gặp trong `openviic_train` (*dao gấp*, *lô cốt*).

---

## 5. Hạn chế (Limitations)

1. **Kích thước và cấu trúc tập kiểm thử ngoài miền không đồng đều:** sau khi lọc trùng SSCD để chống rò rỉ dữ liệu, `ktvic_test` chỉ còn **157 ảnh** (và vẫn có 66 ảnh giao với `openviic_test` theo thống kê kiểm tra của mảng B) còn `uitviic_test` chỉ có **231 ảnh** chuyên cảnh thể thao (gốc COCO), khiến độ lệch chuẩn giữa các seed trên hai tập này lớn và không phản ánh độ tổng quát hóa đa lĩnh vực tốt như `xm3600_test` (3.600 ảnh).
2. **Hạn chế của độ đo tự động tiếng Việt:** dự án không dùng METEOR do thiếu tài nguyên WordNet/paraphrase tiếng Việt chuẩn; trong khi `CIDEr` nhạy mạnh với các khuôn câu mở đầu lặp lại phổ biến trong OpenViIC (như *"một người đàn ông mặc áo..."*, *"nhiều người đang di chuyển..."*), đôi khi cho điểm cao hơn chất lượng mô tả ngữ nghĩa thực tế (thể hiện qua tỉ lệ câu còn lỗi là **55,33%** trên mẫu 150 ảnh dù CIDEr `E5` đạt 60,49).
3. **Bất đối xứng OOV giữa các tokenizer ở RQ4:** `tok_word` (`min_freq=5`) có tỉ lệ `<unk>` cao gấp đôi `tok_syllable`, còn `tok_bpe` đạt 0% OOV, khiến mức trần CIDEr vốn đã chênh ~10 điểm trước khi học; thêm nữa `E8` và `E9` mới chạy ở 1 seed theo ưu tiên tài nguyên GPU.
4. **Giới hạn của mô hình sinh và truy hồi:** toàn bộ mô hình sử dụng đặc trưng ảnh đóng băng (`ResNet-50`, `CLIP ViT-B/32`, `CLIP ViT-B/16`), không tinh chỉnh backbone ảnh nên yếu ở thuộc tính đếm chính xác, màu sắc chi tiết nhỏ và vật thể ít gặp (cả trong bài toán sinh chú thích lẫn truy hồi CLIP như đã thấy ở `R2` và phân tích 150 ảnh).
5. **Điểm yếu của R4 (`BM25`):** dựa trên khớp âm tiết cứng qua một câu sinh trung gian nên không xử lý được hiện tượng đồng nghĩa và bỏ sót ngữ cảnh phụ không xuất hiện trong câu sinh ngắn.
