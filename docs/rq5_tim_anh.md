# RQ5 — Tìm ảnh bằng câu tiếng Việt

Đây là nhiệm vụ **chữ → ảnh** (`t2i`): người dùng gõ một câu tiếng Việt, hệ thống trả về ảnh.
Chiều ảnh → chữ (`i2t`) được đo kèm để tham khảo, **không phải** nhiệm vụ của đề tài.

| Thí nghiệm | Nội dung | Trạng thái |
|---|---|---|
| R1 | Zero-shot, OpenCLIP `xlm-roberta-base-ViT-B-32` | xong |
| R2 | Tinh chỉnh LiT nhánh văn bản bằng InfoNCE, nhánh ảnh khóa | xong |
| R3 | Zero-shot Jina CLIP v2 (mốc so sánh mạnh) | **chưa có kết quả hợp lệ** |

## R1 → R2: tinh chỉnh LiT có hiệu quả, đúng ở chiều cần thiết

| Tập test | Mô hình | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | mean R@K |
|---|---|---|---|---|---|---|
| `openviic_test` | R1 | 24,81 | 45,29 | 55,24 | 41,08 | 51,27 |
| | R2 | **28,32** | **50,23** | **60,02** | 39,33 | **53,32** |
| | Δ | **+3,51** | **+4,95** | **+4,78** | −1,75 | +2,06 |
| `xm3600_test` | R1 | 54,05 | 81,17 | 87,73 | 69,03 | 79,67 |
| | R2 | **58,59** | **84,44** | **90,99** | 66,89 | **81,31** |
| | Δ | **+4,53** | **+3,27** | **+3,27** | −2,14 | +1,64 |

Hai điều đọc được:

1. **R2 hơn R1 ở cả hai tập, trên cả ba mức R@K của chiều chữ → ảnh**, kể cả tập ngoài miền
   `xm3600_test` (+4,53 ở R@1). Nên tinh chỉnh LiT trên OpenViIC **không** làm mất khả năng tổng
   quát hóa đa ngữ của CLIP — nó cải thiện cả in-domain lẫn ngoài miền.
2. **Đổi lại là chiều ảnh → chữ kém đi** (−1,75 và −2,14 ở R@1). Đây là đánh đổi có chủ đích:
   checkpoint được chọn theo `t2i` vì đó là nhiệm vụ của đề tài.

Điểm 1 chỉ đúng khi chọn checkpoint đúng chiều — xem mục dưới.

## Lỗi tiêu chí chọn checkpoint, và vì sao nó đảo ngược kết luận

Bản đầu của `src/train_retrieval.py` chọn checkpoint theo `mean` của **cả 6** chỉ số R@K
(3 chiều chữ → ảnh + 3 chiều ảnh → chữ). Tiến trình thật trên `openviic_val`:

| epoch | `mean` (tiêu chí cũ) | t2i trung bình | i2t trung bình | t2i R@1 |
|---|---|---|---|---|
| 1 | 55,22 | **48,62** | 61,81 | **30,49** |
| 2 | 54,94 | 45,46 | 64,41 | 26,89 |
| 3 | 55,60 | 45,71 | 65,49 | 26,43 |
| 4 | 56,00 | 46,11 | 65,89 | 26,49 |
| 5 | 56,20 | 46,34 | **66,05** | 26,64 |

`mean` **tăng đều** qua 5 epoch, nên tiêu chí cũ chọn epoch 5. Nhưng toàn bộ mức tăng đó đến từ
chiều ảnh → chữ (61,81 → 66,05), còn chiều cần thiết **tệ dần** (48,62 → 46,34). Tiêu chí cũ do
đó chọn đúng epoch **tệ nhất** cho nhiệm vụ của đề tài.

Hệ quả rất lớn, không phải chuyện làm tròn. Với checkpoint sai (epoch 5), R2 cho
`xm3600_test` mean R@K **75,85** — *thấp hơn* R1 (79,67) 3,82 điểm, và kết luận lúc đó là
"tinh chỉnh làm mất khả năng tổng quát hóa". Với checkpoint đúng (epoch 1), R2 cho **81,31**,
tức *cao hơn* R1 1,64 điểm. **Cùng một lần train, hai kết luận trái ngược nhau, chỉ khác ở epoch
được chọn.**

Đã thêm `train.select_by` (`t2i` | `i2t` | `mean`), mặc định `t2i`, kiểm ngay trước vòng train
nên viết sai không tốn một epoch. Chiều đúng do **tên đề tài** quy định từ trước, không phải do
nhìn số rồi chọn.

Một quan sát còn tồn: epoch tốt nhất cho `t2i` là **epoch 1 trên 5**, tức càng tinh chỉnh càng
tệ ở chiều cần thiết. Có thể `lr_encoder = 2e-5` hơi cao. Chưa thử mức thấp hơn vì
`plan/PLAN.md` chốt siêu tham số của R2; đây là biến thể đáng chạy nếu còn thời gian.

## Phân tích RQ5

`scripts/retrieval_analysis.py` sinh `report/tables/retrieval_<split>.md`. Hai điều đáng nêu:

- **R@1 gần như không đổi theo độ dài truy vấn**: 28,64 (≤ 10 âm tiết) · 28,08 (11–20) · 28,97
  (> 20). Câu dài hơn **không** giúp tìm đúng hơn, dù chứa nhiều thông tin hơn — gợi ý rằng
  nhánh văn bản chưa dùng được phần thông tin thêm đó.
- Trong 20 truy vấn xếp sai nặng nhất, phần lớn mô tả bằng **màu sắc, vị trí trong ảnh
  ("bên phải", "góc trái") và số lượng**. Đó là những thuộc tính CLIP vốn yếu.

## R3 chưa có kết quả hợp lệ

Lần chạy đầu chết ngay lúc nạp model: mã remote của Jina CLIP v2 import `clip_loss` từ
`transformers.models.clip.modeling_clip`, mà `transformers` 5.x đã bỏ hàm này. Đã vá
(`va_clip_loss` trong `scripts/retrieval_r3.py`) và bản vá hoạt động.

Lần thứ hai nạp được model nhưng cho **R@1 = 0,03 %** trên 3.600 ảnh — đúng bằng mức ngẫu nhiên
(1/3600 = 0,028 %). Không có exception nào; script vẫn ghi file kết quả và `make_tables.py` đưa
luôn con số đó vào bảng RQ5. Đây là bẫy "nuốt lỗi" mà `CLAUDE.md` cảnh báo, ở dạng khác: không
có lỗi nào được báo, chỉ có số vô nghĩa trông như kết quả.

Đã xử lý hai việc:

- **Cổng kiểm `kiem_embedding`**: in chẩn đoán (shape, độ lệch chuẩn, cos trung bình giữa các
  ảnh khác nhau, cos cặp đúng so với cặp bất kỳ) rồi **chặn** nếu hai tháp lệch số chiều, nếu
  embedding gần như giống nhau hết, hoặc nếu cặp đúng không giống nhau hơn cặp bất kỳ. Thêm
  ngưỡng cuối: `t2i R@1` dưới 5 lần mức ngẫu nhiên thì **không ghi file**.
- Sửa cách tìm ảnh: dùng `file_name` trong annotations (nguồn chuẩn G1) thay vì tự dò đuôi, và
  nếu phải dò thì dò cả chữ hoa. `openviic_test` có 1 ảnh đuôi `.JPG`, nên bản cũ tìm thấy nó
  trên Windows (không phân biệt hoa thường) nhưng **không** trên Linux của Kaggle — đó là lý do
  R3 trên `openviic_test` chết, trong khi `xm3600_test` (toàn `.jpg`) chạy qua.

**Lần thứ ba (v11) chết vì một nguyên nhân khác hẳn: JPEG bị cắt cụt.** Lỗi là
`OSError: image file is truncated (155 bytes not processed)` ở ảnh `00000001010`. Mã remote của
Jina tự gọi `Image.open(img).convert("RGB")` bên trong `encode_image`, nên không chặn được từ
phía ta ngoài cờ toàn cục `ImageFile.LOAD_TRUNCATED_IMAGES = True` (đã thêm vào đầu
`scripts/retrieval_r3.py`).

Ba lần chạy, mỗi lần chết vì một ảnh khác nhau, nên lần này đã **quét trước toàn bộ cả hai tập
test** đúng theo cách Jina mở ảnh: `openviic_test` có đúng 3 ảnh cắt cụt (`00000000768`,
`00000001010`, `00000005095` — cùng 3 ảnh cho đặc trưng vector 0 ở G2), cả 3 cứu được bằng cờ
trên; `xm3600_test` sạch hoàn toàn, 3.600/3.600 ảnh mở được. Không còn ảnh nào chặn đường.

Nguyên nhân embedding **vô nghĩa** (khác với ba lỗi chết máy ở trên) **vẫn chưa xác định**. Đã loại trừ bằng cách đọc mã remote: thứ
tự đầu ra (Jina sắp lại theo độ dài rồi đảo ngược, phần đảo ngược đúng), chuẩn hóa L2 (bật sẵn),
hình dạng trả về, và định hướng ma trận `sim[câu, ảnh]` (giống hệt R1 đang cho số hợp lý).
Lần chạy tới sẽ tự in chẩn đoán nên không cần đoán thêm.

**RQ5 trả lời được mà không cần R3**: R1 là mốc zero-shot, R2 là đóng góp chính và hơn R1 rõ
rệt ở chiều cần thiết trên cả hai tập. R3 chỉ là mốc so sánh mạnh để đối chiếu.
