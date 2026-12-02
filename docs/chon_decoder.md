# Chốt "decoder tốt nhất" (E4)

Tài liệu này trả lời câu hỏi mà **E5, E6, E7, E8, E9 đều phải biết trước khi chạy**: trong hai
decoder, cái nào là "tốt nhất"? `plan/PLAN.md` ghi E6/E7 (mảng B) và E8/E9 (mảng A) dùng
"decoder tốt nhất", nên con số ở đây quyết định cấu hình của cả ba mảng.

**Kết luận: Transformer.** Đặt `model.type: transformer` với khối siêu tham số của `configs/E4.yaml`.

## Số liệu

CIDEr trên `openviic_val`, lấy epoch tốt nhất của mỗi run (trường `best_val_cider` trong
checkpoint). Chạy song song trên T4 ×2 của notebook `kaggle-c`.

| Thí nghiệm | Encoder | Decoder | seed 1 | seed 2 | seed 3 | Trung bình | Độ lệch chuẩn |
|---|---|---|---|---|---|---|---|
| E1 | resnet50 | LSTM + attention | 43,99 | 43,97 | — | **43,98** | 0,01 |
| E2 | resnet50 | Transformer | 44,31 | 43,36 | 44,66 | **44,11** | 0,67 |
| E3 | clip_b32 | LSTM + attention | 50,32 | 50,71 | — | **50,52** | 0,28 |
| E4 | clip_b32 | Transformer | 53,56 | 53,33 | 53,86 | **53,58** | 0,27 |

E1 và E3 hiện chỉ có 2 seed (run của mảng B); E2 và E4 có 3 seed.

## Vì sao không chỉ đọc "Transformer thắng"

Hiệu ứng của decoder **đổi dấu và đổi độ lớn tùy encoder** — đây là phát hiện đáng viết vào
báo cáo, không phải một chiến thắng đơn thuần:

| Đổi decoder LSTM → Transformer | Chênh lệch | So với nhiễu seed |
|---|---|---|
| trên `resnet50` (E1 → E2) | **+0,13** | độ lệch chuẩn của E2 là 0,67 → **không phân biệt được** |
| trên `clip_b32` (E3 → E4) | **+3,06** | độ lệch chuẩn của E4 là 0,27 → **gấp ~11 lần nhiễu** |

Bằng chứng rõ nhất cho dòng đầu: khi E2 chỉ có 2 seed, chênh lệch là **−0,14**; thêm seed thứ ba
nó thành **+0,13**. Một hiệu ứng mà việc thêm một seed đủ làm **đổi dấu** thì không phải hiệu ứng
thật. Trong khi đó chênh lệch E3 → E4 giữ nguyên độ lớn (+2,93 → +3,06) khi thêm seed.

Đọc theo chiều còn lại, đổi encoder `resnet50` → `clip_b32` được +6,54 với LSTM và +9,47 với
Transformer. Hai yếu tố **tương tác dương**: Transformer chỉ sinh lời khi đặc trưng ảnh đủ giàu
để nó khai thác; trên đặc trưng `resnet50` 49 ô, nó không hơn gì LSTM + attention.

Hệ quả cho phần thảo luận: nếu chỉ chạy E1 vs E2 (RQ1) rồi kết luận "kiến trúc decoder không
quan trọng", kết luận đó **sai** — nó chỉ đúng ở mức encoder yếu.

## Giới hạn của những số này

- Đây là **CIDEr validation**, chọn bằng early stopping trên chính tập đó, nên lạc quan hơn
  test. Số test phải chạy `src/evaluate.py` trên `uitviic_test` / `xm3600_test`, và bảng chính
  thức của báo cáo vẫn là `report/tables/results.md` do `scripts/make_tables.py` sinh.
- **Số seed chưa đều**: E2 và E4 có 3 seed, E1 và E3 mới có 2. So sánh RQ1 (E1 vs E2) là câu hỏi
  bắt buộc của đề tài, nên nó xứng đáng được so 3 seed đối 3 seed — nhất là khi seed thứ ba của
  E2 đã làm đổi dấu chênh lệch. Cần mảng B chạy thêm seed 3 cho `configs/E1.yaml` và
  `configs/E3.yaml` (mỗi run ~7 phút GPU). Kết luận chọn Transformer **không** phụ thuộc việc
  này, vì nó dựa trên E3 vs E4 nơi chênh lệch gấp ~11 lần nhiễu.
- Giải mã dùng greedy trong vòng train. Beam search (α chốt một lần trên val) áp ở bước đánh giá,
  không ảnh hưởng so sánh trên đây vì mọi run đều cùng điều kiện.

## Việc của từng mảng

- **Mảng C** — E5 (`clip_b16`) đã ghi sẵn `type: transformer` trong `configs/E5.yaml`, khớp kết
  luận này, không cần sửa. Cần thêm input `nevhung/vicap-features-b16` vào notebook trước khi chạy.
- **Mảng B** — E6/E7 (COCO-vi) đặt decoder theo khối `model` của `configs/E4.yaml`.
- **Mảng A** — E8/E9 (so sánh tokenizer) cũng dùng khối `model` của `configs/E4.yaml`, chỉ đổi
  `tokenizer`.

Giữ nguyên `d_model: 512, layers: 3, heads: 8, ffn: 2048, dropout: 0.1` để E6–E9 còn so sánh
được với E4.
