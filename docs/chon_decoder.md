# Chốt "decoder tốt nhất" (E4)

Tài liệu này trả lời câu hỏi mà **E5, E6, E7, E8, E9 đều phải biết trước khi chạy**: trong hai
decoder, cái nào là "tốt nhất"? `plan/PLAN.md` ghi E6/E7 (mảng B) và E8/E9 (mảng A) dùng
"decoder tốt nhất", nên con số ở đây quyết định cấu hình của cả ba mảng.

**Kết luận: Transformer.** Đặt `model.type: transformer` với khối siêu tham số của `configs/E4.yaml`.

## Số liệu

CIDEr trên `openviic_val`, lấy epoch tốt nhất của mỗi run (trường `best_val_cider` trong
checkpoint). Mỗi thí nghiệm 2 seed, chạy song song trên T4 ×2 của notebook `kaggle-c`.

| Thí nghiệm | Encoder | Decoder | seed 1 | seed 2 | Trung bình | Khoảng cách 2 seed |
|---|---|---|---|---|---|---|
| E1 | resnet50 | LSTM + attention | 43,99 | 43,97 | **43,98** | 0,02 |
| E2 | resnet50 | Transformer | 44,31 | 43,36 | **43,84** | 0,95 |
| E3 | clip_b32 | LSTM + attention | 50,32 | 50,71 | **50,52** | 0,39 |
| E4 | clip_b32 | Transformer | 53,56 | 53,33 | **53,45** | 0,23 |

## Vì sao không chỉ đọc "Transformer thắng"

Hiệu ứng của decoder **đổi dấu và đổi độ lớn tùy encoder** — đây là phát hiện đáng viết vào
báo cáo, không phải một chiến thắng đơn thuần:

| Đổi decoder LSTM → Transformer | Chênh lệch | So với nhiễu seed |
|---|---|---|
| trên `resnet50` (E1 → E2) | **−0,14** | nhiễu seed của E2 là 0,95 → **không phân biệt được** |
| trên `clip_b32` (E3 → E4) | **+2,93** | nhiễu seed của E4 là 0,23 → **gấp ~13 lần nhiễu** |

Đọc theo chiều còn lại, đổi encoder `resnet50` → `clip_b32` được +6,54 với LSTM và +9,61 với
Transformer. Hai yếu tố **tương tác dương**: Transformer chỉ sinh lời khi đặc trưng ảnh đủ giàu
để nó khai thác; trên đặc trưng `resnet50` 49 ô, nó không hơn gì LSTM + attention.

Hệ quả cho phần thảo luận: nếu chỉ chạy E1 vs E2 (RQ1) rồi kết luận "kiến trúc decoder không
quan trọng", kết luận đó **sai** — nó chỉ đúng ở mức encoder yếu.

## Giới hạn của những số này

- Đây là **CIDEr validation**, chọn bằng early stopping trên chính tập đó, nên lạc quan hơn
  test. Số test phải chạy `src/evaluate.py` trên `uitviic_test` / `xm3600_test`, và bảng chính
  thức của báo cáo vẫn là `report/tables/results.md` do `scripts/make_tables.py` sinh.
- Mỗi thí nghiệm hiện chỉ có **2 seed**. Seed 3 của E2 và E4 đang chạy; khoảng cách 2 seed của
  E2 (0,95) đủ lớn để seed thứ ba có thể xê dịch thứ hạng E1/E2 — nhưng **không** đủ để xê dịch
  kết luận E3/E4, vì chênh lệch ở đó là 2,93.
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
