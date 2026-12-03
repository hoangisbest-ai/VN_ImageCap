# Chốt "decoder tốt nhất" (E4)

Tài liệu này trả lời câu hỏi mà **E6, E7, E8, E9 đều phải biết trước khi chạy**: trong hai
decoder, cái nào là "tốt nhất"? `plan/PLAN.md` ghi E6/E7 (mảng B) và E8/E9 (mảng A) dùng
"decoder tốt nhất", nên con số ở đây quyết định cấu hình của cả ba mảng.

**Kết luận: Transformer.** Đặt `model.type: transformer` với khối siêu tham số của `configs/E4.yaml`.

Theo đúng tiêu chí của PLAN dòng 69 — "CIDEr val cao nhất, giải mã greedy, seed 1" — E4 đạt
**53,56** so với E3 **50,32**. Trung bình 3 seed cũng cho cùng kết luận, nên hai cách đọc không
mâu thuẫn.

## Số liệu

CIDEr trên `openviic_val`, giải mã greedy trong vòng train, lấy epoch tốt nhất của mỗi run.
Chạy song song trên T4 ×2 của notebook `kaggle-c`.

| Thí nghiệm | Encoder | Decoder | seed 1 | seed 2 | seed 3 | Trung bình ± đlc |
|---|---|---|---|---|---|---|
| E1 | resnet50 | LSTM + attention | 43,99 | 43,97 | 44,35 | **44,11 ± 0,22** |
| E2 | resnet50 | Transformer | 44,31 | 43,36 | 44,66 | **44,11 ± 0,68** |
| E3 | clip_b32 | LSTM + attention | 50,32 | 50,71 | 50,18 | **50,40 ± 0,27** |
| E4 | clip_b32 | Transformer | 53,56 | 53,33 | 53,86 | **53,58 ± 0,27** |
| E5 | clip_b16 | Transformer | 56,56 | 56,50 | 57,19 | **56,75 ± 0,38** |

Seed 1 và 2 của E1/E3 đọc từ `best_val_cider` trong checkpoint của mảng B
(`vicap-checkpoints`); các run còn lại đọc từ `log.jsonl`.

**Số này tái lập được, đã kiểm hai lần.** E2 và E4 được chạy lại ở một session Kaggle khác,
cách lần đầu nhiều ngày, trên GPU khác: cả sáu run cho CIDEr val **trùng đến hai chữ số thập
phân**. Sau đó 9 run (E1 s3 · E2 s1–3 · E3 s3 · E4 s2–3 · E5 s1–2) còn được train lại lần nữa
để chấm ở α = 0,8, và **cả 9 đều khớp val CIDEr cũ đến hai chữ số**. Việc cố định seed trong
`src/train.py` hoạt động đúng, nên các chênh lệch ở đây không phải nhiễu chạy lại, và số α = 0,8
là của đúng những mô hình đã cho số α = 0.

## Vì sao không chỉ đọc "Transformer thắng"

Hiệu ứng của decoder **phụ thuộc hoàn toàn vào encoder** — đây là phát hiện đáng viết vào báo
cáo, không phải một chiến thắng đơn thuần:

| Đổi decoder LSTM → Transformer | Chênh lệch | So với nhiễu seed |
|---|---|---|
| trên `resnet50` (E1 → E2) | **+0,00** | đlc của E2 là 0,68 → **không có hiệu ứng** |
| trên `clip_b32` (E3 → E4) | **+3,18** | đlc của E4 là 0,27 → **gấp ~12 lần nhiễu** |

Trên `resnet50`, trung bình 3 seed của hai decoder trùng nhau đến hai chữ số thập phân: 44,11
và 44,11. Hai seed đầu còn cho chênh lệch −0,14, thêm seed thứ ba thành +0,00 — một hiệu ứng mà
việc thêm seed làm nó dao động quanh 0 thì không phải hiệu ứng thật. Ngược lại chênh lệch
E3 → E4 giữ nguyên độ lớn khi thêm seed (+2,93 → +3,18).

Đọc theo chiều còn lại, đổi encoder được **+6,30** với LSTM nhưng **+9,48** với Transformer. Hai
yếu tố **tương tác dương**: Transformer chỉ sinh lời khi đặc trưng ảnh đủ giàu để nó khai thác;
trên đặc trưng `resnet50` 49 ô, nó không hơn gì LSTM + attention. Lên `clip_b16` (197 ô) còn
được thêm **+3,17** so với `clip_b32` (50 ô), cùng chiều với cách giải thích này — và gần như
đúng bằng mức +3,18 của việc đổi decoder trên `clip_b32`.

Hệ quả cho phần thảo luận: nếu chỉ chạy E1 vs E2 (RQ1) rồi kết luận "kiến trúc decoder không
quan trọng", kết luận đó **đúng với dữ liệu RQ1 nhưng sai khi tổng quát hóa** — nó chỉ đúng ở
mức encoder yếu, và như mục dưới cho thấy, chỉ đúng ở in-domain. Đây là lý do RQ2 không thể bỏ.

## Số test nói thêm một điều val không thấy

Cả năm thí nghiệm đều có **3 seed trên cả 4 tập test**, beam3, **α = 0,8** (chốt trên val, xem
[chon_alpha.md](chon_alpha.md)). Kết luận "Transformer" không đổi, nhưng chênh lệch của decoder
**không đồng nhất giữa các tập**:

| Đổi decoder LSTM → Transformer | `openviic` (in-domain) | `ktvic` | `uitviic` | `xm3600` |
|---|---|---|---|---|
| trên `resnet50` (E2 − E1) | −1,03 (−1,1σ) | +0,77 (+0,1σ) | **+4,03** (+2,3σ) | **+1,63** (+2,3σ) |
| trên `clip_b32` (E4 − E3) | **+3,03** (+5,9σ) | +2,84 (+1,0σ) | **+6,62** (+6,8σ) | **+3,24** (+5,8σ) |

(σ = độ lệch chuẩn seed lớn nhất của hai bên; |x| < 1 nghĩa là nằm trong nhiễu seed. Số tuyệt
đối của từng thí nghiệm nằm ở `report/tables/results.md`.)

Hai điều đọc được:

**1. Trên `resnet50`, decoder không phải vô ích — nó đổi chỗ sinh lời.** In-domain thì **hòa**:
−1,03 với σ = 0,89 là −1,1σ, tức nằm trong nhiễu seed, đúng như val đã cho +0,00. Nhưng *ngoài*
miền thì Transformer hơn một cách nhất quán, trên cả hai tập đủ lớn để tin: `uitviic` +4,03 và
`xm3600` +1,63, cả hai đều +2,3σ. Nói chính xác thì RQ1 là: **không có khác biệt in-domain,
nhưng có lợi ích khi lệch miền.** Đây là phát biểu mạnh hơn và đúng hơn so với "kiến trúc
decoder không quan trọng".

**2. Lợi ích của Transformer lớn nhất ở `uitviic` trong *cả hai* trường hợp encoder** (+4,03 và
+6,62) — chính là tập lệch miền về nội dung và có điểm tuyệt đối thấp nhất. Cùng chiều với kết
luận ở phần trên: Transformer phát huy khi bài toán khó hơn, không phải khi nó dễ.

Đọc hai dòng cùng nhau thì bức tranh nhất quán: trên `clip_b32`, Transformer thắng ở **mọi** tập
(3 trong 4 ngoài nhiễu rõ rệt); trên `resnet50` nó chỉ thắng ngoài miền. Encoder mạnh làm lợi
ích của decoder hiện ra ở mọi nơi.

**Lưu ý về việc đọc lại bản nháp cũ.** Bảng này từng được tính ở α = 0, và lúc đó ô in-domain
của dòng `resnet50` là −1,29 ở −3,4σ, tức *trông như* Transformer thực sự kém hơn in-domain.
Chuyển sang α = 0,8 — giá trị đã chốt đúng giao thức — thì ô đó thành −1,03 ở −1,1σ, tức hòa.
Kết luận đúng là "hòa in-domain", và con số ở α = 0 là hệ quả của một cấu hình giải mã chưa
tinh chỉnh, không phải của mô hình.


**Đừng đọc σ như p-value.** σ ước lượng từ 3 seed là rất thiếu chắc chắn, và bảng trên có 8 phép
so sánh nên vài ô sẽ trông "ngoài nhiễu" chỉ do ngẫu nhiên. Cột `ktvic` tự nó là lời cảnh báo:
đlc của E2 ở đó là 7,98, nên +4,95 chỉ bằng 0,6σ và **không kết luận được gì** — khớp với bẫy số 3
trong [cach_doc_so_test.md](cach_doc_so_test.md). Hãy đọc bảng này như một *mẫu hình nhất quán
trên nhiều tập*, không phải như từng phép kiểm định riêng lẻ.

## Giới hạn của những số này

- Đây là **CIDEr validation**, chọn checkpoint bằng early stopping trên chính tập đó, nên lạc
  quan hơn test. Số test nằm ở `report/tables/results.md` do `scripts/make_tables.py` sinh.
- E5 đã đủ 3 seed (56,75 ± 0,38), đlc lớn nhất trong năm thí nghiệm nhưng vẫn nhỏ hơn chênh
  lệch E5 − E4 (+3,17) tới 8 lần.
- Giải mã greedy trong vòng train, beam3 khi chấm test. Hệ số phạt độ dài α **đã được chốt
  là 0,8** bằng cách quét trên `openviic_val` — xem [chon_alpha.md](chon_alpha.md). Lần quét đó
  cho thêm một kết quả đáng chú ý: **trên tập in-domain** `openviic_test`, α = 0,8 có lợi cho
  Transformer (+2,36) nhiều hơn cho LSTM (+1,58), nên bảng ở α = 0 hạ thấp lợi thế của
  Transformer khoảng 0,78 CIDEr. Hiệu ứng này **không** tổng quát sang các tập khác: trên
  `uitviic_test` thì Transformer còn bị hại nhiều hơn.

## Việc của từng mảng

- **Mảng C** — E5 (`clip_b16`) đã ghi sẵn `type: transformer` trong `configs/E5.yaml`, khớp kết
  luận này, không cần sửa.
- **Mảng B** — E6/E7 (COCO-vi) đặt decoder theo khối `model` của `configs/E4.yaml`.
- **Mảng A** — E8/E9 (so sánh tokenizer) cũng dùng khối `model` của `configs/E4.yaml`, chỉ đổi
  `tokenizer`. **E1–E5 đã xong hết: 3 seed mỗi thí nghiệm, kèm số test trên cả 4 tập** (xem
  `report/tables/results.md`). Việc "chạy seed 2–3 cho E1–E4 và chạy test cuối" mà PLAN dòng 87
  giao cho mảng A **không cần làm nữa** — đừng chạy lại, vừa tốn hàng chờ GPU vừa tạo ra số thứ
  hai cho cùng một cấu hình.

Giữ nguyên `d_model: 512, layers: 3, heads: 8, ffn: 2048, dropout: 0.1` để E6–E9 còn so sánh
được với E4.
