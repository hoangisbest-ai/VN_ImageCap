# Chốt α của beam search

Giao thức thực nghiệm quy định hệ số phạt độ dài α của beam search được **chọn một lần trên val rồi
dùng chung cho mọi mô hình**. Tài liệu này ghi lại việc chọn đó.

**Kết luận: α = 0,8.** Mọi số test trong `report/tables/results.md` dùng giá trị này.

## α làm gì

`src/decoding/search.py` chia tổng log-prob cho `len**alpha`. α = 0 giữ nguyên tổng log-prob
nên beam ưu ái câu ngắn; α càng lớn thì câu dài càng đỡ bị phạt. Với E1, độ dài câu trung bình
đi từ 13,87 âm tiết (α = 0) lên 15,06 (α = 0,8) và 16,17 (α = 1,0).

## Quét trên `openviic_val`

Quét trên **hai kiến trúc khác nhau** để biết lựa chọn có phụ thuộc mô hình hay không — vì
giao thức yêu cầu dùng chung một α, nếu hai mô hình đòi hai α khác nhau thì phải nói rõ là đã thỏa hiệp.

| α | E1 CIDEr | E1 BLEU-4 | E4 CIDEr | E4 BLEU-4 |
|---|---|---|---|---|
| 0,0 | 43,66 | 29,13 | 54,08 | 33,94 |
| 0,2 | 44,04 | 29,11 | 54,44 | 34,00 |
| 0,4 | 44,43 | 29,11 | 54,67 | 33,94 |
| 0,6 | 44,61 | 28,91 | 54,93 | 33,73 |
| **0,8** | **45,26** | 28,76 | **55,19** | 33,30 |
| 1,0 | 44,99 | 28,02 | 53,59 | 31,41 |

(E1 = `resnet50` + LSTM, seed 1. E4 = `clip_b32` + Transformer, seed 1. Giải mã beam3.)

**Cả hai đỉnh tại α = 0,8, và cả hai đều tụt ở α = 1,0.** Không phải thỏa hiệp, nên α = 0,8
dùng chung được mà không cần ghi chú gì thêm.

Tiêu chí là CIDEr ("CIDEr val cao nhất"). Nhưng phải nói rõ đánh đổi:
**BLEU-4 giảm** khi α tăng (E1: 29,13 → 28,76; E4: 33,94 → 33,30), vì BLEU-4 có phạt độ dài còn
CIDEr thì không. Chọn α theo CIDEr nghĩa là chấp nhận câu dài hơn một chút và BLEU-4 thấp hơn
một chút. ROUGE-L gần như không đổi.

## Vì sao phải chấm lại toàn bộ số test

Số test đầu tiên của dự án chạy ở α = 0 (chưa quét). Câu hỏi đặt ra là có cần chấm lại hay
không — nếu α = 0,8 nâng mọi mô hình lên **đều nhau** thì không kết luận nào đổi, chỉ cần ghi
chú là xong. Nên đã đo mức tăng trên `openviic_test` cho mọi checkpoint còn giữ được:

| Decoder | Δ CIDEr (α 0 → 0,8) | n | Từng số |
|---|---|---|---|
| LSTM + attention | **+1,58 ± 0,20** | 4 | +1,74 · +1,33 · +1,50 · +1,75 |
| Transformer | **+2,36 ± 0,13** | 2 | +2,27 · +2,45 |

Trên `openviic_test`, mức tăng **không đều và thiên vị Transformer**. Hai nhóm không chồng nhau
chút nào: LSTM cao nhất là +1,75, Transformer thấp nhất là +2,27. Khoảng cách +0,78 bằng
**3,9 lần** độ lệch chuẩn trong nhóm LSTM, và nhóm LSTM gồm 4 phép đo trên hai encoder khác
nhau (`resnet50` và `clip_b32`).

Hệ quả: ở α = 0, lợi thế của Transformer trên tập in-domain **bị hạ thấp khoảng 0,78 CIDEr**.
Mà RQ1 và RQ2a chính là phép so decoder, nên đây không phải chuyện làm tròn — nó đổi độ lớn
hiệu ứng vượt mức nhiễu seed (0,19–0,48). Vì vậy mọi số test đã được chấm lại ở α = 0,8.

## α làm gì trên bốn tập test: dấu đi theo độ dài câu tham chiếu

Đây là điều **quan trọng nhất** khi đọc bảng cuối, và nó cũng giới hạn phát biểu ở mục trên.
Đo trên cả bốn tập test, xếp theo độ dài câu tham chiếu:

| Tập test | Âm tiết/câu tham chiếu | Δ LSTM (n=4) | Δ Transformer (n=2) | Chênh |
|---|---|---|---|---|
| `ktvic_test` | 12,1 | −4,31 ± 0,91 | −4,07 ± 1,51 | +0,24 |
| `uitviic_test` | 13,3 | −1,33 ± 0,80 | −2,36 ± 0,84 | −1,03 |
| `openviic_test` | 17,9 | **+1,58 ± 0,20** | **+2,36 ± 0,13** | +0,78 |
| `xm3600_test` | 18,0 | +0,95 ± 0,29 | +1,08 ± 0,26 | +0,14 |

**Dấu của hiệu ứng đi theo độ dài câu tham chiếu, đơn điệu.** α được chọn trên `openviic_val`,
mà OpenViIC có câu dài, nên độ dài sinh ra được căn theo OpenViIC và lệch với hai tập câu ngắn.

Cơ chế này **đã được đo**, không phải suy luận. Đối chiếu độ dài câu mô hình sinh ra với độ dài
câu tham chiếu của từng tập (trung bình trên 6 checkpoint, đơn vị: âm tiết):

| Tập test | Tham chiếu | Sinh ở α=0 | Sinh ở α=0,8 | Lệch ở α=0 | Lệch ở α=0,8 | Gần hơn? | ΔCIDEr |
|---|---|---|---|---|---|---|---|
| `ktvic_test` | 12,15 | 14,16 | 15,38 | 2,02 | 3,23 | không | −4,23 |
| `uitviic_test` | 13,30 | 15,40 | 16,58 | 2,10 | 3,28 | không | −1,68 |
| `openviic_test` | 17,86 | 13,80 | 15,01 | 4,06 | **2,85** | có | +1,84 |
| `xm3600_test` | 18,01 | 13,16 | 14,49 | 4,85 | **3,52** | có | +0,99 |

**Dấu của ΔCIDEr khớp đúng 4/4 với việc α = 0,8 kéo độ dài sinh ra lại gần hay ra xa độ dài
tham chiếu.** Ngay ở α = 0, mô hình đã sinh *quá dài* so với `ktvic` (14,16 so với 12,15) và
`uitviic`, nên kéo dài thêm chỉ làm tệ hơn; ngược lại nó sinh *quá ngắn* so với `openviic`
(13,80 so với 17,86) và `xm3600`, nên kéo dài là đi đúng hướng.

Một hệ quả đáng đưa vào phần thảo luận: mọi mô hình trong dự án đều **sinh câu ngắn hơn câu
tham chiếu của OpenViIC** (13,8 so với 17,9 ở α = 0, vẫn còn 15,0 so với 17,9 ở α = 0,8), dù
được train chính trên OpenViIC. Đây là thiên lệch về độ dài còn tồn, và α chỉ thu hẹp được một
phần chứ không khử được.

Hai điều rút ra:

1. **Phát biểu "α thiên vị Transformer" chỉ đúng trên `openviic_test`.** Trên `uitviic_test`
   Transformer còn bị hại *nhiều hơn* (−1,03), trên hai tập kia thì chênh lệch nằm trong nhiễu.
   Không có hiệu ứng "α có lợi cho Transformer" mang tính tổng quát — chỉ có trên tập in-domain,
   tức đúng tập mà α được tinh chỉnh cho. Dù vậy đó vẫn là tập cho số chính của báo cáo, nên
   việc chấm lại vẫn cần.

2. **α = 0,8 vẫn là lựa chọn đúng theo giao thức.** Giao thức bắt chọn một α trên val rồi dùng chung;
   chọn α riêng cho từng tập test là tinh chỉnh trên test, không được phép. Và hai tập bị hại là
   hai tập **nhỏ nhất** (157 và 231 ảnh), vốn đã được ghi là không kết luận được gì, còn hai tập
   quyết định kết luận (`openviic_test` 2.001 ảnh và `xm3600_test` 3.600 ảnh) thì đều **tốt hơn**.

**Khi đọc bảng cuối, đừng kết luận "mô hình kém đi ở ktvic/uitviic".** Mô hình không đổi — chỉ
cấu hình giải mã bị lệch so với độ dài câu của hai tập đó. Thêm một lý do nữa để không so ngang
giữa các cột tập test, xem [cach_doc_so_test.md](cach_doc_so_test.md).

## Lưu ý khi đọc lại

- Chấm lại ở α khác là **ghi đè** `<run>/results/<split>_<decode>.json`, vì tên file không chứa
  α (hợp đồng G8). Giá trị α dùng thật nằm trong trường `alpha` của chính file đó, và
  `scripts/make_tables.py` in nó ra dưới tiêu đề bảng — nếu bảng trộn nhiều α thì nó báo động.
- Theo quy ước đánh giá, tập test chạy đúng một lần cho mỗi cấu hình cuối. Lần chấm lại này không vi phạm:
  α là một phần của cấu hình giải mã, và cấu hình cuối bây giờ là α = 0,8. Số ở α = 0 không còn
  được dùng ở đâu nữa.
- Quét chỉ chạy trên `openviic_val` với seed 1. Chưa kiểm α trên seed khác hay trên tập val
  khác; đỉnh rất rõ và trùng nhau ở hai kiến trúc nên khả năng xê dịch thấp, nhưng đây vẫn là
  một giới hạn.

Xem thêm [chon_decoder.md](chon_decoder.md) và [cach_doc_so_test.md](cach_doc_so_test.md).
