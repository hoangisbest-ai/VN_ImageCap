# Chốt α của beam search

`plan/PLAN.md` quy định hệ số phạt độ dài α của beam search được **chọn một lần trên val rồi
dùng chung cho mọi mô hình**. Tài liệu này ghi lại việc chọn đó.

**Kết luận: α = 0,8.** Mọi số test trong `report/tables/results.md` dùng giá trị này.

## α làm gì

`src/decoding/search.py` chia tổng log-prob cho `len**alpha`. α = 0 giữ nguyên tổng log-prob
nên beam ưu ái câu ngắn; α càng lớn thì câu dài càng đỡ bị phạt. Với E1, độ dài câu trung bình
đi từ 13,87 âm tiết (α = 0) lên 15,06 (α = 0,8) và 16,17 (α = 1,0).

## Quét trên `openviic_val`

Quét trên **hai kiến trúc khác nhau** để biết lựa chọn có phụ thuộc mô hình hay không — vì
PLAN bắt dùng chung một α, nếu hai mô hình đòi hai α khác nhau thì phải nói rõ là đã thỏa hiệp.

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

Tiêu chí là CIDEr, theo đúng PLAN dòng 69 ("CIDEr val cao nhất"). Nhưng phải nói rõ đánh đổi:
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

Mức tăng **không đều, và thiên vị Transformer**. Hai nhóm không chồng nhau chút nào: LSTM cao
nhất là +1,75, Transformer thấp nhất là +2,27. Khoảng cách +0,78 bằng **3,9 lần** độ lệch chuẩn
trong nhóm LSTM, và nhóm LSTM gồm 4 phép đo trên hai encoder khác nhau (`resnet50` và
`clip_b32`) nên con số đó không phải đặc tính của một mô hình đơn lẻ.

Hệ quả: ở α = 0, lợi thế của Transformer **bị hạ thấp khoảng 0,78 CIDEr**. Mà RQ1 và RQ2a chính
là phép so decoder, nên đây không phải chuyện làm tròn — nó đổi độ lớn hiệu ứng vượt mức nhiễu
seed (0,19–0,48). Vì vậy mọi số test đã được chấm lại ở α = 0,8.

Cách hiểu hợp lý: Transformer xếp hạng beam tốt hơn ở những câu dài, nên nó được lợi nhiều hơn
khi bỏ cái thiên lệch thích câu ngắn của α = 0. Nói cách khác, một phần "Transformer không hơn
gì" ở α = 0 là **giả tạo do cấu hình giải mã**, không phải thuộc tính của mô hình.

## Lưu ý khi đọc lại

- Chấm lại ở α khác là **ghi đè** `<run>/results/<split>_<decode>.json`, vì tên file không chứa
  α (hợp đồng G8). Giá trị α dùng thật nằm trong trường `alpha` của chính file đó, và
  `scripts/make_tables.py` in nó ra dưới tiêu đề bảng — nếu bảng trộn nhiều α thì nó báo động.
- PLAN dòng 71 nói test chạy đúng một lần cho mỗi cấu hình cuối. Lần chấm lại này không vi phạm:
  α là một phần của cấu hình giải mã, và cấu hình cuối bây giờ là α = 0,8. Số ở α = 0 không còn
  được dùng ở đâu nữa.
- Quét chỉ chạy trên `openviic_val` với seed 1. Chưa kiểm α trên seed khác hay trên tập val
  khác; đỉnh rất rõ và trùng nhau ở hai kiến trúc nên khả năng xê dịch thấp, nhưng đây vẫn là
  một giới hạn.

Xem thêm [chon_decoder.md](chon_decoder.md) và [cach_doc_so_test.md](cach_doc_so_test.md).
