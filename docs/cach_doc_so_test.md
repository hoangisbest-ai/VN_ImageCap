# Cách đọc bảng số test

`report/tables/results.md` có bốn tập test cạnh nhau, và **không so sánh ngang được giữa các
cột tập test**. Tài liệu này giải thích vì sao, để phần Đánh giá của báo cáo không kết luận sai.

## Bốn tập test rất khác nhau

| Tập test | Ảnh | Câu/ảnh | Âm tiết/câu | Từ vựng | % âm tiết ngoài `openviic_train` |
|---|---|---|---|---|---|
| `openviic_test` | 2.001 | 5,00 | 17,9 | 2.166 | 10,3 % |
| `ktvic_test` | 157 | 5,00 | 12,1 | 528 | **0,4 %** |
| `uitviic_test` | 231 | 5,00 | 13,3 | 459 | 14,8 % |
| `xm3600_test` | 3.600 | **2,04** | 18,0 | 3.800 | **41,1 %** |

(`openviic_train`: 8.478 ảnh, 38.288 câu, 4,52 câu/ảnh, từ vựng 3.609 âm tiết.)

## Ba cái bẫy

**1. CIDEr phụ thuộc số câu tham chiếu.** CIDEr lấy trọng số TF-IDF từ chính tập được chấm và
so n-gram với *mọi* câu tham chiếu của ảnh. `xm3600_test` chỉ có 2,04 câu/ảnh trong khi ba tập
còn lại có đúng 5,00, nên điểm của nó bị kéo xuống một cách hệ thống. **Thấp hơn ở đây không
có nghĩa là mô hình kém hơn trên tập đó.**

**2. `ktvic_test` là tập dễ nhất, không phải tập mô hình giỏi nhất.** Nó cho CIDEr cao nhất
(E5: 65,0) — cao hơn cả `openviic_test` (60,5) dù mô hình train trên OpenViIC. Lý do nằm ở ba
con số: chỉ 157 ảnh, câu ngắn nhất (12,1 âm tiết), và **0,4 % âm tiết nằm ngoài tập train** —
gần như không có từ nào lạ. Câu càng ngắn và từ vựng càng trùng thì n-gram càng dễ khớp.

**3. Hai tập nhỏ có phương sai lớn.** `ktvic_test` 157 ảnh và `uitviic_test` 231 ảnh. Chênh
lệch vài điểm CIDEr giữa hai mô hình trên hai tập này **không kết luận được gì**; chỉ
`openviic_test` (2.001 ảnh) và `xm3600_test` (3.600 ảnh) đủ lớn để so.

Bảng trên cho ví dụ rõ nhất: độ lệch chuẩn của E2 trên `ktvic` là **6,96**, lớn hơn cả khoảng
cách giữa E2 và E4 trên tập đó (+8,37 nhưng chỉ bằng 1,2σ). Trên `ktvic`, chênh lệch E5 − E4 chỉ
là +1,14 (0,4σ) trong khi ở `openviic` là +4,61 (6,5σ) — `ktvic` không phân biệt được hai mô
hình mà mọi tập khác đều phân biệt rõ. Dùng `ktvic` để xếp hạng mô hình là sai.

## `uitviic_test` thấp bất thường, và đó là kết quả có ý nghĩa

CIDEr, beam3, α = 0,8, trung bình ± độ lệch chuẩn trên 3 seed:

| Mô hình | `ktvic` | `openviic` | `xm3600` | `uitviic` |
|---|---|---|---|---|
| E1 (resnet50 + LSTM) | 54,76 ± 2,10 | 48,02 ± 0,89 | 20,31 ± 0,70 | **7,87 ± 0,88** |
| E2 (resnet50 + Transformer) | 55,53 ± 6,96 | 46,99 ± 0,59 | 21,94 ± 0,22 | **11,90 ± 1,72** |
| E3 (clip_b32 + LSTM) | 61,06 ± 2,72 | 52,85 ± 0,25 | 26,61 ± 0,51 | **8,08 ± 0,94** |
| E4 (clip_b32 + Transformer) | 63,90 ± 2,67 | 55,87 ± 0,51 | 29,86 ± 0,56 | **14,69 ± 0,97** |
| E5 (clip_b16 + Transformer) | 65,04 ± 1,64 | **60,49 ± 0,70** | **31,87 ± 0,81** | **16,28 ± 1,84** |

`uitviic_test` cho CIDEr thấp hơn cả `xm3600_test`, **dù** tỉ lệ từ ngoài tập train của nó
(14,8 %) thấp hơn nhiều so với `xm3600_test` (41,1 %) và nó có 5 câu/ảnh thay vì 2. Vậy nguyên
nhân không phải từ vựng lạ hay thiếu tham chiếu.

Giải thích hợp lý: UIT-ViIC là tập ảnh **thể thao**, còn OpenViIC là cảnh sinh hoạt chung. Mô
hình vẫn sinh tiếng Việt đúng ngữ pháp bằng những từ nó biết, nhưng **nói về sai thứ** — tả cảnh
chung chung trong khi câu tham chiếu tả động tác thể thao cụ thể. Đây là lệch miền về **nội
dung**, không phải về từ vựng, và nó là bằng chứng tốt cho phần Limitations.

Đáng chú ý: so với E3 cùng decoder, E5 cải thiện `uitviic` mạnh nhất theo tỉ lệ
(8,08 → 16,28, tức **+101 %**) trong khi `openviic` chỉ +14 %. Việc đổi decoder cũng vậy: lợi
ích lớn nhất của Transformer nằm ở `uitviic` trong cả hai trường hợp encoder (xem
[chon_decoder.md](chon_decoder.md)). Mô hình mạnh hơn — dù mạnh ở encoder hay ở decoder — giúp
nhiều nhất chính ở nơi lệch miền nặng nhất.

## Khi viết báo cáo

- So mô hình với mô hình **trong cùng một cột**, đừng so giữa các cột.
- Dùng `openviic_test` làm số chính (in-domain, 2.001 ảnh), `xm3600_test` làm số tổng quát hóa.
- Nêu rõ `ktvic_test` và `uitviic_test` nhỏ, chỉ dùng để minh họa xu hướng.
- Nêu rõ `xm3600_test` có 2,04 câu/ảnh nên CIDEr của nó không cùng thang với ba tập kia.

Số trong bảng là beam3 với **α = 0,8**, chốt bằng cách quét trên `openviic_val` đúng như
`plan/PLAN.md` yêu cầu — xem [chon_alpha.md](chon_alpha.md). Đừng so số ở α = 0,8 với số ở
α = 0 từ bản nháp cũ: mức tăng không đều, nên trộn hai α vào một bảng là so sai.
`make_tables.py` sẽ báo động nếu điều đó xảy ra.

**Và đây là bẫy thứ tư, nặng nhất khi so với bản nháp cũ:** đổi từ α = 0 sang α = 0,8 làm
`openviic` và `xm3600` **tăng** (+1,6 đến +2,4 và +1,0) nhưng `ktvic` và `uitviic` **giảm**
(−4,2 và −1,7). Mô hình không hề kém đi. α = 0,8 làm câu sinh ra dài hơn (13,9 → 15,1 âm tiết),
mà `ktvic` (12,1 âm tiết/câu) và `uitviic` (13,3) có câu tham chiếu **ngắn** nhất, còn `openviic`
(17,9) và `xm3600` (18,0) có câu dài. α được chọn trên `openviic_val` nên độ dài sinh ra căn theo
OpenViIC và lệch với hai tập câu ngắn. Dấu của hiệu ứng đi theo độ dài câu tham chiếu, đơn điệu
qua cả bốn tập — chi tiết ở [chon_alpha.md](chon_alpha.md).

Xem thêm [chon_decoder.md](chon_decoder.md).
