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
(E5: 71,2) — cao hơn cả `openviic_test` (57,6) dù mô hình train trên OpenViIC. Lý do nằm ở ba
con số: chỉ 157 ảnh, câu ngắn nhất (12,1 âm tiết), và **0,4 % âm tiết nằm ngoài tập train** —
gần như không có từ nào lạ. Câu càng ngắn và từ vựng càng trùng thì n-gram càng dễ khớp.

**3. Hai tập nhỏ có phương sai lớn.** `ktvic_test` 157 ảnh và `uitviic_test` 231 ảnh. Chênh
lệch vài điểm CIDEr giữa hai mô hình trên hai tập này **không kết luận được gì**; chỉ
`openviic_test` (2.001 ảnh) và `xm3600_test` (3.600 ảnh) đủ lớn để so.

## `uitviic_test` thấp bất thường, và đó là kết quả có ý nghĩa

| Mô hình | `ktvic` | `openviic` | `xm3600` | `uitviic` |
|---|---|---|---|---|
| E1 (resnet50 + LSTM) | 54,26 | 46,60 | 20,30 | **8,32** |
| E3 (clip_b32 + LSTM) | 68,00 | 51,05 | 25,20 | **9,56** |
| E5 (clip_b16 + Transformer) | 70,14 | 57,81 | 30,75 | **16,97** |

`uitviic_test` cho CIDEr thấp hơn cả `xm3600_test`, **dù** tỉ lệ từ ngoài tập train của nó
(14,8 %) thấp hơn nhiều so với `xm3600_test` (41,1 %) và nó có 5 câu/ảnh thay vì 2. Vậy nguyên
nhân không phải từ vựng lạ hay thiếu tham chiếu.

Giải thích hợp lý: UIT-ViIC là tập ảnh **thể thao**, còn OpenViIC là cảnh sinh hoạt chung. Mô
hình vẫn sinh tiếng Việt đúng ngữ pháp bằng những từ nó biết, nhưng **nói về sai thứ** — tả cảnh
chung chung trong khi câu tham chiếu tả động tác thể thao cụ thể. Đây là lệch miền về **nội
dung**, không phải về từ vựng, và nó là bằng chứng tốt cho phần Limitations.

Đáng chú ý: E5 cải thiện `uitviic` mạnh nhất theo tỉ lệ (9,56 → 16,97, tức +77 %) so với
`openviic` (+13 %). Đặc trưng ảnh mạnh hơn giúp nhiều nhất chính ở nơi lệch miền nặng nhất.

## Khi viết báo cáo

- So mô hình với mô hình **trong cùng một cột**, đừng so giữa các cột.
- Dùng `openviic_test` làm số chính (in-domain, 2.001 ảnh), `xm3600_test` làm số tổng quát hóa.
- Nêu rõ `ktvic_test` và `uitviic_test` nhỏ, chỉ dùng để minh họa xu hướng.
- Nêu rõ `xm3600_test` có 2,04 câu/ảnh nên CIDEr của nó không cùng thang với ba tập kia.

Số trong bảng là beam3 với α = 0,0. **α chưa được chọn trên val** như `plan/PLAN.md` yêu cầu —
phải làm trước khi chốt số cuối. Xem thêm [chon_decoder.md](chon_decoder.md).
