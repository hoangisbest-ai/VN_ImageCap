# Cross-attention của Transformer: nó không sụp, và đó là lời giải cho RQ2

PLAN dòng 88 giao phần cross-attention cho mảng C. Tài liệu này là nửa sau của câu chuyện mà
[hinh_attention.md](hinh_attention.md) mở ra ở nửa đầu: attention của LSTM **sụp về gần như đều**
sau 1–2 từ. Câu hỏi còn lại là Transformer có bị vậy không. **Không.**

## Phép so sánh có điều khiển

Cùng encoder `clip_b32`, cùng 60 ảnh đầu của `openviic_test`, cùng giải mã greedy, cùng cách đo
trên α **thô** (không min–max chuẩn hóa — xem bẫy đã ghi ở `hinh_attention.md`).

| | bước 0 | bước 1 | bước 2 | bước 3 | bước ≥ 4 |
|---|---|---|---|---|---|
| **E3** LSTM — entropy chuẩn hóa | 0,951 | 0,985 | 0,998 | 0,994 | **0,998** |
| **E3** đỉnh / mức đều | 3,54× | 1,98× | 1,26× | 1,29× | **1,17×** |
| **E4** Transformer — entropy chuẩn hóa | 0,715 | 0,705 | 0,764 | 0,792 | **0,775** |
| **E4** đỉnh / mức đều | 9,66× | 10,38× | 8,81× | 7,98× | **8,37×** |

Entropy chuẩn hóa chia cho `log T`, nên 1,000 là phân bố đều hoàn hảo. Đọc hai dòng cuối:
**LSTM về 1,17× mức đều và entropy 0,998 — tức gần như không chọn gì nữa; Transformer giữ
8,37× và entropy 0,775 suốt câu.**

Đo trên từng ảnh của 12 ảnh đã chọn cho báo cáo cũng cho cùng kết luận, với biên rất rộng:

| ảnh | E3 (LSTM) | E4 (Transformer) |
|---|---|---|
| `00000008718` | 2,81× | **13,50×** |
| `00000009370` | 2,69× | **16,63×** |

## Vì sao điều này trả lời RQ2

Chú ý của decoder lên đặc trưng ảnh là `z = Σᵢ αᵢ · encᵢ`. Khi α tiến về phân bố đều thì `z`
tiến về **vector ảnh gộp chung**, giống nhau ở mọi bước sinh từ. Nghĩa là sau một hai từ đầu,
"LSTM + attention" hoạt động gần như "LSTM trên một vector ảnh tĩnh" — cơ chế attention còn đó
nhưng thôi không còn chọn lọc.

Transformer thì chọn lại vùng ảnh ở **mọi** bước. Đó là lời giải cơ chế cho con số của RQ2:
trên `clip_b32`, Transformer hơn LSTM **+3,18 CIDEr val** và **+3,03 trên `openviic_test`**
(+5,9σ) — xem [chon_decoder.md](chon_decoder.md). Và nó khớp với mảnh ghép còn lại: trên
`resnet50` (49 ô, đặc trưng nghèo hơn) hai decoder **hòa** in-domain, vì ở đó không có nhiều
thứ để mà chọn.

## Hai điều phải nói rõ kẻo đọc quá số liệu

**1. 8,37× là chặn dưới, không phải giá trị thật.** `TransformerDecoder.step` trả
cross-attention đã **trung bình trên 8 head**. Các head đỉnh ở những chỗ khác nhau, nên bản
trung bình phẳng hơn bất kỳ head riêng lẻ nào. Độ tập trung thật của từng head cao hơn con số
này. Điều đó làm kết luận mạnh thêm chứ không yếu đi.

**2. Đừng so cột "đỉnh / mức đều" giữa hai encoder khác T.** Chỉ số này tự động lớn lên theo số
token, vì mức đều là `1/T`. E5 (`clip_b16`, T = 197) cho 25–32× nhưng không có nghĩa nó tập
trung gấp ba E4 (T = 50). Chỉ **entropy chuẩn hóa** so được, và theo thước đó E5 vẫn tập trung
hơn E4 một chút:

| | bước 0 | bước 1 | bước ≥ 4 |
|---|---|---|---|
| E4 (`clip_b32`, T = 50) | 0,715 | 0,705 | 0,775 |
| E5 (`clip_b16`, T = 197) | 0,627 | 0,639 | ~0,67 |

Cùng chiều với cách giải thích ở trên: đặc trưng càng giàu ô thì chú ý càng có chỗ để chọn.

## Trọng số CLS: đã loại trừ cách giải thích thứ ba

Với `clip_b32`, α trải trên 50 token = 1 CLS + 49 ô ảnh. Nếu mô hình dồn trọng số vào CLS (một
vector tóm tắt toàn ảnh) thì bản đồ 49 ô trông phẳng *trong khi* α thật sự rất tập trung — kết
luận sẽ ngược hẳn. Nên phải đo riêng:

| | trọng số CLS, bước 0 | bước 6 | mức đều (1/50) |
|---|---|---|---|
| E3 (LSTM) | 0,018 | 0,021 | 0,020 |
| E4 (Transformer) | 0,024 | 0,080 | 0,020 |

E3 nằm **đúng mức đều** ở mọi bước, nên bản đồ phẳng của nó là phẳng thật, không phải do CLS hút
trọng số. E4 đặt lên CLS nhiều hơn mức đều (tới 4× ở bước 6) nhưng vẫn là phần rất nhỏ của tổng,
nên 8,37× của nó cũng không phải hiệu ứng của CLS.

## Hình đã sinh

12 hình `report/figures/attn_xattn_E4_s1_<image_id>.png`, trên **đúng 12 ảnh** đã dùng cho bộ
LSTM, để báo cáo đặt cạnh nhau từng đôi:

- `openviic_test`: `00000008718` · `00000009370` · `00000005474` (chú thích tốt) ·
  `00000005414` · `00000007494` · `00000001084` (chú thích kém)
- `xm3600_test`: `b5c89db55b6c4d21` · `96b9579cd2e97de7` · `ccf3369b8a28780f` (tốt) ·
  `0d99f7332e5714ac` · `109c8cd4db8fbf4b` · `1a023cfa4e6b7129` (kém)

Sinh bằng:

```bash
python scripts/plot_attention.py --ckpt runs/E4_s1/best.pt --dataset openviic     --image-dir <root>/images/openviic --feat-root <feat> --image-ids <id>...
```

Tên file mang tiền tố theo `model.type` (`attn_lstm_` / `attn_xattn_`) nên hai bộ hình không
trộn vào nhau. Thang màu neo ở mức đều (`TwoSlopeNorm`, `vcenter = 1`), giống bộ LSTM, nên hai
bộ đọc được bằng cùng một thang.
