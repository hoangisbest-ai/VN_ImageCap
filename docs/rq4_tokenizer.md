# RQ4 — So sánh Tokenizer: Âm tiết, Từ ghép và BPE

Câu hỏi nghiên cứu: trên cùng bộ mã hóa ảnh `clip_b32` và bộ giải mã Transformer (`d_model=512`, 3 lớp, 8 đầu), việc thay đơn vị tách từ từ **âm tiết** (`E4`) sang **từ ghép tiếng Việt** (`E8`, `pyvi`) hoặc **BPE** (`E9`, SentencePiece) có cải thiện chất lượng sinh chú thích không?

## 1. Thiết lập thí nghiệm

Cả ba cấu hình giữ nguyên toàn bộ kiến trúc Transformer, đặc trưng `clip_b32`, siêu tham số tối ưu hóa (`AdamW`, `lr=3e-4`, `batch_size=128`, `max_epochs=30`, `patience=5`, `label_smoothing=0.1`) và tập train `openviic_train` (`8.478` ảnh / `38.288` câu sạch), chỉ thay tệp `tokenizer`:

| Thí nghiệm | Config | Tokenizer | Kích thước từ vựng | Số seed | Giải mã test |
|---|---|---|---:|---:|---|
| `E4` | `configs/E4.yaml` | `artifacts/tok_syllable.json` | 1.918 | 3 | `beam3`, α = 0,8 |
| `E8` | `configs/E8.yaml` | `artifacts/tok_word.json` (`pyvi`) | 2.435 | 1 | `beam3`, α = 0,8 |
| `E9` | `configs/E9.yaml` | `artifacts/tok_bpe.json` (SentencePiece) | 3.000 | 1 | `beam3`, α = 0,8 |

- Quá trình train (seed 1): `E4_s1` đạt đỉnh `val/CIDEr` **53,56** (epoch 9, dừng sớm epoch 14); `E8_s1` đạt đỉnh **53,13** (epoch 8, dừng sớm epoch 13); `E9_s1` đạt đỉnh **54,63** (epoch 8, dừng sớm epoch 13).

## 2. Kết quả trên 4 tập kiểm thử

*(Số `E4` gồm trung bình ± đlc 3 seed từ `report/tables/results.md`, kèm `E4_s1` ở `report/rq3_nhap.md` để đối chiếu cùng seed 1).*

| Tập kiểm thử | Mô hình | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|---:|
| `openviic_test` | `E4` (3 seed) | 70,11 ± 0,50 | 54,81 ± 0,26 | 42,17 ± 0,27 | 31,96 ± 0,32 | 55,87 ± 0,51 | 45,70 ± 0,16 |
| | `E4_s1` (seed 1) | – | – | – | – | 55,98 | – |
| | `E8` (từ ghép, s1) | 70,89 | 55,72 | 43,02 | 32,81 | 56,60 | 46,32 |
| | `E9` (BPE, s1) | **71,27** | **56,26** | **43,75** | **33,63** | **57,09** | **46,54** |
| `xm3600_test` | `E4` (3 seed) | 38,34 ± 0,39 | 23,16 ± 0,19 | 14,42 ± 0,09 | 8,98 ± 0,06 | 29,86 ± 0,56 | 28,09 ± 0,22 |
| | `E4_s1` (seed 1) | – | – | – | – | 29,92 | – |
| | `E8` (từ ghép, s1) | 38,42 | 23,14 | 14,26 | 8,81 | 29,79 | 27,84 |
| | `E9` (BPE, s1) | **38,54** | **23,39** | **14,57** | **9,11** | **30,88** | **28,26** |
| `ktvic_test` | `E4` (3 seed) | 50,58 ± 1,11 | 37,01 ± 0,65 | 27,20 ± 0,24 | 20,18 ± 0,24 | 63,90 ± 2,67 | 42,00 ± 0,81 |
| | `E4_s1` (seed 1) | – | – | – | – | 66,51 | – |
| | `E8` (từ ghép, s1) | **53,36** | **38,33** | 27,51 | 19,76 | 69,28 | **44,08** |
| | `E9` (BPE, s1) | 50,97 | 37,53 | **27,74** | **20,59** | **70,10** | 44,05 |
| `uitviic_test` | `E4` (3 seed) | **31,80 ± 0,75** | 21,25 ± 0,69 | 14,74 ± 0,72 | 9,47 ± 0,44 | 14,69 ± 0,97 | 31,94 ± 0,69 |
| | `E4_s1` (seed 1) | – | – | – | – | 13,67 | – |
| | `E8` (từ ghép, s1) | 30,07 | 19,74 | 13,50 | 8,32 | 12,67 | 31,03 |
| | `E9` (BPE, s1) | 31,46 | **21,29** | **15,06** | **9,79** | **15,19** | **32,80** |

## 3. Phân tích và kiểm chứng mức trần OOV

1. **Chênh lệch tổng thể là rất nhỏ, chưa vượt xa nhiễu liên hạt giống:**
   - Trên `openviic_test`, `E9` (`57,09`) chỉ hơn `E8` (`56,60`) **+0,49 CIDEr** và hơn `E4` (`55,87 ± 0,51`) **+1,22 CIDEr** (~2,4× độ lệch chuẩn của `E4`, trong khi `E8` và `E9` mới có 1 seed).
   - Trên tập ngoài miền lớn `xm3600_test`, `E8` (`29,79`) gần như trùng `E4` (`29,86 ± 0,56`), còn `E9` (`30,88`) chỉ nhỉnh hơn **+1,02 CIDEr**.
   - Trên hai tập nhỏ `ktvic_test` (157 ảnh) và `uitviic_test` (231 ảnh), độ dao động giữa các seed vốn cao (`E4` có đlc 2,67 trên KTVIC; `E4_s1` đạt `66,51` và `13,67`), nên mức `E9` `70,10` / `15,19` chưa thể xem là khác biệt ý nghĩa khi mới chạy 1 seed.

2. **Tất cả tokenizer đều được chấm công bằng theo âm tiết, và khoảng cách một phần đến từ mức trần OOV:**
   - Trong `src/eval/caption_metrics.py`, cả câu dự đoán lẫn câu tham chiếu đều qua `normalize()` trước khi tính metric (`_`, dấu câu bị đổi thành khoảng trắng), nên việc `WordTokenizer` sinh từ ghép có `_` (như `xung_quanh`) không làm hỏng n-gram.
   - Thực nghiệm đo mức trần do mảng C kiểm chứng trên `openviic_test` (`docs/ai_usage.md` mục RQ4): khi đưa chính câu tham chiếu qua `decode(encode(·))` rồi chấm bằng `caption_metrics`:

| Tokenizer | Tỉ lệ `<unk>` | Trần trên toàn bộ 2.001 ảnh | Trần trên 1.741 ảnh sạch OOV |
|---|---:|---:|---:|
| `tok_bpe` (`E9`) | **0,00%** | **247,88** | **249,54** |
| `tok_syllable` (`E4`) | 0,53% | 242,36 | **249,54** |
| `tok_word` (`E8`) | 1,07% | 237,36 | **249,54** |

   - Trên 1.741 ảnh không chứa `<unk>`, cả ba tokenizer đạt **đúng cùng một mức trần 249,54**; toàn bộ chênh lệch `~10 CIDEr` ở cột toàn tập (`247,88` so với `237,36`) đến từ 260 ảnh có từ ngoài từ điển (từ ghép theo `min_freq=5` có tỉ lệ `<unk>` gấp đôi âm tiết, còn BPE tách được subword nên không bao giờ OOV).

3. **Kết luận RQ4:**
   - Trên bài toán sinh chú thích tiếng Việt với `clip_b32` + Transformer, **tách từ ghép (`E8`) không đem lại lợi thế rõ rệt so với âm tiết (`E4`)** mà lại tăng gấp đôi tỉ lệ `<unk>` (`1,07%` vs `0,53%`) và phụ thuộc công cụ `pyvi`.
   - **BPE (`E9`) cho điểm nhỉnh nhất trên cả 4 tập test** (`57,09` trên OpenViIC, `30,88` trên XM3600), chủ yếu nhờ loại bỏ hoàn toàn `<unk>` (0,00% OOV) nhưng chênh lệch thực tế nhỏ (~1 CIDEr trên tập lớn) và mới kiểm ở 1 seed. Do đó, lựa chọn **tách âm tiết (`tok_syllable`) làm chuẩn mặc định cho `E1–E7`** là hợp lý, đơn giản và ít phụ thuộc nhất.
