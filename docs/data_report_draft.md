# Báo cáo Kỹ thuật: Tiền xử lý Dữ liệu, Tokenization và Hệ thống Đánh giá

Tài liệu này tổng hợp toàn bộ quy trình chuẩn bị dữ liệu, chuẩn hóa văn bản, khử trùng lặp SSCD, thiết kế hệ thống tokenizer (Syllable, Syllable RQ3, Word, BPE), bộ độ đo đánh giá hai chiều và khung demo cho Đề tài Chú thích ảnh và Tìm ảnh bằng tiếng Việt với đặc trưng CLIP.

---

## 1. Tổng quan Dữ liệu & Quy trình Làm sạch

### 1.1 Các tập dữ liệu nguồn
- **UIT-OpenViIC**: Bộ dữ liệu chú thích ảnh tiếng Việt chính thức của đề tài (13,100 ảnh gốc; sau lọc trùng SSCD còn 8,478 train / 2,011 val / 2,001 test).
- **UIT-ViIC**: Bộ dữ liệu chú thích ảnh tiếng Việt miền thể thao, chia thành các tập `train`, `val`, `test` (đã làm sạch câu $< 3$ âm tiết và câu trùng trong cùng ảnh).
- **COCO-Vi**: Bản dịch tiếng Việt từ MS-COCO 2017 (`train2017` sau lọc trùng còn 114,436 ảnh; `val2017` 5,000 ảnh), phục vụ huấn luyện tiền đề cho RQ3.
- **KTVIC**: Tập dữ liệu thực nghiệm độc lập dùng cho đánh giá độ tổng quát hóa ngoài miền (`ktvic_test` sau lọc trùng còn 157 ảnh sạch / 558 ảnh gốc).
- **XM3600 (Crossmodal-3600 vi)**: Tập đánh giá chuẩn quốc tế đa ngôn ngữ (3,600 ảnh, 7,350 câu tiếng Việt).

### 1.2 Tiền xử lý và Chuẩn hóa Văn bản (Chuẩn G1 & G3)
1. **Chuẩn hóa Unicode & Dấu thanh tiếng Việt**:
   - Ép chuẩn chuỗi ký tự về dạng Unicode dựng sẵn `NFC`, gộp khoảng trắng và bỏ câu rỗng.
   - Thống nhất phong cách đặt dấu thanh tiếng Việt về chuẩn hiện đại (`òa, óa, úy` thay vì `oà, oá, uỳ`) thông qua `normalize_tone`.
   - Khi tokenize hoặc chấm điểm (`normalize`), chuyển chữ thường, đổi `_` về khoảng trắng và bỏ dấu câu.
2. **Khử trùng lặp SSCD (Cosine $\ge 0.80$)**:
   - Xem chi tiết số liệu đối sánh và 20 cặp cận biên (`0.75–0.80`) tại `docs/dedup_report.md`.
   - Loại 610 ảnh trùng khỏi `openviic_train`, 401 ảnh trùng khỏi `ktvic_test` (còn 157 ảnh sạch, khớp chính xác mốc ViCLIP-OT), và 3,851 ảnh khỏi `cocovi_train` (gồm ảnh trùng UIT-ViIC theo ID và 4 ảnh trùng với `xm3600_test`).
3. **Định dạng chú thích xuất chuẩn G1**:
   ```json
   {
     "images": [{"id": "00000000782", "file_name": "00000000782.jpg"}],
     "annotations": [{"id": 0, "image_id": "00000000782", "caption": "..."}]
   }
   ```
   Danh sách định danh ảnh cho từng phân tập được chốt tại `data/splits/<dataset>_<split>.txt`, dữ liệu ảnh và annotations đặt tại Kaggle Private Dataset `vicap-data`.

---

## 2. Thống kê Chi tiết Corpus (sau lọc trùng SSCD)

Trích từ `docs/data_stats.md`:

| Tập dữ liệu | Số lượng ảnh | Số câu chú thích | Độ dài TB (âm tiết) | Phân vị p95 | Độ dài lớn nhất | Dung lượng từ vựng ($\ge 5$) | Tỉ lệ trùng lặp | Lệch dấu thanh trước xử lý |
|---|---|---|---|---|---|---|---|---|
| `openviic_train` | 8,478 | 38,288 | 17.30 | 28.0 | 127 | 1,919 | 0.27% | 0.036% |
| `openviic_val` | 2,011 | 10,002 | 18.65 | 32.0 | 83 | 1,189 | 0.49% | 0.043% |
| `openviic_test` | 2,001 | 10,001 | 17.86 | 27.0 | 50 | 1,063 | 0.16% | 0.042% |
| `ktvic_test` | 157 | 785 | 12.13 | 15.0 | 21 | 263 | 1.15% | 0.341% |
| `uitviic_test` | 231 | 1,155 | 12.32 | 16.0 | 25 | 192 | 16.28% | 0.042% |
| `xm3600_test` | 3,600 | 7,350 | 18.01 | 30.0 | 66 | 1,536 | 0.00% | 0.149% |
| `cocovi_train` | 114,436 | 572,481 | 12.80 | 19.0 | 69 | 4,298 | 5.20% | 0.376% |
| `cocovi_val` | 5,000 | 25,014 | 12.77 | 19.0 | 60 | 1,665 | 1.34% | 0.396% |

**Nhận xét**:
- Độ dài $p_{95}$ của `openviic_train` là **28.0** âm tiết (`openviic_test` là 27.0, `openviic_val` là 32.0). Với `max_len = 32` trong thiết kế chung, >95% câu train và test được giữ nguyên vẹn; có thể cân nhắc 32 hoặc 36 nếu muốn bao phủ thêm câu dài trên val.
- Tổng tỉ lệ lệch dấu thanh kiểu cũ trên toàn bộ corpus là **0.335%** (< 0.5%), vẫn giữ `unify_tone=True` trong `normalize()` để đảm bảo đồng nhất tuyệt đối.

---

## 3. Kiến trúc Phân rã Từ vựng (Tokenization - Chuẩn G3 & Phục vụ RQ4)

Các tokenizer kế thừa từ `BaseTokenizer`, giữ cố định 4 ID đặc biệt chuẩn G3:
- `<pad>`: ID 0 · `<bos>`: ID 1 · `<eos>`: ID 2 · `<unk>`: ID 3

| Tiêu chí | Syllable Tokenizer | Word Tokenizer (`pyvi`) | BPE Tokenizer (`SentencePiece`) |
|---|---|---|---|
| **Tệp Artifact** | `artifacts/tok_syllable.json` | `artifacts/tok_word.json` | `artifacts/tok_bpe.json` + `.model` |
| **Kích thước từ vựng** | 1,918 (min freq $\ge 5$) | 2,435 (min freq $\ge 5$) | 3,000 |
| **Nguồn build** | `openviic_train` (38,288 câu sạch) | `openviic_train` (38,288 câu sạch) | `openviic_train` (38,288 câu sạch) |
| **Xử lý từ hiếm / OOV** | Gán `<unk>` cho âm tiết ngoài từ điển | Từ ghép giữ dấu `_`, gán `<unk>` cho từ ngoài từ điển | Tách subword nhỏ hơn, độ bao phủ ký tự 100% |
| **Ghi chú** | Dùng cho thí nghiệm E1–E5 | Lưu kèm cache `artifacts/openviic_wordseg.json` | Dùng cho ablation E9 |

*(Ngoài ra, `artifacts/tok_syllable_rq3.json` với **4,591** tokens được xây dựng từ hợp của `cocovi_train` + `openviic_train` (610,769 câu) để phục vụ E6 và E7).*

---

## 4. Hệ thống Đánh giá & Demo (`src/eval/`, `src/evaluate.py`, `app/demo.py`)
- **Captioning Metrics (G8)**: `BLEU-1..4`, `CIDEr`, `ROUGE-L` (chuẩn hóa âm tiết qua `normalize()`, thang điểm $0 - 100$).
- **Retrieval Metrics (G8)**: `t2i_r1/5/10`, `i2t_r1/5/10`, `mean`.
- **Evaluation CLI**: `python -m src.evaluate --run <run> --split <split> --decode <greedy|beam3|beam5> --alpha <val>`.
- **Demo Gradio**: `app/demo.py` cung cấp sẵn 2 tab Tìm ảnh & Sinh chú thích, sẵn sàng nhận `--checkpoint` (Mảng B) và `--features` (Mảng C).
