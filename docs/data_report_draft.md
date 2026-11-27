# Báo cáo Kỹ thuật: Tiền xử lý Dữ liệu, Tokenization và Hệ thống Đánh giá

Tài liệu này tổng hợp toàn bộ quy trình chuẩn bị dữ liệu, chuẩn hóa văn bản, thiết kế hệ thống tokenizer (Syllable, Syllable RQ3, Word, BPE), bộ độ đo đánh giá hai chiều và giao diện ứng dụng cho Đề tài Chú thích ảnh và Tìm ảnh bằng tiếng Việt với đặc trưng CLIP.

---

## 1. Tổng quan Dữ liệu & Quy trình Làm sạch

### 1.1 Các tập dữ liệu nguồn
- **UIT-OpenViIC**: Bộ dữ liệu chú thích ảnh tiếng Việt chính thức của đề tài (13,100 ảnh, 61,239 câu sau chuẩn hóa; phân tập `train` / `val` / `test`).
- **UIT-ViIC**: Bộ dữ liệu chú thích ảnh tiếng Việt miền thể thao, chia thành các tập `train`, `val`, `test` (làm sạch câu $< 3$ âm tiết và câu trùng trong cùng ảnh).
- **COCO-Vi**: Bản dịch tiếng Việt từ MS-COCO 2017 (`train2017`, `val2017`), phục vụ huấn luyện tiền đề cho RQ3.
- **KTVIC**: Tập dữ liệu thực nghiệm độc lập dùng cho đánh giá độ tổng quát hóa ngoài miền.
- **XM3600 (Crossmodal-3600 vi)**: Tập đánh giá chuẩn quốc tế đa ngôn ngữ (lọc phần tiếng Việt `vi`) cho bài toán tìm kiếm ảnh và chú thích ảnh.

### 1.2 Tiền xử lý và Chuẩn hóa Văn bản (Chuẩn G1 & G3)
1. **Chuẩn hóa Unicode & Dấu thanh tiếng Việt**:
   - Ép chuẩn chuỗi ký tự về dạng Unicode dựng sẵn `NFC` (`unicodedata.normalize('NFC', text)`), gộp khoảng trắng và loại bỏ câu rỗng.
   - Thống nhất phong cách đặt dấu thanh tiếng Việt về chuẩn hiện đại (`òa, óa, úy` thay vì `oà, oá, uỳ`) thông qua `normalize_tone`.
   - Khi tokenize hoặc chấm điểm (`normalize`), chuyển chữ thường, đổi `_` về khoảng trắng và bỏ dấu câu.
2. **Khử trùng lặp nội bộ & liên tập (Deduplication)**:
   - Lọc câu $< 3$ âm tiết và câu lặp nguyên văn trong cùng một ảnh trên UIT-ViIC.
   - Kịch bản `scripts/dedup_sscd.py` khử trùng lặp ảnh giữa các tập train (`openviic_train`, `cocovi_train`) với các tập `val`/`test` qua đặc trưng SSCD (`sscd_disc_mixup.torchscript.pt`, ngưỡng cosine $\ge 0.8$), đồng thời loại bỏ ảnh trùng của UIT-ViIC khỏi COCO train theo ID.
3. **Định dạng chú thích xuất chuẩn G1**:
   Mọi tập dữ liệu sau xử lý được xuất dưới định dạng JSON chuẩn hóa (`dev` của OpenViIC được quy chuẩn thành `val`):
   ```json
   {
     "images": [
       {"id": "00000000782", "file_name": "00000000782.jpg"}
     ],
     "annotations": [
       {"id": 0, "image_id": "00000000782", "caption": "một con phố vắng vẻ có một tán cây lớn che ngang"}
     ]
   }
   ```
   Danh sách định danh ảnh cho từng phân tập được lưu trữ tại `data/splits/<dataset>_<split>.txt`. Bộ ảnh và annotations chuẩn hóa được đóng gói vào Kaggle Private Dataset `vicap-data` (`images/<dataset>/<image_id>.<ext>` và `annotations/<dataset>_<split>.json`).

---

## 2. Thống kê Chi tiết Corpus

Bảng số liệu thống kê được tính toán từ các tập chú thích chuẩn hóa (trích từ `docs/data_stats.md`):

| Tập dữ liệu | Số lượng ảnh | Số câu chú thích | Độ dài TB (âm tiết) | Phân vị p95 | Độ dài lớn nhất | Dung lượng từ vựng ($\ge 5$) | Tỉ lệ trùng lặp | Lệch dấu thanh trước xử lý |
|---|---|---|---|---|---|---|---|---|
| `openviic_train` | 9,088 | 41,236 | 17.30 | 28.0 | 127 | 1,951 | 0.32% | 0.036% |
| `openviic_val` | 2,011 | 10,002 | 18.65 | 32.0 | 83 | 1,189 | 0.49% | 0.043% |
| `openviic_test` | 2,001 | 10,001 | 17.86 | 27.0 | 50 | 1,063 | 0.16% | 0.042% |
| `ktvic_test` | 558 | 2,790 | 12.12 | 15.0 | 21 | 449 | 1.97% | 0.414% |
| `uitviic_test` | 231 | 1,155 | 12.32 | 16.0 | 25 | 192 | 16.28% | 0.042% |
| `xm3600_test` | 3,600 | 7,350 | 18.01 | 30.0 | 66 | 1,536 | 0.00% | 0.149% |
| `cocovi_train` | 118,287 | 591,753 | 12.81 | 19.0 | 69 | 4,340 | 5.69% | 0.369% |
| `cocovi_val` | 5,000 | 25,014 | 12.77 | 19.0 | 60 | 1,665 | 1.34% | 0.396% |

**Nhận xét**:
- Tập chính **UIT-OpenViIC** có câu mô tả chi tiết hơn đáng kể (`mean` ~17.3–18.7 âm tiết) so với `cocovi`, `ktvic` và `uitviic` (~12.1–12.8 âm tiết).
- Giá trị phân vị $p_{95}$ của `openviic_train` là **28.0** âm tiết, `openviic_test` là **27.0**, và `openviic_val` là **32.0** (với token ghép độ dài chuỗi giảm còn ~12.8). Nhóm có thể cân nhắc giữ `max_len = 32` hoặc tăng nhẹ lên `36` nếu cần bao phủ hết đuôi câu dài trên `openviic_val`.
- Tổng tỉ lệ lệch dấu thanh kiểu cũ trên toàn bộ corpus chỉ ở mức **0.327%** (< 0.5%), tuy nhiên vẫn bật `unify_tone=True` trong `normalize()` để bảo đảm đồng nhất hoàn toàn.

---

## 3. Kiến trúc Phân rã Từ vựng (Tokenization - Chuẩn G3 & Phục vụ RQ4)

Đề tài triển khai và đóng gói các chiến lược tokenization kế thừa từ `BaseTokenizer`, tuân thủ quy ước 4 ID đặc biệt chuẩn G3:
- `<pad>`: ID 0 · `<bos>`: ID 1 · `<eos>`: ID 2 · `<unk>`: ID 3

### 3.1 Bảng So sánh Chiến lược Tokenizer (xây dựng trên `openviic_train`)
| Tiêu chí | Syllable Tokenizer | Word Tokenizer (`pyvi`) | BPE Tokenizer (`SentencePiece`) |
|---|---|---|---|
| **Tệp Artifact** | `artifacts/tok_syllable.json` | `artifacts/tok_word.json` | `artifacts/tok_bpe.json` + `.model` |
| **Kích thước từ vựng** | 1,950 (min freq $\ge 5$) | 2,496 (min freq $\ge 5$) | 3,000 |
| **Nguyên lý phân tách** | Tách theo từng âm tiết tiếng Việt đơn lẻ | Ghép từ phức / từ ghép thành từ nguyên khối (`đàn_ông`, `xe_đạp`) | Phân rã subword dựa trên tần suất cặp ký tự/byte |
| **Độ dài token TB/câu mẫu** | 15.8 tokens | 12.8 tokens (ngắn nhất) | 17.5 tokens |
| **Xử lý từ hiếm / OOV** | Gán `<unk>` cho âm tiết ngoài từ điển | Gán `<unk>` cho từ ngoài từ điển (khớp roundtrip 100.00% trên `openviic_train` đến mức `<unk>`) | Phân tách thành subword nhỏ hơn; độ bao phủ ký tự 100% |
| **Ghi chú triển khai** | Dùng cho thí nghiệm E1–E5 | Lưu thêm `artifacts/openviic_wordseg.json` để tránh tách lại | Dùng cho ablation E9 |

*(Ngoài ra, bộ từ điển âm tiết mở rộng `artifacts/tok_syllable_rq3.json` với **4,641** tokens được xây dựng từ hợp của `cocovi_train` + `openviic_train` để phục vụ thí nghiệm RQ3: E6, E7).*

---

## 4. Hệ thống Đánh giá Toàn diện (Evaluation Framework - Chuẩn G8)

### 4.1 Bộ độ đo Chú thích ảnh (Image Captioning Metrics)
Tất cả các chỉ số đo lường chất lượng câu sinh được quy chuẩn về thang điểm $0 - 100$ sau khi chuẩn hóa âm tiết (`normalize`):
- **BLEU-1, BLEU-2, BLEU-3, BLEU-4**: Đo mức độ trùng khớp n-gram giữa câu dự đoán và tập câu tham chiếu.
- **ROUGE-L**: Đo độ tương đồng chuỗi con chung dài nhất (Longest Common Subsequence).
- **CIDEr**: Đo mức độ đồng thuận ngữ nghĩa có trọng số TF-IDF, là chỉ số chính để chọn checkpoint (`best_val_cider`).

### 4.2 Bộ độ đo Xếp hạng Tìm kiếm hai chiều (Retrieval Metrics)
Được triển khai trong `src/eval/retrieval_metrics.py`, nhận vào ma trận độ tương đồng `sim` (kích thước $N_{captions} \times N_{images}$) và mảng ánh xạ `txt2img`:
1. **Text-to-Image (t2i)**: $\text{t2i\_r1}, \quad \text{t2i\_r5}, \quad \text{t2i\_r10}$
2. **Image-to-Text (i2t)**: $\text{i2t\_r1}, \quad \text{i2t\_r5}, \quad \text{i2t\_r10}$
3. **Mean Retrieval Score**: Trung bình cộng 6 chỉ số trên.

### 4.3 Kịch bản CLI Đánh giá Chuẩn hóa (`src.evaluate`)
Chạy tự động quá trình sinh và chấm điểm với cấu trúc lệnh:
```bash
python -m src.evaluate --run runs/E1_s1 --split openviic_test --decode beam3 --alpha 0.0
```
Kết quả được lưu trữ dưới tệp JSON tại `<run>/results/<split>_<decode>.json`.

---

## 5. Ứng dụng Giao diện Trực quan (Gradio Demo Scaffold `app/demo.py`)

Hệ thống giao diện tương tác hỗ trợ hai thẻ nghiệp vụ chính:
1. **Tìm kiếm ảnh bằng câu tiếng Việt (Text-to-Image Retrieval)**: Nhập truy vấn và tùy chỉnh Top-K kết quả để hiển thị Gallery xếp hạng theo cosine similarity.
2. **Sinh chú thích ảnh tự động (Image Captioning)**: Tải lên hình ảnh và lựa chọn chiến lược giải mã (`greedy`, `beam3`, `beam5`).
- Hiện ở trạng thái scaffold sạch, sẵn sàng tiếp nhận `--checkpoint` (Mảng B) và `--features` (Mảng C).

---

## 6. Danh mục Bàn giao Artifacts

| Tệp / Thư mục | Định dạng | Nội dung bàn giao |
|---|---|---|
| `vicap-data/` *(Kaggle Dataset)* | Images + JSON | Ảnh phẳng theo từng bộ + `annotations/*.json` chuẩn G1 |
| `artifacts/tok_syllable.json` | JSON | Tokenizer âm tiết OpenViIC (vocab: 1,950 tokens) |
| `artifacts/tok_syllable_rq3.json` | JSON | Tokenizer âm tiết COCO-vi + OpenViIC (vocab: 4,641 tokens) |
| `artifacts/tok_word.json` | JSON | Tokenizer từ ghép `pyvi` (vocab: 2,496 tokens) |
| `artifacts/openviic_wordseg.json` | JSON | Cache kết quả tách từ ghép cho `openviic_train` |
| `artifacts/tok_bpe.json`, `tok_bpe.model` | JSON + Binary | BPE Tokenizer SentencePiece (vocab: 3,000 subwords) |
| `data/splits/*.txt` | Text | Danh sách định danh ảnh cho toàn bộ 11 phân tập |
| `data/annotations/*.json` | JSON | Toàn bộ tệp chú thích chuẩn hóa G1 |
| `src/tokenizers/`, `src/eval/`, `src/evaluate.py` | Python | Mã nguồn tokenizer (G3) & đánh giá (G8) |
| `app/demo.py` | Python | Khung ứng dụng Gradio |
| `notebooks/data_preparation.ipynb` | Jupyter Notebook | Toàn bộ quy trình thực nghiệm chuẩn bị dữ liệu và kiểm thử |
