# Báo cáo Kỹ thuật: Tiền xử lý Dữ liệu, Tokenization và Hệ thống Đánh giá

Tài liệu này tổng hợp toàn bộ quy trình chuẩn bị dữ liệu, chuẩn hóa văn bản, thiết kế ba họ tokenizer (Syllable, Word, BPE), bộ độ đo đánh giá hai chiều và giao diện ứng dụng cho Đề tài Chú thích ảnh và Tìm ảnh bằng tiếng Việt với đặc trưng CLIP.

---

## 1. Tổng quan Dữ liệu & Quy trình Làm sạch

### 1.1 Các tập dữ liệu nguồn
- **UIT-ViIC**: Bộ dữ liệu chú thích ảnh tiếng Việt chuẩn, được kiểm định kỹ lưỡng, chia thành các tập `train`, `val`, `test`.
- **COCO-Vi**: Bản dịch tiếng Việt mở rộng từ MS-COCO 2017, cung cấp lượng dữ liệu dồi dào cho huấn luyện tiền đề.
- **KTVIC**: Tập dữ liệu thực nghiệm độc lập dùng cho đánh giá độ tổng quát hóa của mô hình sinh chú thích.
- **XM3600 (Crossmodal-3600 vi)**: Tập đánh giá chuẩn quốc tế đa ngôn ngữ cho bài toán tìm kiếm ảnh và chú thích ảnh.

### 1.2 Tiền xử lý và Chuẩn hóa Văn bản (Chuẩn G1 & G3)
1. **Chuẩn hóa Unicode & Dấu thanh tiếng Việt**:
   - Ép chuẩn chuỗi ký tự về dạng Unicode dựng sẵn `NFC` (`unicodedata.normalize('NFC', text)`).
   - Thống nhất phong cách đặt dấu thanh tiếng Việt về chuẩn hiện đại (`òa, óa, úy` thay vì `oà, oá, uỳ`).
   - Xóa bỏ ký tự xuống dòng `\r`, `\n`, khoảng trắng thừa và chuẩn hóa dấu câu.
2. **Khử trùng lặp nội bộ (Deduplication)**:
   - Áp dụng kiểm tra trùng lặp văn bản câu chú thích trong từng ảnh.
   - Khử trùng lặp ảnh tương đương thông qua ngưỡng độ tương đồng cosine đặc trưng SSCD $\ge 0.8$.
3. **Định dạng chú thích xuất chuẩn G1**:
   Mọi tập dữ liệu sau xử lý được xuất dưới định dạng JSON COCO chuẩn hóa:
   ```json
   {
     "images": [
       {"id": 1, "file_name": "image_0001.jpg", "height": 480, "width": 640}
     ],
     "annotations": [
       {"id": 1, "image_id": 1, "caption": "một người đàn ông đang đạp xe trên đường"}
     ]
   }
   ```
   Danh sách định danh ảnh cho từng phân tập được lưu trữ tại `data/splits/<split_name>.txt`.

---

## 2. Thống kê Chi tiết Corpus

Bảng số liệu thống kê được tính toán trực tiếp từ các tập chú thích chuẩn hóa:

| Tập dữ liệu | Số lượng ảnh | Số câu chú thích | Độ dài TB (âm tiết) | Phân vị p95 | Độ dài lớn nhất | Dung lượng từ vựng ($\ge 5$) | Tỉ lệ trùng lặp | Lệch dấu thanh trước xử lý |
|---|---|---|---|---|---|---|---|---|
| `ktvic_test` | 558 | 2,790 | 12.12 | 15.0 | 21 | 449 | 1.97% | 0.414% |
| `uitviic_test` | 231 | 1,155 | 12.32 | 16.0 | 25 | 192 | 16.28% | 0.042% |
| `xm3600_test` | 3,600 | 7,350 | 18.01 | 30.0 | 66 | 1,536 | 0.00% | 0.149% |
| `cocovi_train` | 118,287 | 591,753 | 12.81 | 19.0 | 69 | 4,340 | 5.69% | 0.369% |
| `cocovi_val` | 5,000 | 25,014 | 12.77 | 19.0 | 60 | 1,665 | 1.34% | 0.396% |

**Nhận xét**:
- Độ dài trung bình của câu chú thích tiếng Việt dao động ổn định trong khoảng 12 đến 13 âm tiết đối với `uitviic`, `ktvic`, và `cocovi`. Riêng `xm3600_test` mang tính miêu tả phong phú hơn với độ dài trung bình 18.01 âm tiết.
- Độ dài phân vị 95 ($p_{95}$) của các tập dữ liệu không vượt quá 30 tokens, cho phép thiết lập `max_seq_len = 32` hoặc `40` trong mô hình sinh chuỗi tự hồi quy nhằm tối ưu hiệu năng bộ nhớ.

---

## 3. Kiến trúc Phân rã Từ vựng (Tokenization - Chuẩn G3 & Phục vụ RQ4)

Đề tài triển khai và đóng gói 3 chiến lược tokenization riêng biệt, đều kế thừa từ lớp trừu tượng `BaseTokenizer` và tuân thủ tuyệt đối quy ước định danh đặc biệt chuẩn G3:
- `<pad>`: ID 0
- `<bos>`: ID 1
- `<eos>`: ID 2
- `<unk>`: ID 3

### 3.1 Bảng So sánh 3 Chiến lược Tokenizer
| Tiêu chí | Syllable Tokenizer | Word Tokenizer (`pyvi`) | BPE Tokenizer (`SentencePiece`) |
|---|---|---|---|
| **Tệp Artifact** | `artifacts/tok_syllable.json` | `artifacts/tok_word.json` | `artifacts/tok_bpe.json` + `.model` |
| **Kích thước từ vựng** | 4,371 | 512 (min freq $\ge 5$) | 3,000 |
| **Nguyên lý phân tách** | Tách theo từng âm tiết tiếng Việt đơn lẻ | Ghép từ phức / từ ghép thành từ nguyên khối (`đàn_ông`, `xe_máy`) | Phân rã phụ tầng câu dựa trên tần suất cặp byte/subword |
| **Độ dài token TB/câu** | 15.8 tokens | 12.8 tokens (ngắn nhất) | 20.0 tokens |
| **Xử lý từ hiếm / OOV** | Gán `<unk>` cho âm tiết ngoài từ điển | Gán `<unk>` cho từ ngoài từ điển | Phân tách thành các đoạn ký tự phụ âm / subword nhỏ hơn; độ bao phủ ký tự đạt 100% |
| **Bảo toàn ngữ nghĩa** | Tốt cho mô hình sinh tự nhiên | Rõ ràng về mặt ngữ nghĩa tiếng Việt | Khắc phục hoàn toàn lỗi OOV, phù hợp với kiến trúc Transformer |

---

## 4. Hệ thống Đánh giá Toàn diện (Evaluation Framework - Chuẩn G8)

### 4.1 Bộ độ đo Chú thích ảnh (Image Captioning Metrics)
Tất cả các chỉ số đo lường chất lượng câu sinh được quy chuẩn về thang điểm $0 - 100$:
- **BLEU-1, BLEU-2, BLEU-3, BLEU-4**: Đo mức độ trùng khớp n-gram giữa câu dự đoán và tập câu tham chiếu.
- **ROUGE-L**: Đo độ tương đồng chuỗi con chung dài nhất (Longest Common Subsequence).
- **CIDEr**: Đo mức độ đồng thuận ngữ nghĩa có trọng số TF-IDF, phản ánh chính xác nhất chất lượng chú thích mô tả hình ảnh.

### 4.2 Bộ độ đo Xếp hạng Tìm kiếm hai chiều (Retrieval Metrics)
Được triển khai trong `src/eval/retrieval_metrics.py`, nhận vào ma trận độ tương đồng `sim` (kích thước $N_{captions} \times N_{images}$) và mảng ánh xạ `txt2img`:
1. **Text-to-Image (t2i)**: Đánh giá khả năng tìm đúng ảnh tương ứng khi đưa vào câu truy vấn tiếng Việt:
   $$\text{t2i\_r1}, \quad \text{t2i\_r5}, \quad \text{t2i\_r10}$$
2. **Image-to-Text (i2t)**: Đánh giá khả năng tìm đúng câu chú thích khớp với bức ảnh mục tiêu:
   $$\text{i2t\_r1}, \quad \text{i2t\_r5}, \quad \text{i2t\_r10}$$
3. **Mean Retrieval Score**:
   $$\text{Mean} = \frac{\text{t2i\_r1} + \text{t2i\_r5} + \text{t2i\_r10} + \text{i2t\_r1} + \text{i2t\_r5} + \text{i2t\_r10}}{6}$$

### 4.3 Kịch bản CLI Đánh giá Chuẩn hóa (`src.evaluate`)
Chạy tự động quá trình sinh và chấm điểm với cấu trúc lệnh:
```bash
python -m src.evaluate --run runs/exp1 --split uitviic_test --decode beam3 --alpha 0.2
```
Kết quả được lưu trữ dưới tệp JSON tại `<run>/results/<split>_<decode>.json`.

---

## 5. Ứng dụng Giao diện Trực quan (Gradio Demo Scaffold `app/demo.py`)

Hệ thống giao diện tương tác hỗ trợ hai thẻ nghiệp vụ chính:
1. **Tìm kiếm ảnh bằng câu tiếng Việt (Text-to-Image Retrieval)**:
   - Cho phép người dùng nhập truy vấn tiếng Việt tùy ý.
   - Tùy chỉnh tham số Top-K kết quả (1 đến 16 ảnh).
   - Hiển thị Gallery ảnh trực quan kèm nhãn thứ hạng và chỉ số cosine similarity.
2. **Sinh chú thích ảnh tự động (Image Captioning)**:
   - Tải lên hình ảnh tùy ý từ máy tính.
   - Lựa chọn linh hoạt chiến lược giải mã: `greedy`, `beam3`, hoặc `beam5`.
   - Hiển thị câu chú thích tiếng Việt sinh ra cùng thông số suy luận thời gian thực.
- Kiến trúc tích hợp sẵn chế độ dự phòng (fallback backend), cho phép kiểm thử và vận hành ngay cả trước khi checkpoint trọng số hoàn tất huấn luyện.

---

## 6. Danh mục Bàn giao Artifacts

| Tệp / Thư mục | Định dạng | Nội dung bàn giao |
|---|---|---|
| `artifacts/tok_syllable.json` | JSON | Tokenizer âm tiết (vocab: 4,371 tokens) |
| `artifacts/tok_word.json` | JSON | Tokenizer từ ghép `pyvi` (vocab: 512 tokens) |
| `artifacts/tok_bpe.json` | JSON | Cấu hình BPE Tokenizer (vocab: 3,000 subwords) |
| `artifacts/tok_bpe.model` | Binary | Mô hình SentencePiece BPE đã huấn luyện |
| `data/splits/*.txt` | Text | Danh sách định danh ảnh cho toàn bộ các phân tập |
| `data/annotations/*.json` | JSON | Toàn bộ tệp chú thích chuẩn hóa COCO G1 |
| `src/tokenizers/` | Python | Mã nguồn module tokenizer chuẩn G3 & RQ4 |
| `src/eval/` | Python | Mã nguồn độ đo captioning & retrieval chuẩn G8 |
| `src/evaluate.py` | Python | CLI đánh giá mô hình |
| `app/demo.py` | Python | Ứng dụng Gradio phục vụ trình diễn và nghiệm thu |
| `notebooks/data_preparation.ipynb` | Jupyter Notebook | Toàn bộ quy trình thực nghiệm tương tác từ bước chuẩn bị đến kiểm thử |

