# VN_ImageCap — Chú thích Ảnh và Tìm Ảnh bằng Câu Tiếng Việt với Đặc trưng CLIP

Hệ thống thực nghiệm có điều khiển cho hai bài toán liên phương thức tiếng Việt (**Sinh chú thích ảnh** và **Tìm ảnh từ câu truy vấn tiếng Việt**) trong khuôn khổ **Đề tài 05 — Xử lý Ngôn ngữ Tự nhiên (Trường Đại học Công nghệ, ĐHQGHN)**. Toàn bộ 5 bộ dữ liệu được khử trùng lặp chéo bằng embedding **SSCD** (ngưỡng cosine $\ge 0{,}80$), chuẩn hóa văn bản thống nhất và đánh giá tái lập trên các cấu hình `E1`–`E9` (captioning) cùng `R1`–`R4` (text-to-image retrieval).

---

## Thành viên thực hiện và phân công nhiệm vụ

| Thành viên | MSSV | Nhiệm vụ chính |
|---|---|---|
| Trương Huy Hoàng | `24022341` | Chuẩn hóa dữ liệu, lọc trùng SSCD, chốt split, 3 bộ tokenizer tiếng Việt, hệ thống độ đo và `src/evaluate.py`, thực nghiệm `E8`–`E9` (RQ4), `R4` (BM25), đánh giá giải mã (Bảng 6), script tạo bảng LaTeX `scripts/make_tables.py`, tổng hợp phân tích lỗi 150 ảnh, giao diện demo Gradio |
| Dương Việt Hưng | `24022347` | Trích xuất đặc trưng ảnh (`ResNet-50`, `CLIP ViT-B/32`, `CLIP ViT-B/16`, `COCO-vi`), `CaptionDataset`, vòng huấn luyện chung (`src/train.py`), bộ giải mã LSTM + Attention, thực nghiệm `E1, E3, E6, E7`, phân tích RQ3 và script vẽ bản đồ attention (`scripts/plot_attention.py`) |
| Dương Quang Minh | `24022401` | Bộ giải mã Transformer tự viết, giải mã greedy/beam search và quét $\alpha$, mô hình truy hồi `R1`–`R3` (InfoNCE, tinh chỉnh LiT, khắc phục lỗi RoPE trên Jina CLIP v2), thực nghiệm `E2, E4, E5`, đo entropy/đỉnh attention LSTM và cross-attention cùng backend demo |

Cả ba thành viên cùng thực hiện gán nhãn trực quan 150 ảnh phân tích lỗi, rà soát chéo mã nguồn và hoàn thiện báo cáo khoa học.

---

## Cấu trúc thư mục

- `src/`: mã nguồn cốt lõi (`tokenizers/`, `data/`, `models/`, `decoding/`, `eval/`, `train.py`, `train_retrieval.py`, `evaluate.py`).
- `scripts/`: các script xử lý dữ liệu, lọc trùng SSCD, trích đặc trưng, overfit check, vẽ attention, phân tích lỗi/từ vựng/truy hồi và sinh bảng LaTeX.
- `configs/`: cấu hình chuẩn YAML cho `E1`–`E9`, `E6_seed2` và `R2`.
- `artifacts/`: các bộ từ điển/tokenizer đã xây dựng (`tok_syllable.json`, `tok_syllable_rq3.json`, `tok_word.json`, `tok_bpe.json`/`.model`/`.vocab`).
- `data/splits/`: danh sách định danh ảnh sạch của từng split sau khi lọc trùng SSCD.
- `notebooks/`: 4 notebook chạy chuẩn bị dữ liệu cục bộ và thực nghiệm trên Kaggle GPU.
- `app/`: ứng dụng web demo cục bộ dùng Gradio (`app/demo.py`).
- `report/`: báo cáo khoa học hoàn chỉnh (`reports.pdf`), slide thuyết trình (`slides.pdf`), bảng tổng hợp kết quả thực nghiệm (`tables/`) và hình minh họa (`figures/`).
- `docs/`: báo cáo thống kê dữ liệu, khử trùng lặp, phân tích các câu hỏi nghiên cứu RQ1–RQ5, phân tích lỗi và nhật ký sử dụng AI (`ai_usage.md`).
- `tests/`: 22 tệp kiểm thử tự động (`pytest`).

---

## 1. Dữ liệu, khử trùng lặp SSCD và Tokenizer

Dữ liệu ảnh và chú thích gốc được chuẩn hóa về định dạng JSON thống nhất (chuẩn G1), khử trùng lặp giữa tập train và mọi tập val/test bằng embedding **SSCD** (cosine $\ge 0{,}80$), rồi chốt danh sách ID vào `data/splits/*.txt` (ảnh gốc và thư mục `runs/` không đưa lên git).

| Tập dữ liệu | Vai trò | Số ảnh sau lọc | Số câu | Nguồn gốc / Ghi chú |
|---|---|---:|---:|---|
| `openviic_train` | Train chính | 8.478 | 38.288 | Bỏ 610 ảnh trùng với val/test và KTVIC |
| `openviic_val` | Validation | 2.011 | 10.002 | Chọn checkpoint, hyperparameter và $\alpha$ |
| `openviic_test` | Test chính (in-domain) | 2.001 | 10.001 | Đánh giá chính RQ1–RQ5 |
| `xm3600_test` | Test ngoài miền | 3.600 | 7.350 | Crossmodal-3600 tiếng Việt |
| `ktvic_test` | Test ngoài miền | 157 | 785 | Bỏ 401/558 ảnh trùng với OpenViIC train |
| `uitviic_test` | Test phụ | 231 | 1.155 | Đã làm sạch câu $< 3$ âm tiết và câu trùng |
| `cocovi_train` | Pretrain RQ3 (`E7`) | 114.436 | 572.481 | Bỏ 3.851 ảnh trùng UIT-ViIC và XM3600 |

### Chuẩn bị dữ liệu, lọc trùng và tokenizer

```bash
# 1. Chuẩn hóa dữ liệu gốc sang JSON chuẩn G1
python scripts/prepare_data.py --raw-dir <raw_dir> --out-dir data/annotations

# 2. Lọc ảnh trùng SSCD và chốt danh sách splits (xuất docs/dedup_report.md)
python scripts/dedup_sscd.py --data-root <data_root> --coco-dir <coco_train2017>

# 3. Sinh các bộ tokenizer chuẩn G3 vào artifacts/
python -m src.tokenizers.build --kind syllable --train data/annotations/openviic_train.json --min-freq 5 --out artifacts/tok_syllable.json
python -m src.tokenizers.build --kind word --train data/annotations/openviic_train.json --min-freq 5 --out artifacts/tok_word.json
python -m src.tokenizers.build --kind bpe --train data/annotations/openviic_train.json --vocab-size 3000 --out artifacts/tok_bpe.json

# 4. Thống kê corpus (xuất docs/data_stats.md)
python scripts/caption_stats.py --annotations-dir data/annotations --splits-dir data/splits --output-report docs/data_stats.md
```

---

## 2. Trích xuất đặc trưng ảnh

Encoder ảnh giữ nguyên trọng số (đóng băng). Đặc trưng được trích một lần, lưu ở định dạng `float16` để toàn bộ các lần huấn luyện dùng lại đồng nhất.

| Encoder | Mô hình nền | Shape mỗi ảnh |
|---|---|---|
| `resnet50` | torchvision ResNet-50 `IMAGENET1K_V2`, output `layer4` | 49 × 2048 |
| `clip_b32` | OpenCLIP `xlm-roberta-base-ViT-B-32` / `laion5b_s13b_b90k`, output `ln_post` | 50 × 768, kèm `pooled` 512 |
| `clip_b16` | OpenCLIP `ViT-B-16-quickgelu` / `openai`, output `ln_post` | 197 × 768 |

```bash
python scripts/extract_features.py --encoder clip_b32 --dataset openviic \
    --image-dir <data_root>/images/openviic --out <feat_root>
```

Script xuất `<feat_root>/<encoder>/<dataset>.npy` (`float16` `[N, T, D]`) và `<dataset>.ids.json` (riêng `clip_b32` có thêm `<dataset>.pooled.npy` `[N, 512]`). Nếu chạy lại sẽ tự bỏ qua phần đã hoàn thành qua `<dataset>.progress.json`; ảnh hỏng không đọc được sẽ ghi vector 0 và liệt kê tại `<dataset>.failed.txt`.

---

## 3. Huấn luyện mô hình sinh chú thích (`E1`–`E9`)

Kiểm tra nhanh cổng overfit 1 batch (64 cặp):

```bash
python scripts/overfit_batch.py --config configs/E1.yaml
```

Huấn luyện và chạy tiếp từ checkpoint:

```bash
python -m src.train --config configs/E1.yaml --seed 1
python -m src.train --config configs/E1.yaml --seed 1 --resume runs/E1_s1/last.pt
```

Thư mục run `runs/<tên>_s<seed>/` lưu `config.yaml` (kèm `git_commit`), `best.pt` (chọn theo CIDEr validation với giải mã `greedy`), `last.pt` và `log.jsonl`.

| Config | Encoder | Decoder | Tokenizer | Dữ liệu train / Ghi chú |
|---|---|---|---|---|
| `E1.yaml` | `resnet50` | LSTM + attention | `tok_syllable` | `openviic_train` (RQ1) |
| `E2.yaml` | `resnet50` | Transformer (3 lớp, 8 đầu) | `tok_syllable` | `openviic_train` (RQ1) |
| `E3.yaml` | `clip_b32` | LSTM + attention | `tok_syllable` | `openviic_train` (RQ2) |
| `E4.yaml` | `clip_b32` | Transformer (3 lớp, 8 đầu) | `tok_syllable` | `openviic_train` (RQ2, mốc so sánh chính) |
| `E5.yaml` | `clip_b16` | Transformer (3 lớp, 8 đầu) | `tok_syllable` | `openviic_train` (RQ2, 197 token/ảnh) |
| `E7.yaml` | `clip_b32` | Transformer (như `E4`) | `tok_syllable_rq3` | `cocovi_train` dịch máy (RQ3 pretrain) |
| `E6.yaml` / `E6_seed2.yaml` | `clip_b32` | Transformer (như `E4`) | `tok_syllable_rq3` | Tinh chỉnh từ `E7/best.pt` trên `openviic_train`, `lr = 7.5e-5` (RQ3) |
| `E8.yaml` | `clip_b32` | Transformer (như `E4`) | `tok_word` (`pyvi`) | `openviic_train` (RQ4: từ ghép) |
| `E9.yaml` | `clip_b32` | Transformer (như `E4`) | `tok_bpe` (SentencePiece) | `openviic_train` (RQ4: BPE) |

---

## 4. Tìm ảnh bằng câu tiếng Việt (`R1`–`R4`)

- **`R1` (OpenCLIP zero-shot):** đánh giá trực tiếp trên `clip_b32/*.pooled.npy` bằng `python -m src.models.retrieval --split openviic_test`.
- **`R2` (Tinh chỉnh nhánh văn bản kiểu LiT với InfoNCE):**
  ```bash
  python -m src.train_retrieval --config configs/R2.yaml --seed 1
  ```
- **`R3` (Jina CLIP v2 zero-shot tham chiếu):** `python scripts/retrieval_r3.py --split openviic_test`.
- **`R4` (Baseline sinh caption + BM25):**
  ```bash
  python scripts/run_r4.py --pred-json runs/E5_s1/results/openviic_test_beam3.json --split openviic_test
  ```

---

## 5. Đánh giá, tổng hợp bảng và phân tích

Mọi độ đo sinh chú thích (`BLEU-1..4`, `CIDEr`, `ROUGE-L`) chấm **theo âm tiết** sau bước chuẩn hóa đồng nhất qua `src.tokenizers.normalize.normalize` (Unicode `NFC`, chữ thường, đổi `_` thành khoảng trắng, bỏ dấu câu, thống nhất dấu thanh).

```bash
# Chấm test một mô hình (greedy với --alpha 0.0; beam3/beam5 với --alpha 0.8)
python -m src.evaluate --run runs/E4_s1 --split openviic_test --decode beam3 --alpha 0.8

# Tổng hợp toàn bộ runs/*/results/*.json thành Markdown, CSV và 6 bảng LaTeX booktabs
python scripts/make_tables.py --runs-root runs --out report/tables/results.md

# Vẽ bản đồ attention (LSTM hoặc Transformer cross-attention)
python scripts/plot_attention.py --ckpt runs/E3_s1/best.pt --dataset openviic \
    --image-dir <data_root>/images/openviic --image-ids 00000008718 00000009370 --feat-root <feat_root>

# RQ3: đếm từ đặc thù Việt Nam kèm cột câu tham chiếu
python scripts/rq3_vn_words.py \
    --results runs/E4_s1/results/xm3600_test_beam3.json runs/E6_s1/results/xm3600_test_beam3.json \
              runs/E7_s1/results/xm3600_test_beam3.json \
    --refs <data_root>/annotations/xm3600_test.json --out report/tables/rq3_vn_words_xm3600.md

# Phân tích lỗi 150 ảnh (tạo mẫu & tổng hợp tỷ lệ 6 nhãn lỗi)
python scripts/error_analysis.py --mode prepare --pred-json runs/E5_s1/results/openviic_test_beam3.json runs/E5_s1/results/xm3600_test_beam3.json --out report/tables/error_sheet_150.csv
python scripts/error_analysis.py --mode summarize --csv report/tables/error_sheet_150.csv --out docs/error_analysis.md
```

Các tài liệu phân tích chi tiết xem trong thư mục `docs/`: [chon_decoder.md](docs/chon_decoder.md), [chon_alpha.md](docs/chon_alpha.md), [hinh_attention.md](docs/hinh_attention.md), [cross_attention.md](docs/cross_attention.md), [rq3_cocovi.md](docs/rq3_cocovi.md), [rq4_tokenizer.md](docs/rq4_tokenizer.md), [rq5_tim_anh.md](docs/rq5_tim_anh.md), [error_analysis.md](docs/error_analysis.md), [cach_doc_so_test.md](docs/cach_doc_so_test.md) và [ai_usage.md](docs/ai_usage.md).

---

## 6. Chạy trên Kaggle

Các notebook điều phối tác vụ mỏng (gọi trực tiếp vào `src/` và `scripts/`):
- `notebooks/data_preparation.ipynb`: chuẩn hóa dữ liệu gốc, lọc trùng và xuất bộ tokenizer chuẩn.
- `notebooks/kaggle_features_lstm_rq3.ipynb`: trích xuất đặc trưng ảnh, kiểm tra overfit và huấn luyện `E1`, `E3`, `E6`, `E7`.
- `notebooks/kaggle_transformer_retrieval.ipynb`: huấn luyện Transformer (`E2`, `E4`, `E5`) và đánh giá tìm ảnh (`R1`–`R3`).
- `notebooks/kaggle_eval_rq4.ipynb`: huấn luyện/đánh giá `E8`–`E9` (RQ4), chạy baseline `R4` (BM25), đánh giá `greedy`/`beam5` (Bảng 6), tổng hợp bảng và mẫu phân tích lỗi.

---

## 7. Demo Gradio (`app/demo.py`)

Ứng dụng web cục bộ gồm 2 tab (**Tìm kiếm ảnh từ câu tiếng Việt** bằng `R1`/`R2` và **Sinh chú thích ảnh** với lựa chọn `greedy` / `beam3` / `beam5`):

```bash
python app/demo.py \
    --checkpoint runs/E5_s1/best.pt \
    --features <feat_root>/clip_b32/openviic.pooled.npy \
    --image-dir <data_root>/images/openviic \
    --r2-checkpoint runs/R2_s1/best.pt
```

*(Nếu chạy thử giao diện khi chưa truyền `--checkpoint` hoặc `--features`, backend chạy ở chế độ thông báo chờ tài nguyên mà không lỗi).*

---

## 8. Báo cáo & Slide thuyết trình (`report/`)

- Báo cáo khoa học hoàn chỉnh (chuẩn ACL): [report/reports.pdf](report/reports.pdf).
- Slide thuyết trình: [report/slides.pdf](report/slides.pdf).
- Bảng số liệu tổng hợp tự sinh (`results.md`, `results.csv`, `table1_*.tex`..`table6_*.tex`, bảng phân tích lỗi và truy hồi): `report/tables/`.
- Hình minh họa báo cáo (`fig_*`): `report/figures/`.

---

## 9. Kiểm thử toàn hệ thống

```bash
python -m pytest tests
```

Bao gồm 22 tệp kiểm thử tự động: chuẩn hóa & tokenizer (`test_normalize.py`, `test_tokenizers.py`, `test_word_tokenizer.py`, `test_bpe_tokenizer.py`), độ đo (`test_caption_metrics.py`, `test_retrieval_metrics.py`), mô hình & giải mã (`test_lstm.py`, `test_transformer.py`, `test_decoding.py`, `test_infonce.py`), dữ liệu & đánh giá (`test_dataset.py`, `test_features.py`, `test_evaluate.py`, `test_train_retrieval.py`), phân tích & demo (`test_plot_attention.py`, `test_rq3_vn_words.py`, `test_retrieval_analysis.py`, `test_run_r4.py`, `test_error_analysis.py`, `test_make_tables.py`, `test_demo_backend.py`). *(Lưu ý: `test_clip_hook_matches_pooled` tự bỏ qua nếu môi trường chưa cài `open_clip`).*
