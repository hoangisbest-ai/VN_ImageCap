# VN_ImageCap

## Trích đặc trưng ảnh và train (mảng B)

Encoder ảnh giữ nguyên trọng số. Đặc trưng được trích một lần, lưu fp16 thành Kaggle Dataset; mọi lần
train chỉ đọc đặc trưng đã lưu.

| Encoder | Model | Shape mỗi ảnh |
|---|---|---|
| `resnet50` | torchvision ResNet-50 `IMAGENET1K_V2`, output `layer4` | 49 × 2048 |
| `clip_b32` | OpenCLIP `xlm-roberta-base-ViT-B-32` / `laion5b_s13b_b90k`, output `ln_post` | 50 × 768, kèm `pooled` 512 |
| `clip_b16` | OpenCLIP `ViT-B-16-quickgelu` / `openai`, output `ln_post` | 197 × 768 |

Kaggle Dataset: `vicap-features` (`resnet50`, `clip_b32`, `clip_b16` cho `openviic`, `ktvic`, `uitviic`,
`xm3600`), `vicap-features-coco` (`clip_b32` cho `cocovi`), `vicap-checkpoints` (`best.pt`).

### Trích đặc trưng

```bash
python scripts/extract_features.py --encoder clip_b32 --dataset openviic \
    --image-dir <data_root>/images/openviic --out <feat_root>
```

Ghi `<feat_root>/<encoder>/<dataset>.npy` (fp16 `[N, T, D]`) và `<dataset>.ids.json`; `clip_b32` có thêm
`<dataset>.pooled.npy` `[N, 512]`. Chạy lại thì bỏ qua phần đã xong (`<dataset>.progress.json`). Ảnh không
đọc được bị ghi vector 0 và liệt kê ở `<dataset>.failed.txt`.

### Train

```bash
python -m src.train --config configs/E1.yaml --seed 1
python -m src.train --config configs/E1.yaml --seed 1 --resume runs/E1_s1/last.pt   # chạy tiếp
```

Thư mục run `runs/<tên>_s<seed>/` gồm `config.yaml` (có `git_commit`), `best.pt` (CIDEr val cao nhất,
giải mã greedy), `last.pt` và `log.jsonl`. Sửa `paths` trong config cho khớp máy của bạn.

| Config | Encoder | Decoder | Dữ liệu train | Ghi chú |
|---|---|---|---|---|
| `E1.yaml` | `resnet50` | LSTM + attention | `openviic_train` | Adam 4e-4, plateau, 30 epoch, patience 5 |
| `E3.yaml` | `clip_b32` | LSTM + attention | `openviic_train` | như E1, chỉ đổi encoder |
| `E7.yaml` | `clip_b32` | Transformer (như E4) | `cocovi_train` | 8 epoch, patience 2, `tok_syllable_rq3` |
| `E6.yaml` | `clip_b32` | Transformer (như E4) | `openviic_train` | `init_from` `best.pt` của E7, lr 7,5e-5; seed 2 dùng `E6_seed2.yaml` |

Cổng kiểm tra trước khi train (overfit 1 batch 64 cặp):

```bash
python scripts/overfit_batch.py --config configs/E1.yaml
```

### Chạy trên Kaggle

`notebooks/kaggle_b.ipynb`: sửa ô *Tham số* rồi Run All. `TASK` ∈ `check`, `extract`, `overfit`, `train`,
`eval`. Đặt `COMMIT` bằng **hash đầy đủ** để tái tạo đúng mã. Token GitHub chỉ-đọc để trong Kaggle Secrets
(`GITHUB_TOKEN`). Đường dẫn dataset tự dò trong `/kaggle/input`.

### Phân tích

```bash
# Bản đồ attention của LSTM (report/figures/attn_lstm_<run>_<image_id>.png)
python scripts/plot_attention.py --ckpt runs/E3_s1/best.pt --dataset openviic \
    --image-dir <data_root>/images/openviic --image-ids 00000008718 00000009370 --feat-root <feat_root>

# RQ3: đếm từ đặc thù Việt Nam trong caption sinh ra, kèm cột câu tham chiếu
python scripts/rq3_vn_words.py \
    --results runs/E4_s1/results/xm3600_test_beam3.json runs/E6_s1/results/xm3600_test_beam3.json \
              runs/E7_s1/results/xm3600_test_beam3.json \
    --refs <data_root>/annotations/xm3600_test.json --out report/tables/rq3_vn_words_xm3600.md
```

### Test

```bash
python -m pytest tests/test_lstm.py tests/test_dataset.py tests/test_features.py \
    tests/test_plot_attention.py tests/test_rq3_vn_words.py
```

`test_clip_hook_matches_pooled` tự bỏ qua nếu chưa cài `open_clip`.

---

## Dữ liệu và tiền xử lý (mảng A)

Dữ liệu ảnh và chú thích gốc được chuẩn hóa về định dạng G1, khử trùng lặp giữa tập train và mọi tập val/test bằng embedding **SSCD** (ngưỡng cosine $\ge 0{,}80$), sau đó chốt danh sách ID vào `data/splits/*.txt` (chỉ có `data/splits/` và `artifacts/` được lưu trên git; ảnh gốc và `runs/` nằm ngoài git).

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
python scripts/caption_stats.py --ann-dir data/annotations --out docs/data_stats.md
```

---

## Đánh giá, bảng kết quả & phân tích lỗi (mảng A)

Mọi độ đo sinh chú thích (`BLEU-1..4`, `CIDEr`, `ROUGE-L`) chấm **theo âm tiết** sau bước chuẩn hóa đồng nhất qua `src.tokenizers.normalize.normalize` (Unicode NFC, chữ thường, đổi `_` thành khoảng trắng, bỏ dấu câu, thống nhất dấu thanh).

```bash
# Chấm test một mô hình (chế độ giải mã: greedy với --alpha 0.0; beam3/beam5 với --alpha 0.8)
python -m src.evaluate --run runs/E4_s1 --split openviic_test --decode beam3 --alpha 0.8

# R4 (RQ5): baseline tìm ảnh bằng BM25 trên caption dự đoán của mô hình tốt nhất
python scripts/run_r4.py --pred-json runs/E5_s1/results/openviic_test_beam3.json --split openviic_test

# Tổng hợp toàn bộ runs/*/results/*.json thành Markdown, CSV và 6 bảng LaTeX booktabs
python scripts/make_tables.py --runs-root runs --out report/tables/results.md

# Chuẩn bị mẫu 150 ảnh phân tích lỗi và tổng hợp tỉ lệ 6 loại lỗi
python scripts/error_analysis.py --mode prepare --pred-json runs/E5_s1/results/openviic_test_beam3.json runs/E5_s1/results/xm3600_test_beam3.json --out report/tables/error_sheet_150.csv
python scripts/error_analysis.py --mode summarize --csv report/tables/error_sheet_150.csv --out docs/error_analysis.md
```

---

## Demo Gradio (`app/demo.py`)

Ứng dụng web cục bộ gồm 2 tab (**Tìm kiếm ảnh từ câu tiếng Việt** bằng R1/R2 và **Sinh chú thích ảnh** với lựa chọn `greedy` / `beam3` / `beam5`):

```bash
python app/demo.py \
    --checkpoint runs/E5_s1/best.pt \
    --features <feat_root>/clip_b32/openviic.pooled.npy \
    --image-dir <data_root>/images/openviic \
    --r2-checkpoint runs/R2_s1/best.pt
```

*(Nếu chạy thử giao diện khi chưa truyền `--checkpoint` hoặc `--features`, backend chạy ở chế độ thông báo chờ tài nguyên mà không lỗi).*

---

## Kiểm thử toàn hệ thống

```bash
python -m pytest tests
```

Bao gồm các nhóm kiểm thử tự động: chuẩn hóa & tokenizer (`test_normalize.py`, `test_tokenizers.py`, `test_word_tokenizer.py`, `test_bpe_tokenizer.py`), độ đo (`test_caption_metrics.py`, `test_retrieval_metrics.py`), mô hình & giải mã (`test_lstm.py`, `test_transformer.py`, `test_decoding.py`, `test_infonce.py`), dữ liệu & đánh giá (`test_dataset.py`, `test_features.py`, `test_evaluate.py`, `test_train_retrieval.py`), phân tích & demo (`test_plot_attention.py`, `test_rq3_vn_words.py`, `test_retrieval_analysis.py`, `test_run_r4.py`, `test_error_analysis.py`, `test_make_tables.py`, `test_demo_backend.py`).
