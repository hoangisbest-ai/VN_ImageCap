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
