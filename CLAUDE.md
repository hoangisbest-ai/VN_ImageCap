# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Bối cảnh dự án

Đề tài 5 (UET): **Chú thích ảnh tiếng Việt + Tìm ảnh bằng tiếng Việt với đặc trưng CLIP**. Repo là mã nguồn mỏng; toàn bộ dữ liệu nặng, đặc trưng và checkpoint nằm trên **Kaggle Private Datasets**, không commit lên git.

Ngôn ngữ: code comment, docstring và tài liệu đều viết **tiếng Việt**. Giữ nguyên quy ước này khi thêm code mới.

### Phân chia công việc theo "mảng"

Code được chia theo ba mảng, mỗi mảng do một người làm trên một nhánh riêng. Docstring thường ghi rõ mảng nào sở hữu file (`"Mảng C giữ quyền sửa file này"`) — tôn trọng ranh giới này khi sửa.

| Mảng | Nội dung | Nhánh |
|---|---|---|
| A | Dữ liệu, chuẩn hóa, tokenizer, metrics, demo skeleton | `main` |
| B | Trích đặc trưng, LSTM+attention, CaptionDataset, vòng train, configs | `vhung` |
| C | Giải mã (beam search), transformer decoder, retrieval | `vminh` (nhánh hiện tại) |

`vhung` chứa trọn `main` cộng thêm phần mảng B, nên `vminh` được branch ra từ `vhung`.

Kế hoạch chi tiết nằm ở `plan/`: `PLAN.md` (thí nghiệm E1–E9, R1–R4, hợp đồng G1–G8, timeline 21 ngày) và `HUONG_DAN_A/B/C.md`. Docstring khắp repo trích dẫn hai tài liệu này.

### Bản đồ mã mảng C

| Thành phần | Tệp | Thí nghiệm |
|---|---|---|
| Giải mã G6 | `src/decoding/search.py` | mọi mô hình |
| Transformer decoder | `src/models/transformer_decoder.py` | E2, E4, E5 |
| Tìm ảnh zero-shot + InfoNCE | `src/models/retrieval.py` | R1 |
| Train LiT | `src/train_retrieval.py` + `configs/R2.yaml` | R2 |
| Jina CLIP v2 | `scripts/retrieval_r3.py` | R3 |
| Phân tích RQ5 | `scripts/retrieval_analysis.py` | — |
| Bảng kết quả | `scripts/make_tables.py` | — |

Hai điểm quyết định tiến độ cả nhóm: **E4 quyết "decoder tốt nhất"**, mà E6/E7 (mảng B) và E8/E9 (mảng A) đều ghi decoder là "tốt nhất"; và **α của beam** chọn một lần trên val rồi dùng chung cho mọi mô hình.

### Bẫy đã gặp, đừng lặp lại

- **Embedding dùng chung trọng số với lớp output phải khởi tạo std = `d_model^-0.5`.** Mặc định `N(0,1)` của `nn.Embedding` cộng với việc nhân `√d_model` làm logits đầu có std ≈ √512, CE ban đầu ~480 thay vì ~7,6, model gần như không học.
- **`compute_loss` trả CE đã gồm label smoothing.** Ngưỡng `CE < 0,1` của `scripts/overfit_batch.py` không thể đạt với E2/E4/E5 (`label_smoothing: 0.1` → sàn ≈ 1,08). Chạy cổng overfit cho các config đó thì tạm đặt `label_smoothing: 0`.
- **Đừng nuốt lỗi trong `src/evaluate.py`.** Bản cũ có `except ImportError` rồi chép câu tham chiếu làm dự đoán, cho CIDEr gần tuyệt đối mà không báo gì. Giờ chỉ còn chế độ không-checkpoint, và nó gắn cờ `"simulated": true` để `make_tables.py` bỏ qua.
- **Version do `kaggle kernels push` tạo ra không kế thừa liên kết Secret của notebook.** `get_secret("GITHUB_TOKEN")` trả `HTTP 400` rồi `ConnectionError`, run chết ngay ô đầu, dù trong UI secret vẫn hiện đã tick — và API không có trường `secrets` nào để sửa. Vì vậy `notebooks/kaggle_c.ipynb` nạp mã theo hai chế độ: có dataset `vicap-code` thì dùng nó, không có thì mới clone. Chạy từ UI thì clone vẫn hoạt động bình thường.
- **Kaggle chuyển file dạng bảng sang CSV khi tạo dataset.** Thiếu cờ `-t`/`--keep-tabular` là `data/splits/*.txt` và `artifacts/*.json` bị phá. Kaggle cũng **tự giải nén** tarball, nên `repo.tar.gz` thành thư mục `repo/` chứ không còn là file.

## Lệnh thường dùng

```bash
# Toàn bộ pipeline dữ liệu mảng A: chuẩn hóa -> làm sạch -> splits -> 4 tokenizer -> thống kê -> pytest
python scripts/run_pipeline.py [--clean] [--raw-dir test]

# Test
python -m pytest tests -q
python -m pytest tests/test_dataset.py -q                     # một file
python -m pytest tests/test_lstm.py::test_forward_shape_and_aux -q   # một test

# Train (cấu hình quyết định mọi thứ; --seed ghi đè seed trong config)
python -m src.train --config configs/E1.yaml --seed 1 [--resume runs/E1_s1/last.pt]

# Cổng kiểm tra trước khi train thật: CE phải xuống < 0.1 sau ~300 bước
python scripts/overfit_batch.py --config configs/E1.yaml --n 64 --steps 300

# Trích đặc trưng -> <out>/<encoder>/<dataset>.npy + .ids.json
python scripts/extract_features.py --encoder clip_b32 --dataset ktvic --image-dir <dir> --out <feat_root>

# Đánh giá -> <run>/results/<split>_<decode>.json
python -m src.evaluate --run runs/E1_s1 --split uitviic_test --decode beam3 --alpha 0.0

# Tìm ảnh (RQ5)
python -m src.models.retrieval --split openviic_test --data-root <root> --feat-root <feat>   # R1
python -m src.train_retrieval --config configs/R2.yaml --seed 1                              # R2
python scripts/retrieval_r3.py --split openviic_test --data-root <root>                      # R3
python scripts/retrieval_analysis.py --split openviic_test --data-root <root> \
    --feat-root <feat> [--checkpoint runs/R2_s1/best.pt]

# Gộp mọi <run>/results/*.json thành bảng Markdown cho báo cáo
python scripts/make_tables.py --runs-root runs --out report/tables/results.md

# Phân tích RQ3 / hình attention cho báo cáo
python scripts/rq3_vn_words.py --results runs/*/results/xm3600_test_beam3.json --out report/tables/rq3_vn_words.md
python scripts/plot_attention.py --ckpt runs/E1_s1/best.pt --dataset ktvic --image-dir <dir> --image-ids <id>...

# Demo Gradio (2 tab: tìm ảnh + sinh chú thích). Encoder ảnh và tokenizer đọc từ config
# trong checkpoint, không truyền lại. Bỏ --r2-checkpoint thì tìm ảnh bằng R1 zero-shot.
python app/demo.py --checkpoint runs/E4_s1/best.pt \
    --features <feat>/clip_b32/openviic.pooled.npy --image-dir <root>/images/openviic \
    [--r2-checkpoint runs/R2_s1/best.pt]
```

Không có file cấu hình pytest — chạy pytest từ gốc repo để `src` nằm trong `sys.path`.

**Máy local hiện chưa cài dependency nào** (không có venv; `torch`, `pytest`, `yaml`, `open_clip`… đều thiếu). Đừng mặc định chạy được test hay train ở local: hoặc `pip install -r requirements.txt` trước, hoặc đẩy lên Kaggle. Phần lớn việc kiểm thử thực tế diễn ra trên Kaggle.

## Kiến trúc

### Luồng dữ liệu

```
ảnh thô + annotations
  → prepare_data.py / clean_uitviic.py / dedup_sscd.py   (chuẩn G1)
  → data/annotations/<dataset>_<split>.json  +  data/splits/<dataset>_<split>.txt
  → extract_features.py                                   (G2)
  → <feat_root>/<encoder>/<dataset>.npy [N, T, D] fp16 + <dataset>.ids.json
  → CaptionDataset                                        (G4)
  → build_model → LSTMAttention / TransformerDecoder      (G5)
  → src/train.py                                          (G7)
  → src/evaluate.py + src/eval/*                          (G8)
```

Docstring đánh số hợp đồng giao diện **G1–G8** giữa ba mảng. Khi sửa một module, giữ đúng chữ ký mà G tương ứng mô tả, vì mảng khác đang code dựa vào đó.

### Các hợp đồng cần giữ nguyên

**G1 — định dạng annotations.** `{"images": [{"id", "file_name"}], "annotations": [{"id", "image_id", "caption"}]}`. `image_id` luôn so sánh dạng **chuỗi**.

**G2 — bố cục đặc trưng.** `<feat_root>/<encoder>/<dataset>.npy`, kèm `.ids.json` (danh sách image_id theo đúng thứ tự hàng) và `.failed.txt` (ảnh hỏng, đặc trưng ghi 0). `clip_b32` có thêm `.pooled.npy` [N, 512] cho retrieval. `paths.feat_root` trong config là **list**; `find_feature_file` dò lần lượt từng thư mục. Shape theo encoder: `resnet50` (49, 2048), `clip_b32` (50, 768), `clip_b16` (197, 768). `dataset` suy ra từ split bằng `split.rsplit("_", 1)[0]`, nên đặc trưng của cả `openviic_train/val/test` nằm chung một file `openviic.npy`.

**G3 — ID token đặc biệt cố định.** `<pad>`=0, `<bos>`=1, `<eos>`=2, `<unk>`=3 trên **mọi** tokenizer. Tokenizer nạp bằng `load_tokenizer(path)`, chọn lớp theo trường `kind` trong JSON.

**G5 — interface decoder** (`src/models/base.py`): mọi decoder chiếu đặc trưng bằng `Linear(D, 512)` + `LayerNorm`, rồi cài `forward` (teacher forcing), `init_state`, `step`. Trong `init_state`/`step`, **mọi tensor phải có chiều batch đứng đầu** để beam search dùng `index_select` được.

### Config thí nghiệm

`configs/E*.yaml` là nguồn sự thật duy nhất cho mỗi thí nghiệm (E1–E9 ứng với RQ1–RQ4). E3 là bản sao E1 chỉ đổi encoder — **sửa E1 thì phải sửa E3 cho khớp**. E6 tinh chỉnh từ checkpoint E7 qua `train.init_from`.

Run ghi vào `<run_root>/<name>_s<seed>/`, chứa `config.yaml`, `log.jsonl`, `last.pt`, `best.pt`, `results/`. Checkpoint là dict với khóa `model`, `optimizer`, `scaler`, `scheduler`, `epoch`, `step`, `bad_epochs`, `best_val_cider`, `git_commit`, và `config` — nhờ `config` nằm sẵn trong checkpoint mà `plot_attention.py` / `evaluate.py` không cần truyền lại `--tokenizer`, `--feat-root`.

W&B bật nếu có `WANDB_API_KEY`; tắt bằng `WANDB_MODE=disabled`, khi đó chỉ còn `log.jsonl`.

## Quy trình Kaggle

Toàn bộ GPU chạy trên Kaggle qua `notebooks/kaggle_b.ipynb` — notebook mỏng, chỉ clone repo tại một commit rồi gọi `scripts/` và `src/`. Sửa ô *Tham số* rồi Run All; `TASK` nhận `check` | `extract` | `overfit` | `train`.

- Settings: GPU **T4 ×2**, Internet **On**. Notebook chạy 2 job song song, mỗi GPU một job (seed hoặc variant khác nhau).
- Secrets: `GITHUB_TOKEN` (repo private, token chỉ-đọc, truyền qua `http.extraHeader` để không lộ trong log), `WANDB_API_KEY`.
- Đặt `COMMIT` là **commit hash** (khuyên dùng) hoặc tên branch — notebook sẽ clone đúng mốc đó, nên code phải push trước khi chạy.
- `DATA_ROOT` / `FEAT_ROOTS` / `COCO_IMAGE_DIR` = `None` để tự dò trong `/kaggle/input`.
- Kaggle Datasets: `vicap-data` (ảnh + annotations), `vicap-features` (resnet50 + clip_b32), `vicap-features-b16`, `vicap-checkpoints`. Thêm encoder thì tạo version mới của dataset từ Notebook Output.
- **Điều khiển từ xa bằng Kaggle API** (mảng C): `kaggle kernels pull <slug> -p <dir> -m` → sửa → `kernels push -p .` (push là chạy luôn) → `kernels status` → `kernels output`. Luôn `pull` trước khi `push` để khỏi ghi đè phần sửa trên UI. CLI hỏng với đường dẫn tuyệt đối kiểu Windows: `cd` vào thư mục rồi dùng `-p .`. Cách này cần dataset `vicap-code` vì không đọc được Secret — xem mục bẫy ở trên và ô markdown đầu `kaggle_c.ipynb`.
- `/kaggle/input` chỉ đọc: khi `RESUME`, notebook chép checkpoint sang `/kaggle/working` trước.

## Lưu ý khi sửa code

- Không commit dữ liệu nặng. `.gitignore` chặn `data/raw/`, `data/images/`, `data/annotations/`, `runs/`, `checkpoints/`, `*.pt`; nhưng **giữ lại** `data/splits/*.txt` và `artifacts/*.json` — đây là đầu ra đã chốt của mảng A, sửa chúng là thay đổi kết quả thí nghiệm.
- `CaptionDataset` mở file `.npy` bằng `mmap_mode="r"` và mở lại trong từng worker (`self._feats = None`) để không pickle cả mảng — giữ nguyên nếu đụng vào dataset.
- `max_len = 32` chọn theo p95 độ dài câu của `openviic_train` (28 âm tiết); đổi giá trị này là đổi giả định đã ghi trong `docs/data_report_draft.md`.
- Số liệu đã chốt nằm ở `docs/data_stats.md` (thống kê corpus) và `docs/dedup_report.md` (khử trùng SSCD cosine ≥ 0.80).
