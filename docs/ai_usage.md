# Nhật ký sử dụng AI

Mọi lần sử dụng công cụ AI để hỗ trợ sinh mã hoặc tổng hợp nháp tài liệu đều được ghi lại đầy đủ tại đây và tóm tắt trong mục "Đóng góp thành viên và Khai báo sử dụng công cụ AI" của báo cáo cuối (`report/main.tex`).

Quy ước mỗi mục: **ngày · người thực hiện · công cụ · nội dung · mức kiểm chứng**.
Mức kiểm chứng:

- **Mức 1** — đã chạy test tự động và/hoặc đối chiếu số liệu, thành viên đọc lại và kiểm tra toàn bộ mã.
- **Mức 2** — thành viên đọc lại toàn bộ mã nhưng chưa có test tự động.
- **Mức 3** — chỉ dùng để tham khảo ý tưởng, mã cuối cùng do thành viên tự viết.

---

## Dương Quang Minh (`24022401`) — Transformer decoder, giải mã, truy hồi (`R1`–`R3`) & cross-attention

### 2026-12-02 · Claude Code (Opus 4.6) · Mức 1

| Tệp | Nội dung AI sinh | Cách thành viên kiểm chứng |
|---|---|---|
| `src/decoding/search.py` | Greedy và beam search theo chuẩn G6 | 10 test trong `tests/test_decoding.py`; đối chiếu từng token với `greedy_fallback` trong `src/train.py`; kiểm tra chạy batch cho kết quả giống hệt chạy từng ảnh lẻ |
| `tests/test_decoding.py` | Toàn bộ | Gồm đủ các kiểm thử bắt buộc cho giải mã; thêm một decoder giả bẫy greedy để chứng minh beam tìm được chuỗi tổng log-prob cao hơn |
| `src/models/transformer_decoder.py` | Transformer decoder tự viết (multi-head attention, mask, positional encoding, pre-LN) | 10 test trong `tests/test_transformer.py`; chạy cổng overfit: CE giảm 16,9 → 0,0009 sau 300 bước |
| `tests/test_transformer.py` | Toàn bộ | Gồm đủ kiểm thử bắt buộc; thêm test chứng minh đổi nội dung ô pad không đổi logits ở vị trí thật (so khớp tuyệt đối) |
| `configs/E2.yaml`, `E4.yaml`, `E5.yaml` | Toàn bộ | Đối chiếu đúng siêu tham số cấu hình thực nghiệm đã chốt |
| `src/models/retrieval.py` | `R1` zero-shot và hàm InfoNCE | 9 test trong `tests/test_infonce.py`; đã nạp OpenCLIP thật (`xlm-roberta-base-ViT-B-32`) ở local và mã hóa câu tiếng Việt ra `[n, 512]` chuẩn L2 |
| `src/train_retrieval.py`, `configs/R2.yaml` | Vòng train LiT cho `R2` | 8 test trong `tests/test_train_retrieval.py`; đã chạy `split_text_parameters` trên model thật: XLM-R 12 lớp, khóa 6 lớp đầu + embedding, mở 96 tensor encoder + 2 tensor chiếu; sau đó xác minh huấn luyện đầy đủ trên GPU Kaggle |
| `notebooks/kaggle_transformer_retrieval.ipynb` | Notebook chạy `E2`/`E4`/`E5` và `R1`–`R3` trên Kaggle | Kiểm cú pháp mọi ô code; tái dùng cơ chế clone bằng token của `kaggle_features_lstm_rq3.ipynb` |
| `scripts/retrieval_r3.py` | `R3` Jina CLIP v2 zero-shot | `--help` chạy được ở local; kiểm chứng và chẩn đoán tiếp trên GPU Kaggle |
| `scripts/retrieval_analysis.py` | Phân tích RQ5: R@1 theo độ dài, 20 lỗi top-1 | 6 test trong `tests/test_retrieval_analysis.py` cho phần tính toán |
| `app/demo.py` (phần backend) | Hai tab sinh chú thích và tìm ảnh | 7 test trong `tests/test_demo_backend.py`, encoder ảnh và CLIP được thay bằng hàm giả |
| `scripts/make_tables.py` | Khung tổng hợp bảng ban đầu | Chạy thử với kết quả giả: gộp đúng nhiều seed thành trung bình ± độ lệch chuẩn, bỏ đúng file có cờ `simulated` |

**Sửa lỗi do AI phát hiện trong mã nguồn hiện có** (đã cập nhật và đồng bộ với toàn nhóm):

- `src/evaluate.py` sai 5 chỗ nên chưa từng chạy được với run thật: đường dẫn module
  `CaptionDataset` sai, thiếu `collate_fn`, đọc `tokenizer` như dict trong khi config ghi
  chuỗi, lấy `max_len` sai cấp, và `except ImportError` nuốt lỗi rồi chép câu tham chiếu
  làm dự đoán (cho điểm gần tuyệt đối mà không ai biết). Đã sửa, thêm
  `tests/test_evaluate.py` chạy đầu-cuối.
- `scripts/overfit_batch.py` đặt ngưỡng `CE < 0,1`, nhưng `compute_loss` trả CE **đã
  gồm label smoothing**. Với `label_smoothing = 0,1` và từ điển 1.918 token, CE có
  smoothing không xuống dưới ~1,08, mà CE không smoothing cũng chỉ tới `-log(1-ε)` =
  0,105 — cả hai đều trượt ngưỡng dù mô hình bình thường. Đã sửa: cổng overfit luôn
  chạy với `label_smoothing = 0` và in rõ là nó bỏ qua giá trị trong config.
- `src/train_retrieval.py` của chính mình: trọng số OpenCLIP pretrained mang sẵn
  `logit_scale = ln(100)`, đúng bằng trần clamp, nên temperature sẽ không học được hai
  chiều. Phát hiện khi nạp model thật. Đã sửa: khởi tạo lại ở `log(1/0,07)` như chuẩn CLIP gốc.
- `requirements.txt` thiếu `transformers`. Không chỉ R3 cần: encoder `clip_b32`
  (`xlm-roberta-base-ViT-B-32`) dùng `HFTextEncoder` nên `extract_features.py`, R1 và R2
  đều cần. Trước giờ không lộ ra vì Kaggle cài sẵn `transformers`.

**Xác minh trên dữ liệu Kaggle thật** (giải nén về local, CPU):

- `src/evaluate.py` chạy đầu-cuối với checkpoint `E3_s1` thật (lưu từ bước huấn luyện LSTM + CLIP) trên
  `openviic_test`: CIDEr **50,91** (greedy), khớp với `best_val_cider` = 50,32 ghi trong
  checkpoint — bằng chứng đường ống chấm điểm đúng, không còn chép câu tham chiếu.
- Beam search trên mô hình thật: beam3 cho BLEU-4 **31,27** / CIDEr **51,43**, cao hơn
  greedy (29,76 / 50,91); beam5 tụt xuống 30,52 / 49,53.
- Cổng overfit E2 (Transformer) trên đặc trưng `resnet50` thật: CE 16,09 → **0,0042**.
- R1 zero-shot thật: `openviic_test` mean R@K **51,27**; `xm3600_test` mean **79,67**.
- Demo chạy thật với checkpoint E3 và 13.300 ảnh OpenViIC: cả hai tab đều trả kết quả
  hợp lý (truy vấn "xe máy chạy trên đường phố" trả đúng ảnh xe máy trên phố).

**Xác minh trên GPU Kaggle thật** (notebook `kaggle_transformer_retrieval.ipynb`, T4 ×2):

- Cổng overfit E2 trên GPU: CE **16,0911 → 0,0086** sau 300 bước, khớp với số đo trên CPU
  ở local (16,09 → 0,0042) — cùng điểm xuất phát, Transformer học đúng.
- Đường dẫn tự dò đúng: `DATA_ROOT` ra `vicap-data`, `FEAT_ROOTS` ra `vicap-features`,
  bốn file `clip_b32/*.pooled.npy` đều thấy; số liệu split khớp (`openviic_test` 2.001 ảnh /
  10.001 câu, `xm3600_test` 3.600 / 7.350).
- Cờ `label_smoothing = 0` của cổng overfit in ra đúng như thiết kế.
- Train đầy đủ E2 (resnet50 + Transformer), 2 seed song song: CIDEr val **44,31** (s1, epoch 7)
  và **43,36** (s2, epoch 7), dừng sớm ở epoch 12, ~9 phút mỗi seed.
- Train đầy đủ E4 (clip_b32 + Transformer), 2 seed song song: CIDEr val **53,56** (s1, epoch 9)
  và **53,33** (s2, epoch 9), dừng sớm ở epoch 14, 10 phút cho cả hai seed.
- Seed 3 của cả hai (chạy song song, 13 phút): E2 **44,66** (epoch 6), E4 **53,86** (epoch 9).
- Ba lần train trên là bằng chứng vòng train G7 và early stopping chạy đúng trên GPU thật, và
  là cơ sở để chốt "decoder tốt nhất" — phân tích ở `docs/chon_decoder.md`.
- Train đầy đủ E5 (clip_b16 + Transformer), 3 seed: CIDEr val **56,56 / 56,50 / 57,19**
  (epoch 12–13), dừng sớm ở epoch 17–18. Đây là mô hình tốt nhất trong nhóm `E1`–`E5`.
- Seed 3 của E1 và E3 (bổ sung cho RQ1/RQ2 đủ 3 đối 3): val **44,35** và **50,18**.
- **Tái lập được.** E2 và E4 được chạy lại toàn bộ 3 seed ở một session Kaggle khác, cách lần
  đầu nhiều ngày, GPU khác: cả sáu run cho CIDEr val trùng đến hai chữ số thập phân
  (44,31 / 43,36 / 44,66 và 53,56 / 53,33 / 53,86). Việc cố định seed hoạt động đúng, nên mọi
  chênh lệch giữa các thí nghiệm không phải nhiễu chạy lại.
- Chấm test tự động ngay sau train (`EVAL_SPLITS` trong notebook) chạy đúng: 28 file kết quả
  chuẩn G8, không file nào mang cờ `simulated`. Nhờ vậy không phải vận chuyển checkpoint
  177 MB qua Kaggle Dataset chỉ để lấy số test.

**Phát hiện về nền tảng Kaggle** (không phải lỗi mã, nhưng đã làm hỏng 2 lần chạy):

- Version do `kaggle kernels push` tạo ra **không kế thừa liên kết Secret** của notebook.
  `get_secret("GITHUB_TOKEN")` trả `HTTP 400` → `ConnectionError`, run chết ở ô đầu dù
  secret vẫn hiện đã tick trong UI; API cũng không có trường `secrets` nào để sửa. Đã xử
  lý bằng cách nạp mã từ dataset `vicap-code` (ảnh chụp cây repo tại một commit, kèm
  `COMMIT.txt`), giữ nguyên đường clone cho người chạy từ UI.
- Khi tạo dataset, Kaggle **tự giải nén** tarball và **chuyển file dạng bảng sang CSV** nếu
  thiếu cờ `-t` — cờ này bắt buộc, không thì `data/splits/*.txt` và `artifacts/*.json` hỏng.
- Hệ quả của việc tự giải nén: **tarball phải có file ở gốc, tuyệt đối không thêm prefix.**
  Kaggle đã bọc sẵn một lớp thư mục `repo/`, nên `git archive --prefix=repo/` tạo ra
  `/kaggle/input/vicap-code/repo/repo/src` và notebook chết ở `assert os.path.isdir("src")`.
  Đúng là `git archive --format=tar.gz -o repo.tar.gz HEAD`, không có `--prefix`. Lỗi này tốn
  **174 phút** hàng chờ để phát hiện, vì nó chỉ lộ ra khi run thật sự được cấp máy. Kiểm trước
  khi push bằng `tar -tzf repo.tar.gz | awk -F/ '{print $1}' | sort -u` (phải thấy `src`,
  `scripts`), và sau khi push bằng `kaggle datasets files <slug>` (phải thấy `repo/src/...`).
- **Một giả thuyết hợp lý, từng mắt kiểm chứng được, vẫn có thể không phải nguyên nhân.** Tháp
  ảnh của jina-clip-v2 ra toàn NaN trong khi tháp văn bản vẫn sống. Giả thuyết: config của model
  ghi `torch_dtype: bfloat16`; transformers 5.x đổi mặc định của `from_pretrained` từ fp32 sang
  `dtype="auto"` nên lấy luôn dtype đó; T4 của Kaggle (sm_75) không có bf16 phần cứng. Cả ba mắt
  **đều đúng** và khớp triệu chứng — nhưng ép `dtype=torch.float32` rồi NaN **vẫn y nguyên**.
  Chỗ sai nằm ở bước "ba mắt đều đúng nên kết luận đúng": chưa ai đo xem bỏ mắt thứ ba thì NaN
  có mất không. Về sau còn lộ ra nó sai cả ở **cơ chế**: bf16 có *cùng* dải số mũ với fp32, nên
  chưa bao giờ có thể là nguyên nhân của một lỗi tràn số.
- **Nguyên nhân thật tìm được bằng phép đo, không bằng suy luận**, và nó cần đúng *hai* phép đo
  mà vòng trước còn thiếu. (a) Forward hook mọi submodule, báo module đầu tiên có đầu ra xấu mà
  **đầu vào còn lành** — tách chỗ *sinh* lỗi khỏi 456 module chỉ *thừa hưởng*; cộng đối chứng
  CPU–GPU cùng trọng số để loại giả thuyết kernel. (b) Đo **độ lớn**, không chỉ `isfinite`: rope
  trả ra 2,3e38, vẫn hữu hạn nên vòng (a) không thấy gì, mà đã đủ làm `q @ k.T` tràn fp32 (trần
  3,4e38) rồi softmax ra NaN. Nguyên nhân gốc là transformers 5.x gọi `torch.empty_like` lên mọi
  buffer `persistent=False` rồi bỏ qua khởi tạo lại (#43950, #48892), nên hai bảng cos/sin của
  rope nhận bộ nhớ chưa khởi tạo. Đã đóng vào `retrieval_r3.py --chan-doan`.
- **Cùng một kiểu sai, lặp lại lần thứ hai: kiểm chứng từng mắt nhưng bỏ qua mắt quyết định.**
  Thảo luận với cả nhóm một nghi vấn trước khi chạy `E8`: `WordTokenizer.decode` trả từ ghép nối
  bằng `_` (`phụ_nữ`), còn câu tham chiếu không có dấu `_` nào, nên 81% câu sẽ không khớp được và
  RQ4 sẽ ra kết luận sai. Bốn mắt đều đúng và tôi đã đo từng mắt: 925/2435 token có `_`; 0/4000
  tham chiếu có `_`; `decode` đúng là phát ra `_`; `word.py` không có chỗ nào thay thế. **Nhưng
  kết luận sai**, vì tôi chưa kiểm cái mà *hàm chấm điểm* thực sự nhận: `caption_metrics` dòng
  21–22 gọi `normalize()` lên **cả hai phía**, và `normalize()` đã đổi `_` thành dấu cách. Không
  có lỗi nào.
  Điều đáng nói là **tôi đã có sẵn số liệu bác bỏ nó**: phép đo mức trần cho `tok_word` 237,36 so
  với `tok_syllable` 242,36 — nếu `_` thật sự phá mọi n-gram thì khoảng cách phải là hàng trăm
  điểm, không phải 5. Tôi đã nhận xét "thấp hơn tôi dự đoán nhiều" rồi **đi tìm một phép đo khác
  thay vì hỏi vì sao giả thuyết dự đoán sai**. Đó đúng là lỗi đã mắc với giả thuyết bf16 ở trên,
  và lần này tôi mắc lại dù vừa viết nó ra.
  Khi đo lại cho đúng thì khoảng cách 5 điểm đó có nguyên nhân khác và kiểm được dứt khoát:
  trên 1741/2001 ảnh mà **không** tokenizer nào sinh `<unk>`, cả ba cho **đúng cùng một điểm,
  249,54, giống đến hai chữ số**. Toàn bộ chênh lệch là do tỉ lệ OOV (bpe 0,00 % · syllable
  0,53 % · word 1,07 %), và lựa chọn tokenizer không làm đổi mặt phẳng chấm điểm chút nào. Đây
  là phát hiện then chốt cho RQ4: `E9` (BPE) có sẵn lợi thế ~10 CIDEr ở mức trần so với
  `E8`, trước khi mô hình học gì.
  Quy tắc rút ra, cụ thể hơn "hãy đo": **đo ở đúng mặt phân cách mà kết luận nói về.** Kết luận
  là về *điểm số*, nên phép đo phải đi qua hàm tính điểm; đo `decode(encode(x)) == x` trên chuỗi
  thô là đo một mặt phân cách khác. Và khi một phép đo không khớp giả thuyết, đó là dữ liệu cần
  giải thích, không phải phép đo cần thay.
- **Manh mối đúng từng bị gạt đi vì trông như nhiễu.** Lần chẩn đoán đầu đã in ra "124 buffer,
  96 xấu", toàn bộ là `lora_dropout_mask` của tháp văn bản. Tôi xếp nó vào loại vô hại vì tháp
  văn bản vẫn chạy tốt — mà đó chính là **cùng một bug**, chỉ tình cờ vô hại ở chỗ đó do `eval()`
  tắt dropout. Bài học: khi một phép đo báo bất thường ở chỗ "không liên quan", hãy hỏi *cơ chế
  nào gây ra nó* trước khi gạt sang bên.
- **Để chẩn đoán được rẻ thì phải chặn sớm, không phải chặn đúng.** Cổng `kiem_embedding` ở cuối
  pipeline bắt đúng lỗi NaN này, nhưng chỉ sau khi đã mã hóa 5.601 ảnh và 17.351 câu: **116
  phút** cho một kết luận mà lô 32 ảnh đầu đã biết ở giây thứ ba. Thêm `np.isfinite` ngay trong
  vòng lặp lô là đủ hạ xuống **6 phút**, và nhờ vậy giả thuyết dtype bị bác bỏ bằng một dòng log
  thay vì một vòng suy luận nữa. Trên hạ tầng mà hàng chờ áp đảo, giá của một vòng lặp quyết
  định được bao nhiêu giả thuyết dám thử.
- Vẫn nên **ghi rõ `dtype=`** khi dùng `trust_remote_code` trên hạ tầng không kiểm soát được
  phiên bản (đây là bug tiềm ẩn thật, dù không phải nguyên nhân NaN). Lưu ý v5 đổi tên
  `torch_dtype` → `dtype`, nên tham số sai tên bị bỏ qua **im lặng**; `.float()` sau khi nạp là
  lưới an toàn rẻ.
- **Hàng chờ GPU áp đảo thời gian tính toán.** Run E4 mất 155 phút tính từ lúc push, nhưng
  mốc thời gian trong log kernel cho thấy nó chỉ chạy **10 phút** — 145 phút còn lại là xếp
  hàng. Nên dồn tối đa việc vào mỗi lần push thay vì push nhiều lần ngắn. Hiện `jobs` trong
  notebook là tích Descartes `CONFIG × VARIANTS × SEEDS`, nên không diễn đạt được kiểu
  "E2 seed 3 + E5 seed 1, 2" trong một lượt; muốn dồn triệt để thì phải cho khai báo từng
  cặp (config, seed).
- `kaggle kernels output` có `--file-pattern` (regex) để tải chọn lọc — cần thiết vì mỗi
  checkpoint 177 MB: chỉ lấy `.*\.(jsonl|yaml|json)$` là đủ đọc số liệu. Hai cái bẫy của cờ
  này: nó khớp với **tên file trần**, không phải đường dẫn (`runs/E5_s1/best\.pt` không khớp gì,
  phải viết `best\.pt`); và nối nó qua `| head` thì `head` đóng ống làm CLI chết giữa lúc tải,
  nên tải thiếu file mà không báo lỗi.
- **`kernels output` luôn trả output của version mới nhất, kể cả khi chỉ rõ version.** Yêu cầu
  `kaggle-c/7` trả về đúng các run của v8 — đã kiểm bằng cách đối chiếu danh sách run của hai
  version. Không có cảnh báo nào. Hệ quả: **output của version cũ mất khi push version mới**,
  nên phải tải thứ cần giữ về trước mỗi lần push. Checkpoint E5 seed 1 và 2 của v7 đã mất theo
  cách này (số liệu thì đã tải kịp); seed 3 vẫn còn và là seed tốt nhất.
- CLI hỏng khi gặp tiếng Việt trong log kernel: `'charmap' codec can't encode character`, vì nó
  ghi file log bằng encoding locale của Windows. Đặt `PYTHONUTF8=1` là xong — `PYTHONIOENCODING`
  không đủ vì lỗi nằm ở `open()` chứ không ở stdout.

**Chấm test trên CPU local thay vì tốn hàng chờ GPU:**

- Đo thử: `src.evaluate` beam3 chạy ~0,15 s/ảnh trên CPU, tức ~15 phút cho cả 4 tập test của
  một checkpoint. Rẻ hơn một lượt Kaggle (hàng chờ thường hơn một giờ), nên 10 lần chấm còn
  thiếu của E1 seed 1–2 và E3 seed 1–2 được chạy ở local, hai tiến trình song song.
- Checkpoint `E1_s1..s2` và `E3_s1..s2` lấy từ Kaggle Dataset `vicap-checkpoints`. Xác minh đúng file bằng cách đối chiếu
  `best_val_cider` trong checkpoint với số đã ghi: cả bốn khớp đến 4 chữ số thập phân.
- Nhờ vậy **cả E1–E5 đều đủ 3 seed trên cả 4 tập test**, nên RQ1 (câu hỏi bắt buộc) so được
  3 đối 3 trên test, không chỉ trên val. Kết quả làm rõ RQ1: không có lợi ích in-domain
  (−1,29), nhưng có lợi ích khi lệch miền (+5,27 trên `uitviic`) — phân tích ở
  `docs/chon_decoder.md`.

**Chốt α của beam search, và vì sao phải chấm lại toàn bộ số test:**

- Quét α ∈ {0; 0,2; 0,4; 0,6; 0,8; 1,0} trên `openviic_val` ở **hai kiến trúc**: cả hai đỉnh
  CIDEr tại **α = 0,8** và cùng tụt ở α = 1,0, nên dùng chung một α không phải thỏa hiệp.
- Đo mức tăng trên `openviic_test` để biết có cần chấm lại hay không: mức tăng **không đều** —
  LSTM +1,58 ± 0,20 (4 phép đo, 2 encoder) so với Transformer +2,36 ± 0,13 (2 phép đo), hai
  nhóm không chồng nhau. Nên α = 0 hạ thấp lợi thế Transformer ~0,78 CIDEr, vượt nhiễu seed
  (0,19–0,48), mà RQ1/RQ2a chính là phép so decoder. Đã chấm lại toàn bộ ở α = 0,8.
- Đo tiếp trên cả bốn tập test thì **phải thu hẹp phát biểu trên**: hiệu ứng "α có lợi cho
  Transformer" chỉ đúng ở tập in-domain; trên `uitviic_test` Transformer còn bị hại nhiều hơn.
  Mẫu hình thật mạnh hơn và khác hẳn: **dấu của hiệu ứng α đi theo độ dài câu tham chiếu của
  từng tập**, đơn điệu — `ktvic` (12,1 âm tiết) −4,2 · `uitviic` (13,3) −1,7 · `openviic`
  (17,9) +1,8 · `xm3600` (18,0) +1,0 — vì α = 0,8 làm câu sinh ra dài hơn (13,9 → 15,1).
  Phân tích đầy đủ ở `docs/chon_alpha.md`.
- Chia việc để đỡ tốn GPU: 6 checkpoint còn giữ được thì chấm trên CPU local, chỉ 9 run đã mất
  checkpoint mới cần train lại trên Kaggle.

**RQ5 — tìm ảnh (lần chạy thứ 9 và 10):**

- R2 (LiT) đánh đổi rõ: `openviic_test` mean R@K 51,27 → **54,99** (+3,73) nhưng `xm3600_test`
  79,67 → **75,85** (−3,82). Thích nghi miền thì mất một phần căn chỉnh đa ngữ gốc của CLIP —
  ngược chiều với phần chú thích ảnh, nơi mô hình mạnh hơn giúp nhiều nhất *ngoài* miền.
- **Lỗi phương pháp do AI phát hiện trong mã của chính mình:** `train_retrieval.py` chọn
  checkpoint theo `mean` của cả 6 chỉ số R@K. Trên số thật, `mean` tăng đều qua 5 epoch
  (55,22 → 56,20) nhưng toàn bộ mức tăng đến từ chiều ảnh → văn bản (61,81 → 66,05), còn chiều
  văn bản → ảnh tệ dần (`t2i_r1` 30,49 → 26,64). Đề tài là "tìm ảnh bằng tiếng Việt", tức
  chiều văn bản → ảnh, nên tiêu chí cũ chọn đúng epoch tệ nhất cho nhiệm vụ. Đã thêm
  `train.select_by` (mặc định `t2i`); áp vào số cũ thì `t2i` chọn epoch 1, `mean` chọn epoch 5.
- R3 chết ngay lúc nạp: mã remote của Jina CLIP v2 import `clip_loss` từ
  `transformers.models.clip.modeling_clip`, mà `transformers` 5.x đã bỏ hàm này. Chẩn đoán và
  vá **hoàn toàn ở local** (bản local cũng là 5.25.0 nên tái hiện đúng lỗi), không tốn lượt GPU
  nào để thử. Không chạy model thật ở local vì `trust_remote_code=True` thực thi mã bên thứ ba.
- Việc bỏ `!python` (xem dưới) tự chứng minh ngay trong lần chạy thứ 9: R3 hỏng nhưng R2 và
  phân tích **vẫn chạy xong**, và ô tổng kết báo đúng tên hai việc hỏng. Với mã cũ thì R3 hỏng
  sẽ bị nuốt im lặng và run báo COMPLETE.

**Cải tiến hạ tầng chạy thí nghiệm và bảng biểu:**

- `!python` của IPython **bỏ qua mã lỗi**, nên mọi bước R1/R2/R3/analysis trước đây có thể hỏng
  mà không ai biết. Thay bằng `subprocess` có kiểm `returncode`.
- `assert` giữa notebook giết cả lượt chạy khi một job hỏng, mất luôn hàng chờ GPU đã trả tiền.
  Gom lỗi lại, báo ở ô cuối.
- `TASK` nhận list để dồn nhiều việc vào một lượt push.
- `make_tables.py` in α của bảng, và báo động nếu các dòng không cùng một α — cần thiết vì tên
  file kết quả không chứa α (hợp đồng G8) nên chuyện trộn α hoàn toàn vô hình.

**Lần chạy thứ 10 — số cuối ở α = 0,8:**

- Train lại 9 run đã mất checkpoint rồi chấm 4 tập test ở α = 0,8; **cả 9 khớp CIDEr val cũ đến
  hai chữ số**, nên số mới là của đúng những mô hình đã cho số cũ. 6 run còn giữ được checkpoint
  thì chấm trên CPU local, không tốn GPU.
- **RQ1 đổi phát biểu khi sang α đã tinh chỉnh.** Ở α = 0, ô in-domain là −1,29 (−3,4σ), trông
  như Transformer thực sự kém hơn. Ở α = 0,8 nó là −1,03 (−1,1σ), tức **hòa** — khớp với val
  (+0,00). Phát biểu cuối: không khác biệt in-domain, nhưng Transformer hơn ngoài miền một cách
  nhất quán (`uitviic` +4,03 và `xm3600` +1,63, cả hai +2,3σ).
- RQ2 không đổi và mạnh hơn: E4 − E3 = +3,03 (+5,9σ), E5 − E4 = +4,61 (+6,5σ) trên in-domain.

**RQ5 — chi tiết ở `docs/rq5_tim_anh.md`:**

- R2 hơn R1 ở **cả hai** tập trên cả ba mức R@K của chiều chữ → ảnh (`openviic` +3,51 ·
  `xm3600` +4,53 ở R@1), đổi lại chiều ảnh → chữ kém đi ~2 điểm R@1.
- **Lỗi tiêu chí chọn checkpoint đảo ngược kết luận.** Với tiêu chí cũ (`mean` cả hai chiều),
  R2 cho `xm3600` mean 75,85 — *thấp hơn* R1 (79,67), và kết luận là "tinh chỉnh làm mất khả
  năng tổng quát hóa". Với tiêu chí đúng (`t2i`), cùng lần train đó cho **81,31**, *cao hơn* R1.
  Cùng một dữ liệu, hai kết luận trái ngược, chỉ khác epoch được chọn.
- R@1 **phẳng theo độ dài truy vấn** (28,6 / 28,1 / 29,0) — câu dài hơn không giúp tìm đúng hơn.
- **R3 vẫn chưa có kết quả hợp lệ.** Lần đầu chết vì `clip_loss` (đã vá, vá chạy đúng); lần hai
  nạp được model nhưng cho R@1 = 0,03 % trên 3.600 ảnh, đúng mức ngẫu nhiên, **không exception
  nào** — script vẫn ghi file và `make_tables.py` đưa luôn vào bảng. Đã thêm cổng kiểm
  `kiem_embedding` (in chẩn đoán rồi chặn, kèm ngưỡng 5 lần mức ngẫu nhiên) nên số rác không bao
  giờ được ghi ra như kết quả nữa. Nguyên nhân chưa xác định; đã loại trừ thứ tự đầu ra, chuẩn
  hóa, hình dạng và định hướng ma trận bằng cách đọc mã remote.
- Cũng sửa: R3 tìm ảnh theo `file_name` của annotations (chuẩn G1) thay vì tự dò đuôi chữ
  thường — `openviic_test` có 1 ảnh đuôi `.JPG` nên bản cũ chạy được trên Windows mà chết trên
  Linux của Kaggle.

**Hình attention — và một lỗi vẽ làm hình nói sai:**

- `scripts/plot_attention.py` gọi `imshow(m, cmap="jet")` **không truyền `vmin`/`vmax`**,
  nên matplotlib co giãn từng ô theo min–max của riêng ô đó. Bản đồ attention gần như phẳng vì
  thế hiện ra thành mảng đỏ/xanh rực rỡ, **trông như** mô hình nhìn chăm chú vào một vùng. Hình
  cũ sẽ làm người đọc kết luận sai. Đã sửa: chia α cho mức đều rồi dùng thang màu phân kỳ đặt
  tâm tại 1,0, nên phẳng thì ra màu trung tính, và đồng bộ toàn bộ nhóm kiểm thử.
- Đo trên 60 ảnh: attention **có đỉnh thật ở 1–2 token đầu rồi sụp xuống gần như đều** (từ bước
  4, đỉnh chỉ còn ~1,2× mức đều, entropy chuẩn hóa 0,998–0,999). Đặc trưng CLIP cho bước đầu sắc
  hơn hẳn `resnet50` (3,55× so với 1,65×).
- Đã loại trừ hai cách giải thích tầm thường trước khi kết luận: `step()` trả về đúng `alpha`
  của softmax trên vùng ảnh (không phải đọc nhầm tensor), và đặc trưng ở các vị trí rất khác
  nhau (cos 0,19–0,39) nên attention có thừa thứ để phân biệt.
- Hệ quả: sau một hai từ đầu, "LSTM + attention" hoạt động gần như "LSTM trên vector ảnh gộp
  chung" — **giải thích được RQ1** (hai decoder hòa nhau in-domain trên `resnet50`). Chi tiết ở
  `docs/hinh_attention.md`.

**Phần thành viên tự quyết, không theo AI:** lựa chọn siêu tham số mô hình và tối ưu hóa,
thứ tự chạy thí nghiệm, và toàn bộ nội dung báo cáo.

---

## Trương Huy Hoàng (`24022341`) — Dữ liệu, tokenizer, đánh giá, `E8`–`E9`, `R4`, phân tích lỗi & demo

Công cụ: Antigravity (Gemini), giai đoạn chuẩn bị dữ liệu và hoàn thiện đánh giá/báo cáo (2026-11 → 2026-12).

### Mã nguồn và cấu hình — Mức 1

| Tệp | Nội dung AI hỗ trợ | Cách thành viên kiểm chứng |
|---|---|---|
| `scripts/prepare_data.py`, `clean_uitviic.py`, `caption_stats.py` | Chuẩn hóa G1, làm sạch UIT-ViIC, thống kê corpus | Chạy thật trên toàn bộ OpenViIC, UIT-ViIC, KTVIC, XM3600, COCO-Vi; kiểm khớp số ảnh/câu trong `docs/data_stats.md` |
| `scripts/dedup_sscd.py` | Lọc trùng ảnh giữa train và test bằng SSCD | Chạy thật trên Kaggle (kể cả 118.287 ảnh COCO train2017): loại đúng 610 ảnh `openviic_train`, 401 ảnh `ktvic_test` (còn 157 ảnh sạch khớp mốc ViCLIP-OT), 3.851 ảnh `cocovi_train`; đối chiếu trực quan 20 cặp cận biên trong `docs/dedup_report.md` |
| `src/tokenizers/` (`normalize.py`, `base.py`, `syllable.py`, `word.py`, `bpe.py`, `build.py`) | Chuẩn hóa tiếng Việt và 3 tokenizer G3 | Đủ test trong `test_normalize.py`, `test_tokenizers.py`, `test_word_tokenizer.py`, `test_bpe_tokenizer.py`; sinh xong bộ artifacts (`tok_syllable`, `tok_word`, `tok_bpe`) |
| `src/eval/` (`caption_metrics.py`, `retrieval_metrics.py`) | Độ đo `BLEU-1..4`, `CIDEr`, `ROUGE-L` và `R@K` hai chiều | Đủ test trong `test_caption_metrics.py`, `test_retrieval_metrics.py`; đối chiếu trực tiếp kết quả thật trên các tập test |
| `scripts/run_r4.py`, `tests/test_run_r4.py` | Baseline `R4` (`BM25Okapi`) trên caption sinh | 6 test trong `test_run_r4.py`; chạy thật trên cả 3 seed `E5_s1..s3` cho `openviic_test` và `xm3600_test` |
| `scripts/error_analysis.py`, `tests/test_error_analysis.py` | Sinh mẫu 150 ảnh, tạo HTML xem ảnh và tổng hợp 6 loại lỗi | 3 test trong `test_error_analysis.py`; sinh `report/tables/error_sheet_150.csv` khớp 150/150 ảnh cục bộ và đồng bộ với Google Sheet |
| `scripts/make_tables.py`, `tests/test_make_tables.py` | Mở rộng `make_tables.py` để xuất thêm `results.csv` và 6 bảng LaTeX `booktabs` | 3 test trong `test_make_tables.py`; chạy trên đủ kết quả thật toàn dự án (`results.md` 52 dòng, bỏ qua 0 file, đủ 6 bảng LaTeX kể cả Bảng 6), bảo toàn chữ ký hàm và tránh báo nhầm trộn α khi có `greedy` |
| `configs/E8.yaml`, `configs/E9.yaml`, `notebooks/kaggle_eval_rq4.ipynb` | Cấu hình RQ4 (`tok_word`, `tok_bpe` trên nền `E4`) và notebook Kaggle đánh giá/RQ4 | Kiểm tra khớp từng khóa với `E4.yaml`; chạy train và chấm test thật cho `E8_s1`, `E9_s1` và đủ 24 lượt đánh giá `greedy`/`beam5` của `E1–E4` (3 seed) trên GPU T4 ×2 của Kaggle; kiểm tra cú pháp toàn bộ 17 cell |
| `app/demo.py` (giao diện & bản vá nhỏ) | Giao diện Gradio ban đầu, cập nhật `alpha=0.8` cho beam search và hỗ trợ đuôi ảnh hoa `.JPG` | 7 test trong `tests/test_demo_backend.py` (bao gồm kiểm ảnh `.JPG`); kiểm CLI `--help` |

### Gán nhãn lỗi 150 ảnh và tài liệu báo cáo

- **Gán nhãn 150 ảnh (`report/tables/error_sheet_150.csv`):** ghép dự đoán từ `E5_s1`, xuất lưới ảnh thật trong `vicap-data/images/` để cả 3 thành viên kiểm tra trực quan 150 cặp (ảnh, caption dự đoán, 2 câu tham chiếu), phân loại theo 6 nhãn chuẩn và tổng hợp vào `docs/error_analysis.md`.
- **Tài liệu báo cáo & slide:** dựa trên số liệu thực nghiệm đã kiểm chứng trong `docs/` và `runs/`, tổng hợp thành `docs/rq4_tokenizer.md`, bộ báo cáo LaTeX ACL hoàn chỉnh trên Overleaf (`report/main.tex`, `report/references.bib`, 4 hình `report/figures/fig_*`, 6 bảng `report/tables/table1..6.tex`) và bộ slide thuyết trình Beamer (`report/slides.tex`). Các thành viên kiểm tra đối chiếu lại từng số liệu và quyết định nội dung cuối cùng đưa vào báo cáo.

## Dương Việt Hưng (`24022347`) — Đặc trưng ảnh, LSTM + Attention & tiền huấn luyện COCO-vi (`RQ3`)

Công cụ: Claude Code (Claude Opus 5.5), 2026-11-28 → 2026-12-07. Mọi commit có mã do AI sinh
đều ghi `Co-Authored-By: Claude Opus 5.5` (23a04c9, bbecdb5, 6a0183c, 064cbe5, 732544c, facb334,
8639423). Train và trích đặc trưng chạy trên Kaggle (T4) do thành viên tự bấm chạy; AI không
có quyền vào Kaggle, chỉ đọc log và file kết quả tải về.

### Mã nguồn và cấu hình — Mức 1

Test chạy kiểm tra ở local (CPU, `pytest` 9.2): 19 qua, 1 bỏ qua
(`test_clip_hook_matches_pooled` cần `open_clip` và tải trọng số, không cài ở local).

| Tệp | Nội dung AI sinh | Cách thành viên kiểm chứng |
|---|---|---|
| `scripts/extract_features.py` | Trích đặc trưng G2 (`resnet50`, `clip_b32` + pooled, `clip_b16`), ghi memmap fp16, chạy tiếp được, ghi 0 cho ảnh hỏng | 2 test trong `tests/test_features.py`; trên Kaggle: shape đúng G2 cho 4 bộ + COCO (118.287 ảnh, 0 lỗi); 3 ảnh `openviic_test` không đọc được nên ghi vector 0 |
| `src/models/lstm_attention.py` | LSTM + attention cộng, cổng β, h0/c0 từ trung bình đặc trưng, doubly stochastic | 3 test trong `tests/test_lstm.py`: `step` khớp `forward` (≤ 1e-4), α cộng bằng 1, pad cuối câu không đổi kết quả |
| `src/data/caption_dataset.py` | `CaptionDataset` theo G4 | 3 test trong `tests/test_dataset.py` |
| `src/train.py` | Vòng train G7: AMP, plateau / warmup_cosine, early stopping theo CIDEr val, `--resume`, `init_from` | Cổng overfit 1 batch đạt; `E1`, `E3`, `E6`, `E7` train hết trên Kaggle; `init_from` dùng thật ở `E6` (nạp `best.pt` của `E7`, đã kiểm trọng số nạp đúng) |
| `configs/E1.yaml`, `E3.yaml`, `E6.yaml`, `E6_seed2.yaml`, `E7.yaml` | Toàn bộ | Đối chiếu siêu tham số chuẩn; `E3` khác `E1` đúng một dòng encoder; `E6` `lr` = 1/4 `lr` của `E4` |
| `notebooks/kaggle_features_lstm_rq3.ipynb` | Notebook mỏng: check / extract / overfit / train / eval, tự dò đường dẫn | Chạy thật trên Kaggle cho trích đặc trưng và các thí nghiệm `E1`, `E3`, `E6`, `E7` |
| `scripts/overfit_batch.py` | Cổng kiểm tra overfit 1 batch | Chạy trên Kaggle: đạt ngưỡng `CE < 0,1` |
| `scripts/plot_attention.py` | Vẽ attention LSTM và Transformer cross-attention phủ lên ảnh | 6 test trong `tests/test_plot_attention.py` |
| `scripts/rq3_vn_words.py` | Đếm từ đặc thù Việt Nam trong caption sinh ra và trong câu tham chiếu | 3 test trong `tests/test_rq3_vn_words.py`; đếm lại tay vài cụm ("mặc áo", "trên đó") trên file kết quả, khớp bảng |

### Rà soát chéo và sửa lỗi trong nhóm

- `scripts/plot_attention.py`: `imshow` không có `vmin`/`vmax` và min–max chuẩn hóa từng bản đồ làm hình attention gần phẳng trông như tập trung; được phát hiện khi rà soát chéo và sửa (24a1cd0, 134bba3, chi tiết ở `docs/hinh_attention.md`), đồng thời cập nhật `test_upsample_range` theo thang mới (tỉ số so với mức đều) ngày 2026-12-07.
- `scripts/overfit_batch.py`: ngưỡng `CE < 0,1` không đạt được khi có label smoothing; được phát hiện và sửa để ép `label_smoothing = 0` trong cổng overfit.
- `src/evaluate.py`: phát hiện sớm 5 lỗi (tokenizer đọc như dict, fallback in điểm giả, import `CaptionDataset` sai, `dataset[0]["feats"]`, thiếu `collate_fn`) và đã sửa hoàn chỉnh kèm test.
- `clip_b16`: `ViT-B-16` của open_clip dùng GELU trong khi trọng số `openai` train với QuickGELU → đổi sang `ViT-B-16-quickgelu` rồi trích lại (064cbe5).

### Phân tích RQ3 — Mức 1 (số liệu), Mức 2 (lời văn)

- Bảng trung bình ± độ lệch chuẩn, bảng từ đặc thù Việt Nam, bảng cụm dịch máy và 5 ví dụ trong `docs/rq3_cocovi.md` do AI hỗ trợ tính từ file kết quả `runs/*/results/*.json`. Thành viên đối chiếu lại: trung bình khớp `scripts/make_tables.py`, từng file kết quả đủ số ảnh của split.
- Lời văn diễn giải do AI soạn nháp, thành viên đọc lại, chỉnh sửa và quyết định nội dung đưa vào báo cáo.

### Gán nhãn lỗi

AI dựng trang HTML xem 50/150 ảnh được phân công (ảnh, caption `E5_s1`, 2 câu tham chiếu). Thành viên tự xem từng ảnh và quyết định nhãn; AI không gán nhãn.

**Phần thành viên tự quyết, không theo AI:** chọn cấu hình `E1` sau tinh chỉnh, quyết định chạy lại hay dừng các run trên Kaggle, chọn tiêu chí phân tích RQ3 và toàn bộ nội dung báo cáo.
