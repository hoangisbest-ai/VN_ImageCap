# RQ5 — Tìm ảnh bằng câu tiếng Việt

Đây là nhiệm vụ **chữ → ảnh** (`t2i`): người dùng gõ một câu tiếng Việt, hệ thống trả về ảnh.
Chiều ảnh → chữ (`i2t`) được đo kèm để tham khảo, **không phải** nhiệm vụ của đề tài.

| Thí nghiệm | Nội dung | Trạng thái |
|---|---|---|
| R1 | Zero-shot, OpenCLIP `xlm-roberta-base-ViT-B-32` | xong |
| R2 | Tinh chỉnh LiT nhánh văn bản bằng InfoNCE, nhánh ảnh khóa | xong |
| R3 | Zero-shot Jina CLIP v2 (mốc so sánh mạnh) | xong |

## R1 → R2: tinh chỉnh LiT có hiệu quả, đúng ở chiều cần thiết

| Tập test | Mô hình | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | mean R@K |
|---|---|---|---|---|---|---|
| `openviic_test` | R1 | 24,81 | 45,29 | 55,24 | 41,08 | 51,27 |
| | R2 | **28,32** | **50,23** | **60,02** | 39,33 | **53,32** |
| | Δ (R2−R1) | **+3,51** | **+4,95** | **+4,78** | −1,75 | +2,06 |
| | R3 | **30,07** | **52,09** | **61,77** | 40,28 | **53,96** |
| `xm3600_test` | R1 | 54,05 | 81,17 | 87,73 | 69,03 | 79,67 |
| | R2 | **58,59** | **84,44** | **90,99** | 66,89 | **81,31** |
| | Δ (R2−R1) | **+4,53** | **+3,27** | **+3,27** | −2,14 | +1,64 |
| | R3 | **63,86** | **87,28** | **92,61** | **70,81** | **83,85** |

Hai điều đọc được:

1. **R2 hơn R1 ở cả hai tập, trên cả ba mức R@K của chiều chữ → ảnh**, kể cả tập ngoài miền
   `xm3600_test` (+4,53 ở R@1). Nên tinh chỉnh LiT trên OpenViIC **không** làm mất khả năng tổng
   quát hóa đa ngữ của CLIP — nó cải thiện cả in-domain lẫn ngoài miền.
2. **Đổi lại là chiều ảnh → chữ kém đi** (−1,75 và −2,14 ở R@1). Đây là đánh đổi có chủ đích:
   checkpoint được chọn theo `t2i` vì đó là nhiệm vụ của đề tài.

Điểm 1 chỉ đúng khi chọn checkpoint đúng chiều — xem mục dưới. R3 để trong bảng cho dễ
đối chiếu; nó là mốc so sánh mạnh ở cỡ model khác, bàn riêng ở mục *R3* phía dưới.

## Lỗi tiêu chí chọn checkpoint, và vì sao nó đảo ngược kết luận

Bản đầu của `src/train_retrieval.py` chọn checkpoint theo `mean` của **cả 6** chỉ số R@K
(3 chiều chữ → ảnh + 3 chiều ảnh → chữ). Tiến trình thật trên `openviic_val`:

| epoch | `mean` (tiêu chí cũ) | t2i trung bình | i2t trung bình | t2i R@1 |
|---|---|---|---|---|
| 1 | 55,22 | **48,62** | 61,81 | **30,49** |
| 2 | 54,94 | 45,46 | 64,41 | 26,89 |
| 3 | 55,60 | 45,71 | 65,49 | 26,43 |
| 4 | 56,00 | 46,11 | 65,89 | 26,49 |
| 5 | 56,20 | 46,34 | **66,05** | 26,64 |

`mean` **tăng đều** qua 5 epoch, nên tiêu chí cũ chọn epoch 5. Nhưng toàn bộ mức tăng đó đến từ
chiều ảnh → chữ (61,81 → 66,05), còn chiều cần thiết **tệ dần** (48,62 → 46,34). Tiêu chí cũ do
đó chọn đúng epoch **tệ nhất** cho nhiệm vụ của đề tài.

Hệ quả rất lớn, không phải chuyện làm tròn. Với checkpoint sai (epoch 5), R2 cho
`xm3600_test` mean R@K **75,85** — *thấp hơn* R1 (79,67) 3,82 điểm, và kết luận lúc đó là
"tinh chỉnh làm mất khả năng tổng quát hóa". Với checkpoint đúng (epoch 1), R2 cho **81,31**,
tức *cao hơn* R1 1,64 điểm. **Cùng một lần train, hai kết luận trái ngược nhau, chỉ khác ở epoch
được chọn.**

Đã thêm `train.select_by` (`t2i` | `i2t` | `mean`), mặc định `t2i`, kiểm ngay trước vòng train
nên viết sai không tốn một epoch. Chiều đúng do **tên đề tài** quy định từ trước, không phải do
nhìn số rồi chọn.

Một quan sát còn tồn: epoch tốt nhất cho `t2i` là **epoch 1 trên 5**, tức càng tinh chỉnh càng
tệ ở chiều cần thiết. Có thể `lr_encoder = 2e-5` hơi cao. Chưa thử mức thấp hơn vì siêu tham số của R2 được giữ cố định theo cấu hình ban đầu; đây là biến thể đáng chạy nếu mở rộng thêm.

## Phân tích RQ5

`scripts/retrieval_analysis.py` sinh `report/tables/retrieval_<split>.md`. Hai điều đáng nêu:

- **R@1 gần như không đổi theo độ dài truy vấn**: 28,64 (≤ 10 âm tiết) · 28,08 (11–20) · 28,97
  (> 20). Câu dài hơn **không** giúp tìm đúng hơn, dù chứa nhiều thông tin hơn — gợi ý rằng
  nhánh văn bản chưa dùng được phần thông tin thêm đó.
- Trong 20 truy vấn xếp sai nặng nhất, phần lớn mô tả bằng **màu sắc, vị trí trong ảnh
  ("bên phải", "góc trái") và số lượng**. Đó là những thuộc tính CLIP vốn yếu.

## R3: mốc so sánh mạnh, và nó hơn R2

| tập test | mô hình | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | mean R@K |
|---|---|---|---|---|---|---|
| `openviic_test` | R2 (của ta) | 28,32 | 50,23 | 60,02 | 39,33 | 53,32 |
| | R3 (Jina) | **30,07** | **52,09** | **61,77** | **40,28** | **53,96** |
| | Δ | **+1,75** | **+1,86** | **+1,75** | **+0,95** | **+0,64** |
| `xm3600_test` | R2 (của ta) | 58,59 | 84,44 | 90,99 | 66,89 | 81,31 |
| | R3 (Jina) | **63,86** | **87,28** | **92,61** | **70,81** | **83,85** |
| | Δ | **+5,27** | **+2,84** | **+1,62** | **+3,92** | **+2,54** |

**R3 hơn R2 ở mọi chỉ số trên cả hai tập.** Ghi thật như vậy. Nhưng hai con số Δ kể một câu
chuyện cụ thể hơn là "model của ta kém hơn":

- **In-domain `openviic_test`: +1,75.** R2 chỉ tinh chỉnh **nhánh văn bản** của một ViT-B/32
  (~150M tham số) trên OpenViIC, mà gần bắt kịp một model 865M tham số, ảnh 512px, huấn luyện
  đa ngữ quy mô lớn. Khoảng cách hẹp lại nhờ tinh chỉnh đúng miền.
- **Ngoài miền `xm3600_test`: +5,27**, gấp ba lần. Đây là chỗ quy mô huấn luyện của Jina thắng,
  và cũng là giới hạn thật của cách tiếp cận LiT trên một tập in-domain duy nhất.

R3 là **mốc so sánh mạnh, không phải đối thủ cùng hạng**: nó zero-shot, lớn hơn ~6 lần, và
không được huấn luyện thêm trên dữ liệu của đề tài. Đặt cạnh nhau để biết R2 còn cách mốc mạnh
bao xa, chứ không phải để kết luận LiT vô dụng — R2 vẫn hơn R1 (cùng kiến trúc, cùng cỡ) rõ rệt
ở chiều cần thiết, và đó mới là so sánh có điều khiển.

## Vì sao R3 mất năm lần chạy mới ra số

Giữ lại mục này vì mỗi lần chết là một nguyên nhân **khác hẳn**, và cái cuối cùng là loại lỗi
nguy hiểm nhất: không exception, chỉ có số vô nghĩa trông như kết quả.

| # | Triệu chứng | Nguyên nhân |
|---|---|---|
| 1 | chết lúc nạp model | mã remote của Jina import `clip_loss` từ `transformers.models.clip.modeling_clip`, transformers 5.x đã bỏ hàm này |
| 2 | `openviic_test` chết, `xm3600_test` chạy qua | 1 ảnh đuôi `.JPG`; bản cũ tự dò đuôi chữ thường nên tìm thấy trên Windows mà **không** trên Linux của Kaggle |
| 3 | `OSError: image file is truncated` | 3 ảnh JPEG cắt cụt 1–155 byte; mã của Jina tự `Image.open` nên chỉ chặn được bằng cờ toàn cục `ImageFile.LOAD_TRUNCATED_IMAGES` |
| 4 | `t2i R@1` = **đúng** mức ngẫu nhiên, không lỗi nào | **tháp ảnh ra toàn NaN** (xem dưới) |
| 5 | `AssertionError: Cây mã nguồn không đúng` | lỗi quy trình của tôi: Kaggle **tự bọc** một lớp `repo/` khi giải nén, nên `git archive --prefix=repo/` tạo ra `repo/repo/src` |

### Lỗi số 4: transformers 5.x làm hỏng buffer `persistent=False`

Chuỗi nhân quả, đo được từng mắt:

1. `rope.freqs_cos` và `freqs_sin` đăng ký bằng `register_buffer(..., persistent=False)`, nên
   **không nằm trong checkpoint** — chúng được tính trong `__init__`.
2. transformers 5.x (`_move_missing_keys_from_meta_to_device`) gọi `torch.empty_like` trên mọi
   buffer không bền rồi **bỏ qua** bước khởi tạo lại: theo logic của nó thì hợp lý, vì buffer
   không bền bị xem là "khóa thiếu". Lỗi đã biết: huggingface/transformers#43950 và #48892.
3. Hai buffer nhận **bộ nhớ chưa khởi tạo**, đo được `|max| = 2,1e37`. Chúng là cos và sin nên
   lẽ ra phải nằm trong [−1, 1].
4. `rope.forward` là `t*freqs_cos + rotate_half(t)*freqs_sin` → đầu ra 2,3e38 thay vì ≤ 2|t|≈26.
5. `q @ k.T` **tràn fp32** (trần 3,4e38) thành `inf`; softmax trên hàng có `inf` ra NaN.
6. `argsort` trên NaN **không raise**, vẫn trả về một thứ tự → `t2i R@1` = mức ngẫu nhiên, đã
   được định dạng sẵn thành một file kết quả hợp lệ.

Bản vá dựng lại hai buffer đó, và nó xác nhận chẩn đoán bằng một dòng log:

```
rope.freqs_cos |max|: trước 2.103e+37 -> sau 1
```

Tham số của rope suy từ **hình dạng buffer** chứ không từ số học trên config: `freqs_cos` có
shape `(ft**2, 2*dim)`, nên hình dạng tự nó chốt cả hai ẩn, chỉ `pt_seq_len` lấy từ config. Rồi
gọi đúng `__init__` của Jina để nó tự tính, thay vì chép lại công thức. Kiểm chứng chéo với số
đo độc lập: `isqrt(1296) = 36 = 512//14` và `64//2 = 32 = 1024//16//2`, và 1296 đúng bằng số
token trong tensor NaN đã đo trước đó.

Phạm vi bản vá **chỉ** là rope. Cách tổng quát hơn — dựng model thứ hai bằng `from_config` rồi
chép mọi buffer không bền — **không dùng được**: mã của Jina tự gọi
`AutoModel.from_config(..., code_revision=...)`, mà `XLMRobertaLoRA.__init__` của transformers
5.x không nhận tham số đó nên nổ `TypeError`. Các buffer không bền còn lại đều là
`lora_dropout_mask` của tháp văn bản, chỉ được đọc khi dropout hoạt động mà truy xuất luôn chạy
`eval()`; xác nhận được **bằng số** chứ không bằng suy luận: cos giữa các câu 0,27–0,35.

### Một giả thuyết hợp lý đã bị bác bỏ, và nó đáng ghi lại

Trước khi tìm ra nguyên nhân thật, có một chuỗi ba mắt trông rất thuyết phục, và **cả ba mắt
đều là sự thật kiểm chứng được**: config của jina-clip-v2 ghi `torch_dtype: "bfloat16"`;
transformers 5.x đổi mặc định `from_pretrained` sang `dtype="auto"` nên lấy luôn dtype đó; T4
của Kaggle (sm_75) không có bf16 phần cứng. Nó cũng khớp triệu chứng.

Nhưng nó **sai**. Ép `dtype=torch.float32` rồi NaN vẫn y nguyên, 16384/16384 phần tử ở lô đầu.
Và nó sai cả ở cơ chế, không chỉ ở kết luận: **bf16 có cùng dải số mũ với fp32** (8 bit mũ), nên
nó chưa bao giờ có thể là nguyên nhân của một lỗi tràn.

Chỗ sai là bước suy luận "ba mắt đều đúng nên kết luận đúng" — chưa ai đo xem bỏ mắt thứ ba đi
thì NaN có mất không. Vẫn giữ `dtype=torch.float32` vì nó đúng về nguyên tắc (checkpoint lưu
fp16, config đòi bf16, phần cứng không có bf16), chỉ không ghi nó như một bản vá.

### Những cổng kiểm đã giữ lại

- **`np.isfinite` ngay trong vòng lặp lô.** Cổng `kiem_embedding` ở cuối pipeline bắt đúng lỗi
  NaN, nhưng chỉ sau khi mã hóa xong 5.601 ảnh và 17.351 câu — **116 phút** cho một kết luận mà
  lô 32 ảnh đầu đã biết ở giây thứ ba. Hạ xuống **6 phút**, và nhờ vậy giả thuyết bf16 bị bác bỏ
  bằng một dòng log thay vì một vòng suy luận nữa. Trên hạ tầng mà hàng chờ áp đảo, giá của một
  vòng lặp quyết định được thử bao nhiêu giả thuyết.
- **Cổng `rope.freqs_cos |max| ≤ 1`**, vì nó là cos. Sai thì dừng, không ghi ra số.
- **Ngưỡng `t2i R@1` dưới 5× mức ngẫu nhiên thì không ghi file**, cộng với `kiem_embedding` in
  chẩn đoán (shape, độ lệch chuẩn, cos cặp đúng so với cặp bất kỳ, ma trận cos 5×5).
- **`--chan-doan`**: hook mọi submodule, báo module đầu tiên có đầu ra xấu mà đầu vào còn lành,
  và đo **độ lớn** chứ không chỉ `isfinite` — chính phép đo độ lớn mới lộ ra rope, vì 2,3e38 vẫn
  là một số hữu hạn.

Chẩn đoán cuối cùng xác nhận mọi thứ đều lành:

```
độ lệch chuẩn theo chiều: ảnh 0,0180 · câu 0,0224
cos cặp ĐÚNG 0,3662  vs  cặp bất kỳ 0,0754
biên của cặp đúng: +0,2907 = 4,11× độ phân tán
```

## Kết luận RQ5

R1 là mốc zero-shot cùng kiến trúc. **R2 là đóng góp chính** và hơn R1 rõ rệt ở chiều chữ → ảnh
trên cả hai tập (+3,51 và +4,53 ở R@1) — đó là so sánh có điều khiển, cùng cỡ model, chỉ khác
việc tinh chỉnh. R3 là mốc so sánh mạnh và hiện còn hơn R2 (+1,75 in-domain, +5,27 ngoài miền),
cho thấy đúng khoảng cách còn lại tới một model đa ngữ quy mô lớn.
