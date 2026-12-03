# RQ5 — Tìm ảnh bằng câu tiếng Việt

Đây là nhiệm vụ **chữ → ảnh** (`t2i`): người dùng gõ một câu tiếng Việt, hệ thống trả về ảnh.
Chiều ảnh → chữ (`i2t`) được đo kèm để tham khảo, **không phải** nhiệm vụ của đề tài.

| Thí nghiệm | Nội dung | Trạng thái |
|---|---|---|
| R1 | Zero-shot, OpenCLIP `xlm-roberta-base-ViT-B-32` | xong |
| R2 | Tinh chỉnh LiT nhánh văn bản bằng InfoNCE, nhánh ảnh khóa | xong |
| R3 | Zero-shot Jina CLIP v2 (mốc so sánh mạnh) | **chưa có kết quả hợp lệ**; đã tìm ra nguyên nhân, đang chạy lại |

## R1 → R2: tinh chỉnh LiT có hiệu quả, đúng ở chiều cần thiết

| Tập test | Mô hình | t2i R@1 | t2i R@5 | t2i R@10 | i2t R@1 | mean R@K |
|---|---|---|---|---|---|---|
| `openviic_test` | R1 | 24,81 | 45,29 | 55,24 | 41,08 | 51,27 |
| | R2 | **28,32** | **50,23** | **60,02** | 39,33 | **53,32** |
| | Δ | **+3,51** | **+4,95** | **+4,78** | −1,75 | +2,06 |
| `xm3600_test` | R1 | 54,05 | 81,17 | 87,73 | 69,03 | 79,67 |
| | R2 | **58,59** | **84,44** | **90,99** | 66,89 | **81,31** |
| | Δ | **+4,53** | **+3,27** | **+3,27** | −2,14 | +1,64 |

Hai điều đọc được:

1. **R2 hơn R1 ở cả hai tập, trên cả ba mức R@K của chiều chữ → ảnh**, kể cả tập ngoài miền
   `xm3600_test` (+4,53 ở R@1). Nên tinh chỉnh LiT trên OpenViIC **không** làm mất khả năng tổng
   quát hóa đa ngữ của CLIP — nó cải thiện cả in-domain lẫn ngoài miền.
2. **Đổi lại là chiều ảnh → chữ kém đi** (−1,75 và −2,14 ở R@1). Đây là đánh đổi có chủ đích:
   checkpoint được chọn theo `t2i` vì đó là nhiệm vụ của đề tài.

Điểm 1 chỉ đúng khi chọn checkpoint đúng chiều — xem mục dưới.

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
tệ ở chiều cần thiết. Có thể `lr_encoder = 2e-5` hơi cao. Chưa thử mức thấp hơn vì
`plan/PLAN.md` chốt siêu tham số của R2; đây là biến thể đáng chạy nếu còn thời gian.

## Phân tích RQ5

`scripts/retrieval_analysis.py` sinh `report/tables/retrieval_<split>.md`. Hai điều đáng nêu:

- **R@1 gần như không đổi theo độ dài truy vấn**: 28,64 (≤ 10 âm tiết) · 28,08 (11–20) · 28,97
  (> 20). Câu dài hơn **không** giúp tìm đúng hơn, dù chứa nhiều thông tin hơn — gợi ý rằng
  nhánh văn bản chưa dùng được phần thông tin thêm đó.
- Trong 20 truy vấn xếp sai nặng nhất, phần lớn mô tả bằng **màu sắc, vị trí trong ảnh
  ("bên phải", "góc trái") và số lượng**. Đó là những thuộc tính CLIP vốn yếu.

## R3 chưa có kết quả hợp lệ

Lần chạy đầu chết ngay lúc nạp model: mã remote của Jina CLIP v2 import `clip_loss` từ
`transformers.models.clip.modeling_clip`, mà `transformers` 5.x đã bỏ hàm này. Đã vá
(`va_clip_loss` trong `scripts/retrieval_r3.py`) và bản vá hoạt động.

Lần thứ hai nạp được model nhưng cho **R@1 = 0,03 %** trên 3.600 ảnh — đúng bằng mức ngẫu nhiên
(1/3600 = 0,028 %). Không có exception nào; script vẫn ghi file kết quả và `make_tables.py` đưa
luôn con số đó vào bảng RQ5. Đây là bẫy "nuốt lỗi" mà `CLAUDE.md` cảnh báo, ở dạng khác: không
có lỗi nào được báo, chỉ có số vô nghĩa trông như kết quả.

Đã xử lý hai việc:

- **Cổng kiểm `kiem_embedding`**: in chẩn đoán (shape, độ lệch chuẩn, cos trung bình giữa các
  ảnh khác nhau, cos cặp đúng so với cặp bất kỳ) rồi **chặn** nếu hai tháp lệch số chiều, nếu
  embedding gần như giống nhau hết, hoặc nếu cặp đúng không giống nhau hơn cặp bất kỳ. Thêm
  ngưỡng cuối: `t2i R@1` dưới 5 lần mức ngẫu nhiên thì **không ghi file**.
- Sửa cách tìm ảnh: dùng `file_name` trong annotations (nguồn chuẩn G1) thay vì tự dò đuôi, và
  nếu phải dò thì dò cả chữ hoa. `openviic_test` có 1 ảnh đuôi `.JPG`, nên bản cũ tìm thấy nó
  trên Windows (không phân biệt hoa thường) nhưng **không** trên Linux của Kaggle — đó là lý do
  R3 trên `openviic_test` chết, trong khi `xm3600_test` (toàn `.jpg`) chạy qua.

**Lần thứ ba (v11) chết vì một nguyên nhân khác hẳn: JPEG bị cắt cụt.** Lỗi là
`OSError: image file is truncated (155 bytes not processed)` ở ảnh `00000001010`. Mã remote của
Jina tự gọi `Image.open(img).convert("RGB")` bên trong `encode_image`, nên không chặn được từ
phía ta ngoài cờ toàn cục `ImageFile.LOAD_TRUNCATED_IMAGES = True` (đã thêm vào đầu
`scripts/retrieval_r3.py`).

Ba lần chạy, mỗi lần chết vì một ảnh khác nhau, nên lần này đã **quét trước toàn bộ cả hai tập
test** đúng theo cách Jina mở ảnh: `openviic_test` có đúng 3 ảnh cắt cụt (`00000000768`,
`00000001010`, `00000005095` — cùng 3 ảnh cho đặc trưng vector 0 ở G2), cả 3 cứu được bằng cờ
trên; `xm3600_test` sạch hoàn toàn, 3.600/3.600 ảnh mở được. Không còn ảnh nào chặn đường.

## Tháp ảnh ra NaN — đã khoanh được vùng, chưa tìm ra nguyên nhân

Lần chạy v13 đi hết cả hai tập (ảnh cắt cụt và đuôi `.JPG` đã vá xong) và cổng
`kiem_embedding` khoanh được vùng lỗi:

| | `xm3600_test` | `openviic_test` |
|---|---|---|
| độ lệch chuẩn theo chiều — **ảnh** | **nan** | **nan** |
| độ lệch chuẩn theo chiều — câu | 0,0224 | 0,0212 |
| cos trung bình giữa các câu khác nhau | 0,2724 | 0,3536 |

**Tháp văn bản khỏe hoàn toàn, tháp ảnh ra NaN sạch.** Và vì NaN *không phải* exception,
`argsort` vẫn chạy, vẫn trả về một thứ tự nào đó, nên `t2i R@1` rơi đúng mức ngẫu nhiên và
trông y như một kết quả thật. Đây là bẫy "nuốt lỗi" mà `CLAUDE.md` cảnh báo, ở dạng nguy hiểm
nhất: không lỗi nào được nêu, chỉ có số vô nghĩa đã được định dạng sẵn thành kết quả.

### Một giả thuyết hợp lý đã bị bác bỏ

Có một chuỗi ba mắt trông rất thuyết phục, và cả ba mắt đều là **sự thật kiểm chứng được**:

1. `config.json` của jina-clip-v2 ghi `torch_dtype: "bfloat16"`.
2. transformers 5.x đổi mặc định của `from_pretrained` từ fp32 sang `dtype="auto"`, tức lấy
   luôn dtype ghi trong config. Bản 4.x luôn nạp fp32, nên hành vi đổi mà mã không đổi dòng nào.
3. GPU Kaggle là **T4 (Turing, sm_75), không có bfloat16 phần cứng**.

Nhưng chuỗi đó **không phải nguyên nhân**. Run v14 ép `dtype=torch.float32`, log in ra
`dtype=torch.float32 · bf16 phần cứng: False`, và tháp ảnh **vẫn NaN 16384/16384 phần tử ngay
lô đầu**. Vẫn giữ fp32 vì nó đúng về nguyên tắc (trọng số checkpoint là fp16, config đòi bf16,
phần cứng không có bf16), nhưng không được ghi nó như một bản vá.

Bài học rút ra đáng hơn bản thân giả thuyết: **một cơ chế hợp lý, kiểm chứng được từng mắt, và
trùng khớp với triệu chứng vẫn có thể không phải nguyên nhân.** Chỗ sai là ở bước suy luận
"ba mắt đều đúng nên kết luận đúng" — chưa ai đo xem bỏ mắt thứ ba đi thì NaN có mất không.

### Các giả thuyết khác đã loại trừ

Loại trừ bằng cách đọc mã remote của Jina: thứ tự đầu ra (Jina sắp lại theo độ dài rồi đảo
ngược, phần đảo ngược đúng), chuẩn hóa L2 (bật sẵn), hình dạng trả về, và định hướng ma trận
`sim[câu, ảnh]` (giống hệt R1 đang cho số hợp lý). Không mắt nào là nguyên nhân.

### Cách đang dò tiếp

Thay vì đoán thêm, `scripts/retrieval_r3.py --chan-doan` chạy một lượt rồi thoát và trả lời
bốn câu, mỗi câu chia đôi không gian giả thuyết:

1. **Mọi tham số và buffer có hữu hạn không** — phân biệt lỗi *nạp trọng số* với lỗi *tính toán*.
2. Phiên bản `torch` / `transformers` / `xformers` / `timm` / `einops` trên Kaggle.
3. **Forward hook trên mọi submodule**, báo module đầu tiên có đầu ra NaN mà **đầu vào còn hữu
   hạn** — tức chỗ NaN được *sinh*, khác với hàng loạt module phía sau chỉ thừa hưởng.
4. **Chạy lại cùng trọng số trên CPU.** CPU hữu hạn mà GPU NaN ⇒ lỗi kernel/GPU; cả hai NaN ⇒
   lỗi mã hoặc trọng số.

### Hai cải tiến đã giữ lại

- **Kiểm `np.isfinite` ngay trong `encode_in_batches`.** v13 mã hóa xong 5.601 ảnh và 17.351 câu
  rồi mới báo điều mà lô 32 ảnh đầu đã biết — 116 phút cho một kết luận có sẵn ở giây thứ ba.
  v14 chết sau **6 phút**. Cổng kiểm cuối pipeline là đúng nhưng đặt quá muộn.
- **In dtype thật của tham số và `is_bf16_supported(including_emulation=False)`** vào log, nên
  giả thuyết dtype bị bác bỏ bằng một dòng log thay vì một vòng suy luận nữa.

R1 và R2 **không** bị ảnh hưởng bởi bất cứ điều nào ở trên: cả hai nạp model qua
`open_clip.create_model_and_transforms`, không đọc config của HuggingFace và mặc định fp32.
`scripts/retrieval_r3.py` là chỗ duy nhất trong repo gọi `from_pretrained`.

**RQ5 trả lời được mà không cần R3**: R1 là mốc zero-shot, R2 là đóng góp chính và hơn R1 rõ
rệt ở chiều cần thiết trên cả hai tập. R3 chỉ là mốc so sánh mạnh để đối chiếu.
