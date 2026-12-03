# Hình attention: đọc thế nào, và một kết quả bất ngờ

Hình nằm ở `report/figures/attn_lstm_<run>_<image_id>.png`, sinh bằng:

```bash
python scripts/plot_attention.py --ckpt runs/E3_s1/best.pt --dataset openviic \
    --image-dir <root>/images/openviic --image-ids 00000008718 ... \
    --feat-root <feat_root> --out report/figures
```

Chỉ vẽ được cho decoder LSTM (Transformer không có một α duy nhất để phủ lên ảnh). Câu trong
hình là **giải mã greedy**, nên có thể khác câu beam3 trong `report/tables/results.md`.

## Thang màu: 1,0 = mức đều

Mỗi ô chia α cho giá trị đều của nó (= trung bình của chính bản đồ, vì α cộng lại bằng 1 trên
T vùng nên trung bình theo pixel đúng bằng 1/T). Thang màu phân kỳ đặt tâm tại 1,0:

- **trắng** = đúng mức đều (mô hình không ưu tiên vùng này hơn vùng khác)
- **đỏ** = cao hơn mức đều · **xanh** = thấp hơn
- Tiêu đề hình ghi đỉnh của hình đó bằng bao nhiêu lần mức đều.

**Vì sao phải làm vậy.** Bản đầu của `plot_attention.py` gọi `imshow(m, cmap="jet")` mà không
truyền `vmin`/`vmax`, nên matplotlib co giãn **từng ô theo min–max của riêng ô đó**. Với bản đồ
attention gần như phẳng, việc đó biến chênh lệch cực nhỏ thành mảng đỏ/xanh rực rỡ — hình
*trông như* mô hình đang nhìn chăm chú vào một vùng, trong khi nó nhìn gần như đều khắp. Hình cũ
sẽ làm người đọc báo cáo kết luận sai. Đã sửa (`scripts/plot_attention.py` thuộc mảng B — **cần
báo lại cho người phụ trách**).

## Kết quả: attention có đỉnh ở 1–2 từ đầu rồi sụp xuống gần như đều

Đo trên 60 ảnh `openviic_test`, giải mã greedy. Entropy chuẩn hóa của α: **1,000 = phẳng tuyệt
đối**. "Đỉnh" = trọng số lớn nhất chia cho mức đều.

| Bước giải mã | E1 entropy | E1 đỉnh | E3 entropy | E3 đỉnh |
|---|---|---|---|---|
| 0 | 0,992 | 1,65× | **0,952** | **3,55×** |
| 1 | **0,981** | **2,24×** | 0,986 | 1,98× |
| 2 | 0,997 | 1,36× | 0,998 | 1,26× |
| 3 | 0,999 | 1,18× | 0,994 | 1,29× |
| từ 4 trở đi | 0,999 | 1,20× | 0,998 | 1,17× |

Hai điều:

1. **Attention thật sự hoạt động, nhưng chỉ ở đầu câu.** Ở bước 0–1 nó tập trung rõ vào chủ thể
   (trên ảnh `00000008718`, đỉnh đạt 7,86× mức đều, đúng vào người phụ nữ ở hai từ "một" và
   "người"). Từ bước 3 trở đi đỉnh chỉ còn ~1,2× mức đều, tức gần như không ưu tiên gì.
2. **Đặc trưng CLIP cho bước đầu sắc hơn hẳn**: 3,55× so với 1,65× của `resnet50`. Cùng chiều
   với kết quả RQ2 — đặc trưng CLIP định vị đối tượng tốt hơn.

Đã loại trừ hai cách giải thích tầm thường:

- **Không phải do đọc nhầm tensor**: `step()` của `LSTMAttention` trả về đúng `alpha` là softmax
  trên các vùng ảnh, chính cái dùng để tính vector ngữ cảnh.
- **Không phải do đặc trưng đồng nhất**: cos trung bình giữa các vị trí không gian là 0,19
  (`resnet50`), 0,33 (`clip_b32`), 0,39 (`clip_b16`) — các vùng rất khác nhau, attention có thừa
  thứ để phân biệt mà vẫn chọn gần như đều.

## Hệ quả cho báo cáo

Với phần lớn độ dài câu, vector ngữ cảnh `z = Σ αᵢ·encᵢ` ≈ **trung bình của toàn bộ đặc trưng
ảnh**. Nói cách khác, sau một hai từ đầu, "LSTM + attention" hoạt động gần như "LSTM trên một
vector ảnh gộp chung".

Điều này **giải thích RQ1**: trên `resnet50`, LSTM + attention và Transformer hòa nhau in-domain
(−1,03, tức −1,1σ — xem [chon_decoder.md](chon_decoder.md)). Nếu cơ chế attention gần như không
hoạt động sau từ thứ hai, thì hai kiến trúc thực chất đang dùng cùng một lượng thông tin ảnh, và
việc chúng ngang nhau là điều phải xảy ra chứ không phải trùng hợp.

Đây cũng là một hướng cải thiện cụ thể cho phần Hướng phát triển: attention sụp xuống mức đều có
thể do hệ số `lambda_attn` của ràng buộc doubly-stochastic, do dropout 0,5 ở nhánh attention,
hoặc do mô hình học được rằng vector gộp chung là đủ cho văn phong mô tả chung chung của
OpenViIC. Chưa thí nghiệm để tách ba khả năng này.

## Các hình đã sinh

| Tệp | Mô hình | Ghi chú |
|---|---|---|
| `attn_lstm_E3_s1_00000008718.png` | clip_b32 + LSTM | tả đúng; đỉnh 7,86× vào người phụ nữ ở từ đầu |
| `attn_lstm_E3_s1_00000008767.png` | clip_b32 + LSTM | tả thiếu xe máy, chỉ nói về cửa hàng |
| `attn_lstm_E3_s1_00000008715.png` | clip_b32 + LSTM | greedy tả **đúng** màu biển, beam3 lại sai |
| `attn_lstm_E3_s1_00000006098.png` | clip_b32 + LSTM | nhận sai vật thể — ví dụ thất bại |
| `attn_lstm_E1_s1_00000008718.png` | resnet50 + LSTM | so sánh encoder trên cùng một ảnh |
| `attn_lstm_E1_s1_00000006098.png` | resnet50 + LSTM | so sánh encoder trên cùng một ảnh |
