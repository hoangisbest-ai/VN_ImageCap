# Hình attention: đọc thế nào, hai lỗi vẽ đã sửa, và một kết quả bất ngờ

Hình nằm ở `report/figures/attn_lstm_<run>_<image_id>.png`, sinh bằng:

```bash
python scripts/plot_attention.py --ckpt runs/E3_s1/best.pt --dataset openviic \
    --image-dir <root>/images/openviic --image-ids 00000008718 ... \
    --feat-root <feat_root> --out report/figures
```

Chỉ vẽ được cho decoder LSTM (Transformer không có một α duy nhất để phủ lên ảnh). Câu trong
hình là **giải mã greedy**, nên có thể khác câu beam3 trong `report/tables/results.md` — đã
chấm cả hai, xem bảng cuối tài liệu.

## Thang màu: 1,0 = mức đều

Giá trị vẽ lên ảnh là **tỉ số của α so với mức đều**, tính trên α thô rồi mới nội suy:

- **trắng** = đúng mức đều (mô hình không ưu tiên vùng này hơn vùng khác)
- **đỏ** = cao hơn mức đều · **xanh** = thấp hơn
- Tiêu đề hình ghi đỉnh của hình đó bằng bao nhiêu lần mức đều; `plot_attention.py` cũng in
  con số này ra stdout, để nó không chỉ nằm trong ảnh mà còn kiểm lại được.

### Hai lỗi đã sửa trong `scripts/plot_attention.py`

Cả hai lỗi dưới đây trong `scripts/plot_attention.py` đều khiến bản đồ attention phản ánh sai hành vi của mô hình và đã được khắc phục triệt để.

**Lỗi 1 — `imshow` không có `vmin`/`vmax`.** Bản cũ gọi `imshow(m, cmap="jet")`, nên matplotlib
co giãn *từng ô theo min–max của riêng ô đó*. Với bản đồ attention gần như phẳng, việc đó biến
chênh lệch cực nhỏ thành mảng đỏ/xanh rực rỡ — hình *trông như* mô hình đang nhìn chăm chú vào
một vùng, trong khi nó nhìn gần như đều khắp.

**Lỗi 2 — `upsample` min–max chuẩn hóa từng bản đồ về [0, 1]** ("để dễ nhìn"). Lỗi này nguy
hiểm hơn vì nó sống sót qua bản vá đầu: thang màu neo vào mức đều vẫn **vô nghĩa** khi dữ liệu
đưa vào đã bị co giãn mất thang tuyệt đối. Đo trên bản đồ tổng hợp:

| Bản đồ thử | Đỉnh/mức đều THẬT | Pipeline cũ in ra | Pipeline sau khi sửa |
|---|---|---|---|
| gần đều | 2,88× | **47,48×** | 2,82× |
| rất nhọn | 41,11× | **48,23×** | 40,47× |

Con số cũ phản ánh phép co giãn chứ không phản ánh độ tập trung — hai bản đồ khác nhau 14 lần
đều in ra ≈ 48×. Vì vậy **mọi con số đỉnh từng ảnh ghi trong bản trước của tài liệu này đều
sai** và đã được đo lại (ảnh `00000008718`: 5,94× chứ không phải 7,86×).

Bản sửa tính tỉ số trên α thô (chuẩn hóa lại cho tổng bằng 1 sau khi bỏ token CLS, rồi chia cho
mức đều 1/T) *trước khi* nội suy. Chênh lệch còn lại (2,82 so với 2,88) là do nội suy song
tuyến làm tù đỉnh — chấp nhận được và không gây hiểu sai.

Nhân tiện đã sửa `find_image` dò cả đuôi chữ HOA: `openviic` có một ảnh `.JPG`, chỉ dò chữ
thường thì chạy được trên Windows nhưng chết trên Linux của Kaggle — đúng lỗi đã gặp ở
`scripts/retrieval_r3.py`.

## Kết quả: attention có đỉnh ở 1–2 từ đầu rồi sụp xuống gần như đều

Đo trên **α thô** (không qua đường vẽ hình) với 60 ảnh `openviic_test`, giải mã greedy. Entropy
chuẩn hóa: **1,000 = phẳng tuyệt đối**. "Đỉnh" = trọng số lớn nhất chia cho mức đều.

| Bước giải mã | E1 entropy | E1 đỉnh | E3 entropy | E3 đỉnh | E3 trọng số CLS |
|---|---|---|---|---|---|
| 0 | 0,992 | 1,65× | **0,951** | **3,54×** | 0,018 |
| 1 | **0,981** | **2,24×** | 0,985 | 1,98× | 0,022 |
| 2 | 0,997 | 1,36× | 0,998 | 1,26× | 0,020 |
| 3 | 0,999 | 1,18× | 0,994 | 1,29× | 0,019 |
| từ 4 trở đi | 0,999 | 1,17× | 0,998 | 1,17× | 0,020 |

Ba điều:

1. **Attention thật sự hoạt động, nhưng chỉ ở đầu câu.** Ở bước 0–1 nó tập trung rõ vào chủ thể;
   từ bước 3 trở đi đỉnh chỉ còn ~1,2× mức đều, tức gần như không ưu tiên gì.
2. **Đặc trưng CLIP cho bước đầu sắc hơn hẳn**: 3,54× so với 1,65× của `resnet50`; trên cùng
   một ảnh, E3 đạt 5,94× và 10,38× còn E1 chỉ 2,81× và 2,69×. Cùng chiều với kết quả RQ2.
3. **Không phải attention trốn vào token CLS.** Trọng số đặt lên CLS là 0,020, mà mức đều của
   50 token đúng bằng 1/50 = 0,020 — mô hình không ưu tiên CLS chút nào. Nếu nó dồn vào CLS
   (một vector tóm tắt toàn ảnh) thì bản đồ không gian sẽ trông phẳng trong khi α thật ra rất
   tập trung, và kết luận sẽ ngược lại. Đã đo nên loại được khả năng này.

Hai cách giải thích tầm thường khác cũng đã loại:

- **Không phải do đọc nhầm tensor**: `step()` của `LSTMAttention` trả về đúng `alpha` là softmax
  trên các vùng ảnh, chính cái dùng để tính vector ngữ cảnh.
- **Không phải do đặc trưng đồng nhất**: cos trung bình giữa các vị trí không gian là 0,19
  (`resnet50`), 0,33 (`clip_b32`), 0,39 (`clip_b16`) — các vùng rất khác nhau, attention có thừa
  thứ để phân biệt mà vẫn chọn gần như đều.

## Nửa sau của câu chuyện: Transformer thì không sụp

Đo cùng cách, cùng encoder `clip_b32`, cùng 60 ảnh: cross-attention của E4 giữ **8,37× mức đều**
(entropy 0,775) ở bước ≥ 4, chỗ mà LSTM đã về 1,17× (entropy 0,998). Đó là lời giải cơ chế cho
RQ2 — chi tiết ở [cross_attention.md](cross_attention.md).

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

## Cách chọn 12 ảnh

Chọn theo **CIDEr từng ảnh** của E3_s1 (`clip_b32` + LSTM), không chọn bằng mắt. Lọc trước:

- **bỏ 3 ảnh đặc trưng-0** (`00000000768`, `00000001010`, `00000005095`): điểm thấp của chúng là
  lỗi dữ liệu chứ không phải lỗi mô hình, đưa vào báo cáo như ví dụ thất bại là nói sai;
- câu sinh ra ≥ 8 âm tiết, để có đủ bước giải mã mà xem;
- ảnh phải tồn tại trên đĩa, lấy `file_name` từ annotations (chuẩn G1).

Nhãn tốt/xấu được kiểm ở **cả hai cách giải mã**: nhóm tốt ≥ 180 CIDEr và nhóm xấu ≤ 18 ở cả
beam3 lẫn greedy, nên nhãn không phụ thuộc việc hình hiển thị câu greedy.

## Các hình đã sinh

**6 ảnh OpenViIC test** (E3_s1, `clip_b32` + LSTM):

| image_id | CIDEr beam3 | CIDEr greedy | Đỉnh | Ghi chú |
|---|---|---|---|---|
| `00000008718` | 312,23 | 287,18 | 5,94× | tốt — đỉnh rơi đúng vào người phụ nữ ở từ "một" |
| `00000009370` | 312,22 | 180,94 | 10,38× | tốt — đỉnh sắc nhất trong bộ |
| `00000005474` | 305,73 | 327,74 | 2,96× | tốt |
| `00000005414` | 0,01 | 15,22 | 4,31× | xấu — tả chung chung, bỏ sót xe tải ở cổng chợ |
| `00000007494` | 0,03 | 17,26 | 3,02× | xấu — thấy gian hàng, bỏ sót hẳn người |
| `00000001084` | 0,04 | 12,17 | 2,84× | xấu — ảnh chụp màn hình, sai màu và sai ứng dụng |

**6 ảnh Crossmodal-3600** (E3_s1):

| image_id | CIDEr beam3 | CIDEr greedy | Đỉnh | Ghi chú |
|---|---|---|---|---|
| `b5c89db55b6c4d21` | 231,01 | 228,15 | 3,78× | tốt |
| `96b9579cd2e97de7` | 240,24 | 206,90 | 1,90× | tốt — nhưng attention phẳng nhất bộ |
| `ccf3369b8a28780f` | 218,34 | 218,34 | 6,85× | tốt |
| `0d99f7332e5714ac` | 0,00 | 0,59 | 5,81× | xấu |
| `109c8cd4db8fbf4b` | 0,00 | 13,30 | 3,94× | xấu — bao bì có chữ |
| `1a023cfa4e6b7129` | 0,00 | 0,00 | 2,80× | xấu — bảng điểm điện tử |

**3 hình thêm, không nằm trong bộ 12:**

| Tệp | Dùng để |
|---|---|
| `attn_lstm_E1_s1_00000008718.png` | so encoder trên cùng ảnh: E1 2,81× so với E3 5,94× |
| `attn_lstm_E1_s1_00000009370.png` | so encoder trên cùng ảnh: E1 2,69× so với E3 10,38× |
| `attn_lstm_E3_s1_fb548bd4e87c660b.png` | ví dụ **CIDEr chấm sai**, xem dưới |

### `fb548bd4e87c660b`: CIDEr 296,85 cho một câu sai hẳn

Cả hai câu tham chiếu đều nói người phụ nữ **đang chạy bộ** ("đang chạy trong công viên",
"đang chạy bộ trên đường vào buổi sáng"), không ai nhắc tới xe máy hay cổng. Mô hình sinh ra
"một người phụ nữ mặc áo màu đỏ đang **đứng cạnh một chiếc xe máy**" (beam3, CIDEr **296,85** —
hạng 2 toàn tập) và "…đang **đứng trước một cái cổng màu xanh**" (greedy, CIDEr 245,09).

Sai cả hành động lẫn vật thể, mà điểm gần như cao nhất tập — toàn bộ điểm đến từ cụm trùng
"một người phụ nữ mặc áo màu đỏ đang". Đây là ví dụ cụ thể cho phần Hạn chế: **CIDEr thưởng
n-gram trùng, không kiểm mệnh đề đúng sai**, nên không được đọc CIDEr cao là "caption đúng".
Vì lý do này nó **không** được xếp vào nhóm "tốt" dù điểm rất cao.

### Một mẫu đáng nêu

3 trong 6 ví dụ xấu là **ảnh có chữ** (giao diện Zalo, bảng điểm bowling, bao bì snack). Cả ba
lần mô hình đều lùi về mô tả hình thức — "nhiều dòng chữ màu …" — thay vì nhận ra nội dung.
Ảnh chứa chữ là một điểm yếu nhất quán, đáng nêu một dòng trong phần Hạn chế.
