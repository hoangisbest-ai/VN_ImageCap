# RQ3 — Huấn luyện trước trên COCO dịch máy (COCO-vi)

Câu hỏi: huấn luyện trước trên COCO-2017 dịch máy (COCO-vi) rồi tinh chỉnh trên OpenViIC có tốt hơn chỉ train
trên dữ liệu người viết không?

Cả ba mô hình dùng chung encoder `clip_b32` và decoder Transformer (khối `model` của `configs/E4.yaml`,
d_model 512, 3 lớp, 8 đầu). Chấm test: beam3, α = 0,8.

| | Dữ liệu train | Tokenizer |
|---|---|---|
| E4 | OpenViIC (8.478 ảnh, 38.288 câu) | `tok_syllable` |
| E7 | chỉ COCO-vi (114.436 ảnh, 572.481 câu) | `tok_syllable_rq3` |
| E6 | khởi tạo từ E7, tinh chỉnh trên OpenViIC, lr = 1/4 | `tok_syllable_rq3` |

`cocovi_train` đã loại 3.851 ảnh: toàn bộ ảnh UIT-ViIC (vốn là ảnh COCO) và 4 ảnh trùng `xm3600_test`
(`docs/dedup_report.md`). Đối chiếu ID: `uitviic_test` ∩ `cocovi_train` = 0, `openviic_val`/`openviic_test`
∩ `cocovi_train` = 0 (SSCD).

## Kết quả

CIDEr, trung bình ± đlc. E4, E5: 3 seed (`report/tables/results.md`). E6, E7: **2 seed** (1, 2).

| Mô hình | val `openviic` | `openviic_test` | `ktvic_test` | `uitviic_test` | `xm3600_test` |
|---|---|---|---|---|---|
| E4 | 53,58 ± 0,27 | 55,87 ± 0,51 | 63,90 ± 2,67 | 14,69 ± 0,97 | 29,86 ± 0,56 |
| E7 | 24,20 ± 0,68 | 24,70 ± 1,62 | 43,15 ± 1,32 | **90,41 ± 2,27** | 35,72 ± 1,70 |
| E6 | **60,82 ± 0,22** | **62,69 ± 1,41** | **76,71 ± 2,56** | 38,69 ± 8,25 | **45,35 ± 1,31** |
| (E5, `clip_b16`) | 56,75 ± 0,38 | 60,49 ± 0,70 | 65,04 ± 1,64 | 16,28 ± 1,84 | 31,87 ± 0,81 |
| E4_s1 (cùng seed với E6_s1/E7_s1) | 53,56 | 55,98 | 66,51 | 13,67 | 29,92 |

Từng seed (s1 / s2): E6 val 60,97 / 60,66; test 61,69 / 63,69, 78,52 / 74,90, 44,52 / 32,85, 46,28 / 44,42.
E7 val 24,68 / 23,72; test 25,85 / 23,55, 44,09 / 42,21, 92,01 / 88,80, 36,92 / 34,52.

BLEU-4 / ROUGE-L trên `openviic_test` (trung bình 2 seed): E6 35,59 / 47,99; E7 15,20 / 32,00 (E4: 31,96 / 45,70).

### Đọc số

1. **Tinh chỉnh sau huấn luyện trước thắng ở cả 4 tập**: so với E4, E6 được +6,82 in-domain, +12,81 trên
   `ktvic`, +15,49 trên `xm3600` và +24,00 trên `uitviic`. Chênh lệch in-domain gấp ~5 lần đlc seed lớn
   hơn trong hai mô hình (E6: 1,41). So cùng seed 1 (E4_s1) cũng ra cùng kết luận: +5,71 / +16,36 / +30,85.
   Trên `openviic_test` E6 còn vượt E5 (+2,20) dù encoder yếu hơn, nhưng chênh lệch này chưa tới 2 đlc
   của E6.
2. **Chỉ COCO-vi thì kém hẳn in-domain** (E7 24,70, chưa bằng nửa E4) dù có gấp 15 lần số câu train: lệch
   miền ảnh (cảnh Việt Nam so với COCO) cộng lệch văn phong (câu dịch máy so với câu người viết).
3. **`uitviic_test` là ngoại lệ**: E7 đạt 90,41, gấp 6 lần E4. UIT-ViIC dùng ảnh COCO (thể thao), tức
   cùng miền ảnh với dữ liệu train của E7; không có rò rỉ ảnh (đối chiếu ID = 0). Tinh chỉnh trên OpenViIC
   kéo con số này xuống 38,69 — mô hình quên một phần miền COCO — nhưng vẫn gấp ~2,6 lần E4. Mức quên
   dao động mạnh giữa hai seed (44,52 / 32,85; tập chỉ 231 ảnh).
4. **E7 hơn E4 trên `xm3600`** (35,72 so với 29,86): COCO đa dạng cảnh hơn OpenViIC nên tổng quát
   tốt hơn khi ảnh không phải cảnh Việt Nam.
5. Quá trình tinh chỉnh: E6 đạt CIDEr val ~43 ngay sau epoch 1 (43,17 / 42,88), gần bằng E1 sau khi
   train xong; tốt nhất ở epoch 9 (s1, 60,97) và epoch 11 (s2, 60,66).

Lưu ý khi đọc: không so ngang giữa các cột (xem `docs/cach_doc_so_test.md`); `ktvic_test` và
`uitviic_test` nhỏ (157 và 231 ảnh), và 66 ảnh `ktvic_test` trùng `openviic_test`.

## Từ đặc thù Việt Nam

Số ảnh có caption chứa từ (`scripts/rq3_vn_words.py`, 20 từ; cả ba là seed 1). Chỉ liệt kê từ khác 0.

| Từ | E4 `openviic` | E6 `openviic` | E7 `openviic` | E4 `xm3600` | E6 `xm3600` | E7 `xm3600` |
|---|---:|---:|---:|---:|---:|---:|
| áo dài | 43 | 44 | **0** | 20 | 20 | **0** |
| nón lá | 42 | 31 | **0** | 29 | 10 | **0** |
| đền | 24 | 32 | **0** | 4 | 10 | **0** |
| chùa | 5 | 1 | **0** | 1 | 0 | **0** |
| xích lô | 4 | 3 | **0** | 1 | 1 | **0** |
| đèn lồng | 6 | 3 | **0** | 5 | 6 | **0** |
| quán | 9 | 17 | 5 | 5 | 7 | 0 |
| lúa / trâu | 0 / 0 | 0 / 0 | 0 / 0 | 6 / 1 | 8 / 7 | 0 / 0 |
| xe máy | 64 | 81 | 137 | 46 | 40 | 24 |
| chợ | 31 | 28 | 75 | 4 | 3 | 6 |
| thuyền | 43 | 51 | 82 | 62 | 61 | 94 |
| bánh mì | 0 | 1 | 3 | 0 | 12 | 33 |
| cà phê | 3 | 4 | 5 | 3 | 7 | 12 |
| vỉa hè | 3 | 3 | 6 | 4 | 13 | 23 |
| **tổng** (/2001, /3600) | 278 | 299 | 313 | 191 | 205 | 194 |

Ba điều:

1. E7 **không bao giờ** sinh ra áo dài, nón lá, đền, chùa, xích lô, đèn lồng — những khái niệm không có
   trong COCO. Tổng của E7 không thấp hơn chỉ vì các từ nó dùng nhiều (xe máy, chợ, thuyền, bánh mì)
   đều là bản dịch của khái niệm COCO có sẵn (*motorcycle*, *market*, *boat*, *bread/sandwich*).
2. Tinh chỉnh **khôi phục gần đủ** từ vựng Việt Nam: E6 ngang E4 ở "áo dài" (44 so với 43), nhiều hơn ở
   "đền", "quán"; riêng "nón lá" thấp hơn (31 so với 42 in-domain, 10 so với 29 trên `xm3600`).
3. E6 **giữ lại một ít dấu vết COCO** trên `xm3600`: "bánh mì" 12 (E4: 0), "vỉa hè" 13 (E4: 4),
   "cà phê" 7 (E4: 3) — các từ này ở E7 còn nhiều hơn.

**Đối chiếu với người viết** (`report/tables/rq3_vn_words_{openviic,xm3600}.md`, seed 1). Hai cột tham chiếu:
"1 câu" = tỉ lệ câu người viết chứa từ × số ảnh, tức số ảnh kỳ vọng nếu mỗi ảnh chỉ có một câu người viết
(so ngang được với một caption sinh ra); "≥1 câu" = số ảnh có ít nhất một câu người viết chứa từ (OpenViIC
~5 câu/ảnh, XM3600 ~2 câu/ảnh, nên cột này là trần trên).

| Từ | E4 `ov` | E6 `ov` | E7 `ov` | ref 1 câu / ≥1 câu `ov` | E4 `xm` | E6 `xm` | E7 `xm` | ref 1 câu / ≥1 câu `xm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| áo dài | 43 | 44 | 0 | 27 / 50 | 20 | 20 | 0 | 2 / 4 |
| nón lá | 42 | 31 | 0 | 34 / 78 | 29 | 10 | 0 | 1 / 1 |
| xe máy | 64 | 81 | 137 | 101 / 232 | 46 | 40 | 24 | 8 / 13 |
| đền | 24 | 32 | 0 | 4 / 17 | 4 | 10 | 0 | 21 / 37 |
| chùa | 5 | 1 | 0 | 8 / 32 | 1 | 0 | 0 | 9 / 15 |
| chợ | 31 | 28 | 75 | 47 / 139 | 4 | 3 | 6 | 15 / 28 |
| thuyền | 43 | 51 | 82 | 46 / 84 | 62 | 61 | 94 | 48 / 69 |
| quán | 9 | 17 | 5 | 35 / 123 | 5 | 7 | 0 | 32 / 55 |
| đèn lồng | 6 | 3 | 0 | 12 / 55 | 5 | 6 | 0 | 6 / 8 |
| bánh mì | 0 | 1 | 3 | 3 / 5 | 0 | 12 | 33 | 18 / 26 |
| cà phê | 3 | 4 | 5 | 7 / 31 | 3 | 7 | 12 | 23 / 33 |
| vỉa hè | 3 | 3 | 6 | 14 / 51 | 4 | 13 | 23 | 16 / 30 |
| ruộng | 0 | 0 | 0 | 3 / 8 | 0 | 0 | 0 | 13 / 18 |
| **tổng** (20 từ) | 278 | 299 | 313 | 363 / 961 | 191 | 205 | 194 | 227 / 357 |

- **In-domain, E4/E6 dùng "áo dài", "nón lá" đúng mức người viết** (43–44 và 31–42 so với 27 và 34 câu).
  E7 hoàn toàn thiếu.
- **Trên `xm3600`, mô hình học từ OpenViIC gán đặc thù Việt Nam cho ảnh không phải Việt Nam**: "áo dài"
  20 so với 2, "nón lá" 29 (E4) so với 1, "xe máy" 40–46 so với 8. E6 giảm "nón lá" còn 10 nhưng giữ
  nguyên "áo dài". E7 không mắc lỗi này vì COCO không có các khái niệm đó.
- **"đền" bị dùng quá tay trên `openviic`** (E4 24, E6 32 so với 4 câu người viết), trong khi trên `xm3600`
  lại thiếu (4–10 so với 21): mô hình gọi "đền" theo kiểu kiến trúc quen trong OpenViIC, không theo ảnh.
- **Cả ba đều thiếu** cảnh sinh hoạt: "quán" (5–17 so với 32–35), "đèn lồng", "chùa", "ruộng"; "vỉa hè" thiếu trên `openviic` (3–6 so với 14), nhưng trên `xm3600` E7 lại thừa (23 so với 16).
- **E7 thừa cảnh COCO in-domain**: "xe máy" 137, "chợ" 75, "thuyền" 82 so với 101, 47, 46. E4 lại thiếu
  "xe máy" (64). E6 ở giữa (81).
- Với từ gốc COCO trên `xm3600`, E6 gần người viết hơn E4: "bánh mì" 12 (E4 0, ref 18), "vỉa hè" 13 (E4 4,
  ref 16). Vậy "dấu vết COCO" của E6 ở mục trên phần lớn là nói đúng, không phải thừa; E7 thì thừa
  ("bánh mì" 33, "thuyền" 94).
- Đếm theo chuỗi con: "tết" có thể khớp "tết tóc"; nên không đưa vào bảng.

## Lối dịch máy trong caption của E7

Số ảnh có caption chứa cụm (seed 1, beam3):

| Cụm | E4 `openviic` | E6 `openviic` | E7 `openviic` | E4 `xm3600` | E6 `xm3600` | E7 `xm3600` | Gốc tiếng Anh |
|---|---:|---:|---:|---:|---:|---:|---|
| "mặc áo" | 601 | 654 | 39 | 877 | 675 | 103 | (OpenViIC tả quần áo, COCO thì không) |
| "… trên đó" | 0 | 1 | 115 | 4 | 5 | 223 | *with … on it* |
| "đứng xung quanh" | 2 | 8 | 144 | 6 | 11 | 57 | *standing around* |
| "đi bộ xuống một con (phố)" | 0 | 0 | 96 | 0 | 0 | 41 | *walking down a street* |
| "một bức ảnh của" | 0 | 0 | 40 | 0 | 0 | 36 | *a picture of* |
| "phía trước của" | 0 | 0 | 67 | 0 | 0 | 51 | *in front of* |
| "của nó" | 0 | 0 | 55 | 0 | 0 | 77 | *its* |
| `<unk>` | 0 | 0 | 8 | 30 | 0 | 4 | từ ngoài tokenizer |
| độ dài TB (âm tiết) | 14,9 | 14,4 | 12,4 | 14,5 | 13,4 | 12,0 | |

Tinh chỉnh **xóa gần hết** lối dịch máy: ở mọi cụm, E6 về đúng mức của E4 (0–11 ảnh), trong khi E7 dùng
chúng trên hàng chục đến hàng trăm ảnh. Tức là cái E6 giữ lại từ huấn luyện trước là hiểu biết về ảnh,
không phải văn phong. Phụ chú: tokenizer `tok_syllable_rq3` (dựng cả trên COCO-vi) cho E6 0 `<unk>` trên
`xm3600`, E4 với `tok_syllable` có 30.


Năm ví dụ (E7 so với E6 trên cùng ảnh `openviic_test`):

1. `00000000713` — E7: "một nhóm người **đi bộ xuống một con phố** bên cạnh các tòa nhà" ·
   E6: "một con đường có nhiều người qua lại với hai bên là hai dãy nhà". *walk down a street* dịch
   từng chữ; người Việt nói "đi trên phố".
2. `00000000127` — E7: "một cửa hàng bánh rán với một chiếc điện thoại di động **trên đầu trang của nó**" ·
   E6: "một cửa hàng có biển hiệu màu đen và dòng chữ màu vàng". *on top of it* bị dịch thành "đầu trang"
   (*top of page*); "bánh rán" (*donut*) là thiên lệch đồ vật của COCO.
3. `00000000173` — E7: "một tòa nhà với một chiếc đồng hồ **ở phía trước của nó**" ·
   E6: "một ngôi nhà có cửa sổ và cửa ra vào màu xanh". Đại từ sở hữu "của nó" thừa, không tự nhiên.
4. `00000000159` — E7: "một cửa hàng **tạp hóa chứa đầy** các mặt hàng khác nhau" ·
   E6: "một cửa hàng có biển hiệu màu xanh và chữ màu trắng". *grocery store filled with various items*.
5. `00000000736` — E7: "một người đàn ông và **một phụ nữ** đi bộ xuống một con phố **với một chiếc ô**" ·
   E6: "một người phụ nữ mặc áo trắng quần đen đang cầm một chiếc ô". *a man and a woman … with an umbrella*:
   thiếu "người", "với" thay cho động từ "cầm".

Mẫu chung: câu E7 ngắn hơn (12,4 so với 14,4 âm tiết), gần như không tả màu áo, ít dùng "đang", và
dùng cấu trúc giới từ tiếng Anh ("với", "của nó", "trên đó") thay cho động từ tiếng Việt.

## Hạn chế

- E6, E7 chỉ có 2 seed (E4, E5 có 3). Kết luận "E6 > E5" in-domain (+2,20) chưa tới 2 đlc của E6, chưa chắc.
- Bảng từ đặc thù Việt Nam và bảng lối dịch máy bên dưới chỉ dùng caption seed 1.
- E6/E7 dùng `tok_syllable_rq3`, E4 dùng `tok_syllable`; CIDEr chấm trên văn bản nên vẫn so được, nhưng
  không cô lập hoàn toàn tác động của dữ liệu.
- E7 dừng sớm: s1 ở epoch 7/8 (CIDEr val chững quanh 24,4–24,7); s2 ở epoch 4/8, tốt nhất ngay epoch 2
  (23,72). Với patience 2 và val dao động, E7 có thể chưa train đủ.
