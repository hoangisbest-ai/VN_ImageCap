# Báo cáo lọc trùng SSCD

| Cặp đối sánh | Trùng ở Train | Trùng ở Target |
|---|---|---|
| `openviic_train vs openviic_val` | 102 | 89 |
| `openviic_train vs openviic_test` | 107 | 101 |
| `openviic_train vs ktvic_test` | 423 | 401 |
| `openviic_train vs uitviic_test` | 0 | 0 |
| `openviic_train vs xm3600_test` | 0 | 0 |
| `cocovi_train vs openviic_val` | 0 | 0 |
| `cocovi_train vs openviic_test` | 0 | 0 |
| `cocovi_train vs ktvic_test` | 0 | 0 |
| `cocovi_train vs xm3600_test` | 4 | 4 |

## Thống kê sau lọc

| Tập | Ban đầu | Bị loại | Còn lại |
|---|---|---|---|
| `openviic_train` | 9088 | 610 | 8478 |
| `openviic_val` | 2011 | 0 | 2011 |
| `openviic_test` | 2001 | 0 | 2001 |
| `ktvic_test` | 558 | 401 | 157 |
| `uitviic_test` | 231 | 0 | 231 |
| `xm3600_test` | 3600 | 0 | 3600 |
| `cocovi_train` | 118287 | 3851 | 114436 |

## Đối chiếu KTVIC Test (ViCLIP-OT)
- Ban đầu: 558 | Bị loại: 401 | Còn lại: 157 (mốc tham chiếu ViCLIP-OT: ~157 ảnh sạch / 401 trùng trên 558).
- Đối chiếu ID giữa hai tập test (`data/splits/ktvic_test.txt` ∩ `data/splits/openviic_test.txt`): còn **66** ID ảnh trùng nhau (kiểm tra mẫu xác nhận cùng ảnh gốc; cả ViCLIP-OT và quy trình SSCD chỉ lọc rò rỉ train→test, không lọc chéo hai tập test).

## 20 cặp cận biên (Cosine 0.75 - 0.85)

| STT | Ảnh A | Ảnh B | Cosine |
|---|---|---|---|
| 1 | `openviic_train:00000000919` | `openviic_val:00000000480` | 0.7780 |
| 2 | `openviic_train:00000002597` | `openviic_val:00000003778` | 0.7515 |
| 3 | `openviic_train:00000002920` | `openviic_val:00000007614` | 0.7871 |
| 4 | `openviic_train:00000005528` | `openviic_val:00000003728` | 0.7501 |
| 5 | `openviic_train:00000006419` | `openviic_val:00000009528` | 0.7860 |
| 6 | `openviic_train:00000006759` | `openviic_val:00000000450` | 0.7504 |
| 7 | `openviic_train:00000006769` | `openviic_val:00000005847` | 0.7917 |
| 8 | `openviic_train:00000007371` | `openviic_val:00000005898` | 0.7810 |
| 9 | `openviic_train:00000008058` | `openviic_val:00000000474` | 0.7852 |
| 10 | `openviic_train:00000008226` | `openviic_val:00000007592` | 0.7891 |
| 11 | `openviic_train:00000008226` | `openviic_val:00000010697` | 0.7808 |
| 12 | `openviic_train:00000008537` | `openviic_val:00000007592` | 0.7686 |
| 13 | `openviic_train:00000009032` | `openviic_val:00000003568` | 0.7833 |
| 14 | `openviic_train:00000009486` | `openviic_val:00000000450` | 0.7504 |
| 15 | `openviic_train:00000012027` | `openviic_val:00000010673` | 0.7830 |
| 16 | `openviic_train:00000000397` | `openviic_test:00000000127` | 0.7518 |
| 17 | `openviic_train:00000000592` | `openviic_test:00000000774` | 0.7736 |
| 18 | `openviic_train:00000002077` | `openviic_test:00000000127` | 0.7916 |
| 19 | `openviic_train:00000004421` | `openviic_test:00000009689` | 0.7928 |
| 20 | `openviic_train:00000005204` | `openviic_test:00000010564` | 0.7870 |

### Nhận xét kiểm tra trực quan 20 cặp cận biên (0.75 – 0.80)
- Các cặp có độ tương đồng trong vùng `0.7501 – 0.7928` chủ yếu rơi vào 2 nhóm:
  1. **Ảnh chụp cùng một bối cảnh/hiện trường ở góc máy hoặc thời điểm hơi khác nhau** (ví dụ cặp #1, #2, #3, #4, #5 Chợ Bến Thành, #6/#14 quán Trùng Dương, #7 gian hàng chợ, #10/#11/#12 biểu đồ cập nhật theo ngày, #13 El Gaucho, #15 Big C, #16 Món Huế, #19 hàng cây đường phố).
  2. **Biến thể cắt khung (crop) hoặc chèn banner/watermark nhẹ từ cùng một ảnh gốc** (ví dụ cặp #8 giày 35K, #9 cổng Phan Thiết, #17 Hội An có banner top1hoian, #18 Món Huế, #20 Coopmart).
- **Đánh giá ngưỡng `cosine >= 0.80`**: Giữ nguyên ngưỡng `0.80` giúp loại sạch các bản trùng trực tiếp và giữ khớp hoàn toàn với mốc chuẩn của ViCLIP-OT trên `ktvic_test` (`157` ảnh sạch / `401` ảnh trùng trên `558`), đồng thời tránh loại nhầm quá tay các ảnh khác góc chụp ở `openviic_train`; tuy nhiên hiện tượng ảnh tin tức chèn chữ/crop nhẹ ở ngưỡng `0.75–0.79` là một đặc điểm dữ liệu đáng ghi nhận trong mục Limitations của báo cáo cuối.
