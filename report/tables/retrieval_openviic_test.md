# Phân tích tìm ảnh — R2 (R2_s1) trên `openviic_test`

2001 ảnh · 10001 câu · t2i R@1 28.32 · mean 53.32

## R@1 câu→ảnh theo độ dài truy vấn

| Nhóm | Số câu | R@1 |
|---|---|---|
| <= 10 âm tiết | 220 | 28.64 |
| 11-20 âm tiết | 7251 | 28.08 |
| > 20 âm tiết | 2530 | 28.97 |

## 20 truy vấn xếp sai top-1 (hạng tệ nhất trước)

| Truy vấn | Hạng đúng | Ảnh đúng | Top-1 đoán | Dài | Đếm | Màu | Từ VN | Nguyên nhân |
|---|---|---|---|---|---|---|---|---|
| bên phải của bức ảnh có những thùng màu vàng | 1998 | 00000001172 | 00000008312 | 10 |  | x |  | |
| người phụ nữ mặc áo xanh đứng sau người phụ nữ mặc áo kẻ đen trắng dưới nhà lá dừa | 1944 | 00000001041 | 00000009194 | 20 |  | x |  | |
| người phụ nữ mang bộ áo quần màu đen đứng trước một cái cửa xếp | 1916 | 00000005401 | 00000000757 | 15 | x | x |  | |
| người đàn ông mang áo màu trắng quần đen đang đi cạnh cô gái mang váy màu trắng hướng về phía bên trái của bức hình | 1833 | 00000009817 | 00000009958 | 26 |  | x |  | |
| một người phụ nữ mặc áo màu xanh dương đội nón lá đang cúi xuống làm việc | 1756 | 00000009187 | 00000000106 | 17 | x | x | x | |
| một người phụ nữ mặc áo hồng ở góc trái bức hình đang chăm chú viết cái gì đó | 1712 | 00000008336 | 00000007464 | 19 | x | x |  | |
| một lá cờ màu đỏ có ngôi sao màu vàng được treo trên một căn nhà | 1650 | 00000009116 | 00000009909 | 16 | x | x |  | |
| có người đang đứng giữa lối đi mà phía trên có một chiếc đồng hồ | 1545 | 00000008313 | 00000010183 | 15 | x |  |  | |
| người đàn ông mang áo khoác màu đen đang cầm một bao ni lông màu trắng trên tay | 1534 | 00000006962 | 00000005068 | 18 | x | x |  | |
| một người đàn ông mặc áo màu trắng đang ngồi xổm | 1516 | 00000009156 | 00000007477 | 11 | x | x |  | |
| người mang áo khoác màu xanh rêu đang đứng bên cạnh người mang balo | 1509 | 00000005150 | 00000006093 | 14 |  | x |  | |
| hai người phụ nữ đang đi qua khu trưng bày giấy vệ sinh | 1498 | 00000001010 | 00000005128 | 13 | x |  |  | |
| bên phải bức hình có một người đàn ông đang dùng tay trái giữ cái gì đó | 1494 | 00000001496 | 00000005493 | 17 | x |  |  | |
| một cô gái mang áo màu hồng đang đứng cạnh cô gái mang áo màu đen | 1442 | 00000007495 | 00000007468 | 16 | x | x |  | |
| có một chàng trai mang áo màu xanh lá đội mũ bảo hiểm màu đen đang chở một cô gái mang áo mào trắng đội mũ bảo hiểm màu đỏ trên chiếc xe máy màu đỏ | 1427 | 00000009390 | 00000005067 | 36 | x | x | x | |
| người phụ nữ mang quần màu đen đang ngồi trên chiếc ghế màu xanh bên cạnh có một người đàn ông đang đứng | 1418 | 00000008313 | 00000011936 | 23 | x | x |  | |
| trước tòa nhà màu xanh góc trái có hình năm người với màu khác nhau | 1416 | 00000001194 | 00000000771 | 15 | x | x |  | |
| người phụ nữ mang áo màu hồng và quần màu đen có cầm một cây bút đang đước trước mặt một người đàn ông mặc áo màu xám | 1413 | 00000008336 | 00000007742 | 28 | x | x |  | |
| một người đàn ông mặc áo màu trắng đang đứng gần một bức tường màu xám nằm ở phía bên tay phải | 1390 | 00000009199 | 00000007400 | 22 | x | x |  | |
| bé trai mang áo sọc ngang màu trắng đen và bé gái mang áo màu trắng đang ngồi đối diện bé trai mang áo màu trắng ở phía bên phải bức hình | 1353 | 00000009850 | 00000005069 | 32 |  | x |  | |

> Cột *Nguyên nhân* để trống chủ ý: người viết xem ảnh rồi tự gán nhãn.
