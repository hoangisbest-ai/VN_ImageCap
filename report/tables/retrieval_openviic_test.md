# Phân tích tìm ảnh — R1 (zero-shot) trên `openviic_test`

2001 ảnh · 10001 câu · t2i R@1 24.81 · mean 51.27

## R@1 câu→ảnh theo độ dài truy vấn

| Nhóm | Số câu | R@1 |
|---|---|---|
| <= 10 âm tiết | 220 | 26.36 |
| 11-20 âm tiết | 7251 | 24.16 |
| > 20 âm tiết | 2530 | 26.52 |

## 20 truy vấn xếp sai top-1 (hạng tệ nhất trước)

| Truy vấn | Hạng đúng | Ảnh đúng | Top-1 đoán | Dài | Đếm | Màu | Từ VN | Nguyên nhân |
|---|---|---|---|---|---|---|---|---|
| gian hàng bên phải tấm hình trưng bày rất nhiều hủ nhiều màu | 2001 | 00000001010 | 00000011934 | 13 | x |  |  | |
| có nhiều người đang đi mua sắm ở một gian hàng trái cây có đặt nhiều loại trái cây | 1999 | 00000005095 | 00000007793 | 19 | x |  |  | |
| một poster quảng cáo được trang trí bằng màu vàng với chữ màu đỏ | 1996 | 00000000768 | 00000001086 | 14 | x | x |  | |
| một tấm áp phích quảng cáo màu vàng có chữ màu đỏ | 1993 | 00000000768 | 00000008755 | 12 | x | x |  | |
| một tờ quảng cáo có nền vàng và có hình ảnh các món ăn trong nó | 1985 | 00000000768 | 00000008716 | 16 | x | x |  | |
| người phụ nữ mặc áo xanh đứng sau người phụ nữ mặc áo kẻ đen trắng dưới nhà lá dừa | 1981 | 00000001041 | 00000009194 | 20 |  | x |  | |
| người đàn ông áo xám đang cùng người phụ nữ mặc áo xanh bên cạnh lựa trái cây | 1975 | 00000005095 | 00000006997 | 18 |  | x |  | |
| người đàn ông đeo kính đứng cạnh một người phụ nữ mặc áo xanh lam | 1955 | 00000005095 | 00000009388 | 15 | x | x |  | |
| hai người phụ nữ đang đi qua khu trưng bày giấy vệ sinh | 1951 | 00000001010 | 00000005128 | 13 | x |  |  | |
| poster màu nền vàng có nhiều ảnh đồ ăn liên quan đến quảng cáo | 1948 | 00000000768 | 00000008716 | 14 | x | x |  | |
| hai cô gái tóc dài mặc áo hoa đi giữa kệ đừng nhiều vật phẩm khác nhau | 1942 | 00000001010 | 00000005079 | 17 | x |  |  | |
| hai người phụ nữ đang mang váy đi giữa hai kệ hàng | 1942 | 00000001010 | 00000008746 | 12 | x |  |  | |
| người đàn ông mang áo polo màu xanh đang đứng lựa trái cây | 1927 | 00000005095 | 00000011911 | 13 |  | x |  | |
| một người đàn ông đeo đồng hồ đứng kế một người phụ nữ mặc áo xanh trước một gian hàng có nhiều quả màu xanh lá | 1925 | 00000005095 | 00000009164 | 26 | x | x |  | |
| có hai cô gái đang nở nụ cười trước kệ hàng được trưng bày nhiều sản phẩm | 1872 | 00000001010 | 00000009179 | 17 | x |  |  | |
| poster quảng cáo có nền màu vàng kết hợp chữ đỏ và nhiều hình ảnh món ăn minh họa | 1850 | 00000000768 | 00000008716 | 19 | x | x |  | |
| một tấm bìa màu đỏ hình tròn nằm giữa một tấm to hơn hình vuông | 1800 | 00000008796 | 00000011947 | 15 | x | x |  | |
| người mang áo khoác màu xanh rêu đang đứng bên cạnh người mang balo | 1745 | 00000005150 | 00000006093 | 14 |  | x |  | |
| bên phải của bức ảnh có những thùng màu vàng | 1737 | 00000001172 | 00000007417 | 10 |  | x |  | |
| người phụ nữ mang bộ áo quần màu đen đứng trước một cái cửa xếp | 1698 | 00000005401 | 00000010127 | 15 | x | x |  | |

> Cột *Nguyên nhân* để trống chủ ý: người viết xem ảnh rồi tự gán nhãn.
