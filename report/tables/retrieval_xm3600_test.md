# Phân tích tìm ảnh — R2 (R2_s1) trên `xm3600_test`

3600 ảnh · 7350 câu · t2i R@1 58.59 · mean 81.31

## R@1 câu→ảnh theo độ dài truy vấn

| Nhóm | Số câu | R@1 |
|---|---|---|
| <= 10 âm tiết | 840 | 48.33 |
| 11-20 âm tiết | 4174 | 56.68 |
| > 20 âm tiết | 2336 | 65.67 |

## 20 truy vấn xếp sai top-1 (hạng tệ nhất trước)

| Truy vấn | Hạng đúng | Ảnh đúng | Top-1 đoán | Dài | Đếm | Màu | Từ VN | Nguyên nhân |
|---|---|---|---|---|---|---|---|---|
| Chuông có hình | 1152 | 0d4d1169ecf7e56e | db0d8dbb68bc985d | 3 |  |  |  | |
| Hình nộm trong công viên có nhiều cây xanh | 854 | 4d2a58389bc580d4 | c104fa9844cd56d6 | 9 | x | x |  | |
| Chim bay | 805 | 35f62dfaec7a1c56 | 88cfdb6f3d1fe14c | 2 |  |  |  | |
| Một con pphoos nhỏ bán rất nhiều đồ | 711 | f0f684c336c9e9d6 | ec3f33b50590ce6c | 8 | x |  |  | |
| Một tòa nhà có lối kiến trúc châu âu có công rào đen phía trước có nhiều xe hơi đậu và một số người ngồi | 618 | f8736cfd1198d649 | 05b912dc7c89afce | 25 | x | x |  | |
| Một cột đèn cầy được dựng trước một dãy bàn gỗ | 545 | 829c12594ed2ac8d | f083b1623c77356c | 11 | x |  |  | |
| Ảnh chụp cận cạnh những quả tắc đã được cắt ngang nằm chồng lên nhau | 511 | 3145353afb7c7dda | 9dbd853e7b288a4c | 15 |  |  |  | |
| Quang cảnh góc rộng nhìn xuống đất rộng có nhiều căn nhà và lối đi | 478 | 468055081d9dec72 | f015404966e7c197 | 15 | x |  |  | |
| Phía trước cửa kính của một cửa hàng bán đồ ăn | 463 | cff5c3ae116cd26d | 764fa8e413926f04 | 11 | x |  |  | |
| Họa tiết truyền thống của Hàn Quốc | 443 | 2c669fb18d6755de | 60d3d1187a4bb7eb | 7 |  |  |  | |
| Tòa thành cao bị mất một phần trước có nhiều người và xe cộ vào buổi sáng | 293 | d4ea70ad745bccdf | ff653db6f011c516 | 17 | x |  |  | |
| Hai người đàn ông ngồi trên ghế cùng nhiều người khác | 273 | 98fbd215aeaf27e7 | d4e2dfbeeccbb8b8 | 11 | x |  |  | |
| Phần cánh trực trăng màu trắng trên nền đường xám phía trước có người đàn ông đứng trước xe hơi màu vàng sọc đen vào buổi sáng | 261 | ebc31b1b3f0fda29 | e2504e38beda13c9 | 27 |  | x |  | |
| Một vật bằng gỗ nâu trông như chiếc cát sét | 252 | 0f1b59c94d60658c | 18deefd6a2a21338 | 10 | x | x |  | |
| Rất nhiều tàu thuyền đang neo đậu xung quanh một cầu cảng nhỏ bên bờ kè đá trên sông | 239 | 087d26b0afcccfa0 | 97d5b32498d7565f | 19 | x |  | x | |
| Sân gạch vuông màu xám có các cột thấp chắn ra vào phía trước có sau lưng người tóc dài mặc áo khoác hồng đang đứng | 229 | fa040286b8081ce6 | 92bfe7bbc5a5579b | 26 |  | x |  | |
| Một bức ảnh của một công trình kiến trúc đang được tu sửa một phần dưới bầu trời xanh | 223 | a42b32c53e87e491 | fd758a1b1c788095 | 19 | x | x |  | |
| Một con ngõ nhỏ hẹp giữa hai toà nhà ống cao tầng và đôi nam nữ đang nắm tay nhau bước đi trên con hẻm ấy. | 214 | f4aac6342e431b40 | 1447c76465ed795e | 26 | x |  |  | |
| Hình vẽ tàn tích của một nhà thờ cổ với những mảng tường bong tróc trong rừng cây um tùm | 211 | 6fbd5e8112a64c6e | 9998951a5c8b06fb | 20 | x |  |  | |
| Lối đi giữa hai bên nước có sóng trắng phía xa có nhiều thuyền đậu | 206 | 087d26b0afcccfa0 | 5eb57b6cfe49bbc5 | 15 | x | x | x | |

> Cột *Nguyên nhân* để trống chủ ý: người viết xem ảnh rồi tự gán nhãn.
