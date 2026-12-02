# Bảng kết quả

Sinh tự động bằng `scripts/make_tables.py`, đừng sửa tay.

### Sinh chú thích (RQ1–RQ4)

| Thí nghiệm | Split | Giải mã | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr | ROUGE-L | Số seed |
|---|---|---|---|---|---|---|---|---|---|
| E3 | openviic_test | beam3 | 68.77 | 53.79 | 41.30 | 31.27 | 51.43 | 45.09 | 1 |
| E3 | openviic_test | beam5 | 66.80 | 52.37 | 40.28 | 30.52 | 49.53 | 44.31 | 1 |
| E3 | openviic_test | greedy | 69.53 | 53.51 | 40.20 | 29.76 | 50.91 | 44.51 | 1 |

### Tìm ảnh bằng câu tiếng Việt (RQ5)

| Thí nghiệm | Split | t2i_r1 | t2i_r5 | t2i_r10 | i2t_r1 | i2t_r5 | i2t_r10 | mean | Số seed |
|---|---|---|---|---|---|---|---|---|---|
| R1 | openviic_test | 24.81 | 45.29 | 55.24 | 41.08 | 65.77 | 75.41 | 51.27 | 1 |
| R1 | xm3600_test | 54.05 | 81.17 | 87.73 | 69.03 | 90.47 | 95.56 | 79.67 | 1 |
