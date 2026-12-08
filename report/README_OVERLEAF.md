# Hướng dẫn biên dịch Báo cáo & Slide trên Overleaf

Thư mục `report/` chứa đầy đủ mã nguồn LaTeX cho cả **báo cáo ACL** (`main.tex`) và **slide thuyết trình Beamer** (`slides.tex`), cùng 6 bảng số liệu tự sinh từ `scripts/make_tables.py`, các hình minh họa trong `figures/` và tệp tài liệu tham khảo `references.bib`.

## 1. Biên dịch Báo cáo ACL (`main.tex`)

1. Mở Overleaf → chọn **New Project** → **Upload Project** và tải lên `NhomXX_DeTai05_overleaf.zip`.
2. Vào **Menu** (góc trên bên trái) → **Compiler** → chọn **XeLaTeX** (bắt buộc cho `fontspec` và tiếng Việt với `TeX Gyre Termes` / `TeX Gyre Heros` / `DejaVu Sans Mono`).
3. Mục **Main document** chọn `main.tex` → nhấn **Recompile**.

## 2. Biên dịch Slide thuyết trình (`slides.tex`)

1. Tải lên `NhomXX_DeTai05_slides_overleaf.zip` (hoặc mở cùng project nếu gộp chung tệp nguồn).
2. Chọn **Compiler** → **XeLaTeX**, đặt **Main document** là `slides.tex` → nhấn **Recompile**.

## 3. Cập nhật số liệu tự động

Nếu chạy bổ sung thực nghiệm và cần cập nhật lại bảng số liệu:

```bash
python scripts/make_tables.py --runs-root runs --out report/tables/results.md
```

Sau đó cập nhật 6 tệp `report/tables/table1_rq1_architectures.tex` … `table6_decoding.tex` lên Overleaf; `main.tex` nhúng trực tiếp các tệp này qua `\inputwidetable{...}` nên không cần sửa số thủ công.
