# Hướng dẫn biên dịch Báo cáo ACL trên Overleaf

Thư mục `report/` đã có đầy đủ tệp nguồn LaTeX chuẩn ACL (`\usepackage[final]{acl}`, biên dịch **XeLaTeX**) kèm 6 bảng số liệu tự sinh từ `scripts/make_tables.py`, 4 hình minh họa và file `references.bib`.

## Cách đưa lên Overleaf (1 lần upload)

1. Mở Overleaf → chọn **New Project** → **Upload Project** và tải lên file nén `NhomXX_DeTai05_overleaf.zip` (hoặc nén các thành phần `main.tex`, `references.bib`, `acl.sty`, `acl_natbib.bst`, `tables/table*.tex`, `figures/*`).
2. Vào **Menu** (góc trên bên trái) → mục **Compiler** → chuyển sang **XeLaTeX** (bắt buộc để hỗ trợ `fontspec` và chữ tiếng Việt có dấu đầy đủ với bộ font `TeX Gyre Termes`).
3. Mục **Main document** chọn `main.tex` → nhấn **Recompile**.

## Việc cần điền trước khi xuất PDF nộp (`NhomXX_DeTai05.pdf`)

- Mở `main.tex`, tìm dòng `% TODO:` trong khối `\author{...}` để điền tên nhóm (`NhomXX`), họ tên, MSSV và email 3 thành viên.
- Nếu cập nhật lại kết quả thực nghiệm, chỉ cần chạy lại:
  ```bash
  python scripts/make_tables.py --runs-root runs --out report/tables/results.md
  ```
  và thay 6 tệp `tables/table1_*.tex` … `tables/table6_*.tex` trên Overleaf; `main.tex` nhúng trực tiếp chúng qua `\inputwidetable{...}` nên không cần sửa số tay.
