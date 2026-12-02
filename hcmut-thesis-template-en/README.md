# HCMUT Graduation Thesis LaTeX Template (English / OISP Program)

Bộ khung LaTeX chuẩn báo cáo Luận văn Tốt nghiệp ĐH Bách Khoa TP.HCM (chương trình Giảng dạy bằng Tiếng Anh / Chất lượng cao — có sẵn trang **Tóm tắt** tiếng Việt song ngữ và hỗ trợ gõ tiếng Việt có dấu cho tên SV/GVHD).

## Cách 1: Dùng ngay trên Overleaf (Khuyên dùng)

1. Upload trực tiếp file **`hcmut-thesis-template-en.zip`** lên Overleaf (**New Project → Upload Project**).
2. Vào **Menu** (góc trên bên trái Overleaf) → chọn **Compiler: `pdfLaTeX`**.
3. Mở `main.tex` sửa tên đề tài, tên GVHD, danh sách SV và bấm **Recompile**.

## Cách 2: Biên dịch trên máy cá nhân (MiKTeX / TeX Live)

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Lưu ý nhỏ khi gõ LaTeX

- Luôn viết các mục trong `main.tex` hoặc ghi chú giữ chỗ bằng dấu ngoặc tròn `(...)`, tránh đặt dấu `[` ngay sau lệnh xuống dòng `\\` vì LaTeX hiểu nhầm `[...]` là tham số khoảng cách dọc.
- Không viết ký tự `@` bên trong dòng chú thích `%` của file `references.bib`.

## Cấu trúc thư mục

- `main.tex`: File gốc khai báo bìa và thứ tự ghép toàn bộ tài liệu.
- `hcmut-thesis.cls`: Class định dạng chuẩn (A4, lề `3.5 / 2.0 / 2.5 / 2.5 cm`, giãn dòng `1.5`, bìa khung đôi TikZ).
- `references.bib`: Cơ sở dữ liệu trích dẫn BibTeX chuẩn `IEEEtran`.
- `graphics/hcmut.png`: Logo ĐH Bách Khoa TP.HCM.
- `frontmatter/`: Nhiệm vụ luận văn, Cam đoan, Lời cảm ơn, Abstract (EN), Tóm tắt (VI), Danh mục từ viết tắt.
- `chapters/`: Khung 6 chương chuẩn (Chapter 1–6).
