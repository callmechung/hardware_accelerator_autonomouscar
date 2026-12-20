# Branch `thesis-fpga`: phần FPGA (lane detection) của luận văn

> **Cập nhật 20/12/2026:** branch này giờ chứa toàn bộ báo cáo đã gộp của ba thành viên (từ `qthang`, commit `4b05028`), cộng bìa mới và các sửa đổi ở phần FPGA và kế hoạch Phase 2. `main.tex` chỉ dùng `chapters/ch1_*.tex` đến `ch6_*.tex`. Các file riêng `chapters/ch3/`, `ch4/`, `ch5/`, `ch6/` và `appendix/` là bản FPGA cũ, không còn được `\input`. Phần bên dưới mô tả trạng thái ngày 19/12.

Branch này đưa bản thảo phần FPGA của luận văn lên repo để cả nhóm review.
**Chưa merge vào `main`.** Đọc kỹ mục "Trước khi merge" bên dưới trước khi mở hoặc duyệt PR.

## 1. Nội dung của branch

| Đường dẫn (trong `hcmut-thesis-template-en/`) | Nội dung |
|---|---|
| `chapters/ch3/lane_detection.tex` | Ch3: thiết kế chuỗi lane detection |
| `chapters/ch4/RTL_implementation.tex` | Ch4: hiện thực RTL, block design, kiểm chứng |
| `chapters/ch5/lane_results.tex` | Ch5: kết quả đo trên KV260 (mục 5.4–5.4.9) |
| `chapters/ch6/conclu.tex` | Ch6: Summary of Achievements, Limitations, Future Work |
| `appendix/A_interfaces.tex` | Phụ lục A: bảng cổng của các IP (chuyển từ Ch4 sang) |
| `graphics/lane/`, `graphics/results/` | Hình của Ch3–Ch5 |
| `chapters/ch3_system_design.tex` … `ch6_conclusion.tex` | Chỉ thêm dòng `\input{...}` trỏ tới các file trên |
| `main.tex` | Thêm phần Appendices (`\appendix`, tiêu đề "APPENDIX A") |
| `hcmut-thesis.cls` | Thêm `\RequirePackage{float}` (cho `[H]`) |
| `.gitignore` | Bỏ qua `DATN-thamkhao/` và thêm vài đuôi file build |

Không đưa lên: `build/` (đã có trong `.gitignore` ở gốc repo), `notes/` (ghi chú cá nhân, chỉ giữ ở máy), `DATN-thamkhao/` (luận văn tham khảo của người khác, khoảng 226 MB), các file `main.aux`, `main.log`.

Mọi label của phần FPGA đều có tiền tố `fpga-` để không đụng label của các phần khác.

File text được lưu với xuống dòng LF (theo quy ước của repo). Trên Windows, nếu bật `core.autocrlf=true` thì file trong máy vẫn là CRLF như cũ.

## 2. Trích dẫn: phần FPGA đang dùng `\footnote`, chưa dùng `\cite`

Template của nhóm dùng BibTeX (`references.bib`, style `IEEEtran`) với `\cite{...}`. **Phần FPGA hiện ghi nguồn bằng `\footnote{...}`** ngay trong câu, chưa có entry nào trong `references.bib`. `references.bib` vẫn chỉ có 2 entry mẫu của template, và `ch1_introduction.tex` vẫn gọi `\cite{example_article2025,example_conf2024}`.

Trước khi merge, nhóm cần chốt một kiểu cho cả cuốn:
- **Chuyển sang `\cite`** (khớp với template và danh mục tài liệu tham khảo ở cuối luận văn): thêm các nguồn ở bảng 2.2 vào `references.bib`, thay từng `\footnote{...}` bằng `\cite[vị trí]{key}`, ví dụ `\cite[Sec.~9.3.1]{bailey2023}`. Các tham chiếu ngắn kiểu "Bailey, 2023, Sec. 9.3.3" cũng đổi thành `\cite[Sec.~9.3.3]{bailey2023}`.
- **Hoặc giữ footnote** cho cả cuốn; khi đó cần thống nhất định dạng footnote giữa các phần.

### 2.1. Danh sách 22 footnote hiện có (file:dòng)

| # | Vị trí | Nguồn (rút gọn) | Key gợi ý |
|---|---|---|---|
| 1 | `ch3/lane_detection.tex:128` | ITU-R BT.709-6 | `itu_bt709` |
| 2 | `ch3/lane_detection.tex:201` | Alshemi et al. 2022, Sec. 2.1; Guo & Wu 2023 | `alshemi2022`, `guo2023` |
| 3 | `ch3/lane_detection.tex:240` | Bailey 2023, Sec. 9.3.1, Eq. (9.25) (trích Abdou & Pratt 1979); Guo & Wu 2023, Secs. 2.2.2, 3.1; Alshemi 2022, Sec. 2.1 | `bailey2023`, `abdou1979`, `guo2023`, `alshemi2022` |
| 4 | `ch3/lane_detection.tex:263` | Bailey 2023, Secs. 9.3.2–9.3.3; Guo & Wu 2023, Secs. 2.2.2–2.2.3 | `bailey2023`, `guo2023` |
| 5 | `ch3/lane_detection.tex:298` | Yun & Park 2024, Sec. IV.A.4 | `yun2024` |
| 6 | `ch3/lane_detection.tex:303` | Canny 1986; Bailey 2023, Sec. 9.3.3; Guo & Wu 2023, Secs. 2.1, 2.2.3 | `canny1986`, `bailey2023`, `guo2023` |
| 7 | `ch3/lane_detection.tex:349` | Otsu 1979; Guo & Wu 2023, Secs. 2.2.4–2.2.5 | `otsu1979`, `guo2023` |
| 8 | `ch3/lane_detection.tex:358` | Bailey 2023, Sec. 8.1.5.3 (trích Lee & Park 1990) | `bailey2023`, `lee1990` |
| 9 | `ch3/lane_detection.tex:390` | Canny 1986; Yun & Park 2024, Sec. IV.A.5; Guo & Wu 2023, Secs. 2.2.5–2.2.6 | `canny1986`, `yun2024`, `guo2023` |
| 10 | `ch3/lane_detection.tex:410` | Bailey 2023, Secs. 13.4.2, 13.4.5; Guo & Wu 2023, Sec. 2.2.6 | `bailey2023`, `guo2023` |
| 11 | `ch3/lane_detection.tex:442` | Duda & Hart 1972; Bailey 2023, Sec. 13.8.1; Yun & Park 2024, Sec. IV.B.1 | `duda1972`, `bailey2023`, `yun2024` |
| 12 | `ch3/lane_detection.tex:486` | Yun & Park 2024, Sec. IV.B.3; Tang et al. 2020, Sec. 3.4.1 | `yun2024`, `tang2020` |
| 13 | `ch4/RTL_implementation.tex:54` | AMD WP272 | `wp272` |
| 14 | `ch4/RTL_implementation.tex:59` | AMD UG573; AMD UG901 v2025.1 | `ug573`, `ug901` |
| 15 | `ch4/RTL_implementation.tex:132` | LaForest (skid buffer); ZipCPU 2019; Abbas & Betz, FPL 2018; AMD PG085 | `laforest_skid`, `zipcpu2019`, `abbas2018`, `pg085` |
| 16 | `ch4/RTL_implementation.tex:142` | AMD PG021, Ch. 3 | `pg021` |
| 17 | `ch4/RTL_implementation.tex:146` | Arm IHI 0051A, Ch. 2 | `ihi0051a` |
| 18 | `ch4/RTL_implementation.tex:215` | Bailey 2023, Secs. 1.7.4, 2.2.1, 9.1.1 | `bailey2023` |
| 19 | `ch4/RTL_implementation.tex:312` | Bailey 2023, Secs. 4.2.3, 5.4.1 | `bailey2023` |
| 20 | `ch4/RTL_implementation.tex:1014` | Arm IHI 0022 (AXI4-Lite) | `ihi0022` |
| 21 | `ch6/conclu.tex:29` | Lin et al., ASPLOS 2018, Sec. 2.4 | `lin2018` |
| 22 | `ch6/conclu.tex:76` | AMD, trang sản phẩm Kria K26 | `amd_k26` |

Ch5 (`ch5/lane_results.tex`) không có footnote. Các bài Alshemi, Guo & Wu, Yun & Park chỉ được nhắc tên trong bảng của mục 5.4.8; thông tin đầy đủ của chúng nằm ở footnote của Ch3.

### 2.2. Danh sách nguồn duy nhất (để đưa vào `references.bib`)

Thông tin dưới đây chép từ các footnote. Chỗ ghi "thiếu" cần tra lại trước khi tạo entry.

| Key gợi ý | Nguồn |
|---|---|
| `itu_bt709` | ITU-R Recommendation BT.709-6, *Parameter values for the HDTV standards for production and international programme exchange* (kèm URL trong footnote) |
| `alshemi2022` | M. Alshemi, S. Saif, M. Taher, "Hardware Acceleration of Lane Detection Algorithm: A GPU Versus FPGA Comparison," *CS & IT*, pp. 191–199, 2022 |
| `guo2023` | L. Guo, S. Wu, "FPGA Implementation of a Real-Time Edge Detection System Based on an Improved Canny Algorithm," *Applied Sciences*, vol. 13, no. 2, 870, 2023 |
| `bailey2023` | D. G. Bailey, *Design for Embedded Image Processing on FPGAs*, 2nd ed., Wiley, 2023 |
| `abdou1979` | I. E. Abdou, W. K. Pratt, *Proceedings of the IEEE*, vol. 67, no. 5, pp. 753–763, 1979 (thiếu tên bài) |
| `yun2024` | H. Yun, D. Park, "Low-Power Lane Detection Unit With Sliding-Based Parallel Segment Detection Accelerator for FPGA," *IEEE Access*, vol. 12, pp. 4339–4353, 2024 |
| `canny1986` | J. Canny, "A Computational Approach to Edge Detection," *IEEE TPAMI*, vol. PAMI-8, no. 6, pp. 679–698, 1986 |
| `otsu1979` | N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," *IEEE Trans. SMC*, vol. 9, no. 1, pp. 62–66, 1979 |
| `lee1990` | S. U. Lee, R. H. Park, *IEEE Trans. SMC*, vol. 20, no. 3, 1990 (thiếu tên bài, số trang) |
| `duda1972` | R. O. Duda, P. E. Hart, "Use of the Hough Transformation to Detect Lines and Curves in Pictures," *Communications of the ACM*, vol. 15, no. 1, pp. 11–15, 1972 |
| `tang2020` | J. Tang, S. Li, P. Liu, "A Review of Lane Detection Methods Based on Deep Learning," *Pattern Recognition*, 2020 (thiếu volume, số bài) |
| `wp272` | AMD (Xilinx), *Get Smart About Reset: Think Local, Not Global* (WP272) |
| `ug573` | AMD, *UltraScale Architecture Memory Resources User Guide* (UG573) |
| `ug901` | AMD, *Vivado Design Suite User Guide: Synthesis* (UG901), v2025.1 |
| `laforest_skid` | C. E. LaForest, "Pipeline Skid Buffer," *FPGA Design Elements*, GateForge Consulting (kèm URL) |
| `zipcpu2019` | ZipCPU, "Building a Skid Buffer for AXI processing," 22/05/2019 (kèm URL) |
| `abbas2018` | M. Abbas, V. Betz, "Latency Insensitive Design Styles for FPGAs," FPL 2018, Dublin |
| `pg085` | AMD, *AXI4-Stream Infrastructure IP Suite v3.0* (PG085), 24/05/2023 |
| `pg021` | AMD, *AXI DMA v7.1 LogiCORE IP Product Guide* (PG021) |
| `ihi0051a` | Arm, *AMBA 4 AXI4-Stream Protocol Specification* (ARM IHI 0051A), 2010 |
| `ihi0022` | Arm, *AMBA AXI and ACE Protocol Specification* (ARM IHI 0022) |
| `lin2018` | S.-C. Lin, Y. Zhang, C.-H. Hsu, M. Skach, M. E. Haque, L. Tang, J. Mars, "The Architectural Implications of Autonomous Driving: Constraints and Acceleration," ASPLOS 2018, Williamsburg, VA, USA |
| `amd_k26` | AMD, "Kria K26 System-on-Module," trang sản phẩm (kèm URL) |

### 2.3. Nguồn đang được nhắc tới nhưng chưa có trích dẫn đầy đủ

| Nguồn | Nhắc ở đâu | Cần làm |
|---|---|---|
| D. K. Lam, "An Efficiency Hardware Design for Lane Detector Systems," *IJACSA*, vol. 15, no. 4, pp. 1177–1183, 2024 (key gợi ý `lam2024`) | `ch5/lane_results.tex`, mục 5.4.8 (dòng 515, 531, 552, 563) | Thêm footnote hoặc `\cite` |
| BDD100K | `ch5/lane_results.tex:37` trỏ tới `Chapter~\ref{ch:theoretical_background}` | Ch2 vẫn là khung của template; phần viết về BDD100K và trích dẫn của nó cần có trong Ch2 (phần của nhóm) |

## 3. Trước khi merge: checklist

Bản build kiểm tra (TeX Live 2023, `pdflatex` → `bibtex` → `pdflatex` ×2): **86 trang, không có lỗi, không có reference hay citation nào undefined, không thiếu file hình.**

- [ ] **Bắt buộc:** trong `chapters/ch6_conclusion.tex`, xóa 3 `\section` giữ chỗ của template (Summary of Achievements, Limitations, Future Directions) và chỉ giữ dòng `\input{chapters/ch6/conclu.tex}`. Hiện mục lục đang có 6.1–6.3 rỗng, lặp với 6.4–6.6. Không file nào khác tham chiếu tới 3 label `sec:summary_achievements`, `sec:limitations`, `sec:future_work`.
- [ ] Chốt kiểu trích dẫn (mục 2), rồi chuyển đổi nếu cần; bỏ 2 entry mẫu trong `references.bib` và câu `\cite` mẫu ở `ch1_introduction.tex` khi viết Ch1.
- [ ] Thêm trích dẫn cho Lam 2024 và BDD100K (mục 2.3).
- [ ] Sửa overfull `\hbox` (chữ tràn ra lề phải):
  - `ch4/RTL_implementation.tex`: 38 chỗ, lớn nhất 98 pt (dòng 790–800). Phần lớn do tên tín hiệu dài trong `\texttt{...}` không ngắt dòng được. Cách sửa: chèn `\allowbreak` vào tên dài (ví dụ `win\_top/\allowbreak bot`) hoặc viết lại câu.
  - `ch5/lane_results.tex`: 4 chỗ (dòng 22 hai chỗ 25,2 và 17,8 pt; dòng 64: 5,1 pt; dòng 233: 6,9 pt).
  - `frontmatter/05_tom_tat_vi.tex` dòng 6: 3,3 pt (file của template).
- [ ] Hình chưa dùng ở đâu (giữ hay xóa tùy nhóm): `graphics/lane/drawio/shared_block_flow.png`, `graphics/lane/drawio/skid_buffer_blockdiagram.png`, `graphics/lane/drawio/gray_converter_bd.png`, `graphics/lane/wavedrom/nms_thr.png`, `graphics/results/sd_00004.jpg`.
- [ ] Các phần của thành viên khác (Ch1, Ch2, phần AI và Robotics trong Ch3–Ch6) ghép vào cùng các file `chX_*.tex`; kiểm tra không trùng label và không trùng tiêu đề section với phần FPGA.
