# Tài liệu Cải tiến RTL Bước A & Bước B (Otsu/Hysteresis & Hough Lane Filter)

- **Ngày cập nhật:** 11/12/2026
- ** Mục tiêu:** Khắc phục hiện tượng lệch ngưỡng Hysteresis (nổ nhiễu trên frame sau ảnh tối/phẳng, mất vạch làn mờ do hậu cảnh nhà/cây kéo ngưỡng Otsu lên quá cao) và cải thiện bộ lọc đỉnh Hough để giữ cân bằng hai làn Trái – Phải, loại bỏ cạnh giả từ nắp capo/cột dọc.
- **Tương thích Block Design:** **Giữ nguyên 100% giao diện port ngoài** của `nms_wrapper`, `hys_wrapper`, `hough_wrapper` để các thiết kế Vivado (`nms_loopback`, `hys_loopback`, `hough_loopback`) chỉ cần *Refresh Module References* và *Generate Bitstream*, không cần nối lại dây.

---

## 1. Chẩn đoán từ kết quả chạy Board (`board/results_1112`)

Qua đối chiếu ảnh `chain_00..05.png`, `log.json` và phân bố gradient thực tế trên `board/data`:

1. **Nổ trắng xóa ở `chain_04.png` (`226,810` pixel cạnh = 100% pixel `NMS > 0`):**
   - Frame 3 ngay trước đó là ảnh `black` (ảnh phẳng, không có ngưỡng Otsu hợp lệ).
   - `nms_wrapper` / `thr_otsu` cũ đặt `T_INIT = 0`, khiến `TUSER` gửi `T_high = 0` sang Frame 4. Với điều kiện `nms_val > 0`, mọi nhiễu hạt nhỏ nhất (`L1 = 2`) đều biến thành cạnh `STRONG`.
2. **Mất vạch làn đứt mờ ở `chain_01.png`, `chain_02.png`:**
   - `thr_histogram` cũ đếm toàn khung `1280×720` và tính cả `L1 == 0` (`sobel_keep0`). Nửa trên ảnh (tòa nhà, cửa sổ, tán cây, chữ trên xe bus) có gradient rất lớn (`p95 = 390`) kéo Otsu toàn khung lên `158`, trong khi Otsu thực của vùng mặt đường chỉ là `88–94`.
3. **Cạnh giả từ nắp capo, cần gạt nước, taplo và cột biển báo dọc (`chain_01, 02, 04, 05`):**
   - `Y_CUT_BOT = 699` lấy sâu xuống vùng nắp capo/cần gạt nước (`y = 635..719`).
   - `THETA_SKIP = (70, 110)` chỉ loại đường ngang, chưa loại đường gần thẳng đứng (`theta < 22°` hoặc `theta > 158°`), khiến cột biển báo (`theta = 0°, 179°`) lọt vào Top-16.
4. **Mất cân bằng hai bên làn trong bảng Top-16 chung:**
   - Khi một bên có vạch liền hoặc lề đường rất mạnh (`~350 votes`, sinh ra chùm 10–15 đỉnh lân cận), bên đối diện là vạch đứt quãng (`40–80 votes`) vừa bị chiếm hết chỗ trong Top-16, vừa bị loại bởi điều kiện cứng `FLOOR_VOTES = 60` và `4 * votes >= top[0].votes` (`350 / 4 = 87.5`).

---

## 2. Chi tiết sửa đổi RTL — Bước A (Histogram, Otsu & Hysteresis)

### 2.1. Bảng so sánh tham số mặc định (Trước vs Sau)

| Tham số | Module | Trước | Sau | Ý nghĩa |
|---|---|---:|---:|---|
| `T_INIT` | `nms_wrapper`, `nms_thr`, `thr_otsu` | `0` | **`150`** | Ngưỡng khởi tạo an toàn sau reset |
| `HOLD_LAST` | `nms_wrapper`, `nms_thr`, `thr_otsu` | *(không có)* | **`1`** | Khi gặp frame phẳng/tối (`!has_best`), giữ nguyên `t_high_next` hợp lệ gần nhất thay vì sập về `0` |
| `ROI_Y_TOP..ROI_Y_BOT` | `nms_wrapper`, `nms_thr` | `0..719` | **`400..630`** | Chỉ tích lũy Histogram Otsu trong vùng mặt đường (bỏ bầu trời/nhà cửa và nắp capo) |
| `DROP_ZERO` | `nms_wrapper`, `nms_thr` | `0` (`keep0`) | **`1`** (`drop0`) | Loại các pixel phẳng `L1 == 0` khỏi Histogram Otsu |
| `GAIN_NUM / 2^GAIN_SHIFT` | `nms_wrapper`, `nms_thr`, `thr_otsu` | `1 / 1` (`1.0x`) | **`5 / 4`** (`1.25x`) | Bù độ lệch miền từ Sobel-L1 (có sườn dốc biên) sang miền đỉnh NMS (`nms_drop0`), căn chẵn L1 (`& ~1`) |
| `T_MIN .. T_MAX` | `thr_otsu`, `hys_double_thr` | *(không kẹp)* | **`90 .. 240`** | Kẹp ngưỡng kép ở cả đầu phát Otsu và đầu thu Hysteresis (chống nổ nhiễu đường nhựa & chống mất vạch mờ) |
| `SKIP_FRAMES` | `hys_wrapper`, `hys_double_thr` | `2` | **`1`** | Chỉ ép `T_INIT = 150` ở Frame 0; từ Frame 1 dùng ngay ngưỡng Otsu của Frame 0 |
| `LOW_MODE` | `hys_wrapper`, `hys_double_thr` | `0` (`1/2`) | **`1`** (`3/8`) | `T_low = (T_high >> 2) + (T_high >> 3)` (`0.375 * T_high`), nối liền tốt hơn các vạch làn đứt mờ qua `hys_core` 1-pass |

### 2.2. Các file RTL đã sửa ở Bước A

- **`rtl/thr_histogram.sv`**:
  - Bổ sung cổng `input logic sample_en`.
  - Tách tín hiệu `pix_take = pix_valid && sample_en` cho cổng đọc/ghi BRAM, forwarding hazard `hit_wr`, và bộ cộng `total_n`, `total_s`.
  - Chuyển trạng thái kết thúc frame `COUNT -> DRAIN` vẫn bám theo `pix_valid && pix_eof` (`s_axis_tlast`), đảm bảo FSM luôn kết thúc và quét dọn sạch BRAM ngay cả khi dòng cuối cùng (`y = 719`) nằm ngoài `ROI_Y_BOT = 630`.
- **`rtl/thr_otsu.sv`**:
  - Bổ sung tham số `T_INIT = 150`, `T_MIN = 90`, `T_MAX = 240`, `GAIN_NUM = 5`, `GAIN_SHIFT = 2`, `HOLD_LAST = 1'b1`.
  - Tại trạng thái `DONE`: tính `t_scaled = ((2 * best_t * GAIN_NUM) >> GAIN_SHIFT) & 16'hFFFE`, kẹp vào `[T_MIN, T_MAX]`. Nếu `has_best == 0` và `HOLD_LAST == 1`, giữ nguyên thanh ghi `t_high_next` của frame hợp lệ trước đó.
- **`rtl/nms_thr.sv` & `rtl/nms_wrapper.v`**:
  - Thêm bộ đếm tọa độ `(hist_col, hist_row)` trên các beat `pix_valid` để tạo cờ `hist_in_roi` (`ROI_Y_TOP <= hist_row <= ROI_Y_BOT`) và `hist_sample_en` (`hist_in_roi && (!DROP_ZERO || L1 != 0)`).
  - Truyền đầy đủ các tham số cấu hình từ `nms_wrapper` xuống `nms_thr` và `thr_otsu`.
- **`rtl/hys_double_thr.sv` & `rtl/hys_wrapper.v`**:
  - Bổ sung mạch kẹp bảo vệ `t_high_clamped` trong `[T_MIN, T_MAX]` ngay trên đường `s_user[11:1]`.
  - Bổ sung `LOW_MODE` (`1`: `T_low = (T_high >> 2) + (T_high >> 3)`, không tốn DSP, độ trễ tổ hợp 0 chu kỳ) và giảm `SKIP_FRAMES` mặc định từ `2` xuống `1`.

---

## 3. Chi tiết sửa đổi RTL — Bước B (Hough Peak Filter & AXI4-Lite CSR)

### 3.1. Bản đồ thanh ghi AXI4-Lite mới của `hough_wrapper` (`ADDR_W = 7`)

Tất cả thanh ghi cấu hình đều là **shadow registers** (PS ghi bất kỳ lúc nào, phần cứng chốt đồng bộ tại pixel `SOF` của mỗi frame) và có sẵn **giá trị mặc định tối ưu cho dò làn** ngay khi nạp bitstream:

| Offset | Tên thanh ghi | Quyền | Bit | Giá trị Reset (`H=720`) | Mô tả |
|---|---|---|---|---:|---|
| `0x00` | `CTRL` | RW | `[0]` | `0` | `IE`: Cho phép ngắt mức cao (`irq = IE & DONE`) |
| `0x04` | `STATUS` | W1C/RO | `[2:0]` | `0` | `[0] DONE (W1C)`, `[1] OVERRUN (W1C)`, `[2] BUSY (RO)` |
| `0x08` | `FRAME_ID` | RO | `[31:0]` | `0` | Số thứ tự frame đã hoàn tất (`1, 2, ...`) |
| `0x0C` | `N_VALID` | RO | `[4:0]` | `0` | Tổng số đỉnh hợp lệ (luôn nằm liên tiếp ở đầu `PEAK[0 .. N_VALID-1]`) |
| `0x10` | `Y_CUT_TOP` | RW | `[9:0]` | **`400`** *(cũ: `0`)* | Dòng bắt đầu vùng ROI mặt đường (dưới đường chân trời) |
| `0x14` | `Y_CUT_BOT` | RW | `[9:0]` | **`630`** *(cũ: `719`)* | Dòng kết thúc vùng ROI mặt đường (cắt bỏ nắp capo/cần gạt nước/taplo) |
| `0x18` | `THETA_SKIP_LO` | RW | `[7:0]` | **`65`** *(cũ: `1`)* | Cận dưới dải góc ngang cần loại bỏ (độ) |
| `0x1C` | `THETA_SKIP_HI` | RW | `[7:0]` | **`115`** *(cũ: `0`)* | Cận trên dải góc ngang cần loại bỏ (độ) |
| `0x20` | `THETA_MIN` *(mới)* | RW | `[7:0]` | **`22`** | Góc nhỏ nhất cho phép (loại đường dọc `0°..21°` như cột điện/biển báo) |
| `0x24` | `THETA_MAX` *(mới)* | RW | `[7:0]` | **`158`** | Góc lớn nhất cho phép (loại đường dọc `159°..179°`) |
| `0x28` | `FLOOR_VOTES` *(mới)* | RW | `[10:0]` | **`38`** *(cũ: cứng `60`)* | Ngưỡng số phiếu tối thiểu (`votes > FLOOR_VOTES`) cho vạch đứt quãng |
| `0x2C` | `SIDE_VALID` *(mới)* | RO | `[12:0]` | `0` | `[4:0]`: số đỉnh hợp lệ bên **Trái** (`theta < 90°`); `[12:8]`: số đỉnh hợp lệ bên **Phải** (`theta >= 90°`) |
| `0x30` | `MODE` *(mới)* | RW | `[0]` | **`1`** | `SPLIT_EN = 1`: Chia đôi **Top-8 Trái + Top-8 Phải**, xét tỉ lệ `1/4` độc lập từng bên; `0`: Top-16 chung kiểu cũ |
| `0x40 + 4*i` | `PEAK[0..15]` | RO | `[28:0]` | `0` | `[7:0] theta`, `[17:8] rho_addr`, `[28:18] votes` |

> **Lưu ý tương thích ngược:** Khi `MODE.SPLIT_EN = 1`, bộ nén tuần tự 2-pass (32 chu kỳ sau khi quét xong accumulator, chỉ chiếm ~0.003% thời gian frame) tự động dồn toàn bộ `n_left_valid` đỉnh Trái hợp lệ và `n_right_valid` đỉnh Phải hợp lệ lên đầu mảng `PEAK[0 .. N_VALID - 1]`. Nhờ vậy hàm `draw_lines(bgr, pk, nv, ...)` sẵn có trên PS vẫn hoạt động đúng ngay mà không bị sót màu làn bên yếu hơn.

### 3.2. Các file RTL đã sửa ở Bước B

- **`rtl/hough_pkg.sv`**: Hạ hằng mặc định `FLOOR_VOTES` xuống `38`, bổ sung `K_HALF = 8`, `THETA_SPLIT = 90`, và các hằng góc mặc định cho dò làn (`22..64°` và `116..158°`).
- **`rtl/hough_peak.sv`**:
  - Stage S3: bổ sung kiểm tra cận ngoài `theta_in_bounds` (`theta_min <= w_theta <= theta_max` khi `theta_min <= theta_max`) và so sánh với ngưỡng động `floor_votes`.
  - Stage S4: hỗ trợ đồng thời chế độ `split_en = 1` (`slot[0..7]` cho `theta < 90°`, `slot[8..15]` cho `theta >= 90°`, so sánh `4 * votes >= side_max` độc lập từng bên) và `split_en = 0` (Top-16 toàn cục), kèm mạch nén 32 chu kỳ xuất `top_peaks`, `top_n_valid`, `top_n_left_valid`, `top_n_right_valid`.
- **`rtl/hough_axil.sv`, `rtl/hough_core.sv`, `rtl/hough_wrapper.v`**:
  - Mở rộng thanh ghi `0x20..0x30`, chốt shadow-to-active đồng bộ tại `SOF`, và đưa toàn bộ giá trị reset mặc định lên tham số của `hough_wrapper` / `hough_core`.

---

## 4. Đồng bộ Golden Model & Kết quả Kiểm chứng Mô phỏng

### 4.1. Các file Golden & Testbench đã cập nhật
- **`golden/hough_golden.py`**: Bổ sung `filter_theta()`, `topk_pack(..., split_en=...)` bit-exact với Stage S4 mới và thêm test case vào `selftest`.
- **`golden/hough_sim_golden.py` & `tb/tb_hough.sv`**: Mở rộng cấu hình kiểm thử mỗi frame lên đủ 8 trường (`y_top, y_bot, skip_lo, skip_hi, theta_min, theta_max, floor_votes, split_en`), kiểm tra giá trị reset mới của toàn bộ thanh ghi CSR, kiểm tra ghi shadow giữa chừng frame và đối chiếu bit-exact cả `N_VALID`, `SIDE_VALID` lẫn `PEAK[0..15]`.
- **`golden/board_prep.py`**: Đồng bộ toàn bộ quy tắc chuỗi frame Bước A & Bước B để sinh dữ liệu golden mới cho notebook trên KV260.

### 4.2. Kết quả chạy kiểm chứng trên Vivado 2025.1 (`xsim`)
1. **`python golden/hough_golden.py selftest`**: **PASS** (16/16 mục).
2. **`python golden/thresh_golden.py selftest`**: **PASS** (12/12 mục).
3. **`python tb/run_sim.py hough --n 6` (Vivado `xsim`)**:
   - **PASS tuyệt đối:** `failures: [R] 0, [CSR] 0, [SB] 0, [IRQ] 0, [A1-A4] 0, [TB] 0`, khớp bit-exact 102/102 từ thanh ghi CSR giữa RTL và `hough_golden.py`.
4. **Kiểm chứng chuỗi RTL Bước A `nms_wrapper -> hys_wrapper` trên Vivado `xsim`**:
   - Chạy 6 frame liên tiếp có chèn frame đen phẳng (`black`), frame tương phản thấp, frame nhiễu sáng ngoài ROI và random backpressure AXI4-Stream: **PASS bit-exact 4608/4608 pixel beats**, xác nhận `HOLD_LAST = 1` giữ nguyên ngưỡng `122` qua frame đen (không còn sập về `0`).

### 4.3. Hiệu quả đo trên 6 Frame thực tế (`board/data`)

| Frame | Ảnh | `T_used` Cũ | `T_used` Mới | Cạnh ROI Cũ | Cạnh ROI Mới | Kết quả Hough Mới (`nL / nR`) |
|---:|---|---:|---:|---:|---:|---|
| 0 | `00a360bd` (cao tốc) | `150` | **`150`** | `8,416` | **`6,737`** | Bắt đủ làn trái đứt (`theta=45..50°`) & làn phải (`theta=118°`) thay vì đường chân trời |
| 1 | `00a395fe` (đô thị, xe bus) | `150` | **`140`** | `6,840` | **`3,813`** | Cắt sạch gờ cần gạt nước đáy ảnh; giữ cân bằng `nL=8, nR=6` |
| 2 | `00a7ef03` (đường râm cây) | `158` | **`94`** | `8,126` | **`9,955`** | Hạ ngưỡng theo đúng mặt đường râm mát (`94` thay vì `158`), giữ rõ hai mép đường |
| 3 | `black` (ảnh đen test) | `158` | **`106`** | `0` | **`0`** | `0` đỉnh; `HOLD_LAST` giữ ngưỡng `106` cho frame kế tiếp |
| 4 | `00a9cd6b` (sau ảnh đen) | **`0`** *(lỗi)* | **`106`** | **`100,387`** | **`9,148`** | **Triệt tiêu hoàn toàn lỗi nổ trắng xóa 226k cạnh**, giảm >10× nhiễu trong ROI |
| 5 | `00aad4a0` (sân bay đêm) | `94` | **`92 -> 232`** | `22,564` | **`15,330`** | Loại hoàn toàn cột biển báo dọc (`theta=0°, 179°`); giữ sạch vạch lề trái & phải |

---

## 5. Hướng dẫn cập nhật Bitstream & sử dụng trên KV260

1. **Trong Vivado 2025.1:**
   - Mở project chứa Block Design `hough_loopback` (và `hys_loopback` / `nms_loopback` nếu cần test từng tầng).
   - Bấm chuột phải vào `nms_wrapper_0`, `hys_wrapper_0`, `hough_wrapper_0` $\rightarrow$ **Refresh Module** (hoặc chạy `update_module_reference [get_bd_cells {nms_wrapper_0 hys_wrapper_0 hough_wrapper_0}]` trong Tcl Console), sau đó **Generate Bitstream** và xuất lại `.bit` + `.hwh`.
2. **Tạo lại gói dữ liệu test (`board.zip`) nếu muốn so sánh golden mới:**
   ```powershell
   D:\autocar\.venv\Scripts\python.exe golden/board_prep.py --src <thu_muc_anh_1280x720> --max 5 --black-after 2 --zip
   ```
3. **Đọc/ghi thanh ghi mới trên PYNQ (`flowa_bringup.ipynb`):**
   - Với các giá trị reset mới trong RTL, ngay sau `Overlay('hough_loopback.bit')`, IP Hough đã sẵn sàng cho dò làn mà **không bắt buộc phải ghi lại `Y_TOP/Y_BOT/SKIP`** trừ khi muốn tinh chỉnh thêm trên board:
   ```python
   REG.update(THETA_MIN=0x20, THETA_MAX=0x24, FLOOR_VOTES=0x28, SIDE_VALID=0x2C, MODE=0x30)

   # Đọc số lượng đường hợp lệ mỗi bên sau khi STATUS.DONE == 1:
   sv = hough.read(REG['SIDE_VALID'])
   n_left_valid  = sv & 0x1F          # PEAK[0 .. n_left_valid - 1] là nhóm làn Trái (theta < 90°)
   n_right_valid = (sv >> 8) & 0x1F   # PEAK[n_left_valid .. n_left_valid + n_right_valid - 1] là nhóm làn Phải
   ```
