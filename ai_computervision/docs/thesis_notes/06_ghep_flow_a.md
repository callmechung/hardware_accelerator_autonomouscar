# 06. Ghép Flow A (Hough/6C của TV2) với mặt nạ FSNet

Thư mục `fusion/` (6 file, **chưa `git add`**, viết bằng tiếng Việt không dấu) ghép hai nguồn thông tin về làn ego. Đây là thử nghiệm ngoại tuyến, **chưa nằm trong `runtime/`** và chưa chạy trên board
(`fusion/README_FUSION.md:1-16`; `git status` hiện `?? fusion/`).

Thuật ngữ:
- **Flow A**: chuỗi phát hiện làn kiểu cổ điển của TV2 chạy trên PL: gray -> Sobel -> NMS+Otsu -> hysteresis -> Hough (`fpga_ip/rtl/`, mô tả ở `fpga_ip/docs/`).
- **Hough transform**: biến đổi bỏ phiếu tìm đường thẳng; mỗi đỉnh phiếu là một đường thẳng `(theta, rho)` kèm số phiếu `votes`.
- **6C** (bước 6C): phần xử lý trên PS (CPU) do TV2 viết, `fpga_ip/board/lane_post.py`, biến 16 đỉnh Hough thành làn ego (trái/phải, độ lệch, hướng, độ tin cậy).
- **DPU**: bộ tăng tốc CNN có sẵn của Xilinx; TV2 dùng làm baseline chạy FSNet B2 (`fpga_ip/dpu/README.md:3`).

## 1. Ý tưởng

| | Hough/6C | FSNet B2 |
|---|---|---|
| Độ chính xác nét | Cao, trên ảnh 1280x720 | Thô: một ô logit rộng 16 px khung |
| Hiểu ngữ nghĩa (đâu là làn ego, vật cản trong làn) | Không | Có |
| Dễ sai khi | có vết nứt, hàng rào, bóng, lề đường | thiếu dữ liệu, ngoài miền huấn luyện |

Cách ghép (`fusion/fuse_lane.py:1-12`): mỗi cụm đường Hough được so với biên làn ego do FSNet dự đoán. Khớp thì giữ; lệch thì bỏ; thiếu một bên thì lấy biên FSNet làm "đường ảo".
Không đổi RTL, không đổi bitstream (`fusion/README_FUSION.md:6`). Mô hình vẫn nhận ảnh RGB; đây là hợp nhất muộn (late fusion) ở sau mạng.

**Giới hạn phải nhớ** (`fusion/README_FUSION.md:8-16`):
1. Bitstream DPU và bitstream Flow A không cùng nằm trên PL được; nạp `dpu.bit` thay overlay Flow A. Nên thử nghiệm chạy **tuần tự trên cùng lô ảnh rồi ghép ngoại tuyến**. Chạy đồng thời cần bitstream gộp (pha 2).
2. FSNet chỉ nhìn hàng khung 0 đến 599. So sánh chỉ ở dải hàng 450 đến 599; hàng 600 đến 719 chỉ có Hough.
3. Mọi ngưỡng đều là giá trị đặt tạm, chưa chỉnh.
4. Chưa có nhãn: kết quả chỉ nói ghép **đổi** bao nhiêu khung, không nói đổi đúng hay sai.
5. Mọi số tốc độ đo trên PC; chưa đo trên A53.
6. Kết quả vẫn là pixel, chưa phải cm.

## 2. Dữ liệu vào

| Nguồn | Định dạng | Do ai tạo |
|---|---|---|
| `peaks` (16 từ 32 bit) | `word = [28:18] votes (11 bit) | [17:8] rho_addr (10 bit) | [7:0] theta (8 bit)`; `rho = 2·(rho_addr − 367)`, gốc ở tâm ảnh (W/2, H/2) | IP Hough của TV2 (`fpga_ip/board/lane_post.py:1-9`, `:57-60`) |
| `AIMask.pred` | uint8 (320,640) lớp 0..3, trên lưới mạng; `row0` = hàng lưới đầu tiên của `pred` (0 nếu là mặt nạ đầy đủ) | DPU của TV2 sau hậu xử lý bilinear + argmax (`fusion/fuse_batch.py:7`, `:57-58`) |

`fuse_batch.py` đọc `results/batch_pl.npz` (tên ảnh, đỉnh Hough) và `results/dpu_pred/NNNNN.png` (lớp 0..3, 320x640). Phải dùng cùng `list.txt` cho cả hai bước (`fusion/README_FUSION.md:30-31`).

## 3. Bước 0: `lane_post.detect_ego_lane` (làn ego chỉ từ Hough, do TV2 viết)

Đây là mốc "trước khi ghép" (`base`). Tóm tắt các bước (a) đến (e) trong `fpga_ip/board/lane_post.py`:

| Bước | Việc | Tham số mặc định | Dòng |
|---|---|---|---|
| (a) Giải mã | giữ đỉnh có `votes ≥ 61` và `votes ≥ 12%` phiếu lớn nhất; bỏ đường gần nằm ngang (`|θ−90| < 6°`) và gần thẳng đứng (`θ < 10°` hoặc `> 170°`); bỏ đường có `x_bot` ngoài [−350, W+350]; bên trái nếu `θ < 90°` | `min_votes 61`, `rel_vote_floor 0,12` | 93-131 |
| (b) Gom cụm | tham lam theo phiếu: gộp đỉnh vào cụm cùng bên nếu `Δθ ≤ 12°` và (`Δx_bot ≤ 150` px hoặc `Δx_top ≤ 65` px); tâm cụm là trung bình trọng số phiếu | `dtheta_max 12`, `dx_bot_max 150`, `dx_top_max 65` | 134-190 |
| (c)(d) Chọn cặp | cặp (trái, phải) có bề rộng ở đáy 350..1600 px và điểm triệt tiêu (vanishing point, giao của hai đường) nằm trong x∈[0,30W, 0,70W], y∈[0,40H, 0,72H]; chọn cặp có điểm nhỏ nhất: `0,5·lệch_tâm + bề_rộng + phạt_ngoài − 0,15·min(votes)` | `min_width 350`, `max_width 1600`, `vp_*_frac` | 261-298 |
| Dự phòng | nếu không có cặp hợp lệ, giữ bên mạnh hơn (số phiếu cụm) | | 300-312 |
| (e) Số đo | `offset_px = W/2 − tâm_đáy`; `heading_deg` từ độ nghiêng đường tâm; `confidence = 0,4·điểm_phiếu + 0,3·khớp_bề_rộng + 0,3·điểm_VP`; trạng thái `both / left_only / right_only / lost` | | 193-258 |

Khung ảnh của 6C: `y_top = 450`, `y_bot = 719`, `W×H = 1280x720` (`fpga_ip/board/lane_post.py:27-30`). Hàm `LaneTracker` (bước f) làm mượt bằng EMA (`alpha 0,35`), giữ tối đa 5 khung khi mất,
chặn nhảy đột ngột `max_jump_px 160` (dòng 319-377).

## 4. Các bước ghép (`fuse_lane.fuse_frame`, `fusion/fuse_lane.py:146-183`)

Tham số mặc định `FuseConfig` (dòng 40-48): `band_top 450`, `band_bot 599`, `n_rows 10`, `tol_px 40`, `min_rows 4`, `min_ego_px 300`, `ai_conf_cap 0,6`, `obstacle_min_frac 0,15`.
Hằng số lưới: `SX = 1280/640 = 2,0`, `SY = 600/320 = 1,875` (dòng 34-35). **Mọi ngưỡng là giá trị đặt tạm** (`fusion/fuse_lane.py:11`).

**Bước 1. Làn Hough gốc.** Tính `base = detect_ego_lane(peaks)` (hoặc nhận `base` tính sẵn để khỏi tính lại, dòng 151). Nếu không có mặt nạ AI (`ai is None`) thì trả `base` kèm trường thông tin (dòng 154-155).

**Bước 2. Biên làn ego theo FSNet** (`ai_band`, dòng 58-98).
- Lấy các hàng khung `y = linspace(450, 599, 10)`; cắt `pred` ở hàng lưới `round(450/1,875) = 240` đến `round(599/1,875)+1 = 320` (dòng 61-67).
- Đếm pixel lớp 2 (ego). Nếu ít hơn `min_ego_px = 300` thì FSNet "không thấy làn": `ok = False` (dòng 69-71).
- Chạy `cv2.connectedComponentsWithStats` (8 láng giềng) và lấy thành phần ego **lớn nhất** (dòng 72-76), bỏ đốm nhiễu.
- Mỗi hàng mẫu: mép trái = pixel ego đầu tiên nhân `SX`; mép phải = (pixel ego cuối + 1) nhân `SX`. Mép chạm biên ảnh bị bỏ (NaN) (dòng 78-87).
- Vật cản trong làn: tỉ lệ pixel lớp 0 nằm giữa biên trái và biên phải của thành phần, trên mọi hàng của dải. Nếu `≥ obstacle_min_frac = 0,15` thì `obstacle = True` (dòng 88-96).
- `ok = True` khi ít nhất một bên có ≥ `min_rows = 4` hàng mép hợp lệ (dòng 97).
Nếu `ok = False` thì trả `base` (kèm trường `ai_ok = False`, `obstacle_in_lane`) (dòng 157-160).

**Bước 3. Chọn đường cho từng bên** (`_pick_side`, dòng 127-143), lặp cho `left` và `right`:
1. Nếu FSNet có < `min_rows` hàng mép ở bên đó: giữ Hough nguyên, nguồn = `hough_unverified` (hoặc `None` nếu không có) (dòng 129-131).
2. Tính độ lệch của đường Hough gốc: trung vị của `|x_đường(y) − biên_FSNet(y)|` trên các hàng hợp lệ (`score_side`, dòng 105-113; `_x_line` là nội suy tuyến tính giữa `y_top` và `y_bot`). Nếu `≤ tol_px = 40` thì giữ, nguồn = `hough` (dòng 132-134).
3. Ngược lại thử mọi cụm khác cùng bên; giữ những cụm có độ lệch `≤ 40`; chọn cụm nhỏ nhất theo `độ_lệch − 0,02·votes_max`; nguồn = `hough_alt` (dòng 135-139).
4. Không cụm nào khớp: dựng **đường ảo** bằng hồi quy tuyến tính `x = a + b·y` trên biên FSNet (cần ≥ 3 điểm; `np.polyfit` bậc 1), kéo dài đến `y_top` và `y_bot` của 6C (`virtual_line`, dòng 116-124); nguồn = `ai`.
5. Không dựng được: trả lại Hough gốc (`hough_unverified`) (dòng 143).

**Bước 4. Tính lại số đo** (dòng 163-183): điểm triệt tiêu từ hai đường đã chọn; `lp._pair_metrics` tính lại offset, heading, bề rộng, độ tin cậy.
Độ tin cậy ghép: với trạng thái `both`, `k` là trung bình mức khớp `1 − min(1, d/40)` của các bên; `conf` là độ tin cậy của Hough nếu cả hai bên đều từ Hough, ngược lại bị chặn trên bởi `ai_conf_cap = 0,6`;
`confidence = clip(0,5·conf + 0,5·k, 0,1, 1)`; nếu có bên là `ai` thì tối đa 0,6. Trạng thái khác `both` và khác `lost` thì tối đa 0,5 (dòng 168-178).
Trường `changed` = có bên là `hough_alt` hoặc `ai`, hoặc trạng thái đổi so với `base` (dòng 181).

**`FusedTracker`** (dòng 186-206) kế thừa `lp.LaneTracker` nhưng mỗi khung gọi `fuse_frame` thay vì `detect_ego_lane` (EMA, chặn nhảy 160 px, giữ 5 khung vẫn áp dụng).

## 5. Trường hợp biên và cách xử lý

| Trường hợp | Hành vi | Nguồn |
|---|---|---|
| Không có mặt nạ AI | giữ nguyên kết quả Hough | `fuse_lane.py:154-155` |
| FSNet không thấy làn (< 300 pixel ego, hoặc `connectedComponents` không có thành phần, hoặc ít hơn 4 hàng mép) | giữ nguyên Hough; `ai_ok = False` | `fuse_lane.py:69-76`, `:97`, `:157-160` |
| Mặt nạ đã cắt thành dải hàng (từ `pred_band`) | cho kết quả như mặt nạ đầy đủ (kiểm bởi test G) | `fuse_lane.py:60-67`; `test_fuse.py:99-105` |
| Mặt nạ không phủ đủ dải hàng cần so | `ai_band` trả `ok = False` | `fuse_lane.py:65-66` |
| Hough chỉ thấy một bên | bên kia lấy từ FSNet (`ai`), độ tin cậy ≤ 0,6 | `test_fuse.py` test C |
| Hough mất hết | hai bên đều `ai`, trạng thái `both`, độ tin cậy ≤ 0,6 | `test_fuse.py` test D |
| Một bên FSNet không thấy (chạm biên) | bên đó `hough_unverified` | `fuse_lane.py:129-131` |
| Vết nứt, hàng rào giả mạnh gần tâm | `lane_post` chọn sai; ghép sửa bằng cụm khác (`hough_alt`) | `test_fuse.py` test B |
| Vật cản trong làn | cờ `obstacle_in_lane`, không đổi đường | `fuse_lane.py:88-96`; test F |

Điểm cần lưu ý (suy luận từ code, chưa kiểm chứng bằng số): vì FSNet chỉ nhìn tới hàng 599 còn 6C vẽ đến hàng 719, đường ảo ngoại suy phần hàng 600 đến 719; sai số ngoại suy chưa được đo.

## 6. `fuse_batch.py` (chạy trên lô của TV2)

Đọc kết quả lô, chạy `detect_ego_lane` rồi `fuse_frame` cho từng khung, ghi vào `<batch>/fusion/`: `summary.md`, `per_image.csv`, `fused.npz`, các `overlay_*.png` (ưu tiên khung ghép đã đổi kết quả)
(`fusion/fuse_batch.py:1-10`, `:44-111`). Dòng lệnh: `python fuse_batch.py --batch board_batch [--n 1000] [--overlays 20] [--tol 40]`.
Bảng tóm tắt gồm: số ảnh dùng được mặt nạ AI, số ảnh báo vật cản, số khung ghép đổi kết quả, bảng trạng thái (`both / left_only / right_only / lost`) trước và sau, nguồn từng bên,
độ lệch tâm với những khung đều `both` mà ghép đổi, và thời gian (`fuse_batch.py:85-105`). Không so với nhãn vì lô này không có nhãn (`fuse_batch.py:104-105`).

## 7. `dpu_fast.py` (tăng tốc phía DPU của TV2, tùy chọn)

TV2 đo trên board: tiền xử lý 55,2 ms + hậu xử lý 10,7 ms trong khi DPU chỉ 3,07 ms (`fusion/dpu_fast.py:3-4`; số của TV2, chưa kiểm). Ba hàm:

| Hàm | Làm gì | Dòng |
|---|---|---|
| `make_lut(in_fp, bgr)` | bảng 256x3 `q = clip(round(((v − mean)/std) · 2^in_fp), −128, 127)` | 33-41 |
| `preprocess_fast(bgr, lut, resize)` | cắt 600 hàng, resize (PIL mặc định, hoặc `cv2_linear`/`cv2_area`), rồi tra LUT thay cho phép float; cho **cùng kết quả từng bit** với bản cũ khi dùng cùng resize PIL | 44-58 |
| `pred_band(logits, band_top=450)` | phóng bilinear chỉ phần logit phục vụ dải hàng 240..319 của lưới, trả `AIMask(pred_band, row0=240)` | 79-90 |
| `run_q(net, q)` | chạy DPU với đầu vào đã lượng tử, trả logit float | 69-76 |

Test (`fusion/test_dpu_fast.py`): LUT+PIL giống bản cũ từng bit với `fp = 5, 6, 7`; `pred_band` giống các hàng 240..319 của hậu xử lý đầy đủ (80 hàng).
Chạy lại ngày 12/12 trên Mac: `cv2_linear` lệch tuyệt đối trung bình 0,355 (lớn nhất 3), `cv2_area` 0,284 (lớn nhất 3); trên PC: tiền xử lý cũ 15,1 ms, LUT+PIL 10,0 ms, LUT+cv2_linear 2,7 ms;
hậu xử lý cũ 3,68 ms, `pred_band` 1,15 ms. Đây là PC, không phải A53.

Lưu ý lượng tử của đường DPU khác gói INT8 của nhóm (mâu thuẫn 13 ở file 00).

## 8. Test của `fusion/`

`fusion/test_fuse.py` dựng đỉnh Hough tổng hợp (`peak(x_bot, x_top, votes)`) và mặt nạ tổng hợp (`make_pred`), rồi kiểm:

| Test | Kiểm | Kết quả chạy lại 12/12 |
|---|---|---|
| A | cả hai bên đúng và khớp AI -> giữ Hough, `changed = False` | offset −49,9 px, conf 0,95 |
| B | đường giả mạnh gần tâm làm `lane_post` sai (> 100 px so với bề rộng thật), ghép sửa còn sai < 40 px, nguồn `hough_alt` | `lane_post` rộng 490 px, offset −162; ghép rộng 715 px, offset −50 |
| C | Hough chỉ có bên trái -> bên phải là `ai`, bề rộng sai < 80, conf ≤ 0,6 | `left_only` -> `both`, rộng 719, conf 0,60 |
| D | Hough mất hết, AI thấy làn -> hai bên đều `ai` | `lost` -> `both`, conf 0,60 |
| E | AI không thấy làn (toàn nền) hoặc không có AI -> giữ nguyên `lane_post` | đạt |
| F | vật cản trong làn được báo đúng; không có vật cản thì không báo | đạt |
| G | mặt nạ chỉ có dải hàng cho cùng kết quả với mặt nạ đầy đủ | đạt |
| H | `FusedTracker` chạy 10 khung không lỗi, trạng thái `both` | off −49,9, conf 0,95 |
| I | thời gian `fuse_frame` trên PC | 2,36 ms/khung (Mac) |

Cả hai script in `TAT CA DAT` (`fusion/test_fuse.py:120`, `fusion/test_dpu_fast.py:54`). Các test dùng dữ liệu tổng hợp: chúng chứng minh logic đúng với tình huống dựng tay,
**không** chứng minh ghép tốt hơn trên ảnh thật (chưa có nhãn, `fusion/README_FUSION.md:13-15`).

## 9. Việc cần hỏi TV2
Cấu hình Hough của `batch_board.py` là `(380, 699, 70, 110)` hay mặc định RTL `400/630/65/115`: bản nào là chuẩn? Ghép dùng `peaks` đã đóng gói, nên cần biết đúng cấu hình
(`fusion/README_FUSION.md:52-53`). Thêm: ngưỡng `lane_post` mặc định `y_top = 450`, `y_bot = 719` dùng `min_votes = 61` ("Hough v1 không có thanh ghi FLOOR", chú thích ở `fpga_ip/board/lane_post.py:33`),
trong khi RTL mới có `FLOOR_VOTES = 38` (`fpga_ip/docs/rtl_tuning_ab_1112.md`); cần xác nhận hai nơi lọc phiếu không chồng chéo.
