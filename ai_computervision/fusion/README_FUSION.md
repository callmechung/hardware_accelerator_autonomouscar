# Gộp Flow A (Hough/6C của TV2) với FSNet B2 — gói chạy thử ngày 13/12

## Ý tưởng một câu
Hough cho đường nét chính xác trên ảnh 1280×720 nhưng không biết đâu là mặt đường; FSNet biết ngữ nghĩa (làn ego, vật cản trong làn)
nhưng biên thô (1 ô logit = 16 px). Ghép: mỗi cụm đường Hough được so với biên làn ego của FSNet; khớp thì giữ, lệch thì bỏ,
thiếu một bên thì lấy biên FSNet làm "đường ảo". Không đổi RTL, không đổi bitstream.

## Giới hạn phải biết trước khi chạy
1. **Bitstream DPU và bitstream Flow A không cùng nằm trên PL được** (README của dpu: nạp `dpu.bit` sẽ thay overlay Flow A). Nên thử nghiệm ngày mai là
   **chạy tuần tự trên cùng lô ảnh, rồi ghép offline**: `run_pl` → `run_dpu` (DPU chạy SAU CÙNG) → `fuse_batch.py`. Chạy đồng thời thật sự cần bitstream gộp = Phase 2.
2. **FSNet chỉ nhìn hàng 0..599** của khung 1280×720. So sánh chỉ làm ở dải hàng 450..599. Hàng 600..719 chỉ có Hough.
3. Mọi ngưỡng (`tol_px=40`, `min_rows=4`, `obstacle_min_frac=0.15`, `ai_conf_cap=0.6`) là **giá trị đặt tạm, chưa chỉnh**. Chỉnh trên lô 1000 ảnh.
4. Chưa có nhãn: `fuse_batch.py` chỉ cho biết ghép **đổi** bao nhiêu khung, KHÔNG nói đổi đúng hay sai. Muốn có số đúng/sai cần nhãn
   (`analyze_batch.py --gt` của TV2) hoặc xem overlay bằng mắt.
5. Mọi con số tốc độ trong gói này đo trên PC. Số trên A53 phải đo lại.
6. Kết quả vẫn là **pixel**, chưa phải cm. TV3 cần cm → còn thiếu hiệu chuẩn camera / homography.

## Đánh giá có nhãn trên board (mới)
Xem `HUONG_DAN_DANH_GIA.md`: `export_labeled_test.py` (Colab, 408 ảnh test gốc 1280x720 + nhãn) -> `make_eval_pack.py` (laptop, ra `eval_pack.zip`)
-> `run_eval.ipynb` trên board (Hough/6C -> DPU -> `eval_fusion.py`) -> `results_report.zip` (mIoU, IoU làn ego, sai số tâm, thời gian, công suất, ảnh, biểu đồ).

## Các file
| File | Việc |
|---|---|
| (lane_post.py) | KHONG chep vao day: dung truc tiep `fpga_ip/board/lane_post.py` cua TV2 (fuse_lane tu tim ../../fpga_ip/board) |
| `fuse_lane.py` | lõi ghép: `fuse_frame(peaks, AIMask)`, `FusedTracker` |
| `fuse_batch.py` | chạy trên kết quả lô của TV2, ra `summary.md`, `per_image.csv`, `fused.npz`, overlay |
| `dpu_fast.py` | tiền xử lý LUT + hậu xử lý theo dải cho `dpu_fsnet_board.py` (tuỳ chọn, giảm 55 ms + 10.7 ms) |
| `test_fuse.py`, `test_dpu_fast.py` | kiểm thử trên PC, không cần board |

## Quy trình ngày mai (TV2 trên board)
1. Chép cả thư mục này vào PC có `board_batch/` (hoặc vào board). Chạy kiểm thử: `python test_fuse.py` và `python test_dpu_fast.py` → phải in `ALL PASSED`.
2. Trên board, như cũ: `make_batch.py` → `batch_board.run_pl(n)` → `batch_board.run_dpu(n)` (**cuối cùng**) → `zip_results()`.
   Dùng đúng cùng `list.txt` cho cả hai bước (chỉ số k của `batch_pl.npz` phải khớp `dpu_pred/{k:05d}.png`).
3. Giải nén kết quả vào `board_batch/` rồi chạy:
   `python fuse_batch.py --batch board_batch --n 1000 --overlays 30`
4. Đọc `board_batch/fusion/summary.md` và xem các `overlay_*.png`. Mỗi overlay ghi `lane_post→sau ghép`, nguồn từng bên
   (`hough`, `hough_alt` = chọn cụm khác, `ai` = đường ảo từ FSNet, `hough_unverified` = FSNet không thấy bên đó).
5. Nếu có nhãn: chạy `analyze_batch.py --gt` của TV2 trước/sau ghép để có IoU thật.

## Chỉnh nhanh tham số
`python fuse_batch.py --batch board_batch --tol 30` (hoặc 50). `tol_px` nhỏ → loại đường nghiêm hơn, nhiều đường ảo hơn.

## Tăng tốc phía DPU (không đổi độ chính xác)
Trong `dpu_fsnet_board.py`, thay `preprocess_frame` + `DpuFsnet.run` bằng:
```python
import dpu_fast as df
lut = df.make_lut(net.in_fp)
q   = df.preprocess_fast(bgr, lut)        # int8 (320,640,3), giống bản cũ từng bit khi dùng cùng resize PIL
lg, t = df.run_q(net, q)
ai  = df.pred_band(lg)                    # AIMask chỉ dải hàng 450..599, đưa thẳng vào fuse_frame
```
`resize='cv2_linear'` / `'cv2_area'` nhanh hơn nhưng đổi pixel (ego IoU Colab giảm 0.0024 / 0.0012): chỉ dùng nếu chấp nhận.
Cần đo lại trên A53 để biết giảm được bao nhiêu ms (chưa đo).

## Việc cần hỏi TV2
- `batch_board.py` cấu hình Hough `(380,699,70,110)` hay RTL mặc định `400/630/65/115`: bản nào là chuẩn? Ghép dùng `peaks` đã đóng gói, nên cần biết đúng cấu hình.
