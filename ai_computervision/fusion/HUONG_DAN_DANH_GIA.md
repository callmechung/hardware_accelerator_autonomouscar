# Hướng dẫn chạy đánh giá tổng thể trên KV260: Hough/6C (TV2) + FSNet B2 (AI) + ghép, có nhãn

Mục tiêu: chạy một lô ảnh **có nhãn** qua cả hai nhánh trên board, ghép kết quả, rồi ra số liệu (mIoU, IoU làn ego, sai số tâm làn, thời gian, công suất),
ảnh minh hoạ và bảng CSV để đưa vào báo cáo.

Có ba nơi chạy, theo thứ tự:

```
[1] Colab (Drive capstone_ai)        [2] Laptop (repo nhóm)              [3] Board KV260 (Jupyter)
 export_labeled_test.py       -->     make_eval_pack.py          -->     run_eval.ipynb (cell 0 -> 7)
 labeled_test_408.zip                 eval_pack.zip                      results_report.zip  --> báo cáo
```

## Vì sao phải tạo bộ ảnh mới

- Mạch Hough của TV2 cần **khung gốc 1280x720**. Thư mục `capstone_ai/data/v2/hd_test_640x320/` chỉ có ảnh **đã cắt và thu nhỏ** 640x320, nên không dùng được.
- Ảnh gốc và nhãn của 408 ảnh test nằm trong Drive:

| File trên Drive (`MyDrive/capstone_ai/`) | Chứa gì |
|---|---|
| `data/v2/pilot_drv_manifest.csv` | danh sách ảnh; 408 dòng có `split_v2 == test` là bộ test của mô hình |
| `data/bdd100k_seg.tar` | ảnh gốc JPEG 1280x720 + nhãn mặt đường `{id}_train_id.png` |
| `data/v2/drv_masks_3274.tar` | nhãn làn lái `{id}.png` (0 nền, 1 làn ego, 2 làn kề) |
| `data/v2/pilot_drv_y_640x320.npy` | nhãn 4 lớp đã dùng để tính số test của mô hình (chỉ dùng để kiểm) |

`export_labeled_test.py` lấy đúng 408 ảnh test đó, chép nguyên byte JPEG (không nén lại), và dựng nhãn 4 lớp **bằng đúng quy tắc lúc huấn luyện**.
Script so từng pixel nhãn 640x320 với `pilot_drv_y_640x320.npy`; lệch dù 1 pixel là báo `FAIL` và không ghi gì.

## Bước 1. Colab: xuất 408 ảnh test có nhãn

1. Mở một notebook Colab mới. Runtime CPU là đủ.
2. Cell 1:
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   ```
3. Tải file `ai_computervision/fusion/export_labeled_test.py` lên Colab (biểu tượng thư mục bên trái, Upload) hoặc chép vào `MyDrive/capstone_ai/repo/`.
4. Cell 2 (chạy thử 20 ảnh trước):
   ```python
   !python /content/export_labeled_test.py --n 20 --out /content/drive/MyDrive/capstone_ai/eval/labeled_test_try
   ```
   Phải thấy `RESULT: PASS (gt 640x320 identical to the training cache)`. Lần đầu script chép hai file tar về `/content/scratch` (nhanh hơn đọc thẳng Drive).
5. Cell 3 (đủ 408 ảnh):
   ```python
   !python /content/export_labeled_test.py
   !cd /content/drive/MyDrive/capstone_ai/eval && zip -qr0 labeled_test_408.zip labeled_test_408 && ls -la
   ```
6. Trên Drive web: `capstone_ai/eval/labeled_test_408.zip`, chuột phải, **Download**. Giải nén trên laptop, ví dụ `D:\dataset\labeled_test_408\`.
   Phải có: `images/` (408 jpg), `gt/` (408 png 640x320), `gt_hd/` (408 png 1280x720), `list.txt`, `meta.csv`.

Nếu báo `tar members missing` hoặc `manifest lacks column`: chụp màn hình gửi lại, đừng sửa tay.

## Bước 2. Laptop: đóng gói cho board

1. Cập nhật repo nhóm (`git pull`) và chép các file mới vào `ai_computervision/fusion/` (nếu chưa có trong repo).
2. Lấy 4 file DPU từ TV2, đúng bộ TV2 đã chạy bước L9: `dpu.bit`, `dpu.hwh`, `dpu.xclbin`, `fsnet_b2.xmodel`
   (trên máy TV2 thường ở `D:\autocar\fpga_ip\board\`). Ba file `dpu.*` phải cùng một thư mục.
3. Kiểm thử trên laptop (không cần board), trong `ai_computervision/fusion/`:
   ```
   python test_fuse.py
   python test_dpu_fast.py
   ```
   Cả hai phải in `ALL PASSED`.
4. Đóng gói thử 20 ảnh, rồi đủ 408 ảnh (từ thư mục gốc repo):
   ```
   python ai_computervision/fusion/make_eval_pack.py --labeled D:/dataset/labeled_test_408 --dpu-dir D:/autocar/fpga_ip/board --n 20 --out fpga_ip/board_eval/eval_try --zip
   python ai_computervision/fusion/make_eval_pack.py --labeled D:/dataset/labeled_test_408 --dpu-dir D:/autocar/fpga_ip/board --zip
   ```
   Kết quả: `fpga_ip/board_eval/eval_try.zip` và `fpga_ip/board_eval/eval_pack.zip` (script in dung lượng). Thư mục `fpga_ip/board_eval/` đã nằm trong `.gitignore`.
   Nếu không có file DPU trên laptop: bỏ `--dpu-dir`. Trên board, `board_dpu.py` sẽ tự tìm trong `../board/` (thư mục L9 của TV2) và thư mục gói `pynq_dpu`.

Trong zip có:

| File | Nguồn | Việc |
|---|---|---|
| `run_eval.ipynb` | mới | notebook chạy trên board, 8 cell |
| `batch_board.py`, `lane_post.py`, `dpu_fsnet_board.py` | TV2, chép nguyên | chạy chuỗi Hough + 6C; chạy DPU |
| `overlays/hough_loopback.bit/.hwh` | `fpga_ip/vivado/` | bitstream Flow A |
| `dpu/` | TV2 | bitstream DPU + mô hình đã biên dịch |
| `board_dpu.py` | mới | chạy DPU cho cả lô, đo thêm đường nhanh (`dpu_fast`) trên cùng khung và kiểm nó cho kết quả giống hệt |
| `fuse_lane.py`, `dpu_fast.py` | đã có | ghép; tiền xử lý LUT, hậu xử lý theo dải |
| `eval_fusion.py` | mới | ghép + đo mọi chỉ số + vẽ ảnh, biểu đồ |
| `test_fuse.py`, `test_dpu_fast.py` | đã có | kiểm thử nhanh trên board |
| `images/`, `gt/`, `gt_hd/`, `list.txt`, `meta.csv` | Bước 1 | ảnh và nhãn |

## Bước 3. Board: Jupyter

1. Bật board, mở Jupyter bằng đúng địa chỉ TV2 vẫn dùng để mở `flowa_bringup.ipynb`.
2. Trong trình duyệt file của Jupyter, vào **cùng thư mục cha với thư mục `board/` của TV2** (để `../board/` tìm được file DPU nếu cần). Kéo thả `eval_try.zip` vào (Upload).
3. Giải nén: File > New > Terminal, rồi:
   ```
   cd <thư mục vừa upload>
   python3 -m zipfile -e eval_try.zip .
   ```
   (dùng `python3 -m zipfile` vì board có thể không có lệnh `unzip`.)
4. Mở `eval_try/run_eval.ipynb`, chạy lần lượt từng cell từ trên xuống. Kiểm từng cell như bảng dưới.
5. Lần thử 20 ảnh ổn thì: Kernel > **Restart Kernel**, upload `eval_pack.zip`, giải nén, mở `eval_pack/run_eval.ipynb`, chạy lại từ cell 0.

| Cell | Làm gì | Kiểm |
|---|---|---|
| 0 | kiểm gói, tìm file DPU | mọi dòng `OK`; in đủ đường dẫn 4 file DPU. Muốn chạy ít ảnh: sửa `N = 20` |
| 1 | kiểm thử code ghép trên dữ liệu tổng hợp | cả hai `exit 0` và `ALL PASSED` |
| 2 | nạp `hough_loopback.bit`, chạy cả lô qua PL + 6C (code TV2) | `OVERRUN 0`; `FRAME_ID last N (expect N)`; in thời gian PL và trạng thái 6C |
| 3 | nạp DPU (**sau cell 2**), chạy FSNet cho cả lô | `int8 input identical N/N`, `band mask identical N/N` |
| 4 | ghép + tính số + vẽ ảnh | in bảng tổng hợp, ghi `report/` |
| 5 | xem bảng và vài ảnh ngay trong notebook | |
| 6 | (tuỳ chọn) chạy lại với `tol_px` tốt nhất trên nửa "tune" | ghi `report_tuned/` |
| 7 | nén `results/`, `report/`, `report_tuned/` thành `results_report.zip` | chuột phải file, **Download** |

Thứ tự bắt buộc: **cell 2 trước cell 3**. Sau khi DPU đã nạp, nạp overlay khác sẽ lỗi (EBUSY) cho tới khi restart kernel.
Muốn chạy lại cell 2 hay cell 3: restart kernel, chạy cell 0, rồi cell cần chạy. Kết quả đã ghi ở `results/`, nên sau khi restart có thể chạy thẳng cell 4.

## Bước 4. Đọc kết quả và đưa vào báo cáo

`report/` gồm:

| File | Nội dung | Dùng ở đâu trong luận văn |
|---|---|---|
| `summary.md` | toàn bộ bảng, đọc trước tiên | |
| `tables/fsnet_miou.csv` | IoU 4 lớp, mIoU, road IoU, pixel accuracy của FSNet **chạy trên DPU**; tách all / day / dark | kết quả mô hình trên phần cứng (X.1) |
| `tables/ego_lane_iou.csv` | IoU làn ego của hough / ai_lines / fused / fsnet; dải A (hàng 450..599) và B (450..719) | so sánh cổ điển, AI, ghép |
| `tables/centre_error.csv` | sai số tâm làn (px) ở hàng 560 và 700, tỉ lệ khung mất tâm, tỉ lệ sai > 50 / > 100 px | đầu vào cho điều khiển (TV3) |
| `tables/status.csv` | số khung both / left_only / right_only / lost của mỗi cách | |
| `tables/tuning_tol.csv` | chọn `tol_px` trên nửa chẵn, báo trên nửa lẻ | phần tối ưu ghép |
| `tables/timing.csv` | ms từng khâu trên board, đường chuẩn và đường nhanh của DPU, ước lượng một khung | X.2 / X.3 |
| `tables/power.csv` | công suất SOM (INA260) khi rảnh và khi chạy, từng overlay | X.2 |
| `per_image.csv` | mọi số theo từng ảnh | tìm ảnh minh hoạ, phân tích lỗi |
| `metrics.json` | như trên, dạng máy đọc | |
| `figures/*.png` | 5 biểu đồ: IoU từng lớp, IoU làn ego, CDF sai số tâm ở y = 700, chọn `tol_px`, thời gian | hình trong luận văn |
| `panels/panel_*.jpg` | ảnh 2x2: Hough+6C, FSNet, ghép, nhãn | hình minh hoạ |
| `panels/contact_sheet.jpg` | tất cả panel thu nhỏ | |

Các panel được chọn: những khung ghép **cải thiện nhiều nhất**, khung ghép **làm tệ đi nhiều nhất**, khung tối, khung ngẫu nhiên. Cần cả hai chiều để báo cáo trung thực.
Muốn panel cho mọi ảnh: `ev.main(['--panels-all'])`.

Đọc số cho đúng:
1. **Ghép tốt hơn hay không** xem bảng 2 dải B và dòng `fusion FIXES x frames and BREAKS y frames`. Đừng chỉ nhìn trung bình.
2. **Chỉ số "strict"**: khung không có đa giác làn tính IoU = 0, khung không có tâm tính là trượt. Nên `polygon rate` và `miss rate` phải đọc cùng.
3. **`tol_px`**: bảng chọn trên nửa chẵn; cột "report" (nửa lẻ) mới là ước lượng không thiên lệch. Nếu dùng `tol_px` mới làm mặc định thì ghi rõ đã chọn như thế nào.
4. **Dòng ESTIMATE trong bảng thời gian** là tổng các khâu đo ở hai lần chạy riêng (hai bitstream). Đây **không** phải thời gian đầu cuối đo thật. Chạy đồng thời cần bitstream gộp (pha 2).
5. **Bộ test là ảnh dashcam BDD100K**, không phải camera của xe mô hình. Số này cho biết thuật toán trên ảnh đường thật; chưa nói gì về sa bàn.
6. Công suất là của đường cấp `VCC_SOM` (INA260), không phải cả board. Lần chạy DPU có thêm phép kiểm đường nhanh (hai lần gọi DPU mỗi khung), nên công suất khi chạy hơi cao hơn thực tế.
7. FSNet chỉ thấy hàng 0..599. Ở hàng 700, `ai_lines` và `fused` dùng đường ngoại suy, không phải điểm ảnh mạng nhìn thấy.
8. Cấu hình thanh ghi Hough lấy từ `batch_board.py` của TV2: `(380, 699, 70, 110)`. Vẫn cần TV2 xác nhận đây là cấu hình chuẩn (RTL mặc định là `400/630/65/115`).

## Chạy lại phân tích trên laptop (không cần board)

Dùng khi board không có `matplotlib` (sẽ thiếu `figures/`) hoặc muốn đổi tham số:
1. Giải nén `results_report.zip` vào thư mục `eval_pack/` trên laptop (thư mục do `make_eval_pack.py` tạo, đã có ảnh và nhãn).
2. Trong thư mục đó:
   ```
   python eval_fusion.py                       # ra lại report/ đầy đủ, có hình
   python eval_fusion.py --tol 50 --out report_tol50
   ```
3. Kiểm khớp từng bit của mạch Hough so với golden (công cụ của TV2), từ `fpga_ip/`:
   `python tools/batch/analyze_batch.py --dir <đường dẫn eval_pack> --golden --gt <đường dẫn eval_pack>/gt`

Lưu ý: thời gian `fusion fuse_frame` trong bảng là của máy chạy `eval_fusion.py`. Lấy số này từ lần chạy trên board (cột ghi `aarch64`), không lấy từ laptop.

## Lỗi thường gặp

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| cell 0: `missing ['dpu.bit', ...]` | chưa có file DPU | chép 4 file vào `eval_pack/dpu/`, hoặc đặt `eval_pack/` cạnh `board/` của TV2 |
| cell 2: `EBUSY` hoặc lỗi nạp overlay | DPU đã nạp trước đó trong kernel này | restart kernel, chạy cell 0 rồi cell 2 |
| cell 2: `TimeoutError ... DONE not set` | mạch Hough không kết thúc | báo TV2 kèm ảnh bị lỗi; thử nạp lại bằng restart kernel |
| cell 3: `int8 input identical` < N | đường nhanh lệch đường chuẩn | gửi lại log; không ảnh hưởng số đánh giá (dùng đường chuẩn), nhưng không được báo đường nhanh là "giống hệt" |
| cell 4: `different image lists` | cell 2 và cell 3 chạy với N khác nhau | chạy lại cell 3 với cùng N (restart kernel trước) |
| cell 4: `missing image or label` | gói thiếu file | đóng gói lại ở Bước 2 |
| `No module named cv2` khi chạy `python3 file.py` trong Terminal | Terminal không dùng môi trường Python của PYNQ | chạy trong notebook (các cell đã dùng đúng Python của kernel) |
