# 05. Runtime phía board (`runtime/`)

`runtime/` là mã chạy trên A53 của KV260: **chỉ NumPy và OpenCV, Python 3.10, không có PyTorch** (`runtime/__init__.py:1`, `CLAUDE.md:15`).
Luồng: khung camera -> `preprocess` -> `infer` -> `postprocess` -> `types.pack` (`runtime/__init__.py:3`).
Mọi đoạn code này mới được chạy trên Colab và Mac; **chưa đo trên A53** (`CLAUDE.md:66`).

Quy ước tọa độ dùng xuyên suốt: gốc ở góc trên trái khung camera, x sang phải, y xuống dưới; tâm pixel nằm ở số nguyên như OpenCV, pixel i phủ khoảng [i−0,5, i+0,5]
(`runtime/preprocess.py:11-12`, `docs/interfaces/perception_v0.md:18`).

## 1. `preprocess.py` (tiền xử lý)

Mục tiêu: tái hiện **đúng** quy tắc lúc huấn luyện (`make_hd_pilot.py`): cắt (0,0,1280,600), PIL BILINEAR về 640x320, chuẩn hóa, lượng tử (`runtime/preprocess.py:1-5`).
Board không có PIL, nên bilinear của PIL được viết lại bằng NumPy và **khớp từng byte** với PIL (kiểm bởi `tests/test_preprocess.py::test_resize_matches_pil`; trên Colab `0 / 83.558.400 pixel lệch`, `notebooks/30_eval.ipynb` cell 4, mục 1).

| Hàm / lớp | Vào -> ra | Làm gì | Dòng |
|---|---|---|---|
| `_coeffs(in_size, in0, in1, out_size)` | -> (xmin, hệ số int32) | Tính hệ số bộ lọc tam giác của Pillow, kéo giãn theo hệ số thu nhỏ, làm tròn 22 bit | 29-61 |
| `PilBilinear(in_w, in_h, out_w, out_h)` | khởi tạo | Tính trước hệ số một lần cho mỗi cặp kích thước | 64-79 |
| `PilBilinear.chw(x)` | (3,H,W) uint8 -> (3,oh,ow) uint8 | Lọc ngang trước, làm tròn về uint8, lọc dọc sau, như Pillow | 129-136 |
| `PilBilinear._pass` | (C,H,W) -> cùng kiểu | Một lượt lọc bằng số nguyên cố định: `(Σ k·px + 2^21) >> 22`, kẹp [0,255] | 107-127 |
| `grid_to_frame(crop, gw, gh)` | -> ma trận 3x3 | Ma trận đổi tọa độ lưới sang khung: `x_khung = l + (x+0,5)·cw/gw − 0,5` | 143-149 |
| `apply(M, x, y)` | -> (x', y') | Áp phần affine của ma trận | 152-155 |
| `Preprocessor(cfg)` | khởi tạo từ `config/preprocess_b.json` | Đọc thang vào từ `int8_meta.json` của gói, dựng bảng tra LUT 3×256 | 182-216 |
| `Preprocessor._lut` | -> int8 (3,256) | `q = clip(floor(((v−mean)/std)/scale + 0,5), −127, 127)` cho mọi giá trị pixel 0..255, đúng công thức của `int8_sim.forward` | 218-223 |
| `Preprocessor.crop_for(w,h)` | -> (vùng cắt, đã co?) | Nếu khung khác 1280x720 thì co vùng cắt theo tỉ lệ (`scale_crop`) hoặc báo lỗi (`error`) | 225-233 |
| `Preprocessor.quantize_chw` | uint8 -> int8 (1,3,H,W) | Tra bảng LUT bằng `cv2.LUT` (nhanh hơn khoảng 5 lần theo chú thích dòng 252) | 249-258 |
| `Preprocessor.to_float` | uint8 -> float32 (1,3,H,W) | Chuẩn hóa float cho backend ONNX | 264-268 |
| `Preprocessor.__call__(frame)` | (h,w,3) uint8 -> `Prepared` | Cắt, (đảo BGR nếu cần), resize, lượng tử; trả cả ảnh sau resize và ma trận lưới->khung | 270-289 |

`Prepared` giữ `x_int8` (1,3,320,640), `chw` (3,320,640) uint8, `grid_to_frame` 3x3, vùng cắt, kích thước khung (`runtime/preprocess.py:158-170`).

**Lựa chọn resize** (`--resize` hoặc khóa `resize` trong config, dòng 190): `pil_bilinear` (mặc định, giống huấn luyện), `cv2_linear`, `cv2_area`.
Hai cái sau nhanh hơn nhưng **không khử răng cưa giống PIL**, nên ảnh khác lúc huấn luyện (`tests/test_preprocess.py::test_cv2_linear_differs_from_training_resize` ghi nhận điều này).
Với `cv2_*` có đường nhanh: resize trực tiếp trên khung, chỉ đổi bố cục ảnh sau khi đã nhỏ (dòng 280-285).

Độ phức tạp (tính từ code): lọc ngang 1280→640 và dọc 600→320 đều có 5 tap (`ksize = ceil(support)·2 + 1`, dòng 34) nên cỡ `5·3·(600·640 + 320·640) ≈ 8,8 triệu` phép nhân-cộng số nguyên;
lượng tử là một lần tra bảng `3·320·640 ≈ 0,61 triệu`. Thời gian đo trên CPU Colab: `pre` trung bình 17,9 ms (p95 23,7 ms) (`notebooks/30_eval.ipynb` cell 4, mục 4);
`cv2_linear` chỉ 2,21 ms, `cv2_area` 6,67 ms (cell 5, mục 6; là lần chạy khác, `pil_bilinear` trong lần đó là 22,15 ms).

## 2. `infer.py` (chạy mạng)

Mọi backend cùng giao diện `run(x) -> types.Logits` (`runtime/infer.py:1-13`). Đầu vào `x` là int8 (1,3,H,W) RGB (trừ ONNX nhận float khi `input_kind="float"`).

| Backend | Trạng thái | Chi tiết | Dòng |
|---|---|---|---|
| `onnx` | Chạy được | `onnxruntime` trên ONNX FP32 của gói; để đối chiếu, không phải đường INT8. Mặc định nhận float đã chuẩn hóa; nếu `input_kind="int8"` thì giải lượng tử đầu vào trước | 33-53 |
| `int8ref` | Chạy được, chậm | Nạp `int8_ref.py` và `int8_model.npz`, `int8_meta.json` từ gói; bit-exact với `int8_sim`. Trung bình 439,8 ms/ảnh trên CPU Colab | 63-81; số đo: `notebooks/30_eval.ipynb` cell 4 mục 4 |
| `vart` | **NotImplementedError** | DPU qua Vitis AI Runtime của TV2; cần `.xmodel` riêng, đầu vào NHWC int8 với `fix_point` | 84-95 |
| `ip` | **NotImplementedError** | IP CNN tự thiết kế trên PL; chờ TV2 chốt driver, địa chỉ, bố cục bộ nhớ | 98-111 |

`make_backend(cfg, pack_dir, input_scale)` chọn backend theo tên (dòng 114-127). Cấu hình mặc định của B2 là `int8ref` (`config/pipeline_b.json:6-8`).

Kiểu trả về `Logits(q, scale, f)`: `q` int8 (4,40,80) kèm `scale`, hoặc `f` float32 khi là ONNX (`runtime/types.py:49-64`). `as_float()` tính `q.astype(float32) · float32(scale)`, trùng `int8_sim.logits_of`.

## 3. `postprocess.py` (hậu xử lý)

### 3.1 Mặt nạ từ logit
Chế độ `standard` khớp với cách huấn luyện và `int8_sim` đánh giá: `logit = q·scale` -> **bilinear** `align_corners=False` lên lưới vào 320x640 -> `argmax` theo lớp (`runtime/postprocess.py:1-6`).

| Hàm | Vào -> ra | Làm gì | Dòng |
|---|---|---|---|
| `_lin(in_size, out_size)` | -> (i0, i1, w0, w1) | Chỉ số và trọng số nội suy kiểu torch, tính bằng float32 | 33-43 |
| `upsample_bilinear(x, out_h, out_w)` | (C,h,w) -> (C,H,W) float32 | Nội suy ngang rồi dọc, đúng thứ tự phép tính của torch; cache theo kích thước | 49-58 |
| `argmax_classes(x)` | (C,H,W) -> (H,W) uint8 | `np.argmax` theo lớp; hòa thì lấy lớp nhỏ nhất (giống torch) | 61-63 |
| `mask_standard(logits, H, W)` | `Logits` -> (H,W) uint8 | Ghép hai hàm trên | 66-69 |
| `mask_fast(logits)` | `Logits` -> (40,80) uint8 | Argmax trực tiếp trên `q` INT8 (cùng một thang cho cả bốn lớp nên bằng argmax của `q·scale`) | 72-76 |
| `nearest_resize(m, H, W)` | uint8 -> uint8 | Co/giãn nearest: nguồn = `floor(đích · vào/ra)`, như `F.interpolate(nearest)` | 79-84 |

Độ phức tạp: bilinear `O(C·H·W)` phép nhân-cộng (C=4, 320x640 ≈ 0,82 triệu điểm, hai lượt), argmax `O(C·H·W)`. Trên CPU Colab: `post` trung bình 8,4 ms ở lần chạy backend `onnx` và 18,0 ms ở lần chạy `int8ref` (cùng cell 4, mục 4; hai backend dùng chung mã hậu xử lý, chênh lệch là nhiễu đo).
Tính đúng đắn: mặt nạ NumPy trùng mặt nạ torch ở 0,999997 (int8ref) và 1,000000 (onnx) trên 408 ảnh (cell 4, mục 2); phần lệch còn lại là các pixel hòa (`tests/test_postprocess.py`).

### 3.2 Bốn chế độ (`--mode`)

| Chế độ | Cách làm | Lưới tầng 2 | Cờ `fast` của gói |
|---|---|---|---|
| `standard` | bilinear + argmax ở 320x640 | 640x320 | 0 |
| `fast` | argmax trên logit 40x80 rồi lặp pixel lên 320x640 | 640x320 (lặp pixel) | 1 |
| `half` | bilinear + argmax ở 160x320 | 320x160 | 1 |
| `quarter` | bilinear + argmax ở 80x160 | 160x80 | 1 |

Nguồn: `runtime/postprocess.py:185-211` (`GRID_DIV`, `MODES`, `Postprocessor.mask`). Chế độ khác `standard` đặt bit 4 của `flags` trong gói
(`runtime/types.py:37`, `runtime/pipeline.py:98`), và `grid_w/grid_h` trong header cho biết lưới đã dùng.

**Kết quả đo** (CPU Colab, onnx, 408 ảnh, `notebooks/30_eval.ipynb` cell 5, mục 5): `half` đạt IoU gần bằng `standard` (ΔIoU −0,0001, tức không kém) và `post+tier2` 3,24 ms so với 12,93 ms.
Tỉ lệ ảnh lệch tâm làn >100 px (tính cả ảnh thiếu tâm, "chặt") là 0,257 với `half` so với 0,246 của `standard`: xấu hơn +0,011, vượt ngưỡng đặt trước 0,01, nên kết luận **KHÔNG DÙNG**
(tiêu chí ở `runtime/eval_dataset.py:121-127`, tham số `--max_gt100_worse 0.01` dòng 151). Kết quả cho `fast` và `quarter` không có trong notebook đã lưu (cell 5 chỉ chạy `standard` và `half`);
tóm tắt trước đó không còn ở repo (file 07, câu hỏi mở).

### 3.3 Tầng 2 (`compute_tier2`, dòng 147-182)
Đầu vào: mặt nạ (H,W) uint8 và ma trận lưới->khung. Tham số mặc định (`Tier2Config`, dòng 87-99; `config/pipeline_b.json:12-21`): N = 32 cột, M = 8 hàng,
`row_top_frac = 0,6`, `row_bottom_frac = 0,98`, `ego_x_frac = 0,5`, `merge_max_gap_frac = 0,5`, "drivable" là lớp 2 hoặc 3 (thêm lớp 1 nếu `drivable_include_class1`).
**Các tham số này chưa được chỉnh trên ảnh webcam thật** (`runtime/postprocess.py:23`, `CLAUDE.md:84`).

Các cột (khoảng trống phía trước): với mỗi cột `i` ở `x = floor((i+0,5)·W/N)` (`sample_cols`, dòng 110-111) đếm từ hàng dưới cùng lên số pixel "drivable" liên tục (dòng 153-157):
`col_y` là cạnh trên của đoạn đó (đổi sang pixel khung bằng ma trận); cờ `COL_VALID` nếu pixel đáy cột là drivable; `COL_REACHES_TOP` nếu đoạn chạm hàng trên cùng (khoảng trống có thể còn dài hơn, `col_y` chỉ là cận).

Các hàng (làn ego): M hàng cách đều từ 98% đến 60% chiều cao lưới (`sample_rows`, dòng 102-107; ở B là hàng lưới 313 đến 191, tức `y_khung` 587 đến 359, `docs/interfaces/perception_v0.md:30`).
Với mỗi hàng, `lane_row` (dòng 120-144):
1. Tìm các đoạn liên tục lớp 2 (`_runs`, dòng 114-117).
2. Gộp hai đoạn nếu khe giữa chúng toàn lớp 0 và không rộng quá `merge_max_gap_frac · W` (một vật cản trong làn); đặt cờ `ROW_OBSTACLE`.
3. Chọn đoạn chứa (hoặc gần nhất) vị trí tham chiếu: hàng đầu dùng trục xe `ego_x_frac · W`; các hàng sau dùng tâm của hàng ngay bên dưới, nên bám theo làn từ gần ra xa.
4. Mép trái/phải là hai đầu ngoài của đoạn; mép chạm biên ảnh thì không hợp lệ; tâm hợp lệ khi cả hai mép hợp lệ. Cờ `ROW_FOUND` nếu hàng có pixel lớp 2.

Kết quả bằng NaN khi không hợp lệ; luôn đọc cờ trước khi dùng (`runtime/types.py:9`). Độ phức tạp: `O(H·N)` cho cột (cắt `drv[::-1, xs]`) và `O(M·W)` cho hàng; trên Colab `tier2` trung bình 1,5 ms.
Các test dựng tay: làn thẳng, cong, vật cản, lệch trái/phải, không có làn, chạm biên, thoáng đến đỉnh, đốm nhiễu không bị gộp, ánh xạ tỉ lệ của B (`tests/test_tier2.py`).

### 3.4 Công cụ so sánh
`fast_deviation` và `tier2_deviation` (dòng 224-246) đo độ lệch pixel của `col_y` và `row_center` giữa hai chế độ trên những phần tử hợp lệ ở cả hai, và số phần tử hợp lệ một bên.
`logit_grid_to_frame` suy ma trận cho lưới bất kỳ phủ cùng vùng cắt (dòng 214-221).

## 4. `types.py` (bốn tầng và gói nhị phân)

| Tầng | Nội dung | Trạng thái |
|---|---|---|
| 0 | Logit INT8 (4,40,80) + thang, kèm ma trận affine 2x3 lưới logit->khung | Tùy chọn trong gói |
| 1 | Mặt nạ uint8 (320,640), kèm ma trận lưới->khung | Tùy chọn trong gói |
| 2 | Tọa độ pixel khung: N cột trống, M hàng làn ego | Luôn có |
| 3 | Như tầng 2 nhưng tính bằng cm trong hệ tọa độ xe | **Luôn rỗng**: `Tier3.empty` điền NaN, cờ 0 (`runtime/types.py:109-113`, `runtime/pipeline.py:96`) |

Tầng 3 cần hiệu chuẩn webcam (S4) chưa làm (`docs/interfaces/perception_v0.md:15`, `CLAUDE.md:100`). Đây là chỗ "chưa làm" quan trọng nhất của lớp nhận thức:
TV3 cần cm, hiện chỉ có pixel.

`pack(r, include_logits, include_mask, t_publish_ns)` (dòng 180-212) tạo gói little-endian: header 80 byte (`HEADER = struct '<4sHHIQQIHHHHHH16sIIIII'`, dòng 42), body, rồi CRC32 (`zlib.crc32`, dòng 212).
`unpack(buf)` (dòng 219-271) kiểm magic `PERC`, version 0, độ dài và CRC; sai thì ném `PacketError`.
Gói mặc định N=32, M=8 dài **932 byte**: `80 + 8·(2N+4M) + 2(N+M) + đệm + 4 = 80 + 768 + 80 + 0 + 4` (`docs/interfaces/perception_v0.md:110`; công thức từ `payload_size`, dòng 162-173).
Thêm tầng 0 thì 13.768 byte, thêm tầng 1 thì 205.760 byte, cả hai 218.596 byte (`docs/interfaces/perception_v0.md:103-108`). Header chứa `seq`, `t_capture_ns`, `t_publish_ns` (đồng hồ `CLOCK_MONOTONIC`),
cờ, kích thước khung và lưới, N, M, tên mô hình, và thời gian bốn khâu (µs): `pre`, `infer`, `post`, `tier2`.
Gói chưa được thống nhất với TV3 (kênh truyền, tần số, đồng hồ chung; `docs/interfaces/perception_v0.md:112-117`, `CLAUDE.md:100`). Kiểm: `tests/test_packet.py` (khứ hồi, kích thước, hỏng dữ liệu, little-endian).

## 5. `pipeline.py` (nối các khâu)

| Hàm | Làm gì | Dòng |
|---|---|---|
| `Pipeline.__init__(config, root, backend, mode, resize)` | Đọc config JSON, dựng `Preprocessor`, backend, `Postprocessor`; tham số dòng lệnh đè config | 38-68 |
| `Pipeline.process(frame, t_capture_ns, color, keep)` | Một khung -> `PerceptionResult` | 70-75 |
| `Pipeline.process_prepared(p, ...)` | Phần sau tiền xử lý; đo thời gian bốn khâu bằng `perf_counter_ns`; tầng 3 rỗng | 77-99 |
| `Pipeline.run_stream(frames, keep, overlap, depth)` | Chạy luồng khung; `overlap=True`: luồng phụ tiền xử lý khung t+1 trong khi luồng chính chạy mạng, hậu xử lý, tầng 2 cho khung t; hàng đợi giới hạn `depth` | 101-155 |
| `Pipeline.packet(r)` | Đóng gói bytes | 157-159 |
| `read_image`, `summarize`, `main` | Đọc ảnh RGB, thống kê trung bình/p50/p95/max, CLI | 162-221 |

Kết quả chạy gối đầu **giống hệt** chạy tuần tự (chỉ khác thời gian); kiểm bởi `tests/test_pipeline_stream.py` (6 test, gồm lỗi lan ra luồng chính, đóng sớm không treo).
Độ trễ mỗi khung tăng khoảng một khung, thông lượng tăng (`runtime/pipeline.py:6-7`). Kết quả đo trên Colab của chế độ gối đầu không có trong notebook đã lưu
(cell 5 chạy với `--overlap_n 0`).

### Tham số dòng lệnh (`python -m runtime.pipeline`, dòng 183-194)
`--config` (mặc định `config/pipeline_b.json`), `--root`, `--images` (glob, bắt buộc), `--backend onnx|int8ref|vart|ip`, `--mode standard|fast|half|quarter`,
`--resize pil_bilinear|cv2_linear|cv2_area`, `--overlap`, `--n` (số ảnh đầu), `--out` (ghi các gói nối nhau vào file).
Mỗi ảnh in kích thước gói, số cột hợp lệ `/32`, số tâm làn hợp lệ `/8` và thời gian từng khâu.

## 6. `eval_dataset.py` (công cụ đánh giá cho `30_eval`)

Chạy trên Colab với tar ảnh gốc và gói INT8 thật (`runtime/eval_dataset.py:1-18`). Với mỗi ảnh trong 408 ảnh test: giải mã JPEG gốc 1280x720, chạy `Pipeline`, và kiểm:

| Mục in | Kiểm cái gì |
|---|---|
| 1 | Ảnh tiền xử lý trùng cache `pilot_drv_x_640x320.npy` từng pixel |
| 2 | IoU ở lưới 320x160 so với `int8_sim_summary.json` (`--tol`, mặc định 0,001; lệch lớn hơn là FAIL); mặt nạ NumPy so với torch; lệch tâm làn hàng gần xe |
| 3 | Logit INT8 so với `test_int8_logits_quarter.npy` (từng bit) |
| 4 | Thời gian từng khâu trên CPU đang chạy (không phải board) |
| 5 | So sánh chế độ hậu xử lý, tiêu chí đặt trước: `half/quarter/fast` bị loại nếu tỉ lệ ảnh lệch tâm >100 px (tính cả ảnh thiếu tâm) xấu hơn `standard` quá 0,01 (cần ≥30 ảnh có tâm mới kết luận) |
| 6 | So sánh resize: loại nếu IoU (4 lớp hoặc IoU đường) giảm quá `--max_iou_drop 0,001` so với `pil_bilinear` |
| 7 | Chạy gối đầu so với tuần tự |
| 8 | `pre + post + tier2` so với mục tiêu `--target_ms 10` |

**Định nghĩa "lệch tâm làn ở hàng gần xe"** (`lane_add`, `lane_summary`, `lane_gt`; dòng 79-112): tầng 2 cũng được tính trên **nhãn** (pixel 255 coi là không-làn); lấy hàng 0 (gần xe nhất);
nếu cả dự đoán và nhãn đều có tâm hợp lệ thì lỗi là `|tâm_dự_đoán − tâm_nhãn|` (pixel của khung 1280 rộng). `frac_gt100` chỉ tính ảnh cả hai có tâm; `frac_gt100_strict` tính ảnh nhãn có tâm mà dự đoán không có là lỗi >100 px.
Tiêu chí chọn chế độ dùng bản "strict" (`mode_verdict`, dòng 121-127).

## 7. `viz.py`
`overlay(frame_rgb, r, alpha)` tô màu mặt nạ lên khung (warpAffine với ma trận lưới->khung), chấm đỏ ở `col_y`, chữ thập ở mép và tâm làn (`runtime/viz.py:9-30`). Chỉ để kiểm bằng mắt, không dùng trong vòng thời gian thực.

## 8. Test của runtime
`python -m unittest discover -s tests`: 50 test, đạt (chạy lại ngày 12/12 trên Mac: `Ran 50 tests ... OK (skipped=3)`; 3 test bị bỏ qua là test của gói thật, cần `PERCEPTION_PACK`).
Trên Colab cũng đạt 50 test, gồm test với gói thật (`notebooks/30_eval.ipynb` cell 3). Tám file: `test_eval_helpers`, `test_mapping`, `test_pack_backend`, `test_packet`, `test_pipeline_stream`, `test_postprocess`, `test_preprocess`, `test_tier2`.

## 9. Những phần còn `NotImplemented` hoặc chưa làm

| Phần | Trạng thái | Nguồn |
|---|---|---|
| Backend `vart` (DPU) | `NotImplementedError` | `runtime/infer.py:95` |
| Backend `ip` (IP tự thiết kế) | `NotImplementedError` | `runtime/infer.py:111` |
| Tầng 3 (cm) | Luôn NaN, cờ 0 | `runtime/types.py:109-113`; cần hiệu chuẩn S4 |
| Hợp nhất theo thời gian (lọc), radar, siêu âm | chưa có; tầng 2 chỉ theo từng khung | `CLAUDE.md:100-101` |
| Đo thời gian trên A53 | chưa đo | `CLAUDE.md:66` |
| Tham số tầng 2 chỉnh trên ảnh webcam | chưa chỉnh | `runtime/postprocess.py:23` |
| Thống nhất gói với TV3 | chưa | `docs/interfaces/perception_v0.md:112-117` |
