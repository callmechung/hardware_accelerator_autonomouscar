# 04. Lượng tử hóa INT8 và gói bàn giao

Lượng tử hóa (quantization) là đổi số thực 32 bit (FP32) sang số nguyên 8 bit (INT8) để IP chạy nhanh và nhỏ.
Có hai họ phương pháp:
- **PTQ** (Post-Training Quantization): huấn luyện xong mới lượng tử, chỉ cần một ít ảnh để đo dải giá trị (hiệu chuẩn).
- **QAT** (Quantization-Aware Training): mô phỏng lượng tử ngay trong lúc huấn luyện.

Dự án dùng **PTQ**: không có phép "fake quantize" trong `train_v3.py`; `int8_sim.py` đọc `last.pt` đã huấn luyện xong rồi mới hiệu chuẩn và lượng tử
(`repo/int8_sim.py:278-286`, `:322-325`).

Các giả định (Y6) về chi tiết số học chưa được TV2 xác nhận. Mô phỏng đang dùng mặc định ghi ở đầu `int8_sim.py` (`repo/int8_sim.py:2-3`; `CLAUDE.md:12-13`):
đối xứng, zero-point = 0, sau ReLU nằm trong [0, 127], trọng số đối xứng theo từng kênh ra, bias INT32, tái lượng tử (requantization) `(acc·M0 + 2^(shift−1)) >> shift`,
bộ cộng không tràn.

## 1. Quy trình ba bước

| Bước | Script | Việc |
|---|---|---|
| 1 | `repo/make_hd_calib.py` | Chọn 200 ảnh hiệu chuẩn + 100 ảnh test INT8 |
| 2 | `repo/int8_sim.py` | Xuất ONNX, kiểm FP32 khớp `final_metrics.json`, hiệu chuẩn, mô phỏng INT8 bằng số nguyên thật, đo IoU |
| 3 | `repo/int8_pack.py` | Đóng gói bàn giao + chạy `int8_ref.py` kiểm khớp từng bit |

Notebook `40_int8` chạy ba bước này theo thứ tự và dừng nếu một bước lỗi (`make_notebook.py:391-415`). Chạy được trên CPU.

### 1.1 Chọn ảnh hiệu chuẩn (`make_hd_calib.py`)
- 200 ảnh hiệu chuẩn lấy từ **tập train** của bộ pilot (`split_v2 == train`); 100 ảnh test INT8 lấy từ 408 ảnh test (`repo/make_hd_calib.py:3-8`, `:91-93`).
- Chia tầng 3×3 theo độ sáng (cột `bright`) và tỉ lệ đường (cột `road_frac`), mỗi biến chia theo tercile; mỗi ô đóng góp bằng nhau, ô thiếu thì bù ngẫu nhiên với seed cố định
  (`repo/make_hd_calib.py:29-46`).
- Ảnh được dựng bằng đúng hàm của `make_hd_pilot.py` nên khớp cache từng pixel; nếu lệch thì thoát với mã 1 (`repo/make_hd_calib.py:105-123`).
- Tập hiệu chuẩn không trùng tập test (`assert`, dòng 95).

### 1.2 Xuất ONNX và kiểm FP32 (`int8_sim.py`, bước 1 và 2)
`mc.export_onnx` xuất bản đã gộp BN (`repo/int8_sim.py:285-286`). Sau đó chạy ONNX FP32 trên 408 ảnh test, tính IoU ở lưới 320x160 bằng đúng quy trình của `iou_320`:
logit -> bilinear lên (h, w) -> argmax -> nearest về 160x320 -> so với nhãn 320x160 (`repo/int8_sim.py:7-8`, `:205-228`).
Nếu lệch với `final_metrics.json` quá `--tol 0,002` thì dừng, không lượng tử (`repo/int8_sim.py:248`, `:318-319`).
Kết quả cho B2 seed 0: độ lệch lớn nhất 0.0000 (`notebooks/40_int8.ipynb` cell 1).

## 2. Hiệu chuẩn

`calibrate(net, calib_dir)` (`repo/int8_sim.py:84-114`):
1. Thêm mọi tensor trung gian của đồ thị ONNX vào danh sách output (dòng 86-94) và chạy `onnxruntime` FP32 trên từng ảnh hiệu chuẩn.
2. Với mỗi tensor (trừ đầu ra của conv ngay trước ReLU, dòng 106-107), ghi hai thống kê dải giá trị:
   - `max`: `max_ảnh max |a|` (dòng 109).
   - `pct`: `max_ảnh percentile(|a|, 99,99)` (dòng 110): bỏ 0,01% giá trị lớn nhất trong từng ảnh trước khi lấy max qua các ảnh.
3. Gói bàn giao dùng `--method pct` mặc định (`repo/int8_pack.py:26`).

Kết quả cho B2: 200 ảnh, 30 tensor (`notebooks/40_int8.ipynb` cell 1; "30 tensor" là số tensor có thống kê, sau khi bỏ pre-ReLU).

## 3. Thang đo và công thức lượng tử

### 3.1 Nhóm tensor dùng chung một thang
Lớp `Net` (`repo/int8_sim.py:30-63`) gom các tensor phải cùng thang bằng cấu trúc union-find (`parent`, `find`, `union`):
- ReLU, MaxPool, Resize (upsample nearest): đầu vào và đầu ra cùng nhóm (dòng 49-50).
- Concat: tất cả đầu vào và đầu ra cùng nhóm (dòng 51-53).
Lý do (từ hợp đồng): IP nối các nhánh mà không đổi thang, nên hai nhánh Concat phải chung một thang (`CLAUDE.md:12`). Hệ quả suy luận: nhánh có dải giá trị nhỏ hơn dùng ít mã
lượng tử hơn (mất độ phân giải); chưa đo.

Thang của một nhóm: `S = max(dải của mọi tensor trong nhóm) / 127` (`repo/int8_sim.py:119-122`). Tức **activation: đối xứng, theo từng tensor (per-tensor), zero-point = 0**.

### 3.2 Công thức mỗi lớp conv (`build`, dòng 117-145)
Với một conv có trọng số `W` (O×C×k×k) và bias `B`, thang đầu vào `s_x`, thang đầu ra `s_y`:

```
s_w[o]  = max|W[o]| / 127                                  (mỗi kênh ra một thang)       dòng 132
Wq      = clip( floor(W / s_w + 0,5), −127, 127 )          (INT8)                        dòng 133
Bq      = floor( B / (s_x · s_w) + 0,5 )                    (INT32)                       dòng 134
m[o]    = s_x · s_w[o] / s_y                                                              dòng 135
e       = floor(log2 m);  shift = 30 − e;  M0 = floor( m · 2^shift + 0,5 )               dòng 136-138
```

Nếu `M0 ≥ 2^31` thì đặt `M0 = 2^30` và giảm `shift` đi 1 (dòng 139-141). Có assert `1 ≤ shift ≤ 60` và `M0 ≥ 2^29` (dòng 142).
Ý tưởng: thay phép nhân thực `m` bằng nhân số nguyên `M0` rồi dịch phải `shift` bit, vì `m ≈ M0 / 2^shift`.

Suy luận trên mỗi lớp (`forward`, dòng 163-186):

```
acc[o]  = Σ Wq[o] · xq  + Bq[o]                              (số nguyên, tích lũy đủ rộng)
y[o]    = clip( (acc[o] · M0[o] + 2^(shift[o] − 1)) >> shift[o],  lo, 127 )     lo = 0 nếu có ReLU, −127 nếu không
```

Dòng code: tích chập chính xác ở `conv_exact` (dòng 148-160); `acc * M0 + (1 << (sh-1))) >> sh` ở dòng 174-176; kẹp ở dòng 177.
Làm tròn "half-up": cộng `2^(shift−1)` rồi dịch phải số học (floor). MaxPool lấy max trên số nguyên (dòng 178-181); Resize lặp pixel nhân đôi (dòng 182-183); Concat nối kênh (dòng 184-185).

Lượng tử đầu vào: `q = clip(floor(x / s_in + 0,5), −127, 127)` với `x = (RGB − mean)/std` (`repo/int8_sim.py:165`). Đầu ra: `logit = q · s_out` (`repo/int8_sim.py:189-190`).

Kiểm số học: hàm `conv_exact` tính bằng `float64` nhưng **chính xác** vì `|acc| < 2^26 ≪ 2^53` (assert dòng 159; chú thích dòng 150-152). Có thêm assert `|acc·M0| < 2^62` (dòng 175).
Chú thích dòng 150-152 còn ghi lý do không dùng `F.conv2d`: torch 2.2.2 (CPU) từng trả kết quả sai ở một lớp 128 kênh 5x10.

### 3.3 Thang thực tế của B2
Từ gói `handoff_s3b_fsnet_m_p1s5_640x320_s4` (`notebooks/40_int8.ipynb` cell 1): thang vào `0,020787402400820273`, thang ra `0,09411871902585968`.
Kiểm hợp lý: `0,0207874 × 127 = 2,640`, đúng bằng giá trị lớn nhất của ảnh chuẩn hóa `(255 − 103,53)/57,375 = 2,640` (kênh B); nghĩa là thang vào bị ràng buộc bởi giới hạn của dữ liệu 8 bit,
không phải bởi thống kê hiệu chuẩn (suy luận từ số). Dải logit biểu diễn được là ±(127 × 0,0941) ≈ ±11,95 (suy ra từ thang ra).

## 4. Mô hình tham chiếu `int8_ref.py`

`repo/int8_ref.py` (64 dòng) là bản **chỉ dùng NumPy**, chép nguyên vào gói để TV2 so với phần cứng (`repo/int8_pack.py:109`).
Hai hàm chính: `conv_int` (dòng 7-15: cửa sổ trượt rồi nhân ma trận `float64`, làm tròn về `int64`; chính xác vì `|acc| ≪ 2^53`) và `requant` (dòng 18-21: cộng bias, nhân `M0`, cộng `2^(sh−1)`, dịch, kẹp).
Hàm `run(model, meta, x_int8)` đi qua danh sách `ops` trong `int8_meta.json` (dòng 24-39).

Cách làm khác `int8_sim.conv_exact` (cửa sổ + một phép nhân ma trận thay cho tổng k×k lát cắt), nên hai bản độc lập cùng ra một kết quả là bằng chứng chéo.
Khi chạy như script, nó so với `golden_int8.npz` và `test_int8_logits_quarter.npy`: số giá trị lệch phải bằng 0 để in `RESULT: PASS (bit-identical)` (dòng 54-65).

Kết quả B2: 6 ảnh golden, 27.340.800 giá trị so sánh, 0 giá trị lệch (`notebooks/40_int8.ipynb` cell 1).
Output ghi trong notebook là `KET QUA: DAT (trung tung bit)` vì gói đó dùng bản `int8_ref.py` cũ (trước khi đổi sang tiếng Anh); bản hiện tại in `RESULT: PASS (bit-identical)`.
`runtime/infer.py` có backend `int8ref` gọi chính file này (`runtime/infer.py:63-81`), và kết quả `30_eval` xác nhận logit INT8 khớp từng bit trên 20 ảnh
(`notebooks/30_eval.ipynb` cell 4, mục 3).

## 5. Gói bàn giao

`int8_pack.py` tạo thư mục `handoff_s3b_{arch}_{w}x{h}_s4` và zip `..._v1.zip` (19,7 MB cho B2; `notebooks/40_int8.ipynb` cell 1). 14 tệp:

| Tệp | Định dạng và nội dung | Dòng tạo |
|---|---|---|
| `fsnet_m_p1s5_c4_640x320.onnx` | ONNX FP32, BN đã gộp (opset 13). Vào `image` (1,3,320,640), ra `logits_quarter` (1,4,40,80) | `int8_sim.py:285` |
| `layer_table.csv` | từng lớp: cin, cout, kích thước vào/ra, k, MAC, tham số, line buffer | `int8_sim.py:287-288` |
| `export_info.json` | run nguồn, arch, epoch, GMAC, params_M, w, h, logit_hw | `int8_sim.py:292-293` |
| `int8_model.npz` | mảng `W{i}` int8 (O,C,k,k), `B{i}` int32, `M0_{i}` int64, `SH{i}` int16 cho mỗi conv thứ i | `int8_pack.py:57-58`, `:82` |
| `int8_meta.json` | mô tả mô hình, thang vào/ra, danh sách `ops` (conv: in, out, k, relu, idx, cin, cout, s_in, s_out; maxpool; resize; concat), danh sách giả định | `int8_pack.py:59-81`, `:83` |
| `preprocess_spec.json` | quy tắc tiền xử lý (chép từ gói cũ, đổi kích thước) | `int8_pack.py:84-92` |
| `golden_int8.npz` | với 6 ảnh: ảnh vào INT8 `x{k}` và đầu ra INT8 của mọi conv `y{k}_{i}` | `int8_pack.py:95-108`, `N_GOLD = 6` ở dòng 11 |
| `test_int8_logits_quarter.npy` | logit INT8 của 100 ảnh test (100,4,40,80) | `int8_pack.py:106` |
| `test_fp32_logits_quarter.npy` | logit FP32 của cùng 100 ảnh | `int8_pack.py:107` |
| `int8_ref.py` | mô hình tham chiếu NumPy | `int8_pack.py:109` |
| `int8_layers_pct.csv`, `int8_layers_max.csv` | từng lớp: thang vào/ra, M0 nhỏ/lớn nhất, shift nhỏ/lớn nhất, `max_acc`, `acc_bits_needed` | `int8_sim.py:340-345` |
| `int8_sim_summary.json` | IoU FP32/max/pct, độ khớp pixel, `max_acc_bits`, cấu hình | `int8_sim.py:355-356` |
| `README.md` | trạng thái, nội dung, bảng độ chính xác, thang, các câu hỏi cho FPGA | `int8_pack.py:126-158` |

Sau cùng `int8_pack.py` ghi `MANIFEST.json` (kích thước và sha256 mỗi tệp) và nén zip (dòng 160-168). Gói **nằm trên Drive**, không nằm trong git (`CLAUDE.md:30`, `.gitignore:1,4,14,15`).
`runtime/` đọc gói qua `config/pipeline_b.json:4` (`pack_dir`) và `preprocess_b.json:28` (`int8_meta`).

Hai tập ảnh, hai mục đích: **golden** (6 ảnh) để TV2 so từng tầng từng bit; **test_int8_logits** (100 ảnh) để so đầu ra cuối. Cả hai tạo từ ảnh trong `hd_test_{w}x{h}/` (`repo/int8_pack.py:97`).

### Các câu hỏi cho TV2 (Y6) còn mở
README gói liệt kê (`repo/int8_pack.py:150-156`): (1) zero-point và khoảng kẹp sau ReLU; (2) số bit bộ cộng và hành vi tràn; (3) số bit bias, bit M0, dải shift, công thức làm tròn; (4) cách khớp thang Concat, MaxPool/Resize có chạy trên số nguyên không đổi thang;
(5) IP có đệm kênh `cout=4` và `cin=3` lên bội của 16 không; (6) đầu ra IP là INT8 hay INT32 trước bước tái lượng tử cuối; thêm (7) IP có nhận ảnh 640x320 không (E3), tensor lớn nhất 3,13 MiB có vừa trên chip không;
(8) gói dùng crop (0,0,1280,600) rồi resize, Y2 từng yêu cầu khung HD đầy đủ. `CLAUDE.md:99` cho biết các câu này chờ TV2.

Số bit bộ cộng: đo thực tế ở B2 là **19 bit có dấu** (`notebooks/40_int8.ipynb` cell 1: `max: 19, pct: 19`), A cần 20 bit (`CLAUDE.md:39`).
Cách tính (`repo/int8_sim.py:344`): `acc_bits = ceil(log2(max|acc| + 1)) + 1` trên các lớp của 408 ảnh test. Cận trên lý thuyết theo công thức của README
(`repo/int8_pack.py:119`, `bound = ceil(log2(cin·k²·127·127 + 1)) + 1`, bỏ qua bias) cho lớp `dz` có `cin = 256`: `ceil(log2(37.161.217)) + 1 = 27` bit
(tôi tính tay ngày 12/12 từ công thức; số 27 không có trong file kết quả). Con số đo 19 bit nhỏ hơn cận 27 bit vì đo trên dữ liệu thật chứ không phải trường hợp xấu nhất.

## 6. Sai khác INT8 so với FP32 và cách đo

Cách đo (`repo/int8_sim.py:326-353`): trên 408 ảnh test tính IoU ở lưới 320x160 cho FP32 (ONNX), INT8 `max`, INT8 `pct`; độ khớp pixel với FP32;
`logit_dev_pct = 100 · mean|logit_INT8 − logit_FP32| / max|logit_FP32|` (dòng 337).

Kết quả của B2 seed 0 (`notebooks/40_int8.ipynb` cell 1; thứ tự: không đường, không thuộc ta, làn đang đi, làn kề, IoU đường):

| Mô hình | không đường | không thuộc ta | ego | kề | IoU đường | khớp pixel (640x320) | lệch logit % |
|---|---|---|---|---|---|---|---|
| FP32 (ONNX) | 0.9674 | 0.5298 | 0.8266 | 0.6781 | 0.8995 | 1.0000 | 0.000 |
| INT8 (max) | 0.9671 | 0.5270 | 0.8215 | 0.6672 | 0.8987 | 0.9914 | 1.611 |
| INT8 (pct) | 0.9671 | 0.5273 | 0.8223 | 0.6702 | 0.8985 | 0.9927 | 1.445 |

INT8 trừ FP32 (pct): −0.0003, −0.0025, −0.0043, −0.0079, −0.0010. Với `max`: −0.0003, −0.0028, −0.0051, −0.0109, −0.0008. So `pct` với `max`: `pct` tốt hơn ở ba lớp (không thuộc ta, ego, kề), bằng nhau ở lớp không đường, kém hơn 0.0002 ở IoU đường
(chỉ một mô hình, không có t). Các số này khớp `CLAUDE.md:38-40` (INT8 pct B2: 0.8223 / 0.6702 / 0.5273 / 0.8985).

Với B và A: INT8 của B làn kề giảm 0,0052, ego giảm khoảng 0,0006; A giảm không quá 0,0023 mỗi lớp (`CLAUDE.md:40`). B2 giảm nhiều hơn B khi lượng tử nhưng vẫn tốt hơn B ở cả bốn chỉ số (một mô hình mỗi bên, không có t).
**Chưa có ngưỡng riêng cho mức giảm INT8** được đặt trước (`CLAUDE.md:41`). Đây là điểm yếu cần nói rõ khi bảo vệ.

## 7. Đường DPU (baseline của TV2) không dùng gói này

TV2 chạy FSNet B2 trên DPU có sẵn (`fpga_ip/dpu/`). Đường này dùng bộ lượng tử của Vitis AI với thang là lũy thừa của 2, **không** bit-exact với `int8_ref.py`; chỉ so khớp pixel và IoU
(`fpga_ip/dpu/README.md:4`). README của TV2 ghi INT8 của gói đạt 99,27% khớp FP32 trên 408 ảnh (`fpga_ip/dpu/README.md:44`; con số này bằng `pixel_agree` của `pct`, 0.9927, trong bảng trên).
`fusion/dpu_fast.py` lượng tử đầu vào cho DPU bằng `round(x · 2^fp)` kẹp [−128, 127] (`fusion/dpu_fast.py:40`), khác hẳn công thức của gói (xem mâu thuẫn số 13 ở file 00).
