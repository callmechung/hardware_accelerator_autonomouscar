# 07. Kết quả, giới hạn và việc còn mở

Quy ước (`CLAUDE.md:25-26`): mọi số báo ở **epoch cuối**, không chọn epoch tốt nhất; so nhiều seed, dùng Welch's t, coi `t ≥ 3` là có ý nghĩa; tiêu chí đặt trước khi chạy.
Mọi IoU ở file này tính trên **bộ test 408 ảnh** (`iou_320`, lưới 320x160, xem file 03 mục 5). `±` là độ lệch chuẩn mẫu giữa các seed (`ddof = 1`, `docs/results_2026-11-23.md:7`).
Cột nguồn ghi nơi lấy số. "(Colab)" nghĩa là đo trên GPU/CPU Colab; "(board)" là đo trên KV260 do TV2 ghi; "(Mac)" là tôi chạy lại ngày 12/12.

Quy tắc đọc: lớp 1 = "đường không thuộc ta" (road not ours), lớp 2 = ego, lớp 3 = làn kề. "Road IoU" gộp lớp 1,2,3.

## 1. Kết quả FP32 (huấn luyện, Colab, 408 ảnh test, epoch cuối)

### 1.1 Bảng tổng (`docs/results_2026-11-23.md:12-20`)

| Nhóm | n seed | ego | làn kề | không thuộc ta | road IoU |
|---|---|---|---|---|---|
| Pilot 2.826 ảnh, aug mạnh, 320x160 | 5 | 0.7517 ± 0.0061 | 0.5362 ± 0.0068 | 0.4417 ± 0.0029 | 0.8707 ± 0.0014 |
| +1 shard, 320x160 | 5 | 0.7824 ± 0.0018 | 0.5968 ± 0.0066 | 0.4719 ± 0.0018 | 0.8730 ± 0.0010 |
| **A**: +4 shard, 320x160 | 3 | 0.8032 ± 0.0028 | 0.6244 ± 0.0038 | 0.4562 ± 0.0036 | 0.8700 ± 0.0004 |
| HD 640x320 `p1s5_reg`, pilot | 2 | 0.7795 ± 0.0007 | 0.5831 ± 0.0025 | 0.4489 ± 0.0018 | 0.8734 ± 0.0007 |
| Giáo viên MiT-B2, HD, pilot | 1 | 0.8146 | 0.6619 | 0.5402 | 0.9091 |
| HD 640x320 `p1s5_reg`, +1 shard | 1 | 0.8151 | 0.6553 | 0.4854 | 0.8798 |
| **B**: HD 640x320 `p1s5` + KD, +1 shard | 3 | 0.8100 ± 0.0041 | 0.6484 ± 0.0066 | 0.5045 ± 0.0021 | 0.8927 ± 0.0017 |
| **B2**: HD 640x320 `p1s5` + KD, +4 shard (mô hình chính) | 3 | 0.8265 ± 0.0013 | 0.6781 ± 0.0069 | 0.5278 ± 0.0029 | 0.9003 ± 0.0007 |

Hàng B2 chỉ có trong `CLAUDE.md:34` (và ghi chú đầu `docs/results_2026-11-23.md:4`); các bảng chi tiết của B2 từng seed nằm trên Drive (`results/final_results.md`), không có trong repo.
`false_floor` của B2 là 0.0120 ± 0.0003 (`CLAUDE.md:34`).

### 1.2 B2 so với B (Welch, 3 seed mỗi bên; `CLAUDE.md:35`)

| Chỉ số | Hiệu B2 − B | t |
|---|---|---|
| ego | +0.0165 | 6.6 |
| làn kề | +0.0297 | 5.4 |
| không thuộc ta | +0.0233 | 11.1 |
| road IoU | +0.0076 | 7.1 |
| false_floor (thấp là tốt) | −0.0009 | −2.9 (chưa đến ngưỡng 3) |

B và B2 chỉ khác số shard (1 so với 4), nên "thêm dữ liệu giúp ích" có cơ sở (`CLAUDE.md:36`). Khoảng cách train − test ở ego: B2 0.0465, B 0.0492 (`CLAUDE.md:36`). Đường cong test phẳng từ epoch 40 (`CLAUDE.md:36`).

### 1.3 B so với A (23/11; `docs/results_2026-11-23.md:35-52`)
ego +0.0068 (t = 2.4, chưa đạt tiêu chí ≥ 0,01 và t ≥ 3); làn kề +0.0240 (5.5); không thuộc ta +0.0484 (19.8); road IoU +0.0227 (22.4); false_floor −0.0039 (−12.9).
Quyết định lúc đó giữ A vì tiêu chí đặt trước chỉ tính ego; sau đó chuyển sang B (24/11, sau INT8) rồi B2 (25/11) (`CLAUDE.md:64`).

### 1.4 Từng seed của A và B (`docs/results_2026-11-23.md:26-33`)
`b9s4_c4aug_s0/1/2` (A): ego 0.8052 / 0.8044 / 0.8000. `hd640s1_p1s5_kdT_c4aug_s0/1/2` (B): ego 0.8131 / 0.8053 / 0.8116.
Độ lệch giữa seed ở ego của B là 0.0041, lớn hơn B2 (0.0013). Chỉ 3 seed nên độ lệch chuẩn ước lượng thiếu chắc chắn (nhận xét của tôi).

## 2. Kết quả sau INT8 (một mô hình mỗi bên, seed 0, không có t)

### 2.1 B2 (đo thật, Colab; `notebooks/40_int8.ipynb` cell 1)

| | không đường | không thuộc ta | ego | kề | road IoU |
|---|---|---|---|---|---|
| FP32 (ONNX) | 0.9674 | 0.5298 | 0.8266 | 0.6781 | 0.8995 |
| INT8 `pct` | 0.9671 | 0.5273 | 0.8223 | 0.6702 | 0.8985 |
| INT8 − FP32 | −0.0003 | −0.0025 | −0.0043 | −0.0079 | −0.0010 |

Độ khớp pixel INT8 `pct` so với FP32: 0.9927 (640x320) và 0.9927 (sau nearest 320x160); lệch logit trung bình 1,445% của |logit| lớn nhất. Bộ cộng cần 19 bit có dấu. Chi tiết `max` vs `pct` ở file 04 mục 6.

### 2.2 B và A (`CLAUDE.md:38-40`, một mô hình mỗi bên; chỉ ghi số có trong CLAUDE.md)

| | ego | kề | không thuộc ta | road IoU |
|---|---|---|---|---|
| B2 INT8 | 0.8223 | 0.6702 | 0.5273 | 0.8985 |
| B INT8 | 0.8125 | 0.6423 | 0.4995 | 0.8894 |
| A INT8 | 0.8042 | 0.6275 | 0.4498 | 0.8689 |

Sau INT8 B2 vẫn tốt hơn B ở cả bốn chỉ số (một mô hình mỗi bên, không có t). B2 giảm nhiều hơn B khi lượng tử. Bộ cộng: B2 19 bit, A 20 bit. **Chưa có ngưỡng chấp nhận riêng cho mức giảm INT8** (`CLAUDE.md:41`).
Số này chỉ cho seed 0; độ nhạy lượng tử theo seed khác chưa đo.

## 3. Đánh giá runtime trên 408 ảnh (Colab; `notebooks/30_eval.ipynb` cell 4)

| Kiểm | Kết quả |
|---|---|
| Ảnh tiền xử lý so với cache | 0 / 83.558.400 pixel lệch |
| IoU `int8ref` so với `int8_sim` (pct) | [0.9671, 0.5273, 0.8223, 0.6702], road 0.8985; lệch lớn nhất 0.00000 -> ĐẠT |
| IoU `onnx` so với `int8_sim` (fp32) | [0.9674, 0.5298, 0.8266, 0.6781], road 0.8995; lệch 0.00000 -> ĐẠT |
| Mặt nạ NumPy so với torch | 0.999997 (int8ref), 1.000000 (onnx) |
| Logit INT8 so với tham chiếu gói | 20 ảnh, 0 giá trị lệch (bit-exact) |
| Khớp pixel `int8ref` so với `onnx` | 0.9927 |
| Kết luận chung | KẾT QUẢ: ĐẠT |

Lệch tâm làn ở hàng gần xe so với nhãn (pixel khung 1280, `runtime/eval_dataset.py:79-112`):

| Backend | Số ảnh có tâm cả hai bên | trung bình | p90 | tỉ lệ > 100 px | tính cả ảnh thiếu tâm ("chặt") |
|---|---|---|---|---|---|
| `int8ref` | 154 | 56,2 px | 167,5 px | 0.162 | 0.279 |
| `onnx` | 155 | 53,7 px | 130,0 px | 0.129 | 0.246 |

Mục tiêu đặt ra là dưới 10% (`CLAUDE.md:44`): **chưa đạt** với cả hai cách tính. Con số cũ "khoảng 16%" không có công thức trong repo, nên không biết có cùng định nghĩa không (`CLAUDE.md:44`, `notebooks/30_eval.ipynb` cell 4 ghi chú cuối).

### 3.1 So sánh chế độ và resize (`notebooks/30_eval.ipynb` cell 5; backend `onnx`, FP32, **chưa qua lượng tử INT8**)

Tiêu chí đặt trước: mode làm "chặt" xấu hơn `standard` quá 0,01 thì không dùng (`CLAUDE.md:85-87`); resize làm IoU giảm quá 0,001 thì giữ `pil_bilinear`.

| Phương án | ΔIoU lớn nhất (dương = kém) | "chặt" | thời gian | Kết luận (do code in ra) |
|---|---|---|---|---|
| mode `standard` | 0 | 0.246 | post+tier2 12,93 ms | mốc |
| mode `half` (160x320) | −0.0001 | 0.257 (+0.011) | 3,24 ms | KHÔNG DÙNG (xấu hơn +0.011) |
| resize `pil_bilinear` | 0 | 0.246 | pre 22,15 ms | mốc |
| resize `cv2_linear` | +0.0024 | 0.251 | pre 2,21 ms | GIỮ `pil_bilinear` |
| resize `cv2_area` | +0.0012 | 0.257 | pre 6,67 ms | GIỮ `pil_bilinear` |

Chỉ số kém nhất của `cv2_linear` và `cv2_area` là lớp "không thuộc ta" (0.5298 -> 0.5274 và 0.5286), không phải ego (xem mâu thuẫn số 12 ở file 00).
Hàng `half` vượt ngưỡng chỉ 0,001; đây là điểm bảo vệ khi bị hỏi vì sao không dùng chế độ rẻ hơn 4 lần.
Kết quả `fast`, `quarter` và chạy gối đầu **không có trong notebook đã lưu** (cell 5 chỉ chạy `standard,half`, `--overlap_n 0`); kết luận ở phiên trước chỉ nằm trong ghi chú làm việc, không lưu thành file.

### 3.2 Thời gian từng khâu (CPU Colab, **không phải A53**; `notebooks/30_eval.ipynb` cell 4, mục 4)

| Khâu | `onnx` (ms, trung bình / p95) | `int8ref` |
|---|---|---|
| pre | 17,9 / 23,7 | 17,9 / 23,7 |
| infer | 30,8 / 43,6 | 439,8 / 699,5 |
| post | 8,4 / 10,8 | 18,0 / 30,7 |
| tier2 | 1,5 / 2,2 | 2,2 / 4,3 |

Mục tiêu nội bộ `pre + post + tier2 ≤ 10 ms` trên CPU Colab: `standard` + `pil_bilinear` là 27,7 ms (chưa đạt). Phối hợp `half` + `cv2_linear` đạt (5,4 ms) nhưng cả hai bị loại bởi tiêu chí chất lượng (cell 5, mục 8).
Mục tiêu này không phải hợp đồng; chưa có ngưỡng độ trễ toàn chuỗi (`CLAUDE.md:65-66`). Trên board (TV2 đo, `fusion/dpu_fast.py:3-4`): tiền xử lý 55,2 ms, hậu xử lý 10,7 ms, DPU 3,07 ms. Đó là đường DPU baseline chứ không phải IP.

## 4. Thời gian huấn luyện (`CLAUDE.md:96-97`)
GPU L4 24 GB: giáo viên MiT-B2 70 đến 74 s/epoch (bộ pilot); học sinh +1 shard 44 s/epoch, 133 s/epoch có KD; 4 shard 640x320 có KD 425 s/epoch (60 epoch khoảng 7 giờ mỗi seed, ba seed 1.278 phút).

## 5. Kích thước mô hình (chạy lại 12/12; khớp `notebooks/40_int8.ipynb`)
B2: 0.7248 GMAC, 1,316 M tham số, tensor lớn nhất 3,13 MiB, 17 conv. A: 0.5847 GMAC, 0,726 M tham số, 800 KiB, 14 conv. Ngân sách MAC/bộ nhớ của IP chưa được TV2 xác nhận (`CLAUDE.md:16`).

## 6. Giới hạn đã biết

| Giới hạn | Nguồn |
|---|---|
| Chỉ có 408 ảnh test, không có tập test độc lập; chọn mô hình dựa trên cùng tập đó | `CLAUDE.md:22` |
| Ba seed mỗi nhóm; Welch's t với n = 3 chỉ mang tính chỉ báo | `CLAUDE.md:25`; `make_notebook.py:220-222` |
| INT8 chỉ lượng tử một seed (s0) mỗi mô hình | `CLAUDE.md:38`, `:41` |
| Chưa đặt ngưỡng chấp nhận mức giảm INT8 | `CLAUDE.md:41` |
| Chi tiết số học INT8 (Y6) chưa được TV2 xác nhận | `CLAUDE.md:12-13`; `repo/int8_pack.py:150-156` |
| Chưa đo thời gian trên A53; backend `vart` và `ip` chưa làm | `CLAUDE.md:66`; `runtime/infer.py:95`, `:111` |
| Tầng 3 (cm) rỗng; chưa hiệu chuẩn webcam (S4) | `CLAUDE.md:100`; `runtime/types.py:109-113` |
| Tham số tầng 2 chưa chỉnh trên ảnh webcam thật | `runtime/postprocess.py:23` |
| So sánh resize đo trên FP32, chưa qua INT8 | `notebooks/30_eval.ipynb` cell 5 ghi chú mục 6 |
| Chưa có miền webcam xe thật trong bộ test; BDD100K là ảnh lái xe thật | `repo/aug_strong.py:8` |
| Lệch tâm làn > 100 px chưa đạt mục tiêu dưới 10% | `notebooks/30_eval.ipynb` cell 4 |
| Ghép Flow A mới thử trên dữ liệu tổng hợp; chưa có nhãn để chấm đúng sai | `fusion/README_FUSION.md:13-15`; `fusion/test_fuse.py` |
| `perception_v0` chưa thống nhất với TV3 | `docs/interfaces/perception_v0.md:112-117` |

## 7. Việc còn mở (`CLAUDE.md:69-101`)
- Đổi `BASE` của `20_train` sang B2 trước thí nghiệm kế tiếp (hiện vẫn trỏ B; `make_notebook.py:169`).
- Hướng chưa thử: tắt KD ở 4 shard (gói `reg`) để đo KD còn giúp không; huấn luyện lại giáo viên MiT-B2 trên 4 shard (giáo viên hiện chỉ thấy bộ pilot, thua học sinh ở ego) (`CLAUDE.md:75-76`).
- Chờ TV2: ngân sách IP và bộ nhớ, đầu vào 640x320 (E3), đệm kênh, chi tiết Y6, hàm resize, driver và bố cục bộ nhớ cho backend `ip` (`CLAUDE.md:99`).
- Chưa làm: hiệu chuẩn webcam và tầng 3; thống nhất `perception_v0` với TV3 (kênh, tần số, đồng hồ chung); lọc theo thời gian và hợp nhất radar/siêu âm (`CLAUDE.md:100-101`).
- Cập nhật `CLAUDE.md` bằng kết quả `30_eval` đã có; sửa cell DEPLOY của notebook cho repo nhóm; `git add` thư mục `fusion/` (file 00, mục 5).
- Đo lại `cv2_*`/`half` qua đường INT8 nếu muốn dùng (`CLAUDE.md:85-87`).

## 8. Câu hỏi tôi không trả lời được từ code (đem hỏi lại)

Mỗi câu dưới đây là chỗ code và tài liệu trong repo không đủ để kết luận; tôi không đoán.

1. **Nguồn gốc `split_v2`.** File nào, bằng cách nào tạo `pilot_drv_manifest.csv` và `manifest_v2_in100k.csv` (cột `split_v2`, `bright`, `road_frac`, `prefix`)? Tiêu chí gom theo video và chọn 408 ảnh test là gì? Không có script trong repo.
2. **Số ảnh thật** của 4 shard, của tập train B2, và tỉ lệ nhãn 254 ở 640x320 (chỉ có 76,8% ở cấu hình 4 shard 320x160, `CLAUDE.md:47`).
3. **Giáo viên MiT-B2:** lệnh huấn luyện `hd640s0_mitb2_c4aug_s0` (số epoch, lr, bs, có `--pretrained` không); vì sao MiT-B2 mà không `unetr34`; vì sao KD weight 1,0 và T = 2,0 (`CLAUDE.md:90` nói chưa chỉnh giá trị nào).
4. **Bằng chứng cho các thử nghiệm "không giúp ích"** (đầu ra 1/2, gộp 3 lớp, tắt lật ngang) và "giúp ích" (aug mạnh, thêm dữ liệu): các số chỉ được tóm tắt trong `CLAUDE.md:46`, không có bảng.
5. **Từng seed của B2**, các giá trị t đầy đủ (chỉ có trong `CLAUDE.md:34-35`).
6. **Cách tính "16% ảnh lệch tâm > 100 px"** trước đây có cùng định nghĩa với `eval_dataset.py` không (`CLAUDE.md:44`).
7. **Kết quả `fast`, `quarter`, chạy gối đầu** từ lần chạy `30_eval` đầu: nằm ngoài notebook đã lưu.
8. **Vì sao crop đúng 600 hàng**, và có đo tỉ lệ nắp capo không (`docs/interfaces/perception_v0.md:19` chỉ nói "ngay nắp capo").
9. **Cách gán nhãn "làn ego/làn kề"** của BDD100K gốc và chất lượng nhãn (chỉ biết id 1 = ego, id 2 = kề do kiểm bằng ảnh màu, `CLAUDE.md:21`).
10. **Ngân sách IP:** số MAC/s, bộ nhớ chip, có nhận 640x320 không, có đệm kênh không (đều chờ TV2, `CLAUDE.md:99`).
11. **Ngưỡng độ trễ toàn chuỗi** (ví dụ 100 ms/khung) chưa quyết (`CLAUDE.md:65`).
12. **Ghép Flow A:** đúng/sai trên ảnh thật (cần nhãn hoặc xem overlay); cấu hình Hough chuẩn `(380,699,70,110)` hay `400/630/65/115`; có đưa vào `runtime/` hay giữ ngoại tuyến; chạy đồng thời DPU + Flow A cần bitstream gộp.
13. **Yêu cầu của TV3** với gói: kênh truyền (UDP, UART, bộ nhớ chung), tần số, đồng hồ chung (`docs/interfaces/perception_v0.md:112-114`).
14. **Hệ số lượng tử `max` so với `pct` ở các seed khác** và ở B (chỉ có một mô hình mỗi bên).
15. **Vì sao chọn `Dice` trọng số 0,5, `ls` 0,05, EMA 0,999, `wd` 0,01, cutout 2 hộp** — "chưa chỉnh giá trị nào" (`CLAUDE.md:90`); không có thí nghiệm tách riêng từng thành phần của gói chống quá khớp trong repo.
