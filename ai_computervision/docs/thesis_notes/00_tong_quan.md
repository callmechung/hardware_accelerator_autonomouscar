# 00. Tổng quan phần AI/Thị giác máy tính

Người đọc: thành viên 1 (TV1, phụ trách AI/CV). Mục đích: hiểu toàn bộ phần AI do chính mình làm để viết luận văn và bảo vệ.
Ngày viết: 2026-12-12. Mọi khẳng định có nguồn dạng `đường/dẫn/file:dòng`. Chỗ không có nguồn được ghi "suy luận, chưa kiểm chứng".

Quy ước: số liệu lấy từ file trong repo (CLAUDE.md, docs/, các notebook có output Colab). Số tôi tự chạy lại trong phiên viết tài liệu này
(gọi `layer_table`, chạy `unittest`) được ghi rõ là "chạy lại ngày 12/12".

## 1. Bài toán một câu

Xe tự hành thu nhỏ có webcam phía trước. Phần AI nhận một ảnh 1280x720 và trả về cho lớp điều khiển (TV3) biết:
làn xe đang đi (ego lane) nằm ở đâu, làn kề (adjacent lane), vùng đường không thuộc làn của ta, và khoảng trống theo từng hướng.
Mạng chạy INT8 trên một IP CNN tự thiết kế trên PL (phần logic lập trình được) của KV260. Nguồn: `CLAUDE.md:3-7`.

- Ego lane (làn ego): làn mà xe của ta đang chạy trong đó.
- INT8: số nguyên có dấu 8 bit, giá trị -127 đến 127 trong dự án này.
- PL: Programmable Logic, phần FPGA của chip Zynq trên KV260. PS/A53: phần CPU ARM Cortex-A53 chạy Python.

Vai trò nhóm: TV1 = AI/CV (bạn), TV2 = FPGA (IP, DPU baseline, chuỗi Hough), TV3 = điều khiển/nhúng (`CLAUDE.md:6`).
Cảm biến khác (radar, siêu âm) được ghép ở lớp sau mạng, không đưa vào mạng (`CLAUDE.md:7`).

## 2. Sơ đồ thư mục

Gốc: `ai_computervision/` (nằm trong repo nhóm `hardware_accelerator_autonomouscar/`).

| Đường dẫn | Việc của nó (một dòng) | Có trong git? |
|---|---|---|
| `CLAUDE.md` | Hợp đồng, quyết định, kết quả hiện hành, việc còn mở | Không (`.gitignore:19`) |
| `make_notebook.py` | Sinh 4 notebook Colab từ code (không sửa notebook tay) | Có |
| `config/pipeline_b.json`, `preprocess_b.json` | Cấu hình runtime cho B2 (mô hình chính) | Có |
| `config/*_fallback.json` | Cấu hình runtime cho B (dự phòng) | Có |
| `docs/interfaces/perception_v0.md` | Đặc tả 4 tầng kết quả + gói nhị phân gửi TV3 | Có |
| `docs/results_2026-11-23.md` | Bảng kết quả huấn luyện (A, B, giáo viên) | Có |
| `repo/models_custom.py` | Kiến trúc FSNet, các preset, kiểm hợp đồng toán tử, xuất ONNX, bảng lớp | Có |
| `repo/train_v3.py` | Vòng huấn luyện, loss, EMA, KD, đánh giá | Có |
| `repo/aug_strong.py` | Augmentation mạnh chạy trên GPU | Có |
| `repo/make_hd_pilot.py` | Dựng cache bộ "pilot" (ảnh + nhãn 4 lớp) ở kích thước tuỳ ý | Có |
| `repo/b9_prepare_v2.py` | Tải và dựng cache từng shard của tập 100K | Có |
| `repo/make_hd_calib.py` | Chọn 200 ảnh hiệu chuẩn + 100 ảnh test cho INT8 | Có |
| `repo/int8_sim.py` | Xuất ONNX, hiệu chuẩn, mô phỏng INT8 bằng số nguyên thật, đo IoU | Có |
| `repo/int8_pack.py` | Đóng gói bàn giao cho TV2 (trọng số INT8, golden, README, zip) | Có |
| `repo/int8_ref.py` | Mô hình tham chiếu INT8 thuần NumPy (cũng được chép vào gói) | Có |
| `runtime/preprocess.py` | Tiền xử lý phía board: crop, resize giống PIL, lượng tử | Có |
| `runtime/infer.py` | Các backend chạy mạng: `onnx`, `int8ref`, `vart`/`ip` (chưa làm) | Có |
| `runtime/postprocess.py` | Logit -> mặt nạ 4 lớp -> tầng 2 (cột trống, mép làn) | Có |
| `runtime/types.py` | Kiểu dữ liệu 4 tầng và gói nhị phân `perception_v0` | Có |
| `runtime/pipeline.py` | Nối các khâu, đo thời gian từng khâu, chạy 2 luồng | Có |
| `runtime/eval_dataset.py` | Công cụ đánh giá runtime trên 408 ảnh test (cho `30_eval`) | Có |
| `runtime/viz.py` | Vẽ kết quả lên ảnh để xem bằng mắt | Có |
| `notebooks/10_data … 40_int8.ipynb` | 4 notebook Colab: dữ liệu, huấn luyện, đánh giá, INT8 | Có |
| `tests/` (8 file) | 50 test đơn vị của runtime | Không (`.gitignore:20`) |
| `fusion/` (6 file) | Ghép Hough/6C của TV2 với mặt nạ FSNet; tăng tốc phía DPU | Không (chưa add, `git status` hiện `??`) |

Ngoài `ai_computervision/` (cùng repo nhóm):
`../fpga_ip/` là phần của TV2 (RTL, golden, `board/lane_post.py`, `dpu/`), `../ackermann_sim/` là phần của TV3,
`../hcmut-thesis-template-en/` là mẫu luận văn. Phần AI chỉ đọc `fpga_ip/` ở chỗ ghép (xem file 06).

Trên Google Drive (`/content/drive/MyDrive/capstone_ai`, không nằm trong git, `CLAUDE.md:30`) có: `data/` (tar BDD100K, `data/v2/` cache),
`runs/` (mỗi run một thư mục: `last.pt`, `final_metrics.json`), `models_final/` (trọng số đóng băng), `handoff_*` (gói bàn giao),
`eval_runtime*/` (kết quả đánh giá). Tên thư mục lấy từ `make_notebook.py` (ví dụ `make_notebook.py:248-262`, `:391-423`).

## 3. Luồng dữ liệu từ ảnh gốc đến TV3

```mermaid
%%{init: {'theme':'base','flowchart':{'curve':'step'},'themeVariables':{'primaryColor':'#ffffff','primaryBorderColor':'#000000','primaryTextColor':'#000000','lineColor':'#000000','secondaryColor':'#ffffff','tertiaryColor':'#ffffff','fontFamily':'Arial'}}}%%
flowchart LR
  A["BDD100K 1280x720<br/>ảnh + mặt nạ"] --> B["Cache 4 lớp<br/>crop 0,0,1280,600<br/>resize 640x320<br/>make_hd_pilot.py<br/>b9_prepare_v2.py"]
  B --> C["Huấn luyện FP32<br/>train_v3.py<br/>CE + Dice + KD, EMA"]
  C --> D["last.pt<br/>trọng số EMA"]
  D --> E["Xuất ONNX<br/>BN gộp vào conv<br/>int8_sim.py"]
  E --> F["Hiệu chuẩn 200 ảnh<br/>PTQ INT8 per-channel<br/>int8_sim.py"]
  F --> G["Gói bàn giao<br/>int8_model.npz, int8_meta.json<br/>golden, int8_ref.py<br/>int8_pack.py"]
  G --> H["Tiền xử lý board<br/>preprocess.py"]
  H --> I["Mạng INT8<br/>logit 4x40x80<br/>infer.py"]
  I --> J["Hậu xử lý<br/>bilinear + argmax<br/>postprocess.py"]
  J --> K["Tầng 2: 32 cột, 8 hàng<br/>gói 932 byte<br/>types.py"]
  K --> L["TV3: điều khiển"]
  M["Hough/6C của TV2<br/>fpga_ip/board/lane_post.py"] -.-> N["Ghép<br/>fusion/fuse_lane.py"]
  I -.-> N
  N -.-> L
```

Đường nét liền là luồng chính đã chạy được (trên Colab, bằng backend `onnx` và `int8ref`). Đường nét đứt (ghép với Hough) là thử nghiệm,
chưa được tích hợp vào `runtime/` (xem file 06). Backend `vart` (DPU) và `ip` (IP tự thiết kế) còn là `NotImplementedError`
(`runtime/infer.py:95`, `runtime/infer.py:111`).

Giải thích từng khâu bằng lời:
1. Ảnh gốc BDD100K được cắt vùng (0,0,1280,600) rồi thu nhỏ còn 640x320 (`repo/make_hd_pilot.py:24`, `:85-89`). Nhãn 4 lớp được dựng từ hai nguồn mặt nạ (file 02).
2. `train_v3.py` huấn luyện FSNet B2 trên GPU Colab, báo kết quả ở epoch cuối (file 03).
3. `int8_sim.py` gộp BatchNorm vào conv, xuất ONNX, hiệu chuẩn thang đo trên 200 ảnh rồi mô phỏng suy luận bằng số nguyên thật (file 04).
4. `int8_pack.py` đóng gói để TV2 so khớp từng bit. Gói là `handoff_s3b_fsnet_m_p1s5_640x320_s4` (file 04).
5. Trên board, `runtime/` làm lại tiền xử lý bằng NumPy, chạy mạng, hậu xử lý và đóng gói kết quả 932 byte cho TV3 (file 05).

## 4. Mô hình chính và các quyết định

Mô hình chính là **B2**: preset `fsnet_m_p1s5`, ảnh vào 640x320, logit INT8 ra 1x4x40x80, huấn luyện 4 shard có chưng cất (KD) từ giáo viên MiT-B2.
Gói `handoff_s3b_fsnet_m_p1s5_640x320_s4`; run `hd640s4_p1s5_kdT_c4aug_s0`; seed 0 được chọn trước, không chọn seed tốt nhất (`CLAUDE.md:59-60`).
B (1 shard) là mô hình dự phòng; A (320x160) đã ngừng phát triển (`CLAUDE.md:63`). Lịch sử: 23/11 chọn A, 24/11 chọn B, 25/11 chọn B2 (`CLAUDE.md:64`).

## 5. Mâu thuẫn phát hiện

Đây là những chỗ code, tài liệu và tên gọi không khớp nhau. Đã kiểm lại từng chỗ trong code ngày 12/12. Mức độ: **Cao** = có thể gây hiểu sai khi bảo vệ;
**Thấp** = chỉ là chú thích hoặc tên cũ.

| # | Mức | Mâu thuẫn | Nguồn |
|---|---|---|---|
| 1 | Cao | Docstring nói `deploy=True` trả logit "1/4 độ phân giải". Đúng với preset không có `pre`. Với `fsnet_m_p1s5` (`pre=1`), logit ở **1/8** (40x80 từ 640x320). Tên `logits_quarter`, `test_*_logits_quarter.npy` cũng là tên cũ. | `repo/models_custom.py:9` so với `:105-106`, `:115-121`; `CLAUDE.md:14`; `repo/int8_sim.py:190`; `repo/int8_pack.py:73` |
| 2 | Thấp | Chú thích tỉ lệ ở `forward` ("1/2", "1/4", "1/8", "1/16") đúng cho `pre=0`. Với `p1s5` thực tế là 1/4, 1/8, 1/16, 1/32 (xem bảng lớp ở file 01). | `repo/models_custom.py:107-117` |
| 3 | Thấp | Chú thích tiếng Việt "tang them o 1/32..." còn sót trong code, trái quy ước "code/comment bằng tiếng Anh". | `repo/models_custom.py:87` so với `CLAUDE.md:29` |
| 4 | Thấp | Docstring `aug_strong` nói nhãn là (0, 1, 255). Thực tế nhãn có 0..3, 254, 255. Code vẫn đúng: nhãn được cộng 1 khi lấy mẫu, vùng ngoài ảnh thành 255 (ignore), 254 giữ nguyên. | `repo/aug_strong.py:3`, `:45-47` so với `CLAUDE.md:20` |
| 5 | Trung bình | Thư mục `fusion/` viết bằng tiếng Việt không dấu và chưa được `git add`. Trái quy ước ngôn ngữ và nghĩa là chưa được lưu trong repo. | `git status` (`?? fusion/`); `fusion/fuse_lane.py:1`; `CLAUDE.md:29` |
| 6 | Cao | `CLAUDE.md` ghi "đang chờ kết quả `30_eval` cell 4" và "chưa có số thật". Nhưng `notebooks/30_eval.ipynb` đã có output thật (IoU, tỉ lệ lệch tâm, thời gian, kết luận resize/mode). CLAUDE.md chưa cập nhật. | `CLAUDE.md:85-87` so với `notebooks/30_eval.ipynb` (cell 4, 5) |
| 7 | Trung bình | Notebook `30_eval.ipynb` lưu trên Colab có 7 cell (thừa cell 0 chạy `git status/stash`), còn `make_notebook.py` sinh 6 cell. Cell 5 đã chạy với tham số khác mặc định (`--modes standard,half --resizes pil_bilinear,cv2_linear,cv2_area --overlap_n 0`). Nghĩa là notebook đã bị sửa tay, trái quy ước "không sửa tay". | `notebooks/30_eval.ipynb` (cell 0, 5) so với `make_notebook.py:425` (`NOTEBOOKS`), `:357-380` (cell `E_CMP`) |
| 8 | Cao | Cell DEPLOY của notebook còn trỏ repo cũ `github.com/quocthangtrann/computer_vision_ADAS.git` và copy `{CODE}/repo/`. Repo nhóm có thư mục con `ai_computervision/`. Ngoài ra `tests/` bị `.gitignore` nên bản clone trên Colab không có `tests/`, trong khi cell kiểm đơn vị chạy `unittest discover -s tests`. (Lần chạy Colab đã lưu vẫn đủ 50 test vì lúc đó `tests/` còn được theo dõi trong repo cũ; sau khi bỏ theo dõi thì cell này sẽ không tìm thấy test.) | `make_notebook.py:14`, `:29`, `:343`; `.gitignore:20` |
| 9 | Thấp | `int8_sim.build` ghi chú "M0 trong [2^30, 2^31]" nhưng assert chỉ đòi `M0 >= 2^29`. Code vẫn an toàn (M0 thực tế nằm trong [2^30, 2^31]); chỉ là assert lỏng hơn chú thích. | `repo/int8_sim.py:2`, `:139-142` |
| 10 | Thấp | `fuse_lane.ai_band` đổi biên làn sang pixel khung bằng `x * 2.0` hoặc `(x+1) * 2.0`, không có hiệu chỉnh +0.5 pixel như quy ước `types.py`/`preprocess.py` (x_khung = 2*x_lưới + 0.5). Sai số khoảng 0,5 đến 1 pixel khung, nhỏ so với `tol_px = 40`. Suy luận, chưa kiểm chứng bằng số. | `fusion/fuse_lane.py:85-87` so với `runtime/preprocess.py:143-149`, `docs/interfaces/perception_v0.md:20` |
| 11 | Thấp | `README_FUSION.md` ghi "1 ô logit = 16 px". Đúng theo chiều ngang (1280/80). Theo chiều dọc là 600/40 = 15 px. | `fusion/README_FUSION.md:6` |
| 12 | Cao | `README_FUSION.md` và `dpu_fast.py` ghi "ego IoU Colab giảm 0.0024 / 0.0012" cho `cv2_linear` / `cv2_area`. Output thật (`notebooks/30_eval.ipynb` cell 5, mục 6) cho thấy 0.0024 và 0.0012 là mức giảm lớn nhất trong 4 lớp và IoU đường, và nó rơi vào lớp **"không thuộc ta"** (0.5298 -> 0.5274 và 0.5286). IoU ego gần như không đổi (0.8266 -> 0.8266 và 0.8260). Ghi "ego" là sai. | `fusion/README_FUSION.md:49`; `fusion/dpu_fast.py:9`; `notebooks/30_eval.ipynb` cell 5, mục 6 |
| 13 | Thấp | Bộ lượng tử của đường DPU (`dpu_fast.make_lut`: `np.round`, kẹp -128..127, thang 2^fp) khác bộ lượng tử của gói INT8 của nhóm (`floor(x/scale+0.5)`, kẹp ±127, thang `s_in`). Hai đường này không bit-exact với nhau. TV2 đã ghi điều này. Cần nhớ khi so IoU hai đường. | `fusion/dpu_fast.py:40` so với `runtime/preprocess.py:222`; `fpga_ip/dpu/README.md:4` |
| 14 | Trung bình | Con số "khoảng 16% ảnh lệch tâm làn > 100 px" trong CLAUDE.md không rõ cách tính. Kết quả `30_eval` cho int8ref là 0.162 (tính cả ảnh thiếu tâm: 0.279) và onnx 0.129 (0.246). Cùng một chữ "16%" nhưng chưa chứng minh là cùng định nghĩa. | `CLAUDE.md:44`; `notebooks/30_eval.ipynb` cell 4, mục 2 |
| 15 | Thấp | Đường dẫn trong `fusion/` đã đúng cho cấu trúc mới (`../../fpga_ip/board`) nhưng `README_FUSION.md:21` còn viết "KHONG chep... dung truc tiep `fpga_ip/board/lane_post.py`" theo cách nói cũ. Chỉ là cách viết, không gây lỗi (test đã chạy được ngày 12/12). | `fusion/fuse_lane.py:26`; `fusion/README_FUSION.md:21` |
| 16 | Thấp | Output đã lưu của `40_int8.ipynb` in `KET QUA: DAT (trung tung bit)` (tiếng Việt không dấu) trong khi `int8_ref.py` hiện tại in `RESULT: PASS (bit-identical)`. Gói `_s4` được tạo trước khi dịch nên chép `int8_ref.py` bản cũ. Hành vi giống nhau, chỉ khác chuỗi in. | `notebooks/40_int8.ipynb` cell 1; `repo/int8_ref.py:65` |
| 17 | Thấp | `_selftest` chỉ miễn kiểm "kênh chia hết cho 16" cho `cout = 2` (mô hình hai lớp cũ). Với mô hình 4 lớp, lớp head `cout = 4` bị liệt kê là vi phạm. Không ảnh hưởng chạy thật (chỉ in cảnh báo), nhưng chú thích đầu file nói "mọi kênh là bội của 16". | `repo/models_custom.py:4`, `:208` |

## 6. Mục lục bộ tài liệu

| File | Nội dung |
|---|---|
| `01_mo_hinh.md` | Kiến trúc FSNet, bảng từng lớp, tham số, GMAC, lý do thiết kế |
| `02_du_lieu_nhan.md` | Bộ dữ liệu, nhãn 4 lớp, tiền xử lý, augmentation, chia train/test, giới hạn |
| `03_huan_luyen.md` | Loss, optimizer, scheduler, KD, EMA, cấu hình run, metric |
| `04_luong_tu_hoa.md` | PTQ INT8, hiệu chuẩn, `int8_ref`, gói bàn giao, sai khác INT8 so với FP32 |
| `05_runtime.md` | Từng module và hàm của `runtime/`, các chế độ, tầng 2/3 |
| `06_ghep_flow_a.md` | Thuật toán ghép Hough + FSNet, tham số, trường hợp biên, test |
| `07_ket_qua_han_che.md` | Mọi số kết quả kèm nguồn, giới hạn, việc còn mở, câu hỏi chưa trả lời được |
| `08_thuat_ngu_va_phan_bien.md` | Từ điển, 19 câu hỏi hội đồng, ánh xạ sang chương luận văn |
