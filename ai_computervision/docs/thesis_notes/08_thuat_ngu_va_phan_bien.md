# 08. Thuật ngữ, câu hỏi phản biện, ánh xạ sang luận văn

## (a) Từ điển thuật ngữ

Mỗi mục 2 đến 4 câu, cho người học năm cuối. Giữ nguyên tên tiếng Anh của kỹ thuật.

### Bài toán và dữ liệu
- **Segmentation (phân đoạn ngữ nghĩa)**: gán một nhãn lớp cho từng pixel của ảnh. Ở đây có 4 lớp: không phải đường, đường không thuộc ta, làn ego, làn kề.
- **Ego lane**: làn mà xe của ta đang chạy trong đó. **Adjacent lane (làn kề)**: làn bên cạnh làn ego. Nhãn của hai lớp này lấy từ mặt nạ "làn lái" của BDD100K (`runtime/types.py:19`, `CLAUDE.md:21`).
- **BDD100K**: bộ dữ liệu lái xe công khai với ảnh 1280x720 và nhiều loại nhãn. Giấy phép phi thương mại (`CLAUDE.md:19`).
- **Shard**: một khối ảnh của bộ 100K được tải và dựng cache riêng; dùng 4 shard cho B2 (`repo/b9_prepare_v2.py`).
- **Manifest**: file CSV liệt kê từng ảnh kèm tập chia (`split_v2`: train/test), đặc điểm (`bright`, `road_frac`).
- **Ignore label (255)**: nhãn "không tính vào loss/metric". **Nhãn 254**: "không phải đường hoặc đường không thuộc ta, chưa biết cái nào" (nhãn không đầy đủ của ảnh shard) (`repo/b9_prepare_v2.py:49`, `repo/train_v3.py:211-217`).
- **Crop**: cắt vùng (0,0,1280,600) của khung 1280x720, bỏ 120 hàng đáy (nắp capo) (`repo/make_hd_pilot.py:24`).
- **Domain gap**: sự khác biệt giữa dữ liệu huấn luyện (BDD100K) và dữ liệu thật của xe (webcam trên xe thu nhỏ); chưa đo ở dự án.

### Mô hình
- **CNN (mạng tích chập)**: mạng nơ-ron dùng phép tích chập để rút đặc trưng từ ảnh.
- **Encoder-decoder / U-Net**: encoder thu nhỏ ảnh để lấy ngữ cảnh, decoder phóng to lại; các nhánh "skip" nối đặc trưng chi tiết từ encoder sang decoder bằng Concat (`repo/models_custom.py:102-121`).
- **Conv 3x3 / 1x1**: tích chập với bộ lọc 3x3 hoặc 1x1. **BatchNorm (BN)**: chuẩn hóa theo batch, giúp huấn luyện ổn định; khi triển khai được gộp vào conv.
- **BN folding (gộp BN)**: nhân trọng số conv với hệ số của BN rồi cộng bias, nên lúc suy luận không cần lớp BN (`repo/models_custom.py:55-66`).
- **ReLU**: hàm kích hoạt `max(0, x)`. **MaxPool 2x2**: lấy giá trị lớn nhất trong ô 2x2, giảm một nửa kích thước. **Upsample nearest x2**: nhân đôi kích thước bằng cách lặp pixel.
- **Concat**: nối hai tensor theo chiều kênh.
- **Skip connection**: nối tắt đặc trưng từ encoder sang decoder; dự án dùng Concat chứ không cộng (không có residual add vì hợp đồng cấm).
- **MAC / GMAC**: phép nhân-cộng (multiply-accumulate); 1 GMAC = 10⁹ MAC. Dùng để đo khối lượng tính toán. B2 có 0,7248 GMAC ở 640x320 (`notebooks/40_int8.ipynb` cell 1).
- **Hợp đồng toán tử**: danh sách phép toán IP hỗ trợ; mạng không được dùng gì ngoài đó (`repo/models_custom.py:162-182`).
- **Logit**: giá trị thô của mạng trước softmax, một số cho mỗi lớp mỗi pixel. Mạng ra logit 4x40x80 (4 lớp, lưới 40x80).
- **Softmax**: biến logit thành xác suất `p_k = e^{o_k} / Σ e^{o_j}`. **Argmax**: chọn lớp có logit lớn nhất; vì softmax tăng đơn điệu nên argmax logit bằng argmax xác suất.
- **Bilinear upsampling**: phóng to bằng nội suy tuyến tính hai chiều. `align_corners=False` là quy ước căn tâm ô, giống PyTorch (`runtime/postprocess.py:33-58`). **Nearest**: lấy pixel gần nhất, không nội suy (dùng cho nhãn).

### Huấn luyện
- **Cross-entropy (CE)**: hàm mất mát phạt khi xác suất của lớp đúng thấp: `−log p_đúng`. **Dice loss**: phạt khi vùng dự đoán và vùng thật ít chồng nhau; tốt cho lớp nhỏ.
- **Label smoothing**: làm nhãn mềm bớt (xác suất lớp đúng 1−ε thay vì 1) để mạng bớt quá tự tin; ở đây ε = 0,05 (`repo/train_v3.py:214`).
- **KD (Knowledge Distillation, chưng cất tri thức)**: mạng nhỏ (học sinh) học theo phân phối xác suất mềm của mạng lớn (giáo viên), ngoài nhãn cứng. **Nhiệt độ T** làm phân phối mềm hơn (`repo/train_v3.py:228-232`). **KL divergence** đo khác biệt giữa hai phân phối.
- **EMA (trung bình trượt mũ)**: giữ bản sao có trọng số là trung bình trượt của trọng số trong lúc huấn luyện; thường tổng quát hóa tốt hơn bản thô (`repo/train_v3.py:171-181`).
- **AdamW**: bộ tối ưu Adam có weight decay tách riêng. **Weight decay**: phạt trọng số lớn để chống quá khớp. **Learning rate (lr)**: bước cập nhật trọng số.
- **Warm-up và cosine schedule**: lr tăng dần trong epoch đầu rồi giảm theo đường cos tới 1% (`repo/train_v3.py:206`).
- **AMP (Automatic Mixed Precision)**: tính một phần bằng fp16 để nhanh hơn trên GPU.
- **Cutout**: che ngẫu nhiên vài hình chữ nhật trên ảnh, giữ nguyên nhãn, để ép mạng dùng ngữ cảnh (`repo/train_v3.py:153-163`). **Augmentation**: biến đổi ngẫu nhiên ảnh khi huấn luyện để tăng đa dạng.
- **Overfitting (quá khớp)**: mạng nhớ dữ liệu train mà kém trên dữ liệu mới. **Gap train − test**: chênh IoU giữa tập train và tập test, đo mức quá khớp (B2: 0,0465 ở ego, `CLAUDE.md:36`).
- **Seed**: số khởi tạo ngẫu nhiên; chạy nhiều seed để đo độ nhiễu của kết quả. **Welch's t**: kiểm định so sánh trung bình hai nhóm không giả định phương sai bằng nhau; `t ≥ 3` coi là có ý nghĩa (`CLAUDE.md:25`).
- **Tiêu chí đặt trước (pre-registered)**: ngưỡng quyết định được viết ra trước khi chạy thí nghiệm, để không "chọn số đẹp" sau khi thấy kết quả.

### Metric
- **IoU (Intersection over Union)**: `|dự đoán ∩ thật| / |dự đoán ∪ thật|` cho một lớp; từ ma trận nhầm lẫn là `TP / (TP + FP + FN)`. **mIoU**: trung bình IoU các lớp (`repo/train_v3.py:234-239`).
- **Road IoU**: IoU khi gộp ba lớp đường (1, 2, 3) thành "đường". **false_floor**: tỉ lệ pixel thật là không-đường bị đoán nhầm thành đường (thấp là tốt).
- **iou_320**: IoU tính ở lưới 320x160 để so với mô hình cũ: argmax ở lưới cao, thu nhỏ nearest, so với nhãn 320x160.
- **Ma trận nhầm lẫn (confusion matrix)**: bảng đếm pixel theo cặp (lớp thật, lớp dự đoán).

### Lượng tử hóa INT8
- **Quantization**: đổi số thực thành số nguyên ít bit. **INT8**: số nguyên 8 bit; ở đây kẹp trong [−127, 127].
- **Scale (thang đo)**: hệ số nhân đổi số nguyên về số thực, `x_thực ≈ q · scale`.
- **Symmetric / zero-point**: lượng tử đối xứng quanh 0 nên zero-point = 0 (không cần cộng độ lệch).
- **Per-channel / per-tensor**: mỗi kênh ra có thang riêng (trọng số) / cả tensor một thang (activation) (`CLAUDE.md:12`).
- **PTQ / QAT**: lượng tử sau huấn luyện / lượng tử có mô phỏng trong lúc huấn luyện. Dự án dùng PTQ.
- **Calibration (hiệu chuẩn)**: chạy mạng FP32 trên ít ảnh để đo dải giá trị của mỗi tensor và chọn thang. **Percentile 99,99 (`pct`)**: bỏ 0,01% giá trị lớn nhất để dải bớt bị kéo bởi giá trị cực đoan (`repo/int8_sim.py:109-110`).
- **Accumulator (bộ cộng)**: thanh ghi cộng dồn các tích `W·x`; cần đủ bit để không tràn (B2 cần 19 bit có dấu).
- **Requantization với (M0, shift)**: đổi kết quả tích lũy về thang đầu ra chỉ bằng nhân số nguyên và dịch bit: `y = (acc·M0 + 2^(shift−1)) >> shift` (`repo/int8_sim.py:174-177`). **Half-up**: làm tròn nửa đơn vị lên.
- **Golden**: bộ giá trị tham chiếu (ảnh vào + đầu ra từng lớp) để so với phần cứng từng bit (`repo/int8_pack.py:95-108`).
- **Bit-exact**: hai cách tính cho kết quả giống hệt nhau từng bit (không phải "gần giống").
- **ONNX**: định dạng trao đổi mô hình; **opset**: phiên bản tập toán tử (ở đây 13).
- **fix_point**: cách DPU của Xilinx biểu diễn thang là lũy thừa của 2 (`x ≈ q · 2^−fix_point`); khác hệ (M0, shift) của nhóm (`runtime/infer.py:87-91`, `fpga_ip/dpu/README.md:4`).
- **Line buffer**: bộ nhớ đệm các hàng ảnh để tích chập 3x3 chạy theo luồng trên FPGA.

### Phần cứng và hệ thống
- **KV260**: bo mạch Kria của AMD/Xilinx, chip Zynq UltraScale+ gồm **PS** (CPU ARM Cortex-**A53**, chạy Python) và **PL** (FPGA).
- **IP (Intellectual Property)**: một khối phần cứng tái dùng. "IP CNN" là bộ tăng tốc mạng do TV2 thiết kế; **DPU** là bộ tăng tốc CNN có sẵn của Xilinx dùng làm baseline; **VART** là thư viện chạy DPU.
- **TV1/TV2/TV3**: thành viên 1 (AI/CV), 2 (FPGA), 3 (điều khiển).
- **Tier 0/1/2/3**: bốn mức kết quả của lớp nhận thức: logit, mặt nạ, tọa độ pixel (cột trống, hàng làn), tọa độ cm (`runtime/types.py:1-10`).
- **perception_v0**: tên gói nhị phân gửi TV3; header 80 byte, CRC32 cuối (`docs/interfaces/perception_v0.md`). **CRC32**: mã kiểm lỗi 32 bit.
- **LUT (lookup table)**: bảng tra; ở đây tra sẵn 256 giá trị pixel -> int8 thay cho phép tính float (`runtime/preprocess.py:218-223`).
- **PIL BILINEAR**: thu nhỏ ảnh bằng bộ lọc tam giác có khử răng cưa của thư viện Pillow; board không có PIL nên nhóm viết lại bằng NumPy, trùng từng byte.
- **Hough transform**: phát hiện đường thẳng bằng cách để mỗi pixel cạnh "bỏ phiếu" cho các cặp (theta, rho); đỉnh phiếu là đường. **Vanishing point (điểm triệt tiêu)**: điểm các làn song song hội tụ trên ảnh.
- **Late fusion (hợp nhất muộn)**: ghép kết quả của hai bộ nhận thức sau khi mỗi bộ đã ra kết quả riêng (`fusion/fuse_lane.py`).

## (b) 19 câu hỏi hội đồng có thể hỏi (kèm gợi ý trả lời và chứng minh)

**1. Vì sao dùng phân đoạn ngữ nghĩa 4 lớp thay vì chỉ phát hiện vạch kẻ?**
Gợi ý: lớp điều khiển cần làn ego, làn kề, vật cản và khoảng trống theo hướng; mặt nạ cho cả vùng chứ không chỉ đường. Cảm biến khác (radar, siêu âm) được ghép sau mạng.
Bằng chứng: `CLAUDE.md:3-7`; tầng 2 trong `runtime/postprocess.py:147-182`; so sánh với Hough ở `fusion/README_FUSION.md:3-6`.

**2. Vì sao mạng chỉ dùng Conv 3x3/1x1, MaxPool, Upsample nearest, Concat?**
Gợi ý: đó là hợp đồng toán tử với IP của TV2; bilinear không có trong IP nên làm trên A53. Hợp đồng được kiểm tự động.
Bằng chứng: `CLAUDE.md:10-14`; `repo/models_custom.py:162-182` (`contract_violations`); `repo/int8_sim.py:283-284`.

**3. Vì sao chọn B2 chứ không B?**
Gợi ý: tiêu chí đặt trước (ego +0,01 với t ≥ 3, IoU đường không giảm, false_floor không tăng, INT8 và `30_eval` đạt) đều đạt, trừ ngân sách TV2 chưa xác nhận. B2 hơn B +0,0165 ở ego (t = 6,6). B và B2 chỉ khác số shard nên kiến trúc IP không đổi.
Bằng chứng: `CLAUDE.md:34-36`, `:59-62`; `make_notebook.py:211-246`.

**4. Vì sao báo số ở epoch cuối chứ không phải epoch tốt nhất?**
Gợi ý: chọn epoch theo tập test làm kết quả lạc quan. Code chỉ giữ `last.pt`; đường cong test phẳng từ epoch 40.
Bằng chứng: `repo/train_v3.py:297-299`, `:309`; `CLAUDE.md:25`, `:36`.

**5. Tập test 408 ảnh có độc lập không? Con số của em có đáng tin không?**
Gợi ý: không hoàn toàn độc lập: nhiều thiết kế được chọn trên chính tập này, nên có thể lạc quan nhẹ. Giảm nhẹ: gom theo video, không rò ảnh, báo trung bình 3 seed kèm độ lệch chuẩn, tiêu chí đặt trước. Hạn chế cần thừa nhận.
Bằng chứng: `CLAUDE.md:22`; `repo/train_v3.py:77`; `repo/make_hd_calib.py:95`.

**6. Nhãn 254 là gì? Vì sao loss xử lý như vậy?**
Gợi ý: ảnh shard 100K chỉ có mặt nạ làn lái, nên pixel ngoài làn là "không đường hoặc đường không thuộc ta". Loss `−log(p0 + p1)` chỉ ép mạng không đoán nhầm thành làn ego/kề mà không ép phân biệt lớp 0/1.
Bằng chứng: `repo/b9_prepare_v2.py:48-50`; `repo/train_v3.py:211-217`.

**7. Chưng cất (KD) hoạt động thế nào? Vì sao tính cả pixel 254?**
Gợi ý: giáo viên MiT-B2 cho xác suất mềm; KL(giáo viên ‖ học sinh) có nhiệt độ T = 2 và hệ số T²; ở pixel 254 giáo viên cung cấp nhãn mềm nơi nhãn cứng không biết. KD giúp "không thuộc ta" và IoU đường.
Bằng chứng: `repo/train_v3.py:228-232`, `:230`; `CLAUDE.md:46`, `:89`. Hạn chế: chưa thí nghiệm tắt KD ở 4 shard (`CLAUDE.md:75`).

**8. Vì sao lượng tử sau huấn luyện (PTQ) chứ không QAT? Mất bao nhiêu?**
Gợi ý: PTQ đơn giản và mất ít: B2 mất 0,0043 ở ego và 0,0079 ở làn kề, vẫn hơn B sau INT8. Chưa có ngưỡng chấp nhận mức giảm đặt trước, nên không thể nói "đạt/không đạt" theo tiêu chí nào.
Bằng chứng: `notebooks/40_int8.ipynb` cell 1; `CLAUDE.md:38-41`; file 04 mục 6.

**9. Vì sao per-channel cho trọng số và per-tensor cho activation?**
Gợi ý: đó là mặc định của hợp đồng Y6 (chưa được TV2 xác nhận). Per-channel giảm sai số khi các kênh ra có dải khác nhau; per-tensor giúp IP chỉ cần một thang cho mỗi tensor. Phần "vì sao phần cứng chọn vậy" là quyết định của TV2, không có trong code.
Bằng chứng: `CLAUDE.md:12`; `repo/int8_sim.py:132`, `:122`. Phần lý do: suy luận, chưa kiểm chứng.

**10. Vì sao hai nhánh Concat phải chung một thang?**
Gợi ý: Concat chạy thẳng trên số nguyên không đổi thang; nếu hai nhánh khác thang thì số nguyên của chúng không cùng đơn vị. Code gom chúng bằng union-find và lấy thang theo dải lớn nhất.
Bằng chứng: `repo/int8_sim.py:30-63`, `:119-122`; `CLAUDE.md:12`.

**11. Làm sao em biết mô phỏng INT8 của em đúng?**
Gợi ý: hai cài đặt độc lập (`int8_sim.conv_exact` bằng tổng k×k lát cắt và `int8_ref.conv_int` bằng cửa sổ + ma trận) cho kết quả khớp từng bit trên 6 ảnh golden: 27.340.800 giá trị, 0 lệch. FP32 trong ONNX khớp `final_metrics.json` (lệch 0,0000).
Bằng chứng: `notebooks/40_int8.ipynb` cell 1; `repo/int8_ref.py`; `repo/int8_sim.py:148-160`.

**12. Vì sao dùng `pct` (percentile 99,99) thay vì `max`?**
Gợi ý: `max` bị kéo bởi giá trị cực đoan nên thang thô hơn. Trên B2 seed 0 `pct` tốt hơn `max` ở ba lớp và kém hơn 0,0002 ở IoU đường. Chỉ một mô hình, nên chưa kết luận chắc.
Bằng chứng: bảng ở `notebooks/40_int8.ipynb` cell 1; `repo/int8_sim.py:109-110`; `repo/int8_pack.py:26`.

**13. Vì sao bilinear và argmax làm trên CPU chứ không trong mạng?**
Gợi ý: IP không có bilinear; logit 40x80 nhỏ (12.800 byte) nên truyền và phóng to rẻ so với phóng to trong mạng. Phóng bilinear rồi argmax trùng cách huấn luyện đánh giá.
Bằng chứng: `CLAUDE.md:14`; `runtime/postprocess.py:49-69`; `docs/interfaces/perception_v0.md:11`. Thời gian `post` đo trên Colab 8,4 ms (chưa đo trên A53).

**14. Làm sao đảm bảo runtime trên board cho cùng kết quả như lúc huấn luyện?**
Gợi ý: tiền xử lý bằng NumPy trùng PIL từng byte (0/83,5 triệu pixel lệch trên 408 ảnh); mặt nạ NumPy trùng torch (0,999997 đến 1,0); IoU `int8ref` và `onnx` trùng `int8_sim` đến 5 chữ số; logit INT8 bit-exact.
Bằng chứng: `notebooks/30_eval.ipynb` cell 4 mục 1-3; `tests/test_preprocess.py`, `tests/test_postprocess.py`.

**15. Vì sao không dùng `cv2.resize` cho nhanh hơn? Chênh bao nhiêu?**
Gợi ý: nhanh hơn rất nhiều (2,2 ms so với 22,2 ms) nhưng không khử răng cưa nên ảnh khác lúc huấn luyện; IoU giảm 0,0024 (`cv2_linear`) và 0,0012 (`cv2_area`) ở lớp "không thuộc ta", vượt ngưỡng đặt trước 0,001, nên giữ PIL NumPy. Phép đo ở FP32, chưa qua INT8.
Bằng chứng: `notebooks/30_eval.ipynb` cell 5 mục 6; `runtime/eval_dataset.py:130-132`.

**16. Có thể giảm thời gian hậu xử lý bằng cách giảm lưới không? Vì sao em không dùng?**
Gợi ý: chế độ `half` giảm `post+tier2` từ 12,93 ms còn 3,24 ms và IoU gần như giữ nguyên, nhưng tỉ lệ ảnh lệch tâm >100 px xấu thêm 0,011, vượt ngưỡng đặt trước 0,01. Em giữ nguyên tiêu chí đặt trước dù chỉ vượt 0,001 để tránh chỉnh ngưỡng sau khi thấy kết quả.
Bằng chứng: `notebooks/30_eval.ipynb` cell 5 mục 5; `runtime/eval_dataset.py:121-127`.

**17. Tầng 2 tính thế nào và các tham số lấy từ đâu?**
Gợi ý: 32 cột đếm số pixel làn liên tục từ đáy; 8 hàng từ 98% đến 60% chiều cao lưới, mép/tâm làn ego theo đoạn lớp 2 gần trục xe hoặc gần hàng bên dưới nhất. Tham số là giá trị đặt tạm, chưa chỉnh trên webcam thật.
Bằng chứng: `runtime/postprocess.py:87-182`; `config/pipeline_b.json:12-21`; `runtime/postprocess.py:23`.

**18. Hệ thống đã chạy thời gian thực chưa?**
Gợi ý: chưa có số đo trên A53 và chưa có backend IP. Trên CPU Colab: pre 17,9 + infer(onnx) 30,8 + post 8,4 + tier2 1,5 ms; mục tiêu nội bộ 10 ms cho pre+post+tier2 chưa đạt (27,7 ms). TV2 đo đường DPU baseline: 55,2 ms tiền xử lý, 10,7 ms hậu xử lý, 3,07 ms DPU. Chưa có ngưỡng độ trễ toàn chuỗi.
Bằng chứng: `notebooks/30_eval.ipynb` cell 4; `fusion/dpu_fast.py:3-4`; `CLAUDE.md:65-66`; `runtime/infer.py:95`, `:111`.

**19. Vì sao ghép Hough với FSNet? Có chứng minh nó tốt hơn không?**
Gợi ý: Hough cho nét chính xác nhưng không hiểu ngữ nghĩa; FSNet hiểu ngữ nghĩa nhưng biên thô (ô logit 16 px). Ghép sửa đường giả, bù bên thiếu bằng đường ảo. Test tổng hợp đạt (A đến I). **Chưa chứng minh trên ảnh thật**: chưa có nhãn cho lô ảnh của TV2, chưa chạy đồng thời DPU và Flow A. Hãy nói thật điều này.
Bằng chứng: `fusion/fuse_lane.py:127-183`, `fusion/test_fuse.py`, `fusion/README_FUSION.md:8-16`.

## (c) Gợi ý ánh xạ nội dung sang các chương luận văn

Mẫu luận văn có sáu chương (`hcmut-thesis-template-en/main.tex:75-80`): `ch1_introduction`, `ch2_theoretical_background`, `ch3_system_design`, `ch4_implementation`, `ch5_experiments_evaluation`, `ch6_conclusion`.
Chương của bạn chỉ là phần AI; phần FPGA (TV2) và điều khiển (TV3) do thành viên khác viết, nên các chương dưới đây là đề xuất để bạn chọn phần của mình.

| Chương | Nội dung phần AI nên đưa vào | Lấy từ file |
|---|---|---|
| 1. Giới thiệu | Bài toán, vai trò TV1/TV2/TV3, cảm biến, mục tiêu và ràng buộc (hợp đồng toán tử, INT8, không PyTorch trên board), đóng góp của phần AI | 00 mục 1 và 4; 01 mục 1 |
| 2. Cơ sở lý thuyết | Phân đoạn ngữ nghĩa, CNN encoder-decoder, BatchNorm/ReLU/MaxPool; hàm mất mát CE/Dice/KD; lượng tử hóa PTQ, per-channel, requantization (M0, shift); các chỉ số IoU; (nếu có) Hough | 08 (a); 03 mục 2; 04 mục 3 |
| 3. Thiết kế hệ thống | Kiến trúc tổng và luồng dữ liệu; thiết kế FSNet và lý do; quy trình lượng tử và gói bàn giao; giao diện `perception_v0` (4 tầng); thiết kế ghép Flow A | 00 mục 3; 01; 04 mục 1-5; 05 mục 4; 06 |
| 4. Triển khai | Dữ liệu và nhãn (ánh xạ 4 lớp, nhãn 254), huấn luyện (loss, KD, EMA, cấu hình), mô phỏng INT8 và `int8_ref`, runtime NumPy (tiền xử lý trùng PIL, hậu xử lý, tầng 2, gói nhị phân), công cụ đánh giá | 02; 03; 04; 05 |
| 5. Thực nghiệm và đánh giá | Bảng FP32 (A, B, B2, so sánh Welch), sai khác INT8, kiểm đúng đắn runtime, so sánh resize và chế độ, thời gian trên CPU Colab, lệch tâm làn, kết quả test ghép; giới hạn trung thực | 07 mục 1-6 |
| 6. Kết luận | Mô hình chính B2, các quyết định và lý do, việc còn mở (IP, A53, hiệu chuẩn webcam, tầng 3, thống nhất với TV3, ghép Flow A trên ảnh thật), hướng phát triển (tắt KD ở 4 shard, giáo viên 4 shard, lọc theo thời gian) | 07 mục 6-8 |

Gợi ý hình và bảng cho luận văn: sơ đồ luồng dữ liệu (file 00, mục 3); bảng lớp của B2 (file 01, mục 3); bảng so sánh A/B/B2 (file 07, mục 1); bảng INT8 so với FP32 (file 04, mục 6); bảng chế độ và resize (file 07, mục 3.1); ảnh overlay từ `runtime/viz.py` (cell 6 của `30_eval` đã tạo 4 ảnh, `make_notebook.py:371-389`).
Khi đưa số vào luận văn, ghi rõ: epoch cuối, bộ test 408 ảnh dùng chung, kích thước mẫu 3 seed, một mô hình duy nhất cho INT8, thời gian đo trên CPU Colab chứ không phải A53.
