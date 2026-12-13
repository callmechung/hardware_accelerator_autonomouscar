# 01. Mô hình FSNet

Mô hình nằm ở `repo/models_custom.py`. Tên "FSNet" là tên do dự án đặt; trong code đó là lớp `FSNet` (`repo/models_custom.py:69`).
Đây là một mạng CNN thuần (không có attention, không có phép cộng residual), có dạng encoder-decoder kiểu U-Net:
encoder thu nhỏ ảnh dần để lấy ngữ cảnh, decoder phóng to lại và nối (concat) với đặc trưng của encoder để lấy chi tiết.

## 1. Hợp đồng toán tử với TV2 (lý do thiết kế số một)

IP CNN của TV2 chỉ hỗ trợ một tập toán tử nhỏ. Mô hình bị giới hạn đúng trong tập đó (`CLAUDE.md:10-11`, `repo/models_custom.py:1-4`):

| Cho phép | Không cho phép |
|---|---|
| Conv 3x3 hoặc 1x1, stride 1, groups = 1, padding "same" | depthwise, dilated, ConvTranspose |
| BatchNorm (gộp vào conv khi xuất) | ReLU6, AvgPool |
| ReLU | cộng residual, attention |
| MaxPool 2x2 | upsample bilinear trong mạng |
| Upsample nearest x2, Concat | |

Hàm `contract_violations(model)` duyệt mọi module và liệt kê cái nào nằm ngoài hợp đồng (`repo/models_custom.py:162-182`).
Danh sách rỗng nghĩa là đạt. `int8_sim.py` gọi nó và dừng nếu vi phạm (`repo/int8_sim.py:283-284`); cell cấu hình của notebook `20_train` cũng assert danh sách rỗng (`make_notebook.py:181-182`). `train_v3.py` không tự kiểm.
Mọi preset kể cả `fsnet_m_p1s5` đạt hợp đồng (`CLAUDE.md:98`; chạy lại ngày 12/12 bằng venv, `contract_violations` trả `[]`).

Bilinear không nằm trong mạng. Phép phóng to logit từ 40x80 lên 320x640 bằng bilinear là việc của CPU A53 (hậu xử lý, file 05),
vì IP không có bilinear (`repo/models_custom.py:6-10`, `CLAUDE.md:14`).

BatchNorm gộp vào conv: `ConvBNReLU.fuse` nhân trọng số conv với `gamma / sqrt(var + eps)` và tính lại bias
(`repo/models_custom.py:55-66`). Sau khi gộp mạng chỉ còn Conv + ReLU, đúng với hợp đồng.

## 2. Các preset

`PRESETS` định nghĩa các cấu hình (`repo/models_custom.py:19-38`). Ý nghĩa tham số (chú thích dòng 20-26):
`e0..e4` là số kênh của encoder, `n1`/`n4` là số conv ở tầng 1/2 và tầng 1/16, `d1`, `d2` là số kênh decoder,
`pre` là số MaxPool thêm ngay sau lớp conv đầu (downsample sớm), `e5` và `d0` là tầng thêm ở độ phân giải thấp nhất.

| Preset | Dùng cho | Khác biệt chính |
|---|---|---|
| `fsnet_m` | A (320x160), mô hình cũ | không có `pre`, không có `e5` |
| `fsnet_m_p1s5` | **B và B2 (640x320)** | `pre=1`, `e5=128`, `d0=128` |
| `fsnet_l_p1s5` | thử nghiệm | rộng hơn (kênh lớn hơn) |
| `fsnet_s`, `fsnet_m_o2`, `fsnet_m_p1`, `fsnet_m_deep`, `fsnet_m_ctx`, `fsnet_l`, `fsnet_l_p1` | thử nghiệm cũ | xem `CLAUDE.md:53`, `:98` |

Ghép tên: "p1" = `pre=1`; "s5" = có tầng thêm `s5` (`e5`) ở 1/64 độ phân giải ảnh vào (xem bảng bên dưới).
Tên này là suy luận từ cấu hình ở `repo/models_custom.py:28`, không có chú thích trực tiếp trong code.

## 3. Luồng tensor của `fsnet_m_p1s5` (B2) với ảnh vào 3x320x640

Tất cả kích thước dưới đây là (cao x rộng). Bảng này lấy từ `FSNet.forward` (`repo/models_custom.py:102-121`) và từ bảng lớp do
`layer_table` tạo ra (`repo/models_custom.py:138-159`); tôi chạy lại hàm này ngày 12/12 trên Mac và tổng GMAC khớp con số
trong output Colab của `notebooks/40_int8.ipynb` (cell 1: "17 conv | 0.7248 GMAC | 1.316 M tham số").

| Bước | Phép | Kích thước vào -> ra | MAC (triệu) | Tham số |
|---|---|---|---|---|
| e0 | Conv3x3+BN+ReLU 3->16 | 320x640 -> 320x640x16 | 88.5 | 448 |
| (pre) | MaxPool 2x2 | -> 160x320 | | |
| | MaxPool 2x2 | -> 80x160 | | |
| s1 | Conv 16->32 | 80x160 | 59.0 | 4,640 |
| | MaxPool | -> 40x80 | | |
| s2 | Conv 32->48, Conv 48->48 | 40x80 (lưu skip k2) | 44.2 + 66.4 | 13,872 + 20,784 |
| | MaxPool | -> 20x40 | | |
| s3 | Conv 48->96, Conv 96->96 | 20x40 (lưu skip k3) | 33.2 + 66.4 | 41,568 + 83,040 |
| | MaxPool | -> 10x20 | | |
| s4 | Conv 96->128, 128->128, 128->128 | 10x20 (lưu skip k4) | 22.1 + 29.5 + 29.5 | 110,720 + 147,584 + 147,584 |
| | MaxPool | -> 5x10 | | |
| s5 | Conv 128->128 hai lần | 5x10 | 7.4 + 7.4 | 147,584 x 2 |
| | Upsample nearest x2, Concat với k4 (128+128=256) | -> 10x20x256 | | |
| dz | Conv 256->128 | 10x20 | 59.0 | 295,040 |
| | Upsample x2, Concat với k3 (128+96=224) | -> 20x40x224 | | |
| d1 | Conv 224->48, Conv 48->48 | 20x40 | 77.4 + 16.6 | 96,816 + 20,784 |
| | Upsample x2, Concat với k2 (48+48=96) | -> 40x80x96 | | |
| d2 | Conv 96->32, Conv 32->32 | 40x80 | 88.5 + 29.5 | 27,680 + 9,248 |
| head | Conv 1x1 32->4 (có bias, không BN/ReLU) | 40x80x4 | 0.4 | 132 |

Cộng lại: 17 lớp conv, 6 MaxPool, 3 Upsample, 3 Concat, tổng 29 bước (khớp "29 bước" trong output `notebooks/40_int8.ipynb` cell 1).
Số 6 MaxPool: 1 pool của `pre`, 5 pool trước s1..s5 (`repo/models_custom.py:105-113`).

Số liệu tổng (chạy lại ngày 12/12, và khớp output Colab):

| Đại lượng | Giá trị | Nguồn |
|---|---|---|
| Số lớp conv | 17 | `notebooks/40_int8.ipynb` cell 1 |
| GMAC ở 640x320 | 0.7248 | cùng cell; `CLAUDE.md:16` ghi 0.725 |
| Tham số (kể cả BN) | 1.316 M | cùng cell; `export_info.json` do `repo/int8_sim.py:289-293` ghi |
| Tham số conv sau khi gộp BN | 1,315,108 | chạy lại `layer_table`, 12/12 (không có trong file kết quả) |
| Tensor lớn nhất (INT8) | 3,276,800 byte = 3,125 MiB | lớp e0: 16x320x640; `CLAUDE.md:16` ghi "khoảng 3.1 MiB" |
| Lưới logit ra | 40x80 (cao x rộng), tức 1/8 ảnh vào | `notebooks/40_int8.ipynb` cell 1 ("lưới logit 80x40" là rộng x cao) |

So với A (`fsnet_m`, 320x160): 0.585 GMAC, tensor lớn nhất 800 KiB, 14 lớp conv, 725,780 tham số (chạy lại 12/12; `CLAUDE.md:16`
ghi 0.585 GMAC và 800 KiB). Cùng lưới logit 40x80, nhưng A có độ phân giải ảnh vào thấp hơn một nửa.

Phân bố MAC (tính từ bảng trên): các lớp conv lớn nhất là e0 (88.5), conv đầu của d2 (88.5), conv đầu của d1 (77.4), rồi conv thứ hai của s2 và của s3 (cùng 66.4).
Lớp e0 chạy ở độ phân giải đầy đủ 320x640 nhưng chỉ có 3 kênh vào nên rẻ về tham số (448) mà đắt về MAC. Mạng không có lớp nào chiếm quá 12,2% tổng MAC.
Việc `pre=1` cho phép lớp s1 chạy ở 1/4 ảnh vào thay vì 1/2 (suy luận: số MAC của s1 sẽ gấp 4 lần nếu không downsample sớm; chưa chạy thử).

## 4. Vì sao thiết kế như vậy (chỉ nêu lý do có nguồn)

| Quyết định | Lý do và nguồn |
|---|---|
| Chỉ dùng Conv 3x3/1x1, MaxPool, Upsample nearest, Concat | Hợp đồng với TV2 để IP nhỏ gọn (`CLAUDE.md:10-11`). Nội dung "vì sao IP chỉ hỗ trợ những phép này" là quyết định của TV2, không có trong code của bạn. |
| Số kênh là bội của 16 | Chú thích đầu file (`repo/models_custom.py:4`) và kiểm tra trong `_selftest` (dòng 208). Lý do phần cứng (căn kênh cho IP) chỉ được hỏi lại TV2 ở câu 5 của README gói (`repo/int8_pack.py:155`), chưa có trả lời trong repo. Ngoại lệ do code cho phép chỉ là `cout = 2` (mô hình hai lớp cũ, `repo/models_custom.py:208`); với 4 lớp, lớp cuối `cout = 4` không chia hết cho 16 và `_selftest` sẽ liệt kê nó (xem mâu thuẫn số 17 ở file 00). |
| `pre=1` (downsample sớm) | Chú thích: "để giữ MAC ở mức vừa phải với ảnh độ phân giải cao (640x320, 1280x576)" (`repo/models_custom.py:35`). Kết quả: logit ra 1/8 ảnh vào thay vì 1/4. |
| Tầng thêm `s5` (1/64) | Thêm ngữ cảnh. Tên preset `fsnet_m_ctx` gợi ý mục đích "context" (`repo/models_custom.py:31-32`). Không có thí nghiệm riêng trong repo tách tác dụng của `s5`. Suy luận, chưa kiểm chứng. |
| Decoder nối skip bằng Concat, không cộng | Hợp đồng cấm cộng residual (`CLAUDE.md:11`). |
| Head 1x1 ra 4 kênh | 4 lớp: not road, road not ours, ego lane, adjacent lane (`runtime/types.py:19`). |
| Đầu ra ở lưới thô 40x80 | Giảm lượng dữ liệu ghi ra. Thử đầu ra 1/2 không cải thiện (`CLAUDE.md:46`). |
| 640x320 thay vì 320x160 | "Độ phân giải 640x320" nằm trong danh sách "Helped" (`CLAUDE.md:46`). B2 cùng kiến trúc với B nên IP không đổi, chỉ đổi trọng số (`CLAUDE.md:62`). |

Khởi tạo trọng số: Kaiming normal (`fan_out`, ReLU), bias bằng 0 (`repo/models_custom.py:96-100`).

## 5. Chế độ train và chế độ deploy

`FSNet.forward` có hai chế độ (`repo/models_custom.py:119-121`):
- Train/eval (mặc định, `deploy=False`): sau head có `F.interpolate(..., bilinear, align_corners=False)` phóng logit lên đúng kích thước ảnh vào.
  Nhờ vậy loss và metric tính ở độ phân giải ảnh, dùng chung với các mô hình khác.
- Deploy (`deploy=True`): trả logit thô 40x80, đúng phần chạy trên IP.

`fuse_for_deploy(model)` tạo bản sao đã gộp BN và đặt `deploy=True` (`repo/models_custom.py:128-135`). Bản này được xuất ONNX bởi
`export_onnx` (opset 13, tên vào `image`, tên ra `logits_quarter`; `repo/models_custom.py:185-192`). Danh sách toán tử trong ONNX là
`Concat, Constant, Conv, MaxPool, Relu, Resize` (`notebooks/40_int8.ipynb` cell 1). `Resize` ở đây là upsample nearest x2.

Kiểm tra tự động `_selftest` (`repo/models_custom.py:195-221`): số conv, MMAC, vi phạm hợp đồng, kênh không chia hết cho 16, độ lệch sau gộp BN
(so logit train bilinear với logit deploy bilinear), và toán tử có nằm trong danh sách cho phép.

## 6. Các mô hình khác trong dự án

| Mô hình | Vai trò | Nguồn |
|---|---|---|
| MiT-B2 Unet (qua thư viện `segmentation_models_pytorch`, `smp:Unet:mit_b2`) | Giáo viên cho chưng cất. Kết quả 1 seed ở 640x320: ego 0.8146, kề 0.6619, không thuộc ta 0.5402, IoU đường 0.9091 | `repo/train_v3.py:3`, `:165-169`; `docs/results_2026-11-23.md:18` |
| `unetr34` | Giáo viên khác, đã thử nhưng không dùng | `CLAUDE.md:54` (chỉ có tên, không có số) |
| `fsnet_m` (A) | Mô hình cũ 320x160, đã ngừng | `CLAUDE.md:63` |

Giáo viên MiT-B2 chỉ được huấn luyện trên bộ pilot, tệ hơn học sinh ở làn ego: giáo viên 0.8146 so với B2 0.8265 (CLAUDE.md:76, 34).
Giáo viên không phải mạng triển khai trên board, chỉ dùng khi huấn luyện. Lệnh huấn luyện giáo viên không nằm trong `make_notebook.py`
(notebook `20_train` chỉ huấn luyện học sinh); xem câu hỏi mở số 3 ở file 07.
