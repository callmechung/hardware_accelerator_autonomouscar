# 02. Dữ liệu, nhãn, tiền xử lý, augmentation

## 1. Nguồn dữ liệu

Toàn bộ dữ liệu huấn luyện và test lấy từ **BDD100K** (bộ ảnh lái xe, giấy phép phi thương mại, `CLAUDE.md:19`). Có hai phần:

| Phần | Nội dung | Nguồn trong code |
|---|---|---|
| Bộ "pilot" (còn gọi bộ 10K) | Ảnh trong `data/bdd100k_seg.tar` (thư mục `images_10k/10k/{train,val}`), mặt nạ phân đoạn đường `{id}_train_id.png` (0 = đường, 255 = bỏ qua) trong cùng tar, và mặt nạ làn lái `drv_masks_3274.tar` (3.274 mặt nạ, giá trị 0 nền, 1 làn ego, 2 làn kề) | `repo/make_hd_pilot.py:3-6`, `:29-52` |
| Các shard của bộ 100K | Ảnh từ `data/images_100k/100k/train/shard_*` của dataset Hugging Face `dronefreak/BDD100K-Drivable-Area-Segmentation`, kèm mặt nạ làn lái `*_drivable_id.png`. Chỉ có mặt nạ làn lái, **không có** mặt nạ đường | `repo/b9_prepare_v2.py:17`, `:36-37`, `:58-61` |

Thứ tự id trong mặt nạ làn lái: id 0 = nền, 1 = làn ego, 2 = làn kề. README gốc của dataset ghi sai thứ tự; nhóm đã đối chiếu bằng ảnh màu (`CLAUDE.md:21`).
Bản đối chiếu bằng ảnh màu không có trong repo; chỉ có kết luận.

Quy mô (chỉ những số có nguồn):
- Bộ pilot dùng để train: 2.826 ảnh (`CLAUDE.md:53`; dòng "Mốc thí điểm, 2.826 ảnh" trong `docs/results_2026-11-23.md:14`).
- Train với 1 shard 640x320: 10.200 ảnh, đọc từ đĩa (`docs/results_2026-11-23.md:69`).
- Số ảnh của 4 shard và của B2: không có trong file kết quả của repo (có trong log in ra từ `train_v3.py:132`, ở trên Drive). Xem file 07, câu hỏi mở.

## 2. Ánh xạ nhãn sang 4 lớp

Bốn lớp (`runtime/types.py:19-20`): 0 không phải đường (`NOT_ROAD`), 1 đường nhưng không thuộc ta (`ROAD_NOT_OURS`), 2 làn ego (`EGO_LANE`), 3 làn kề (`ADJ_LANE`).
Hai giá trị đặc biệt trong nhãn lúc huấn luyện: **255** = bỏ qua (ignore), **254** = "không phải đường HOẶC đường không thuộc ta, chưa biết cái nào".

### 2.1 Ảnh có nhãn đầy đủ (bộ pilot): hàm `make_label`

`repo/make_hd_pilot.py:64-74`. Cho `s` là mặt nạ đường (0 = đường, 255 = bỏ qua) và `d` là mặt nạ làn lái (0, 1, 2):

```
road = (s == 0);  ign = (s == 255)
lab  = road            # 1 nếu đường, 0 nếu không
lab[d == 1] = 2        # làn ego
lab[d == 2] = 3        # làn kề
lab[(d == 1 | d == 2) & ~road & ~ign] = 255   # mâu thuẫn: làn lái nhưng không phải đường
lab[ign] = 255
```

Nghĩa là: pixel nào là đường theo phân đoạn ngữ nghĩa nhưng không nằm trong làn ego/kề thì thành lớp 1. Pixel làn lái mà mặt nạ đường nói "không phải đường" bị loại (255).

### 2.2 Ảnh của shard 100K (nhãn không đầy đủ)

`repo/b9_prepare_v2.py:48-50`: khởi tạo mọi pixel bằng **254**, rồi đặt `y[d == 1] = 2`, `y[d == 2] = 3`.
Vì không có mặt nạ đường, pixel ngoài làn lái có thể là "không phải đường" hoặc "đường không thuộc ta" (lớp 0 hoặc 1) và code không phân biệt được, nên gán 254.
Nếu một ảnh shard cũng nằm trong bộ pilot (có nhãn đầy đủ) thì dùng nhãn đầy đủ của pilot (`repo/b9_prepare_v2.py:50`, `:35`).

Hàm mất mát xử lý 254 bằng cách chỉ yêu cầu `p(lớp 0) + p(lớp 1)` lớn (xem file 03, mục loss). Ở 320x160 với 4 shard, nhãn 254 chiếm 76,8% số pixel
(`CLAUDE.md:47`; số này thuộc cấu hình 4 shard 320x160, chưa có số cho 640x320). Đây là lý do thêm shard ở 320x160 làm lớp "không thuộc ta" và IoU đường tụt
(`CLAUDE.md:47`); ở 640x320 có chưng cất thì thêm shard lại giúp (B2 tốt hơn B ở cả 4 chỉ số, `CLAUDE.md:36`, `:47`).

Việc dựng cache được kiểm bằng hai cách:
- `repo/make_hd_pilot.py --w 320 --h 160` dựng lại cache cũ rồi so từng pixel với cache có sẵn, in `RESULT: PASS` nếu 0 pixel lệch (`repo/make_hd_pilot.py:12-14`, `:162-171`).
- Notebook `10_data` có cell kiểm độc lập 24 ảnh bằng đoạn code viết riêng (`make_notebook.py:85-113`, cell `D_SPOT`). Output của notebook này
  chưa được lưu (`notebooks/10_data.ipynb` không có output), nên kết quả "ĐẠT" của cell này không có bằng chứng trong repo.

## 3. Cắt và thu nhỏ (tiền xử lý lúc huấn luyện)

Cùng một quy tắc cho ảnh và nhãn (`repo/make_hd_pilot.py:24`, `:85-89`; `repo/b9_prepare_v2.py:42`, `:48`, `:51`):

| Bước | Ảnh | Nhãn |
|---|---|---|
| Kiểm kích thước | phải là 1280x720, nếu không thì lỗi hoặc bỏ | giống ảnh |
| Cắt vùng | `(left, top, right, bottom) = (0, 0, 1280, 600)` | giống ảnh |
| Thu nhỏ về 640x320 | `Image.BILINEAR` của PIL (có khử răng cưa) | `Image.NEAREST` (không nội suy nhãn) |

Hàng 600 đến 719 của khung là vùng sát nắp capo, mạng không nhìn thấy (`docs/interfaces/perception_v0.md:19`). Lý do chính xác chọn đúng 600 hàng
không được ghi trong code; chỉ có nhận xét "ngay nắp capo" ở tài liệu giao diện. Hệ số thu nhỏ: ngang 1280/640 = 2.0, dọc 600/320 = 1.875
(`docs/interfaces/perception_v0.md:20`).

Lưu cache: tệp `.npy` kiểu `uint8`, ảnh dạng (N, 320, 640, 3), nhãn dạng (N, 320, 640) (`repo/make_hd_pilot.py:147-150`).
Cache pilot ghi theo đúng thứ tự dòng của `data/v2/pilot_drv_manifest.csv` (`repo/make_hd_pilot.py:1`).

Chuẩn hóa lúc huấn luyện: `(pixel - mean) / std` với mean = [0.485, 0.456, 0.406] x 255 và std = [0.229, 0.224, 0.225] x 255
(`repo/train_v3.py:136-137`). Tức mean [123.675, 116.28, 103.53], std [58.395, 57.12, 57.375], đúng bằng giá trị trong `config/preprocess_b.json:18-26`.
Đây là các hằng số ImageNet; code không giải thích vì sao dùng chúng cho mạng huấn luyện từ đầu (suy luận: là thông lệ).

## 4. Chia train/test

| Tập | Cách xác định | Nguồn |
|---|---|---|
| Test (408 ảnh) | các dòng có `split_v2 == "test"` trong `data/v2/pilot_drv_manifest.csv`. Gom theo video, không trùng video với train | `repo/train_v3.py:68`; `CLAUDE.md:22` |
| Train pilot | các dòng `split_v2 == "train"`, bỏ những ảnh đã có trong shard | `repo/train_v3.py:68`, `:78` |
| Train shard | ảnh các shard 100K, **bỏ** mọi video có tiền tố id nằm trong các split `val`, `test`, `dropped_overlap` của `manifest_v2_in100k.csv` | `repo/b9_prepare_v2.py:30`, `:64` |

Hai kiểm tra chống rò rỉ nằm trong code:
- `assert not (b9ids & set(man.id.values[te]))`: không ảnh test nào lọt vào dữ liệu train (`repo/train_v3.py:77`).
- `assert set(rows_c.id).isdisjoint(rows_t.id)`: 200 ảnh hiệu chuẩn (lấy từ train) và 100 ảnh test INT8 không trùng nhau (`repo/make_hd_calib.py:95`).

Cách gom theo video được thể hiện ở code bằng tiền tố id trước dấu `-` (`repo/b9_prepare_v2.py:64`: `i.split('-')[0] not in bad`).
File tạo cột `split_v2` (`manifest_v2_in100k.csv`, `pilot_drv_manifest.csv`) không có trong repo; chỉ biết cách dùng. Xem câu hỏi mở số 1 ở file 07.

Ảnh "nhãn đầy đủ" (fully labeled) là ảnh pilot có cả bốn lớp; mảng `IsFull` đánh dấu chúng (`repo/train_v3.py:76`, `:79`, `:81`).
Cờ `--full_w` có thể lấy mẫu chúng nhiều hơn, nhưng mặc định bằng 1.0 (không dùng) và B2 không đặt (`repo/train_v3.py:27-28`; `make_notebook.py:184` không có `--full_w`).

## 5. Augmentation

Chỉ áp dụng khi huấn luyện, không áp dụng khi đánh giá. Cờ `--aug strong` là mặc định (`repo/train_v3.py:24`, `:151`). Tên run có `c4aug` = 4 lớp + aug mạnh
(`CLAUDE.md:50`). Hàm `augment` trong `repo/aug_strong.py:26-66` chạy trên GPU, theo thứ tự:

| Bước | Tham số | Dòng |
|---|---|---|
| Lật ngang | xác suất 0,5 (ảnh và nhãn cùng lật) | 29-31 |
| Hình học | scale s đều trong [0.6, 1.2] (s<1 phóng to, s>1 thu nhỏ); đổi tỉ lệ khung [0.9, 1.1]; xoay ±5°; dịch ngẫu nhiên | 33-43 |
| Lấy mẫu ảnh | bilinear, độn viền kiểu phản chiếu | 44 |
| Lấy mẫu nhãn | nearest; vùng ngoài ảnh được gán 255 (bỏ qua) | 45-47 |
| Độ sáng, tương phản | độ sáng [0.6, 1.4], tương phản [0.7, 1.3] | 49-52 |
| Cân bằng màu theo kênh | nhân mỗi kênh với số trong [0.9, 1.1] | 53 |
| Độ bão hòa | [0.7, 1.3] | 54-55 |
| Gamma | [0.8, 1.25] | 57-58 |
| Làm mờ Gauss | 30% ảnh; một giá trị sigma [0.4, 1.5] cho cả batch | 60-63 |
| Nhiễu Gauss | 50% ảnh; độ lệch chuẩn đều trong [0, 6] | 64-65 |

Lý do ghi trong code: các bước màu, mờ, nhiễu là "để giả lập webcam khác miền" (`repo/aug_strong.py:8`). Chưa có số đo độ lệch miền thật
(chưa có ảnh webcam của xe thật trong bộ test; `CLAUDE.md:22`, `:100`).

Cutout (thêm bằng cờ `--cutout 2` trong gói chống quá khớp): che k hình chữ nhật, mỗi cạnh dài 10 đến 30% cạnh ảnh, mỗi hộp áp dụng với xác suất 0,5,
tô bằng màu trung bình ImageNet, nhãn giữ nguyên, nhằm "ép mạng dùng ngữ cảnh" (`repo/train_v3.py:153-163`). Cutout chạy trước bước chuẩn hóa (`repo/train_v3.py:288-289`).

Bản augment cũ `augment_base` (scale 0.7 đến 1.0, lật, độ sáng và tương phản) còn trong code nhưng chỉ dùng với `--aug` khác `strong` (`repo/train_v3.py:138-151`).
Kết quả thử nghiệm: aug mạnh có ích, tắt lật ngang làm tệ hơn (`CLAUDE.md:46`). Số cụ thể của hai thử nghiệm này không có trong repo.

## 6. Cách `train_v3.py` nạp dữ liệu

`train_v3.py:62-134`:
1. Đọc manifest pilot, tải cache pilot ảnh/nhãn bằng `np.load(..., mmap_mode="r")` (dòng 63-66).
2. Với mỗi shard trong `--b9` đọc `{shard}_ids.csv`, `{shard}_x.npy`, `{shard}_y.npy`, kiểm kích thước khớp (dòng 71-76).
3. Ghép thành danh sách nguồn kèm chỉ số toàn cục (dòng 79-81). Hàm `fetch(idx)` lấy theo chỉ số toàn cục (dòng 84-93).
4. Nếu dữ liệu vượt 6 GB (`N * h * w * 4 > 6e9`) thì tự bật chế độ `--stream`: đọc từng batch từ đĩa bằng luồng nền `Prefetch` (dòng 82, 95-113). Ngược lại nạp hết lên GPU (dòng 118-119).
5. Giữ một tập con cố định gồm tối đa 408 ảnh train có nhãn đầy đủ, không augment, để đo khoảng cách train - test (dòng 126-128).

## 7. Giới hạn đã biết của dữ liệu

| Giới hạn | Nguồn |
|---|---|
| Chỉ có **một** bộ test 408 ảnh, không có tập test độc lập. Mọi nhóm (cấu hình, thang so sánh) đều được so trên đúng tập này; các quyết định chọn mô hình cũng dựa trên tập này. Nguy cơ ước lượng lạc quan | `CLAUDE.md:22` |
| Test được đánh giá mỗi epoch nhưng không dùng để chọn checkpoint (báo epoch cuối) | `repo/train_v3.py:296`, `:304`; `CLAUDE.md:25` |
| BDD100K là ảnh lái xe thật; xe của dự án là xe thu nhỏ với webcam. Chưa đo độ lệch miền | `repo/aug_strong.py:8`; `CLAUDE.md:100` (chưa hiệu chuẩn webcam) |
| Giấy phép dữ liệu phi thương mại | `CLAUDE.md:19` |
| Nhãn 254 chiếm 76,8% pixel ở cấu hình 4 shard 320x160, nên phần lớn ảnh shard chỉ cung cấp nhãn cho làn ego/kề | `CLAUDE.md:47` |
| Thứ tự id của mặt nạ làn lái phải sửa tay so với README gốc | `CLAUDE.md:21` |
| Nhãn làn kề và làn ego do dataset gốc gán (không phải nhóm tự gán); chất lượng nhãn chưa được kiểm | suy luận, chưa kiểm chứng |
| Đường hiệu chuẩn INT8 dùng 200 ảnh từ train, chia tầng theo độ sáng và tỉ lệ đường | `repo/make_hd_calib.py:29-46` |
| Độ khớp giữa nhãn 640x320 (thu nhỏ nearest) và nhãn 320x160 chỉ được in ra "for reference", không lưu thành file | `repo/make_hd_pilot.py:173-177` |
