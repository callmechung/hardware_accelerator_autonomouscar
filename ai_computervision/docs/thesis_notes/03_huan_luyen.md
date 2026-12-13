# 03. Huấn luyện

Toàn bộ huấn luyện nằm trong `repo/train_v3.py` (316 dòng), chạy trên GPU Colab (L4 24 GB, `CLAUDE.md:96`). Claude Code không có GPU, nên
notebook `20_train` gọi script này (`make_notebook.py:189-209`, cell `T_RUN`). Mọi tính năng thêm vào đều **tắt mặc định**, nên chạy lại run cũ cho cùng hành vi
(`repo/train_v3.py:4`).

## 1. Cấu hình của B2 (mô hình chính)

Cell cấu hình `T_CFG` (`make_notebook.py:159-186`) ghép tham số rồi gọi `train_v3.py` cho từng seed:

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Kiến trúc | `fsnet_m_p1s5` | `make_notebook.py:167` |
| Kích thước ảnh | 640x320 | `make_notebook.py:167` |
| Số shard | 4 (`shard_000` đến `shard_003`) | `make_notebook.py:162`, `:178-184` |
| Seed | 0, 1, 2 | `make_notebook.py:163` |
| Số epoch | 60 | `make_notebook.py:165`; mặc định của script `repo/train_v3.py:22` |
| Batch size | 32 (mặc định, không đổi) | `repo/train_v3.py:22` |
| Learning rate | 1e-3 (mặc định), AdamW | `repo/train_v3.py:23`, `:186` |
| Trọng số Dice | 0,5 (mặc định) | `repo/train_v3.py:23` |
| EMA | 0,999 | `make_notebook.py:171` |
| Weight decay | 0,01, không áp cho bias và BN (`--wd_nobn 1`) | `make_notebook.py:171` |
| Label smoothing | 0,05 | `make_notebook.py:171` |
| Cutout | 2 hộp | `make_notebook.py:171` |
| Chưng cất (KD) | `--kd 1.0 --kd_T 2.0`, giáo viên `hd640s0_mitb2_c4aug_s0` | `make_notebook.py:168`, `:172` |
| Độ chính xác số | AMP fp16 (autocast) khi có CUDA | `repo/train_v3.py:18`, `:209` |
| Tên run | `hd640s4_p1s5_kdT_c4aug_s{seed}` | `make_notebook.py:170`, `:193`; `CLAUDE.md:50-52` |

Gói bốn thứ EMA, weight decay, label smoothing, cutout gọi là "gói chống quá khớp" (biến `REG`). "Không giá trị nào được tinh chỉnh"
(`CLAUDE.md:90`). Mô hình B2 và B khác nhau duy nhất ở số shard (1 so với 4) (`CLAUDE.md:36`).

Thời gian: 425 giây mỗi epoch cho 4 shard 640x320 có KD, tức 60 epoch khoảng 7 giờ mỗi seed (`CLAUDE.md:97`).

## 2. Hàm mất mát

Ký hiệu: `o` là logit ở độ phân giải ảnh (mạng ở chế độ train đã phóng bilinear lên 320x640), `y` là nhãn, `p = softmax(o)`.
`lossf(o, y)` ở `repo/train_v3.py:211-217` gồm hai thành phần cộng lại. Thành phần KD cộng thêm ở dòng 292.

### 2.1 Cross-entropy (CE) có xử lý nhãn 254

Đặt `yy` là `y` nhưng pixel 254 đổi thành 255 (`repo/train_v3.py:212-213`). Cross-entropy là độ lệch giữa phân phối dự đoán và nhãn đúng.
Cho tập pixel hợp lệ `V = {p : y_p ∈ {0,1,2,3}}` và tập pixel mơ hồ `A = {p : y_p = 254}`:

```
CE(o, y) = [ Σ_{p∈V} CE_ε(o_p, y_p)  +  Σ_{p∈A} ( −log( p_p[0] + p_p[1] ) ) ] / ( |V| + |A| )
```

- `CE_ε` là CE có label smoothing ε = 0,05 (`F.cross_entropy(..., label_smoothing=a.ls)`, dòng 214). Label smoothing làm nhãn mềm bớt: nhãn đúng nhận xác suất 1−ε và phần ε chia đều cho các lớp.
- Với pixel 254 (không biết là lớp 0 hay lớp 1): mất mát là `−log(p0 + p1)`. Dòng 216 tính nó bằng `logsumexp(o, 1) − logsumexp(o[:, :2], 1)`, vì
  `log(Σ e^{o_k}) − log(e^{o_0} + e^{o_1}) = −log((e^{o_0}+e^{o_1}) / Σ e^{o_k}) = −log(p0 + p1)`.
  Ý nghĩa: chỉ cần mạng dồn xác suất vào "không phải đường hoặc đường không thuộc ta"; mạng không bị phạt vì chọn lớp 0 hay lớp 1, nhưng bị phạt nếu dự đoán làn ego/kề.
- Mẫu số `|V| + |A|` là số pixel khác 255 cộng pixel 254: `((yy != 255) | m254).sum().clamp(min=1)` (dòng 217; `clamp` tránh chia cho 0).
- Reduction là `sum` rồi chia cho mẫu số ở dòng 217, nên mỗi pixel có trọng số như nhau trong cả batch (dòng 214).

### 2.2 Dice loss

`dice = smp.losses.DiceLoss("multiclass", ignore_index=255)` (dòng 210), tính trên `yy` nên pixel 254 và 255 đều bị bỏ qua.
Dice loss đo độ chồng lấp giữa vùng dự đoán và vùng thật: `Dice_c = 1 − 2·|P_c ∩ G_c| / (|P_c| + |G_c|)`, rồi lấy trung bình lớp
(công thức chuẩn của thư viện `segmentation_models_pytorch`; chi tiết cài đặt nội bộ thư viện không có trong repo). Trọng số là `--dice`, mặc định 0,5 (dòng 23, 217).

Tổng (chưa có KD): `L = CE + 0,5 · Dice`. Dòng 217: `return l / (...) + a.dice * dice(o, yy)`.

### 2.3 Chưng cất tri thức (Knowledge Distillation, KD)

KD là cho mạng nhỏ (học sinh) học theo phân phối xác suất mềm của mạng lớn (giáo viên), ngoài nhãn cứng. `kd_loss` (dòng 228-232):

```
KD = kd · T² · Σ_p [ m_p · KL( softmax(t_p / T)  ||  softmax(o_p / T) ) ] / Σ_p m_p
```

- `t` là logit của giáo viên (không có gradient, `torch.no_grad`, dòng 229), `T = kd_T = 2,0` là nhiệt độ làm mềm phân phối, `kd = 1,0`.
- `m_p = 1` nếu `y_p ≠ 255` (dòng 230). Chú ý: gồm cả pixel 254, vì giáo viên cung cấp nhãn mềm cho những pixel mà nhãn cứng không biết (chú thích dòng 230, `CLAUDE.md:89`).
- Hệ số `T²` bù lại việc gradient bị co khi chia cho nhiệt độ (thông lệ trong KD; không có chú thích trong code, suy luận).
- `F.kl_div(log_softmax(o/T), softmax(t/T), reduction="none").sum(1)` tính `Σ_c p_t (log p_t − log p_s)` (dòng 231).
- Giáo viên phải được huấn luyện cùng kích thước ảnh với học sinh (assert dòng 222). Giáo viên được nạp từ `runs/<tên>/last.pt` (dòng 223-226) và đặt `eval()`.

Tổng cuối cùng cho B2: `L = CE + 0,5·Dice + 1,0·KD` (dòng 291-292).

Tác dụng quan sát được: chưng cất giúp "không thuộc ta" và IoU đường (`CLAUDE.md:46`). Chưa có thí nghiệm tắt KD ở 4 shard (việc còn mở, `CLAUDE.md:75`).
Giáo viên chỉ thấy bộ pilot và thua học sinh ở làn ego (`CLAUDE.md:76`).

## 3. Optimizer và scheduler

- Optimizer: `torch.optim.AdamW`. Với B2, vì `--wd_nobn 1`, tham số chia thành các nhóm (dòng 185-202): trọng số conv có `ndim > 1` nhận `weight_decay = 0,01`; bias và BN nhận 0.
  Nhóm "encoder" rỗng vì `FSNet` không có thuộc tính `encoder` (dòng 188); `--lr_enc_mult` mặc định 1,0.
- Learning rate: `lr = 1e-3` (dòng 23). `LambdaLR` (dòng 206):
  `factor(s) = min(1, (s+1)/spe) · (0,99 · 0,5 · (1 + cos(π · min(s, total)/total)) + 0,01)`,
  trong đó `s` là số bước, `spe = N // (bs·accum)` là số bước mỗi epoch, `total = spe · epochs`.
  Nghĩa là: warm-up tuyến tính trong đúng 1 epoch, rồi giảm theo cosine từ 1 xuống 0,01 lần lr gốc.
- Gradient scaler cho AMP fp16 (dòng 207-209); `--accum` cộng dồn gradient (mặc định 1).
- Mỗi bước gọi `scaler.step`, `scaler.update`, `sched.step`, rồi `ema.update(model)` nếu có EMA (dòng 294-295).

### EMA (Exponential Moving Average)
`class EMA` giữ bản sao có trọng số là trung bình trượt của trọng số mô hình (`repo/train_v3.py:171-181`):
`e ← d·e + (1−d)·v`, với `d = min(decay, (1+n)/(10+n))` (khởi động nhanh trong lúc `n` nhỏ); `decay = 0,999`. Buffer BN cũng được lấy trung bình, buffer số nguyên được chép.
**Bản EMA là bản được đánh giá và triển khai**: `net_eval = ema.m` (dòng 259) và `last.pt["model"]` luôn là bản triển khai; bản thô nằm ở `last.pt["raw"]` (dòng 12, 297-298).
`int8_sim.py` đọc đúng khóa `"model"` (`repo/int8_sim.py:279`).

## 4. Vòng lặp và chọn checkpoint

Mỗi epoch (`repo/train_v3.py:270-303`):
1. Đặt seed `a.seed + ep` (dòng 271), tạo hoán vị ngẫu nhiên các chỉ số (hoặc lấy mẫu có trọng số nếu `--full_w` khác 1).
2. Với mỗi batch: lấy ảnh/nhãn, `augment`, `cutout` nếu bật, chuẩn hóa, chạy mạng (autocast), tính `lossf` (+ `kd_loss`), backward qua scaler.
3. Cuối epoch: đánh giá bản `net_eval` trên 408 ảnh test, ghi `last.pt` (ghi nguyên tử bằng `.tmp` rồi `os.replace`, dòng 258, 297-299), in IoU từng lớp.
4. Mỗi 10 epoch và epoch cuối: in khoảng cách train − test ở làn ego (dòng 301-302).

**Chọn checkpoint: không chọn.** Chỉ có `last.pt`, bị ghi đè mỗi epoch; không lưu "checkpoint tốt nhất". Số liệu báo cáo là ở epoch cuối và được ghi bằng `reported="last epoch"`
(dòng 309; `CLAUDE.md:25`). Điều này tránh chọn epoch theo tập test. Chỉ ghi vào `final_metrics.json` sau epoch cuối (dòng 304-315).
Run có thể tiếp tục: nếu `last.pt` đã có, nạp lại mô hình, optimizer, scheduler, scaler, epoch (dòng 261-268).

Đường cong test phẳng từ epoch 40 (`CLAUDE.md:36`), đây là cơ sở để 60 epoch là đủ; đường cong thật nằm trong log trên Drive, không có trong repo.

## 5. Metric và cách tính

`summarize(conf)` (`repo/train_v3.py:234-239`). `conf` là ma trận nhầm lẫn C×C (C=4): dòng = nhãn thật, cột = dự đoán. Nó được tính bằng
`torch.bincount(y[m] * C + pr[m])` với `m = y < C` (dòng 248), nghĩa là chỉ pixel nhãn 0 đến 3 được tính, 254 và 255 bị loại.

| Metric | Công thức | Dòng |
|---|---|---|
| IoU lớp k | `conf[k,k] / (Σ_j conf[k,j] + Σ_i conf[i,k] − conf[k,k] + 1e-9)` | 236 |
| mIoU | trung bình 4 IoU | 238 |
| IoU đường (road IoU) | gộp các lớp 1,2,3 thành "đường": `TP / (TP + FP + FN)`; `TP = conf[1:,1:].sum()`, `FP = conf[0,1:].sum()` (thật không-đường, đoán đường), `FN = conf[1:,0].sum()` | 237, 238 |
| IoU nền | `TN / (TN + FP + FN)`, `TN = conf[0,0]` | 239 |
| false_floor | `FP / (FP + TN)` = tỉ lệ pixel không-đường bị đoán nhầm là đường (thấp là tốt) | 239 |

Đánh giá (`evaluate`, dòng 241-256): chạy ở batch `EB = max(1, min(64, 3,3e6 // (w·h)))` (dòng 50; ở 640x320 là 16), dùng autocast fp16,
lấy `argmax` theo lớp.

**`iou_320`**: để so với mô hình 320x160 cũ, các run độ phân giải cao tính thêm IoU trên lưới 320x160. Cách làm (dòng 249-252): lấy `argmax` ở lưới cao,
**thu nhỏ bằng nearest** về 160x320, rồi so với nhãn 320x160 của đúng các ảnh test. Chỉ `iou_320` so sánh trực tiếp được với baseline 320x160 (`CLAUDE.md:55-56`).
Các số của B và B2 trong tài liệu này là `iou_320`. Mọi IoU tính trên bộ test 408 ảnh, epoch cuối.

Khoảng cách train − test (`iou_trainsub`): tập con cố định 408 ảnh train có nhãn đầy đủ, không augment (dòng 126-128); đánh giá bằng cùng `evaluate`. Khoảng cách ở làn ego:
B2 0,0465, B khoảng 0,049, `reg` 0,032, giáo viên 0,118 (`CLAUDE.md:36`, `:91`).

## 6. So sánh thống kê: Welch's t

Quy ước (`CLAUDE.md:25`): báo số ở epoch cuối, so nhiều seed (nhiễu giữa seed khoảng 0,002 đến 0,009), dùng Welch's t và coi `t ≥ 3` là có ý nghĩa.
Hàm trong notebook `20_train` (`make_notebook.py:220-222`):

```
d = mean(B) − mean(A)
t = d / sqrt( var(A)/nA + var(B)/nB )        # phương sai mẫu, ddof = 1
```

Welch's t là kiểm định hai mẫu không giả định phương sai bằng nhau. Với 3 seed mỗi bên, kết quả chỉ mang tính chỉ báo (chưa có p-value hay bậc tự do trong code).

**Tiêu chí đặt trước** để nhận mô hình mới thay mô hình hiện tại (`make_notebook.py:213-214`, `:235-243`; `CLAUDE.md:61`):
làn ego tăng ≥ 0,01 với t ≥ 3; IoU đường không giảm; false_floor không tăng; INT8 và `30_eval` đạt; TV2 xác nhận ngân sách.
B2 đạt tất cả, trừ ngân sách TV2 (chưa xác nhận). Kết quả so B2 với B nằm ở file 07.

## 7. Đóng băng trọng số

Cell `T_FREEZE` (`make_notebook.py:248-262`) lưu `last.pt["model"]` thành `models_final/{tên}_weights.pt`, kèm `config.json` và `final_metrics.json`, ghi sha256
vào `models_final/MODELS.json`; tên đã tồn tại thì không ghi đè. Mặc định đóng băng B2 seed 0: `B2_hd640s4_p1s5_kdT_s0` (dòng 253). Seed 0 được chọn trước,
không chọn seed tốt nhất (`CLAUDE.md:60`). Các trọng số này nằm trên Drive, không được commit (`CLAUDE.md:67`).

## 8. Những điều chưa có trong repo

- Lệnh huấn luyện giáo viên MiT-B2 (`hd640s0_mitb2_c4aug_s0`). `20_train` chỉ huấn luyện học sinh (`make_notebook.py:161`: "chỉ huấn luyện B"). Chỉ biết tên run và hiệu năng 1 seed.
- Đường cong loss/IoU theo epoch (ở log và `runs/*/` trên Drive; `context_pack` gom chúng nhưng không nằm trong git).
- Bất kỳ thí nghiệm nào tinh chỉnh siêu tham số (`CLAUDE.md:90`: "no value has been tuned").
