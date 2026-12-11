# lưu thành tools/filter_bdd_30.py rồi chạy: python tools/filter_bdd_30.py
import shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(r"D:\autocar\fpga_ip")
sys.path[:0] = [str(ROOT / "golden"), str(ROOT / "board")]
from gray_core_golden import COEFS, gray
from sobel_golden import sobel_tdata
from nms_golden import nms_tdata_from_sobel
import thresh_golden as tg
import hough_golden as hg
from lane_post import LaneConfig, detect_ego_lane

SRC = Path(r"D:\dataset\bdd100k_seg_v1")
OUT = Path(r"D:\dataset\bdd_highway_30")
OUT.mkdir(parents=True, exist_ok=True)

cfg = LaneConfig(W=1280, H=720)
picked = []
for p in sorted(SRC.iterdir()):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    if rgb.shape != (720, 1280, 3):
        continue
    r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
    y = gray(r, g, b, COEFS["709"])
    if y.mean() < 75:  # bỏ ảnh đêm/tối
        continue
    nms = np.asarray(nms_tdata_from_sobel(sobel_tdata(y)), dtype=np.int64)
    lab = tg.double_threshold(nms, 150, 75)
    edge = hg.hysteresis_onepass(lab == tg.STRONG, lab == tg.WEAK)
    res = hg.hough(edge, y_cut=(380, 699), border="zero", win=5, theta_skip=(70, 110))
    peaks = [0 if v <= 0 else ((int(v) & 0x7FF) << 18) | ((int(ad) & 0x3FF) << 8) | (int(th) & 0xFF)
             for v, th, ad in res["top"]]
    lane = detect_ego_lane(peaks, cfg)
    if lane["status"] == "both" and lane["confidence"] >= 0.75:
        dst = OUT / f"bdd_{len(picked):02d}_{p.name}"
        shutil.copy2(p, dst)
        picked.append((dst.name, lane["confidence"]))
        print(f"[{len(picked):02d}/30] {dst.name}  conf={lane['confidence']:.2f}")
        if len(picked) == 30:
            break