"""dpu_fast.py - tien xu ly / hau xu ly nhanh cho dpu_fsnet_board.py (TV2). Thay the preprocess_frame va postprocess.

Vi sao: tren board do duoc tien xu ly 55.2 ms + hau xu ly 10.7 ms, trong khi DPU chi 3.07 ms. Phan lon thoi gian la phep float
tren mang (320, 640, 3) va phong 4 kenh logit len 320x640.

1) preprocess_fast: CUNG phep resize (PIL bilinear, hoac 'cv2_linear'/'cv2_area' neu muon nhanh hon), nhung bo toan bo phep float:
   q = clip(round(((v - mean_c) / std_c) * 2^in_fp), -128, 127) chi phu thuoc gia tri pixel uint8 v va kenh c, nen tra bang 3 x 256
   mot lan (cv2.LUT). Voi cung resize ket qua GIONG HET (tung bit) bản cu; test_dpu_fast.py kiem dieu nay.
   'cv2_linear' / 'cv2_area' DOI pixel (do tren Colab: ego IoU giam 0.0024 / 0.0012), nen chi dung neu chap nhan.
2) pred_band: chi phong bilinear cac hang logit phuc vu dai hang khung [450, 599] (hang luoi 240..319), cho cung gia tri nhu postprocess day du
   o cac hang do. Tra ve AIMask(pred_band, row0) cho fuse_lane.fuse_frame. Neu can mat na day du (vat can, khoang trong): dung postprocess cu.

Dung trong dpu_fsnet_board.DpuFsnet:
    lut = make_lut(net.in_fp)
    q = preprocess_fast(bgr, lut)                       # (320, 640, 3) int8
    lg, t = run_q(net, q)                               # (40, 80, 4) float32 logit
    ai = pred_band(lg)                                  # AIMask
"""
import time

import cv2
import numpy as np
from PIL import Image

from fuse_lane import AIMask, SY

MEAN_RGB = np.array([123.675, 116.28, 103.53], np.float32)
STD_RGB = np.array([58.395, 57.12, 57.375], np.float32)
CROP_B = 600
OUT_WH = (640, 320)


def make_lut(in_fp, bgr=True):
    """cv2.LUT 3 kenh: bang (1, 256, 3) int8. bgr=True: kenh 0 = B (khop anh cv2.imread)."""
    v = np.arange(256, dtype=np.float32)
    mean, std = (MEAN_RGB[::-1], STD_RGB[::-1]) if bgr else (MEAN_RGB, STD_RGB)
    lut = np.empty((1, 256, 3), np.int8)
    for c in range(3):
        x = (v - mean[c]) / std[c]
        lut[0, :, c] = np.clip(np.round(x * np.float32(2.0 ** in_fp)), -128, 127).astype(np.int8)
    return lut


def preprocess_fast(bgr, lut, resize='pil'):
    """BGR 1280x720 (hoac 640x320) -> int8 (320, 640, 3) ket kenh RGB (nhu preprocess_frame cu, sau buoc nhan 2^fp va lam tron)."""
    if bgr.shape[:2] == (720, 1280):
        crop = bgr[:CROP_B]
        if resize == 'pil':
            rgb = np.asarray(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize(OUT_WH, Image.BILINEAR))
            return _lut_rgb(rgb, lut)
        interp = cv2.INTER_LINEAR if resize == 'cv2_linear' else cv2.INTER_AREA
        small = cv2.resize(crop, OUT_WH, interpolation=interp)          # BGR
    elif bgr.shape[:2] == (320, 640):
        small = bgr
    else:
        raise ValueError(f'frame {bgr.shape[1]}x{bgr.shape[0]}: expected 1280x720 or 640x320')
    q = cv2.LUT(small, lut)                                            # BGR int8
    return np.ascontiguousarray(q[:, :, ::-1])                          # -> RGB


def _lut_rgb(rgb, lut_bgr):
    """Ap bang LUT (lap theo thu tu BGR) len anh RGB: dung bang cua kenh tuong ung (R dung cot 2, G cot 1, B cot 0)."""
    out = np.empty_like(rgb, dtype=np.int8)
    for c_rgb, c_bgr in ((0, 2), (1, 1), (2, 0)):
        out[:, :, c_rgb] = cv2.LUT(np.ascontiguousarray(rgb[:, :, c_rgb]), np.ascontiguousarray(lut_bgr[0, :, c_bgr]))
    return out


def run_q(net, q):
    """Chay DPU voi dau vao da luong tu hoa. net: dpu_fsnet_board.DpuFsnet. Tra (logit (40,80,4) float32, giay trong DPU)."""
    net.inp[0][0] = q.astype(net.inp[0].dtype, copy=False)
    t0 = time.perf_counter()
    job = net.runner.execute_async(net.inp, net.out)
    net.runner.wait(job)
    dt = time.perf_counter() - t0
    return net.out[0][0].astype(np.float32) * (2.0 ** -net.out_fp), dt


def pred_band(logits, band_top=450):
    """(40, 80, 4) logit -> AIMask chi gom cac hang luoi tu round(band_top / SY) den 319. Giong postprocess day du o cac hang do."""
    h = logits.shape[0]
    r0 = int(round(band_top / SY))                # hang luoi dau (240)
    g0 = max(0, int((r0 + 0.5) * (OUT_WH[1] / h) ** -1 - 0.5) - 2)    # hang logit dau co le (co dem)
    sub = np.ascontiguousarray(logits[g0:])
    scale = OUT_WH[1] / h                          # 8
    up = cv2.resize(sub, (OUT_WH[0], int(round(sub.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    row_off = int(round(g0 * scale))
    pred = up.argmax(-1).astype(np.uint8)
    skip = r0 - row_off
    return AIMask(pred[skip:], r0)
