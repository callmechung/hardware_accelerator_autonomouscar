"""Kiem thu dpu_fast: python test_dpu_fast.py  (khong can board)"""
import time
import cv2
import numpy as np
from PIL import Image
import dpu_fast as df
import fuse_lane as fl

MEAN = df.MEAN_RGB; STD = df.STD_RGB


def old_pre(bgr, fp):   # y het dpu_fsnet_board.preprocess_frame + DpuFsnet.run (buoc luong tu hoa)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.asarray(Image.fromarray(rgb[0:600, 0:1280]).resize((640, 320), Image.BILINEAR))
    x = (np.asarray(rgb, np.float32) - MEAN) / STD
    return np.clip(np.round(x * (2.0 ** fp)), -128, 127).astype(np.int8)


def old_post(lg):
    up = cv2.resize(lg, (640, 320), interpolation=cv2.INTER_LINEAR)
    return up.argmax(-1).astype(np.uint8)


rng = np.random.default_rng(1)
bgr = (rng.random((720, 1280, 3)) * 255).astype(np.uint8)
bgr = cv2.GaussianBlur(bgr, (0, 0), 3)
for fp in (5, 6, 7):
    lut = df.make_lut(fp)
    a, b = old_pre(bgr, fp), df.preprocess_fast(bgr, lut, 'pil')
    assert a.shape == b.shape == (320, 640, 3) and a.dtype == b.dtype == np.int8
    assert np.array_equal(a, b), f'fp={fp}: khac {(a != b).sum()} gia tri'
print('pre (PIL resize + LUT) == ban cu, tung bit, fp 5/6/7')
for m in ('cv2_linear', 'cv2_area'):
    q = df.preprocess_fast(bgr, df.make_lut(6), m)
    d = np.abs(q.astype(int) - old_pre(bgr, 6).astype(int))
    print(f'pre {m}: lech tuyet doi trung binh {d.mean():.3f}, lon nhat {d.max()} (doi pixel, khong bit-exact)')

lg = (rng.standard_normal((40, 80, 4)) * 3).astype(np.float32)
full = old_post(lg)
ai = df.pred_band(lg)
sub = full[ai.row0:]
assert ai.pred.shape == sub.shape, (ai.pred.shape, sub.shape)
assert np.array_equal(ai.pred, sub), (ai.pred != sub).sum()
print(f'pred_band == hang {ai.row0}..319 cua postprocess day du ({ai.pred.shape[0]} hang)')

def bench(f, n=20):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e3
lut = df.make_lut(6)
print(f'PC: pre cu {bench(lambda: old_pre(bgr, 6)):.1f} ms | pre LUT+PIL {bench(lambda: df.preprocess_fast(bgr, lut, "pil")):.1f} ms '
      f'| LUT+cv2_linear {bench(lambda: df.preprocess_fast(bgr, lut, "cv2_linear")):.1f} ms')
print(f'PC: post cu {bench(lambda: old_post(lg)):.2f} ms | pred_band {bench(lambda: df.pred_band(lg)):.2f} ms  (PC, khong phai A53)')
print('TAT CA DAT')
