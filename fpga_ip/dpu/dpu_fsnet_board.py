"""FSNet (B2) on the DPU-PYNQ 2.5 overlay of the KV260: baseline runner for notebook step L9.

The DPU is only the BASELINE (decision B1). Loading dpu.bit replaces whatever overlay was in the PL
(hough_loopback etc.), so run L9 after the PL steps, never in between.

Usage in the notebook (folder board/, next to fsnet_b2.xmodel):
    from dpu_fsnet_board import DpuFsnet, preprocess_frame, postprocess, overlay
    net = DpuFsnet('fsnet_b2.xmodel')            # prints input/output shape and fix_point
    x = preprocess_frame(bgr_1280x720)           # (320, 640, 3) float32, normalized
    logits, t = net.run(x)                       # (40, 80, 4) float32, t = seconds spent in the DPU call
    pred = postprocess(logits)                   # (320, 640) uint8 classes 0..3
    cv2.imwrite('x.png', overlay(bgr_1280x720, pred))

Checked only on the cloud with a fake runner (flow, shapes); NOT yet on the board. Before trusting the numbers,
compare the buffer dtype with the overlay's own sample notebook (pynq-dpu/dpu_resnet50.ipynb on the board).
"""
import time

import cv2
import numpy as np
from PIL import Image

MEAN = np.array([123.675, 116.28, 103.53], np.float32)     # config/preprocess_b.json (RGB order)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CROP = (0, 0, 1280, 600)                                     # left, top, right, bottom of the 1280x720 frame
OUT_WH = (640, 320)
COLORS = np.array([[0, 0, 0], [0, 140, 255], [0, 255, 0], [255, 128, 0]], np.uint8)   # BGR: not road, road not ours, ego, adjacent


def preprocess_frame(bgr):
    """BGR 1280x720 (crop + PIL bilinear resize, the training rule) or 640x320 (kept) -> normalized RGB (320, 640, 3) float32."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] == (720, 1280):
        l, t, r, b = CROP
        rgb = np.asarray(Image.fromarray(rgb[t:b, l:r]).resize(OUT_WH, Image.BILINEAR))
    elif rgb.shape[:2] != (OUT_WH[1], OUT_WH[0]):
        raise ValueError(f'frame {rgb.shape[1]}x{rgb.shape[0]}: expected 1280x720 or 640x320')
    return (np.asarray(rgb, np.float32) - MEAN) / STD


def run_list(net, files):
    """Run the DPU on image files (order = list.txt). Returns (N, 4, 40, 80) float32 logits (NCHW, like the pack) and DPU seconds."""
    lg, ts = [], []
    for f in files:
        out, dt = net.run(preprocess_frame(cv2.imread(str(f))))
        lg.append(out.transpose(2, 0, 1)); ts.append(dt)
    return np.stack(lg).astype(np.float32), ts


def agreement(lg, ref):
    """Pixel agreement at 320x640 between two (N, 4, 40, 80) logit sets (argmax after bilinear upsample)."""
    a = [postprocess(x.transpose(1, 2, 0)) == postprocess(y.transpose(1, 2, 0)) for x, y in zip(lg, ref)]
    return float(np.mean(a))


class DpuFsnet:
    def __init__(self, xmodel, bitfile='dpu.bit', in_dtype=np.int8):
        from pynq_dpu import DpuOverlay
        t0 = time.perf_counter()
        self.ol = DpuOverlay(bitfile)
        self.ol.load_model(xmodel)
        self.runner = self.ol.runner
        it, ot = self.runner.get_input_tensors()[0], self.runner.get_output_tensors()[0]
        self.in_shape, self.out_shape = tuple(it.dims), tuple(ot.dims)
        self.in_fp, self.out_fp = int(it.get_attr('fix_point')), int(ot.get_attr('fix_point'))
        self.inp = [np.empty(self.in_shape, dtype=in_dtype, order='C')]
        self.out = [np.empty(self.out_shape, dtype=in_dtype, order='C')]
        print(f'DPU overlay + model loaded in {time.perf_counter() - t0:.2f} s')
        print(f'  input  {it.name} {self.in_shape} fix_point {self.in_fp}')
        print(f'  output {ot.name} {self.out_shape} fix_point {self.out_fp}')

    def run(self, x):
        """x: (320, 640, 3) float32 normalized. Returns ((h, w, 4) float32 logits, seconds in execute_async + wait)."""
        q = np.clip(np.round(x * (2.0 ** self.in_fp)), -128, 127)
        self.inp[0][0] = q.astype(self.inp[0].dtype)
        t0 = time.perf_counter()
        job = self.runner.execute_async(self.inp, self.out)
        self.runner.wait(job)
        dt = time.perf_counter() - t0
        return self.out[0][0].astype(np.float32) * (2.0 ** -self.out_fp), dt


def postprocess(logits, wh=OUT_WH):
    """(h, w, 4) logits -> (320, 640) classes: bilinear (same as align_corners=False) then argmax."""
    up = cv2.resize(logits, wh, interpolation=cv2.INTER_LINEAR)
    return up.argmax(-1).astype(np.uint8)


def overlay(bgr, pred, alpha=0.45):
    """Draw the class map on the cropped and resized frame (640x320 view)."""
    l, t, r, b = CROP
    base = cv2.resize(bgr[t:b, l:r], OUT_WH, interpolation=cv2.INTER_LINEAR)
    color = COLORS[pred]
    mask = pred > 0
    out = base.copy()
    out[mask] = (base[mask] * (1 - alpha) + color[mask] * alpha).astype(np.uint8)
    return out
