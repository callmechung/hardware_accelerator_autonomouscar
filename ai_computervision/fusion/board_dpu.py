"""board_dpu.py - FSNet B2 on the DPU for every image of list.txt (KV260, PYNQ). Run AFTER batch_board.run_pl.

Same as batch_board.run_dpu (TV2), plus two things:
  1. The DPU files are searched in this order: ./dpu/, ../board/ (TV2's L9 folder), and for dpu.bit/.hwh/.xclbin the pynq_dpu package folder.
  2. check_fast=True also runs the fast path of dpu_fast.py on the SAME frame (LUT preprocessing + band-only postprocessing), times it,
     and checks on the board that it gives the same int8 input and the same mask rows as the standard path.

Writes results/batch_dpu.npz (same keys as batch_board.run_dpu, so TV2's analyze_batch.py still reads it, plus *_fast keys)
and results/dpu_pred/NNNNN.png (320x640, classes 0..3, NNNNN = index in list.txt).

Notebook:
    import board_dpu as bd
    bd.run_dpu(n=408)
"""
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
RES = BASE / 'results'
sys.path.insert(0, str(BASE))
import batch_board as bb  # noqa: E402  (names, read_img, power_w, idle_power)

DPU_FILES = ('dpu.bit', 'dpu.hwh', 'dpu.xclbin', 'fsnet_b2.xmodel')


def find_dpu_files():
    """Return {name: Path}. dpu.bit, dpu.hwh, dpu.xclbin must sit in the same folder."""
    cands = [BASE / 'dpu', BASE.parent / 'board']
    try:
        import pynq_dpu
        cands.append(Path(pynq_dpu.__file__).resolve().parent)
    except ImportError:
        pass
    found = {}
    for d in cands:                                   # take the overlay triple from one folder only
        if all((d / n).exists() for n in DPU_FILES[:3]):
            found.update({n: d / n for n in DPU_FILES[:3]})
            break
    for d in cands:
        if (d / DPU_FILES[3]).exists():
            found[DPU_FILES[3]] = d / DPU_FILES[3]
            break
    miss = [n for n in DPU_FILES if n not in found]
    if miss:
        raise FileNotFoundError(f'missing {miss}; looked in {[str(c) for c in cands]}. '
                                'Put dpu.bit, dpu.hwh, dpu.xclbin and fsnet_b2.xmodel in ./dpu/')
    for n, p in found.items():
        print(f'  {n:16s} {p}')
    return found


def run_dpu(n=None, check_fast=True):
    from pynq import Clocks
    from dpu_fsnet_board import DpuFsnet, preprocess_frame, postprocess
    import dpu_fast as df
    RES.mkdir(exist_ok=True)
    pred_dir = RES / 'dpu_pred'
    pred_dir.mkdir(exist_ok=True)
    lst = bb.names(n if n else len([s for s in (BASE / 'list.txt').read_text().splitlines() if s.strip()]))
    f = find_dpu_files()
    net = DpuFsnet(str(f['fsnet_b2.xmodel']), bitfile=str(f['dpu.bit']))
    m = re.search(r'PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ" VALUE="([0-9.]+)"', f['dpu.hwh'].read_text())
    if m:
        Clocks.fclk0_mhz = float(m.group(1))
    clk = float(Clocks.fclk0_mhz)
    print(f'DPU overlay loaded, PL0 {clk:.3f} MHz, input fix_point {net.in_fp}, output fix_point {net.out_fp}')
    lut = df.make_lut(net.in_fp)
    p_idle = bb.idle_power()
    N = len(lst)
    T = {k: np.zeros(N) for k in ('decode', 'pre', 'dpu', 'post', 'pre_fast', 'dpu_fast', 'post_band')}
    q_equal = np.zeros(N, bool)
    band_equal = np.zeros(N, bool)
    pw = []
    t_all = time.perf_counter()
    for i, name in enumerate(lst):
        t0 = time.perf_counter(); bgr = bb.read_img(name)
        t1 = time.perf_counter(); x = preprocess_frame(bgr)
        t2 = time.perf_counter(); lg, t_dpu = net.run(x)
        t3 = time.perf_counter(); pred = postprocess(lg)
        t4 = time.perf_counter()
        cv2.imwrite(str(pred_dir / f'{i:05d}.png'), pred)
        T['decode'][i], T['pre'][i], T['dpu'][i], T['post'][i] = t1 - t0, t2 - t1, t_dpu, t4 - t3
        if check_fast:
            t5 = time.perf_counter(); q = df.preprocess_fast(bgr, lut)
            t6 = time.perf_counter(); lg2, t_dpu2 = df.run_q(net, q)
            t7 = time.perf_counter(); band = df.pred_band(lg2)
            t8 = time.perf_counter()
            T['pre_fast'][i], T['dpu_fast'][i], T['post_band'][i] = t6 - t5, t_dpu2, t8 - t7
            q_old = np.clip(np.round(x * (2.0 ** net.in_fp)), -128, 127).astype(np.int8)
            q_equal[i] = np.array_equal(q, q_old)
            band_equal[i] = np.array_equal(band.pred, pred[band.row0:])
        if i % bb.POWER_EVERY == 0:
            pw.append(bb.power_w())
        if (i + 1) % 50 == 0 or i + 1 == N:
            msg = f'  {i + 1}/{N}  DPU median {np.median(T["dpu"][:i + 1]) * 1e3:.2f} ms, pre {np.median(T["pre"][:i + 1]) * 1e3:.1f} ms'
            if check_fast:
                msg += f', pre_fast {np.median(T["pre_fast"][:i + 1]) * 1e3:.1f} ms'
            print(msg, flush=True)
    dt_all = time.perf_counter() - t_all
    np.savez_compressed(RES / 'batch_dpu.npz', names=np.array(lst), power_run=np.array(pw), power_idle=p_idle,
                        clk_mhz=clk, wall_s=dt_all, in_fp=net.in_fp, out_fp=net.out_fp, check_fast=check_fast,
                        q_equal=q_equal, band_equal=band_equal, **{f't_{k}': v for k, v in T.items()})
    print(f'{N} images in {dt_all:.1f} s; DPU median {np.median(T["dpu"]) * 1e3:.2f} ms; '
          f'pre {np.median(T["pre"]) * 1e3:.1f} ms, post {np.median(T["post"]) * 1e3:.1f} ms; '
          f'power idle {np.nanmean(p_idle):.3f} W, run {np.nanmean(pw) if pw else float("nan"):.3f} W')
    if check_fast:
        print(f'fast path: pre {np.median(T["pre_fast"]) * 1e3:.1f} ms, post_band {np.median(T["post_band"]) * 1e3:.2f} ms; '
              f'int8 input identical {int(q_equal.sum())}/{N}, band mask identical {int(band_equal.sum())}/{N}')
    return RES / 'batch_dpu.npz'
