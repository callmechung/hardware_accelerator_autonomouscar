"""batch_board.py - run N images through the lane-detection PL chain (+ 6C on the PS), then FSNet on the DPU.

Runs on the KV260 (PYNQ 3.0.1). Folder layout (made by tools/batch/make_batch.py, unzipped on the board):
    board_batch/
        batch_board.py, lane_post.py, list.txt, images/*.jpg, overlays/hough_loopback.{bit,hwh}
DPU files are taken from ../board/ (dpu.bit/.hwh/.xclbin, fsnet_b2.xmodel, dpu_fsnet_board.py), as in L9.

Notebook (inside board_batch/):
    import batch_board as bb
    bb.run_pl(n=1000)          # PL + 6C; writes results/batch_pl.npz
    bb.run_dpu(n=1000)         # DPU; writes results/batch_dpu.npz + results/dpu_pred/*.png  (run LAST: after it,
                               #   loading another overlay fails with EBUSY until the kernel is restarted)
    bb.zip_results()           # results_batch.zip to download

Nothing is compared on the board: bit-exactness, statistics and mIoU are computed on the PC (tools/batch/analyze_batch.py).
"""
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
OVL, RES = BASE / 'overlays', BASE / 'results'
DPU_DIR = BASE.parent / 'board'
W, H = 1280, 720
CFG_LANE = (380, 699, 70, 110)                 # Y_TOP, Y_BOT, SKIP_LO, SKIP_HI (same as board_prep --lane-all)
REG = dict(CTRL=0x00, STATUS=0x04, FRAME_ID=0x08, N_VALID=0x0C, Y_TOP=0x10, Y_BOT=0x14, SKIP_LO=0x18,
           SKIP_HI=0x1C, PEAK=0x40)
PL0_MHZ = 250
POWER_EVERY = 5                                # read the INA260 every N frames (inline: a thread starves)


def names(n):
    lst = [s.strip() for s in (BASE / 'list.txt').read_text().splitlines() if s.strip()]
    if n > len(lst):
        raise ValueError(f'list.txt has {len(lst)} images, asked {n}')
    return lst[:n]


def find_ina260():
    for d in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        try:
            if 'ina260' in (d / 'name').read_text():
                return d
        except OSError:
            pass
    return None


INA = find_ina260()


def power_w():
    if INA is None:
        return float('nan')
    return int((INA / 'power1_input').read_text()) / 1e6


def idle_power(seconds=5.0):
    s, t_end = [], time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        s.append(power_w()); time.sleep(0.05)
    return np.array(s, float)


def fix_hwh(name):
    p = OVL / f'{name}.hwh'
    s = p.read_text()
    m = re.search(r'<MODULE [^>]*INSTANCE="axis_broadcaster_0"', s)
    if m is None:
        return
    i, j = m.start(), s.index('</MODULE>', m.start())
    blk = s[i:j].replace('<PORTMAP LOGICAL="TUSER" PHYSICAL="m_axis_tuser"/>', '')
    if blk != s[i:j]:
        p.write_text(s[:i] + blk + s[j:])


def pack_bgr(bgr, buf):
    v = np.asarray(buf).view(np.uint8).reshape(H, W, 4)          # {pad = 0, R, B, G}, same as board_prep.py
    v[..., 0] = bgr[..., 1]
    v[..., 1] = bgr[..., 0]
    v[..., 2] = bgr[..., 2]
    v[..., 3] = 0


def read_img(name):
    bgr = cv2.imread(str(BASE / 'images' / name))
    if bgr is None:
        raise FileNotFoundError(name)
    if bgr.shape[:2] != (H, W):
        bgr = cv2.resize(bgr, (W, H))
    return bgr


def run_pl(n=1000):
    """Load hough_loopback once (= reset), stream n images in list order, read 16 peaks, run 6C on the PS."""
    from pynq import Overlay, allocate, Clocks
    sys.path.insert(0, str(BASE))
    from lane_post import LaneConfig, detect_ego_lane
    RES.mkdir(exist_ok=True)
    lst = names(n)
    fix_hwh('hough_loopback')
    ol = Overlay(str(OVL / 'hough_loopback.bit'))
    Clocks.fclk0_mhz = PL0_MHZ
    clk = float(Clocks.fclk0_mhz)
    print(f'hough_loopback loaded, PL0 {clk:.3f} MHz')
    hough, dma = ol.hough_wrapper_0, ol.axi_dma_0
    hough.write(REG['CTRL'], 0)
    for r, v in zip(('Y_TOP', 'Y_BOT', 'SKIP_LO', 'SKIP_HI'), CFG_LANE):
        hough.write(REG[r], v)                     # latched at each SOF, kept for the whole batch
    cfg = LaneConfig(W=W, H=H)
    inp = allocate(shape=(H, W), dtype=np.uint32)
    out = allocate(shape=(H, W), dtype=np.uint8)
    p_idle = idle_power()
    N = len(lst)
    peaks = np.zeros((N, 16), np.uint32)
    n_valid = np.zeros(N, np.uint32)
    frame_id = np.zeros(N, np.uint32)
    edges = np.zeros(N, np.int64)
    T = {k: np.zeros(N) for k in ('decode', 'pack', 'pl', 'post')}
    status = np.zeros(N, np.int8)                 # 0 lost, 1 left_only, 2 right_only, 3 both
    lane = np.full((N, 6), np.nan)                # offset_px, width_bot, heading_deg, confidence, vp_x, vp_y
    code = {'lost': 0, 'left_only': 1, 'right_only': 2, 'both': 3}
    pw = []
    t_all = time.perf_counter()
    for i, name in enumerate(lst):
        t0 = time.perf_counter(); bgr = read_img(name)
        t1 = time.perf_counter(); pack_bgr(bgr, inp)
        t2 = time.perf_counter()
        dma.recvchannel.transfer(out)
        dma.sendchannel.transfer(inp)
        dma.sendchannel.wait(); dma.recvchannel.wait()
        while not (hough.read(REG['STATUS']) & 1):
            if time.perf_counter() - t2 > 2.0:
                raise TimeoutError(f'image {i} {name}: DONE not set, STATUS={hough.read(REG["STATUS"]):#x}')
        frame_id[i] = hough.read(REG['FRAME_ID'])
        n_valid[i] = hough.read(REG['N_VALID'])
        pk = [hough.read(REG['PEAK'] + 4 * j) for j in range(16)]
        hough.write(REG['STATUS'], 1)
        t3 = time.perf_counter()
        res = detect_ego_lane(pk, cfg)
        t4 = time.perf_counter()
        out.invalidate()
        edges[i] = int(np.count_nonzero(out))
        peaks[i] = pk
        status[i] = code[res['status']]
        if res['offset_px'] is not None:
            vp = res['vp'] or (np.nan, np.nan)
            lane[i] = (res['offset_px'], res['lane_width_bot'], res['heading_deg'], res['confidence'], vp[0], vp[1])
        for k, dt in zip(T, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            T[k][i] = dt
        if i % POWER_EVERY == 0:
            pw.append(power_w())
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{N}  PL median {np.median(T["pl"][:i + 1]) * 1e3:.2f} ms')
    dt_all = time.perf_counter() - t_all
    st = hough.read(REG['STATUS'])
    inp.freebuffer(); out.freebuffer()
    np.savez_compressed(RES / 'batch_pl.npz', names=np.array(lst), peaks=peaks, n_valid=n_valid, frame_id=frame_id,
                        edges=edges, status=status, lane=lane, power_run=np.array(pw), power_idle=p_idle,
                        clk_mhz=clk, overrun=(st >> 1) & 1, wall_s=dt_all, cfg=np.array(CFG_LANE),
                        **{f't_{k}': v for k, v in T.items()})
    print(f'{N} images in {dt_all:.1f} s ({N / dt_all:.1f} img/s incl. jpeg decode); OVERRUN {(st >> 1) & 1}; '
          f'FRAME_ID last {frame_id[-1]} (expect {N})')
    print(f'PL (DMA start -> DONE) median {np.median(T["pl"]) * 1e3:.2f} ms; 6C median {np.median(T["post"]) * 1e3:.2f} ms; '
          f'power idle {np.nanmean(p_idle):.3f} W, run {np.nanmean(pw):.3f} W ({len(pw)} samples)')
    print('6C status:', {k: int((status == v).sum()) for k, v in code.items()})


def run_dpu(n=1000):
    """FSNet B2 on the DPU for the same n images. Run after run_pl (loading the DPU replaces the PL)."""
    from pynq import Clocks
    sys.path.insert(0, str(DPU_DIR))
    from dpu_fsnet_board import DpuFsnet, preprocess_frame, postprocess
    RES.mkdir(exist_ok=True)
    pred_dir = RES / 'dpu_pred'
    pred_dir.mkdir(exist_ok=True)
    lst = names(n)
    net = DpuFsnet(str(DPU_DIR / 'fsnet_b2.xmodel'), bitfile=str(DPU_DIR / 'dpu.bit'))
    hwh = (DPU_DIR / 'dpu.hwh').read_text()
    m = re.search(r'PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ" VALUE="([0-9.]+)"', hwh)
    if m:
        Clocks.fclk0_mhz = float(m.group(1))
    clk = float(Clocks.fclk0_mhz)
    print(f'DPU overlay loaded, PL0 {clk:.3f} MHz')
    p_idle = idle_power()
    N = len(lst)
    T = {k: np.zeros(N) for k in ('decode', 'pre', 'dpu', 'post')}
    pw = []
    t_all = time.perf_counter()
    for i, name in enumerate(lst):
        t0 = time.perf_counter(); bgr = read_img(name)
        t1 = time.perf_counter(); x = preprocess_frame(bgr)
        t2 = time.perf_counter(); lg, t_dpu = net.run(x)
        t3 = time.perf_counter(); pred = postprocess(lg)
        t4 = time.perf_counter()
        cv2.imwrite(str(pred_dir / f'{i:05d}.png'), pred)        # (320, 640) classes 0..3
        T['decode'][i], T['pre'][i], T['dpu'][i], T['post'][i] = t1 - t0, t2 - t1, t_dpu, t4 - t3
        if i % POWER_EVERY == 0:
            pw.append(power_w())
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{N}  DPU median {np.median(T["dpu"][:i + 1]) * 1e3:.2f} ms')
    dt_all = time.perf_counter() - t_all
    np.savez_compressed(RES / 'batch_dpu.npz', names=np.array(lst), power_run=np.array(pw), power_idle=p_idle,
                        clk_mhz=clk, wall_s=dt_all, **{f't_{k}': v for k, v in T.items()})
    print(f'{N} images in {dt_all:.1f} s ({N / dt_all:.1f} img/s incl. decode + png write); '
          f'DPU median {np.median(T["dpu"]) * 1e3:.2f} ms; power idle {np.nanmean(p_idle):.3f} W, '
          f'run {np.nanmean(pw):.3f} W ({len(pw)} samples)')


def zip_results():
    z = BASE / 'results_batch.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in sorted(RES.rglob('*')):
            if p.is_file():
                f.write(p, p.relative_to(BASE))
    print(z.name, z.stat().st_size // 1024, 'KB')
