#!/usr/bin/env python3
"""analyze_batch.py - statistics, bit-exact check and IoU / mIoU for a batch run on the KV260.

Usage (from D:\\autocar\\fpga_ip, after unzipping results_batch.zip into board_batch/):
  python tools/batch/analyze_batch.py                         # timing, power, 6C, DPU, 6C vs FSNet
  python tools/batch/analyze_batch.py --golden                # + bit-exact check of every image against golden (slow)
  python tools/batch/analyze_batch.py --gt D:/dataset/xxx_gt --gt-map 0:0,1:1,2:2,3:3    # + IoU / mIoU vs labels

Subsets: the first 100, 500, 1000 images of list.txt (nested).
Label masks (--gt): one PNG per image, same stem as the image, pixel = class id. 1280x720 masks are cropped to rows
0..599 and resized to 640x320 (nearest), the same crop and size as the FSNet input; 640x320 masks are used as they are.
--gt-map maps label ids to FSNet classes (0 not_road, 1 road_not_ours, 2 ego_lane, 3 adjacent_lane); unmapped ids
are ignored (255).
Writes board_batch/analysis/: summary.md, per_image.csv.
"""
import argparse
import csv
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # fpga_ip/
W, H = 1280, 720
CROP_ROWS = 600                                     # FSNet input: rows 0..599 of the frame -> 640x320
OUT_WH = (640, 320)
Y_BAND = 450                                        # compare ego lanes only for y >= 450 (6C polygon area)
CLASSES = ('not_road', 'road_not_ours', 'ego_lane', 'adjacent_lane')
SUBSETS = (100, 500, 1000)


def load_lane_post(path):
    spec = importlib.util.spec_from_file_location('lane_post', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stats(a):
    a = np.asarray(a, float) * 1e3
    return dict(mean=a.mean(), median=np.median(a), p95=np.percentile(a, 95), p99=np.percentile(a, 99), std=a.std())


# ---------------- golden (same rules as golden/board_prep.py, hold-T Otsu, SKIP_FRAMES = 2) ----------------
def _gold_init():
    sys.path.insert(0, str(ROOT / 'golden'))


def _front(path):
    from PIL import Image
    from gray_core_golden import COEFS, gray
    from sobel_golden import sobel_tdata
    from nms_golden import nms_tdata_from_sobel
    rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)
    if rgb.shape != (H, W, 3):
        rgb = cv2.resize(rgb, (W, H))
    r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
    y = gray(r, g, b, COEFS['709'])
    t_sobel = np.asarray(sobel_tdata(y), dtype=np.int64)
    nms = np.asarray(nms_tdata_from_sobel(t_sobel), dtype=np.int64)
    return t_sobel & 0x7FF, nms


def _otsu_job(path):
    import thresh_golden as tg
    l1, _ = _front(path)
    t, _ = tg.otsu_bin(tg.histogram(l1, shift=1, drop0=False), tie='first')
    return None if t is None else int(tg.bin_to_t(t, 1))


def _hough_job(args):
    path, t_used, cfg = args
    import thresh_golden as tg
    import hough_golden as hg
    _, nms = _front(path)
    lab = tg.double_threshold(nms, t_used, t_used >> 1)
    edge = hg.hysteresis_onepass(lab == tg.STRONG, lab == tg.WEAK)
    res = hg.hough(edge, y_cut=(cfg[0], cfg[1]), border='zero', win=5, theta_skip=(cfg[2], cfg[3]))
    pk = [0 if v <= 0 else ((int(v) & 0x7FF) << 18) | ((int(ad) & 0x3FF) << 8) | (int(th) & 0xFF) for v, th, ad in res['top']]
    return np.array(pk, np.uint32), int(res['n_valid']), int(edge.sum())


def golden(paths, cfg, workers):
    with ProcessPoolExecutor(workers, initializer=_gold_init) as ex:
        t_own = list(ex.map(_otsu_job, paths, chunksize=4))
        t_prev, t_used = 0, []                                   # T_INIT_NMS = 0, T_INIT_HYS = 150, SKIP 2, hold
        for k, t in enumerate(t_own):
            t_used.append(150 if k < 2 else t_prev)
            if t is not None:
                t_prev = t
        out = list(ex.map(_hough_job, [(p, t, cfg) for p, t in zip(paths, t_used)], chunksize=4))
    return out, t_used


# ---------------- masks ----------------
def to_view(mask_full):
    """(720, 1280) frame-space mask -> (320, 640) FSNet view (crop rows 0..599, nearest)."""
    return cv2.resize(mask_full[:CROP_ROWS], OUT_WH, interpolation=cv2.INTER_NEAREST)


def load_gt(gt_dir, stem, lut):
    for ext in ('.png', '.PNG'):
        p = Path(gt_dir) / f'{stem}{ext}'
        if p.exists():
            g = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if g.ndim == 3:
                g = g[..., 0]
            g = lut[g.astype(np.int64)]
            return to_view(g) if g.shape == (H, W) else g
    return None


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=str(ROOT / 'board_batch'))
    ap.add_argument('--golden', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--gt', default='')
    ap.add_argument('--gt-map', default='0:0,1:1,2:2,3:3')
    a = ap.parse_args()
    d = Path(a.dir)
    res, an = d / 'results', d / 'analysis'
    if not (res / 'batch_pl.npz').exists() and (d / 'results_batch' / 'batch_pl.npz').exists():
        res = d / 'results_batch'                    # zip unzipped into a folder named after the zip
    an.mkdir(exist_ok=True)
    lp = load_lane_post(d / 'lane_post.py')
    cfg6 = lp.LaneConfig(W=W, H=H)
    pl = dict(np.load(res / 'batch_pl.npz'))
    names = [str(s) for s in pl['names']]
    N = len(names)
    dpu = dict(np.load(res / 'batch_dpu.npz')) if (res / 'batch_dpu.npz').exists() else None
    subsets = [n for n in SUBSETS if n <= N] or [N]
    L = []

    def row(*c):
        L.append('| ' + ' | '.join(str(x) for x in c) + ' |')

    L.append(f'# Batch analysis ({N} images, `{d.name}`)\n')
    L.append(f"PL0 {float(pl['clk_mhz']):.3f} MHz on the board; OVERRUN {int(pl['overrun'])}; FRAME_ID last "
             f"{int(pl['frame_id'][-1])} (expect {N}); Hough cfg {tuple(int(x) for x in pl['cfg'])}.\n")

    # ---- timing ----
    L.append('## Timing per image (ms): mean / median / p95 / p99\n')
    row('Stage', *[f'N = {n}' for n in subsets]); row('---', *['---'] * len(subsets))
    stages = [('PL: decode jpg (A53)', pl['t_decode']), ('PL: pack BGR -> uint32 (A53)', pl['t_pack']),
              ('PL: DMA start -> Hough DONE', pl['t_pl']), ('6C on A53', pl['t_post']),
              ('PL chain total (pack + PL + 6C)', pl['t_pack'] + pl['t_pl'] + pl['t_post'])]
    if dpu is not None:
        stages += [('DPU: preprocess (A53)', dpu['t_pre']), ('DPU: run', dpu['t_dpu']), ('DPU: postprocess (A53)', dpu['t_post']),
                   ('DPU total (pre + run + post)', dpu['t_pre'] + dpu['t_dpu'] + dpu['t_post'])]
    for nm, arr in stages:
        cells = []
        for n in subsets:
            s = stats(arr[:n])
            cells.append(f"{s['mean']:.2f} / {s['median']:.2f} / {s['p95']:.2f} / {s['p99']:.2f}")
        row(nm, *cells)
    L.append('')
    L.append('## Power (SOM, INA260, W)\n')
    row('Run', 'idle (overlay loaded)', 'running', 'samples'); row('---', '---', '---', '---')
    row('PL + 6C', f"{np.nanmean(pl['power_idle']):.3f}", f"{np.nanmean(pl['power_run']):.3f}", len(pl['power_run']))
    if dpu is not None:
        row('DPU', f"{np.nanmean(dpu['power_idle']):.3f}", f"{np.nanmean(dpu['power_run']):.3f}", len(dpu['power_run']))
    L.append('')

    # ---- bit-exact ----
    per = [{'k': k, 'name': names[k], 'edges_board': int(pl['edges'][k]), 'n_valid': int(pl['n_valid'][k])} for k in range(N)]
    if a.golden:
        paths = [str(d / 'images' / nm) for nm in names]
        gold, t_used = golden(paths, tuple(int(x) for x in pl['cfg']), a.workers)
        ok = np.zeros(N, bool)
        for k, (gpk, gnv, ged) in enumerate(gold):
            ok[k] = (np.array_equal(gpk, pl['peaks'][k]) and gnv == int(pl['n_valid'][k]) and ged == int(pl['edges'][k]))
            per[k].update(golden_ok=int(ok[k]), t_used=t_used[k], edges_golden=ged)
        L.append('## Bit-exact vs golden (16 PEAK + N_VALID + edge count)\n')
        row('Subset', 'PASS'); row('---', '---')
        for n in subsets:
            row(f'N = {n}', f'{int(ok[:n].sum())}/{n}')
        bad = np.flatnonzero(~ok)[:10]
        if bad.size:
            L.append('\nFirst mismatches: ' + ', '.join(f'{k} ({names[k]})' for k in bad))
        L.append('')

    # ---- 6C ----
    codes = ('lost', 'left_only', 'right_only', 'both')
    st_pc = np.array([codes.index(lp.detect_ego_lane(pl['peaks'][k], cfg6)['status']) for k in range(N)])
    L.append('## 6C status (board)\n')
    row('Subset', *codes, 'PC re-run equal'); row('---', *['---'] * 5)
    for n in subsets:
        row(f'N = {n}', *[int((pl['status'][:n] == i).sum()) for i in range(4)], f'{int((st_pc[:n] == pl["status"][:n]).sum())}/{n}')
    L.append('')

    # ---- masks: 6C ego polygon, FSNet, labels ----
    band = np.zeros((OUT_WH[1], OUT_WH[0]), bool)
    band[round(Y_BAND * OUT_WH[1] / CROP_ROWS):] = True
    lut = np.full(256, 255, np.int64)
    for kv in a.gt_map.split(','):
        s, t = kv.split(':')
        lut[int(s)] = int(t)
    inter = np.zeros(4); union = np.zeros(4)
    for k in range(N):
        r6 = lp.detect_ego_lane(pl['peaks'][k], cfg6)
        m6 = to_view(lp.ego_lane_mask(r6, cfg6)).astype(bool)
        pred = cv2.imread(str(res / 'dpu_pred' / f'{k:05d}.png'), cv2.IMREAD_UNCHANGED) if dpu is not None and k < len(dpu['t_dpu']) else None
        if pred is not None:
            per[k]['iou_6c_vs_fsnet_band'] = iou(m6 & band, (pred == 2) & band) if r6['status'] == 'both' else float('nan')
        gt = load_gt(a.gt, Path(names[k]).stem, lut) if a.gt else None
        if gt is not None:
            valid = gt != 255
            per[k]['iou_6c_vs_gt_band'] = iou(m6 & band & valid, (gt == 2) & band) if r6['status'] == 'both' else float('nan')
            if pred is not None:
                for c in range(4):
                    pc, gc = (pred == c) & valid, gt == c
                    inter[c] += (pc & gc).sum(); union[c] += (pc | gc).sum()
                    per[k][f'iou_fsnet_{CLASSES[c]}'] = iou(pc, gc)
                per[k]['iou_fsnet_vs_gt_ego_band'] = iou((pred == 2) & band & valid, (gt == 2) & band)
    if dpu is not None:
        v = np.array([p.get('iou_6c_vs_fsnet_band', np.nan) for p in per])
        L.append(f'## 6C ego lane vs FSNet ego lane (agreement, y >= {Y_BAND}; only images where 6C = both)\n')
        row('Subset', 'images', 'mean IoU', 'median IoU'); row('---', '---', '---', '---')
        for n in subsets:
            x = v[:n][~np.isnan(v[:n])]
            row(f'N = {n}', x.size, f'{x.mean():.3f}' if x.size else '-', f'{np.median(x):.3f}' if x.size else '-')
        L.append('')
    if a.gt:
        have = [p for p in per if 'iou_6c_vs_gt_band' in p]
        L.append(f'## Against labels (`{a.gt}`, {len(have)} images with a label)\n')
        if union.sum():
            L.append('FSNet on the DPU, dataset IoU (sum of intersections / sum of unions) at 640x320:\n')
            row(*CLASSES, 'mIoU'); row(*['---'] * 5)
            ious = inter / np.maximum(union, 1)
            row(*[f'{x:.4f}' for x in ious], f'{ious.mean():.4f}')
            L.append('')
        for key, title in (('iou_6c_vs_gt_band', f'6C ego lane vs label ego lane (y >= {Y_BAND}, 6C = both)'),
                           ('iou_fsnet_vs_gt_ego_band', f'FSNet ego lane vs label ego lane (y >= {Y_BAND})')):
            x = np.array([p[key] for p in per if key in p], float)
            x = x[~np.isnan(x)]
            if x.size:
                L.append(f'- {title}: {x.size} images, mean {x.mean():.3f}, median {np.median(x):.3f}')
        L.append('')
    (an / 'summary.md').write_text('\n'.join(L) + '\n', newline='\n')
    keys = sorted({k for p in per for k in p}, key=lambda s: (s not in ('k', 'name'), s))
    with open(an / 'per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(per)
    print('\n'.join(L))
    print(f'-> {an / "summary.md"}, {an / "per_image.csv"}')


if __name__ == '__main__':
    main()
