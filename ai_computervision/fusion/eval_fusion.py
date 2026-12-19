#!/usr/bin/env python3
"""eval_fusion.py - late fusion (Hough/6C of TV2 + FSNet B2) and evaluation against labels, on one batch run.

Runs on the board (after batch_board.run_pl and board_dpu.run_dpu) or on a PC (after unzipping the results). Needs numpy, opencv;
matplotlib only for the figures (skipped if missing).

Inputs (folder --pack, default: the folder of this file):
  list.txt, images/{id}.jpg (1280x720), gt/{id}.png (640x320), gt_hd/{id}.png (1280x720)   <- export_labeled_test.py
  results/batch_pl.npz (batch_board.run_pl), results/batch_dpu.npz + results/dpu_pred/NNNNN.png (board_dpu.run_dpu)
Outputs (--out, default <pack>/report):
  summary.md, metrics.json, per_image.csv, tables/*.csv, figures/*.png, panels/*.jpg, panels/contact_sheet.jpg

Methods compared on the same frames:
  hough     classical chain of TV2: PL gray/Sobel/NMS/Otsu/hysteresis/Hough, then 6C (lane_post.detect_ego_lane) on the A53
  ai_lines  FSNet ego-lane boundaries fitted to two straight lines (fuse_frame with no Hough peak)
  fused     late fusion (fuse_lane.fuse_frame): keep Hough lines that match the FSNet boundary, else another Hough cluster, else the FSNet line
  fsnet     the FSNet mask itself (4-class mIoU; ego IoU only in rows the network sees)

Metric definitions (fixed before running):
  4-class IoU / mIoU: confusion matrix summed over all pixels of the subset at 640x320 (label 255 ignored), IoU_c = TP / (TP + FP + FN).
  Ego-lane IoU in frame coordinates against gt_hd == 2, label 255 ignored, two row bands:
     A = rows 450..599 (seen by both Hough and FSNet), B = rows 450..719 (B includes the rows under the FSNet crop).
     Frame set = frames whose label has ego-lane pixels in the band; a method with no lane polygon scores 0 there ("strict").
     The lane polygon of hough / ai_lines / fused is lane_post.ego_lane_mask (only when both sides exist, as in TV2's code).
  Lane-centre error at rows y = 560 and y = 700: |centre(method) - centre(label)| in frame pixels; label centre = middle of the
     ego-lane pixels on that row (>= 20 px). Centre of a line method = lane_post's own centre line (also for left_only / right_only).
     A frame whose label has a centre but the method has none counts as a miss; frac_err>50/100 counts misses as errors.
  Day / dark: mean gray of the image < 80 = dark (same rule as make_batch.py --day).
  Tuning of tol_px: chosen on the even-index frames (tune split), reported on the odd-index frames (report split).

Usage:  python eval_fusion.py [--pack .] [--n 0] [--tol 40] [--panels 32] [--panels-all]
"""
import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fuse_lane as fl  # noqa: E402  (must come before lane_post: it adds the folder of lane_post.py)
import lane_post as lp  # noqa: E402

W, H = 1280, 720
VIEW_W, VIEW_H = 640, 320
CROP = 600
CLASSES = ('not_road', 'road_not_ours', 'ego_lane', 'adjacent_lane')
BANDS = {'A': (450, 599), 'B': (450, 719)}
Y_CENTER = (560, 700)
MIN_GT_ROW_PX = 20
DARK_GRAY = 80
LINE_METHODS = ('hough', 'ai_lines', 'fused')
ZERO_PEAKS = np.zeros(16, np.uint32)
COLORS = np.array([[60, 60, 60], [0, 140, 255], [0, 220, 0], [255, 128, 0]], np.uint8)   # BGR per class


# ---------------------------------------------------------------- geometry
def line_x(ln, y, lc):
    return ln['x_top'] + (y - lc.y_top) * (ln['x_bot'] - ln['x_top']) / (lc.y_bot - lc.y_top)


def center_at(res, y, lc):
    """Lane-centre x at frame row y from lane_post's own centre line; None if lost."""
    if res is None or res['status'] == 'lost':
        return None
    L, R = res['left'], res['right']
    if L is not None and R is not None:
        return 0.5 * (line_x(L, y, lc) + line_x(R, y, lc))
    w = res['lane_width_bot']
    ln, s = (L, 1.0) if L is not None else (R, -1.0)
    c_bot, c_top = ln['x_bot'] + s * 0.5 * w, ln['x_top'] + s * 0.5 * w * 0.35
    return c_top + (y - lc.y_top) * (c_bot - c_top) / (lc.y_bot - lc.y_top)


def row_center(row_mask, min_px):
    xs = np.flatnonzero(row_mask)
    return None if xs.size < min_px else 0.5 * (xs[0] + xs[-1] + 1)


def band_counts(pred_mask, gt_ego, valid, y0, y1):
    """(intersection, union, gt_pixels) of a frame-space mask against the label in rows y0..y1."""
    p = pred_mask[y0:y1 + 1] & valid[y0:y1 + 1]
    g = gt_ego[y0:y1 + 1]
    return int((p & g).sum()), int((p | g).sum()), int(g.sum())


def iou_from_conf(c):
    c = np.asarray(c, float).reshape(4, 4)
    iou = [c[k, k] / max(c[k].sum() + c[:, k].sum() - c[k, k], 1) for k in range(4)]
    tp_road = c[1:, 1:].sum()
    road = tp_road / max(tp_road + c[0, 1:].sum() + c[1:, 0].sum(), 1)
    acc = np.trace(c) / max(c.sum(), 1)
    return [float(v) for v in iou], float(np.mean(iou)), float(road), float(acc)


# ---------------------------------------------------------------- drawing
def label_tile(img, title, lines=()):
    """640x360 image with a title bar on top and the caption lines in a strip BELOW the image (nothing drawn over the road)."""
    t = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (640, 26), (0, 0, 0), -1)
    cv2.putText(t, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cap = np.zeros((44, 640, 3), np.uint8)
    for i, line in enumerate(list(lines)[:2]):
        cv2.putText(cap, line, (8, 17 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([t, cap])


def class_overlay(bgr, cls_frame, alpha=0.45, seen_rows=None):
    out = bgr.copy()
    m = cls_frame < 4
    col = COLORS[np.where(m, cls_frame, 0)]
    out[m] = (bgr[m] * (1 - alpha) + col[m] * alpha).astype(np.uint8)
    if seen_rows is not None:
        out[seen_rows:] = (out[seen_rows:] * 0.35).astype(np.uint8)
        cv2.putText(out, 'rows 600-719: not seen by FSNet', (20, seen_rows + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


def fmt(v, d=3):
    return '-' if v is None or (isinstance(v, float) and not math.isfinite(v)) else f'{v:.{d}f}'


def make_panel(bgr, base, fused, pred, gt_hd, row, lc, fcfg):
    t1 = label_tile(lp.draw_ego_lane(bgr, base, lc, show_raw=True), 'Hough + 6C (classical, TV2)',
                    [f"status {base['status']} | IoU_B {fmt(row['iouB_hough'])} | c-err@700 {fmt(row['cerr700_hough'], 0)} px"])
    if pred is not None:
        pf = np.full((H, W), 255, np.uint8)
        pf[:CROP] = cv2.resize(pred, (W, CROP), interpolation=cv2.INTER_NEAREST)
        img2 = class_overlay(bgr, pf, seen_rows=CROP)
    else:
        img2 = bgr.copy()
    t2 = label_tile(img2, 'FSNet B2 on DPU (green ego, orange road, blue adjacent)',
                    [f"IoU_A ego {fmt(row['iouA_fsnet'])} | frame mIoU {fmt(row['miou_frame'])}"])
    img3 = lp.draw_ego_lane(bgr, fused, lc, show_raw=False)
    if pred is not None:
        band = fl.ai_band(fl.AIMask(pred), fcfg)
        for y, xl, xr in zip(band['ys'], band['left'], band['right']):
            for x in (xl, xr):
                if np.isfinite(x):
                    cv2.circle(img3, (int(round(x)), int(round(y))), 7, (255, 0, 255), -1)
    t3 = label_tile(img3, f"Fused (L: {fused.get('src_left')}, R: {fused.get('src_right')})",
                    [f"{base['status']} -> {fused['status']} | IoU_B {fmt(row['iouB_fused'])} | c-err@700 {fmt(row['cerr700_fused'], 0)} px",
                     'magenta dots: FSNet ego boundary used for checking'])
    img4 = class_overlay(bgr, gt_hd)
    for y in Y_CENTER:
        c = row_center(gt_hd[y] == 2, MIN_GT_ROW_PX)
        if c is not None:
            cv2.drawMarker(img4, (int(round(c)), y), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 30, 4)
    t4 = label_tile(img4, 'Label (BDD100K), yellow x = label lane centre at y 560 / 700')
    top = np.hstack([t1, t2]); bot = np.hstack([t3, t4])
    head = np.zeros((30, 1280, 3), np.uint8)
    cv2.putText(head, f"#{row['k']}  {row['name']}  ({'dark' if row['dark'] else 'day'}, gray {row['gray']:.0f})", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, top, bot])


# ---------------------------------------------------------------- statistics helpers
def summ(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not x.size:
        return dict(n=0, mean=None, median=None, p90=None)
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)))


def center_stats(rows, y, method, idx):
    """Centre error over frames whose label has a centre; misses = frames where the method has none."""
    key = f'cerr{y}_{method}'
    have = [r for r in (rows[i] for i in idx) if r[f'gtc{y}'] is not None]
    if not have:
        return None
    err = [r[key] for r in have]
    got = [e for e in err if e is not None]
    n = len(have)
    s = summ(got)
    return dict(frames=n, with_centre=len(got), miss_rate=1 - len(got) / n, mean_px=s['mean'], median_px=s['median'],
                p90_px=s['p90'], frac_err_gt50=float(sum(1 for e in err if e is None or e > 50) / n),
                frac_err_gt100=float(sum(1 for e in err if e is None or e > 100) / n))


def ego_stats(rows, inter, union, method, band, idx):
    sel = [i for i in idx if rows[i][f'gtpx{band}'] > 0]
    v = [rows[i][f'iou{band}_{method}'] for i in sel]
    v = [x for x in v if x is not None]
    if not v:
        return None
    I, U = inter[(method, band)][idx].sum(), union[(method, band)][idx].sum()
    cov = float(np.mean([rows[i][f'poly_{method}'] for i in sel])) if method != 'fsnet' else 1.0
    return dict(frames=len(v), mean=float(np.mean(v)), median=float(np.median(v)), pooled=float(I / max(U, 1)),
                frac_ge_0_5=float(np.mean([x >= 0.5 for x in v])), polygon_rate=cov)


def nmean(a):
    a = np.asarray(a, float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else float('nan')


def stage_stats(a):
    a = np.asarray(a, float) * 1e3
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a, 95)))


def md_table(L, header, body):
    L.append('| ' + ' | '.join(header) + ' |')
    L.append('|' + '---|' * len(header))
    for r in body:
        L.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    L.append('')


def write_csv(path, header, body):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pack', default=str(HERE))
    ap.add_argument('--out', default='')
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--tol', type=float, default=None, help='tol_px of the main "fused" run (default FuseConfig: 40)')
    ap.add_argument('--tols', default='20,30,40,50,60,80')
    ap.add_argument('--panels', type=int, default=32)
    ap.add_argument('--panels-all', action='store_true')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args(argv)
    P = Path(a.pack)
    res_dir = P / 'results'
    out = Path(a.out) if a.out else P / 'report'
    for sub in ('tables', 'figures', 'panels'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    pl = dict(np.load(res_dir / 'batch_pl.npz'))
    names = [str(s) for s in pl['names']]
    dpu = dict(np.load(res_dir / 'batch_dpu.npz')) if (res_dir / 'batch_dpu.npz').exists() else None
    if dpu is not None:
        dn = [str(s) for s in dpu['names']]
        if dn != names[:len(dn)]:
            sys.exit('results/batch_dpu.npz and batch_pl.npz were run on different image lists: rerun both with the same list.txt')
    N = min(len(names), len(dpu['names']) if dpu is not None else len(names))
    if a.n:
        N = min(N, a.n)
    lc = lp.LaneConfig()
    fcfg = fl.FuseConfig()
    if a.tol is not None:
        fcfg.tol_px = a.tol
    tols = [float(t) for t in a.tols.split(',')]
    tcfgs = []
    for t in tols:
        c = fl.FuseConfig(); c.tol_px = t; tcfgs.append(c)

    rows, conf = [], np.zeros((N, 16), np.int64)
    inter = {(m, b): np.zeros(N, np.int64) for m in LINE_METHODS + ('fsnet',) for b in BANDS}
    union = {(m, b): np.zeros(N, np.int64) for m in LINE_METHODS + ('fsnet',) for b in BANDS}
    tune_iou = np.full((N, len(tols)), np.nan)
    tune_cerr = np.full((N, len(tols)), np.nan)
    t_lp, t_fu = np.zeros(N), np.zeros(N)
    results = {}
    trans = np.zeros((4, 4), int)
    codes = ('both', 'left_only', 'right_only', 'lost')
    t_start = time.perf_counter()
    for k in range(N):
        name, stem = names[k], Path(names[k]).stem
        bgr = cv2.imread(str(P / 'images' / name))
        gray = cv2.imread(str(P / 'images' / name), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        gt = cv2.imread(str(P / 'gt' / f'{stem}.png'), cv2.IMREAD_UNCHANGED)
        gt_hd = cv2.imread(str(P / 'gt_hd' / f'{stem}.png'), cv2.IMREAD_UNCHANGED)
        if bgr is None or gt is None or gt_hd is None:
            sys.exit(f'missing image or label for {name} (images/, gt/, gt_hd/)')
        pf = res_dir / 'dpu_pred' / f'{k:05d}.png'
        pred = cv2.imread(str(pf), cv2.IMREAD_UNCHANGED) if pf.exists() else None
        ai = fl.AIMask(pred) if pred is not None else None
        peaks = pl['peaks'][k]

        t0 = time.perf_counter(); base = lp.detect_ego_lane(peaks, lc)
        t1 = time.perf_counter(); fused = fl.fuse_frame(peaks, ai, fcfg, lc, base=base)
        t2 = time.perf_counter()
        t_lp[k], t_fu[k] = t1 - t0, t2 - t1
        ai_only = fl.fuse_frame(ZERO_PEAKS, ai, fcfg, lc) if ai is not None else None
        R = {'hough': base, 'fused': fused, 'ai_lines': ai_only}
        trans[codes.index(base['status']), codes.index(fused['status'])] += 1

        valid = gt_hd < 4
        gt_ego = gt_hd == 2
        row = dict(k=k, name=name, gray=float(gray.mean()), dark=int(gray.mean() < DARK_GRAY),
                   status_hough=base['status'], status_ai=ai_only['status'] if ai_only else 'no_mask', status_fused=fused['status'],
                   src_left=fused.get('src_left'), src_right=fused.get('src_right'), changed=int(fused.get('changed', False)),
                   obstacle=int(fused.get('obstacle_in_lane', False)), ai_ok=int(fused.get('ai_ok', False)),
                   t_lane_post_ms=t_lp[k] * 1e3, t_fuse_ms=t_fu[k] * 1e3)
        masks = {m: (lp.ego_lane_mask(r, lc).astype(bool) if r is not None else np.zeros((H, W), bool)) for m, r in R.items()}
        fs_frame = np.zeros((H, W), bool)
        if pred is not None:
            fs_frame[:CROP] = cv2.resize(pred, (W, CROP), interpolation=cv2.INTER_NEAREST) == 2
        masks['fsnet'] = fs_frame
        for b, (y0, y1) in BANDS.items():
            for m in LINE_METHODS + ('fsnet',):
                if m == 'fsnet' and b == 'B':
                    continue
                i_, u_, g_ = band_counts(masks[m], gt_ego, valid, y0, y1)
                inter[(m, b)][k], union[(m, b)][k] = i_, u_
                row[f'gtpx{b}'] = g_
                row[f'iou{b}_{m}'] = (i_ / u_) if g_ > 0 else None
            row[f'iou{b}_fsnet'] = row.get(f'iou{b}_fsnet')
        for m in LINE_METHODS:
            row[f'poly_{m}'] = int(masks[m].any())
        for y in Y_CENTER:
            gc = row_center(gt_ego[y], MIN_GT_ROW_PX)
            row[f'gtc{y}'] = gc
            for m in LINE_METHODS:
                c = center_at(R[m], y, lc)
                row[f'cerr{y}_{m}'] = None if (gc is None or c is None) else abs(c - gc)
            if y < CROP:
                c = None
                if pred is not None:
                    c = row_center(pred[min(int(y / fl.SY), VIEW_H - 1)] == 2, 10)
                    c = None if c is None else c * fl.SX
                row[f'cerr{y}_fsnet'] = None if (gc is None or c is None) else abs(c - gc)
        if pred is not None:
            v = gt < 4
            conf[k] = np.bincount(gt[v].astype(np.int64) * 4 + pred[v].astype(np.int64), minlength=16)
            cm = conf[k].reshape(4, 4)
            uni = cm.sum(0) + cm.sum(1) - np.diag(cm)
            row['miou_frame'] = float(np.mean(np.diag(cm)[uni > 0] / uni[uni > 0])) if (uni > 0).any() else None
        else:
            row['miou_frame'] = None
        if ai is not None:
            for j, tc in enumerate(tcfgs):
                r = fl.fuse_frame(peaks, ai, tc, lc, base=base)
                i_, u_, g_ = band_counts(lp.ego_lane_mask(r, lc).astype(bool), gt_ego, valid, *BANDS['B'])
                tune_iou[k, j] = (i_ / u_) if g_ > 0 else np.nan
                c, gc = center_at(r, 700, lc), row['gtc700']
                tune_cerr[k, j] = np.nan if gc is None else (abs(c - gc) if c is not None else np.inf)
        rows.append(row)
        results[k] = (base, fused, pred)
        if (k + 1) % 50 == 0 or k + 1 == N:
            print(f'  {k + 1}/{N}  {time.perf_counter() - t_start:.0f}s', flush=True)

    # ------------------------------------------------ aggregate
    allk = np.arange(N)
    subsets = {'all': allk, 'day': allk[[r['dark'] == 0 for r in rows]], 'dark': allk[[r['dark'] == 1 for r in rows]]}
    M = dict(n_images=N, machine=platform.machine(), fuse_config=vars(fcfg), lane_config_y=(lc.y_top, lc.y_bot),
             hough_cfg=[int(x) for x in pl['cfg']] if 'cfg' in pl else None, subsets={k: int(len(v)) for k, v in subsets.items()})
    L = [f'# Hough/6C + FSNet B2 fusion: evaluation on {N} labeled BDD100K test images', '']
    L.append(f"Subsets: all {len(subsets['all'])}, day {len(subsets['day'])}, dark (mean gray < {DARK_GRAY}) {len(subsets['dark'])}. "
             f"Hough register config (Y_TOP, Y_BOT, SKIP_LO, SKIP_HI) = {M['hough_cfg']}; fusion tol_px = {fcfg.tol_px}.")
    L.append('Metric definitions are in the header of eval_fusion.py. Numbers are for these images only; '
             'thresholds of 6C and fusion were set before this run (except the tuning table).\n')

    # 4-class
    if dpu is not None:
        L.append('## 1. FSNet B2 on the DPU: 4-class IoU at 640x320 (pixels summed over the subset)\n')
        body, js = [], {}
        for sname, idx in subsets.items():
            if not len(idx):
                continue
            ious, miou, road, acc = iou_from_conf(conf[idx].sum(0))
            js[sname] = dict(iou=dict(zip(CLASSES, ious)), miou=miou, road_iou=road, pixel_acc=acc)
            body.append([sname, len(idx)] + [f'{v:.4f}' for v in ious] + [f'{miou:.4f}', f'{road:.4f}', f'{acc:.4f}'])
        hdr = ['subset', 'images'] + list(CLASSES) + ['mIoU', 'road IoU (1-3 merged)', 'pixel acc']
        md_table(L, hdr, body)
        write_csv(out / 'tables' / 'fsnet_miou.csv', hdr, body)
        M['fsnet_4class'] = js

    # ego lane IoU
    L.append('## 2. Ego-lane IoU in frame coordinates (strict: no polygon = 0)\n')
    L.append('Band A = rows 450-599 (both methods see it); band B = rows 450-719 (FSNet does not see rows 600-719). '
             '"polygon rate" = share of frames where the method outputs a two-sided lane polygon.\n')
    body, js = [], {}
    for sname, idx in subsets.items():
        for b in BANDS:
            for m in ('hough', 'ai_lines', 'fused', 'fsnet'):
                if m == 'fsnet' and b == 'B':
                    continue
                s = ego_stats(rows, inter, union, m, b, idx)
                if s is None:
                    continue
                js[f'{sname}/{b}/{m}'] = s
                body.append([sname, b, m, s['frames'], fmt(s['mean']), fmt(s['median']), fmt(s['pooled']),
                             fmt(s['frac_ge_0_5']), fmt(s['polygon_rate'])])
    hdr = ['subset', 'band', 'method', 'frames', 'mean IoU', 'median IoU', 'pooled IoU', 'frac IoU>=0.5', 'polygon rate']
    md_table(L, hdr, body)
    write_csv(out / 'tables' / 'ego_lane_iou.csv', hdr, body)
    M['ego_lane_iou'] = js

    # fixed / broken
    ib_h = np.array([r['iouB_hough'] if r['iouB_hough'] is not None else np.nan for r in rows])
    ib_f = np.array([r['iouB_fused'] if r['iouB_fused'] is not None else np.nan for r in rows])
    ok = np.isfinite(ib_h) & np.isfinite(ib_f)
    fixed = int(((ib_h < 0.5) & (ib_f >= 0.5) & ok).sum())
    broken = int(((ib_h >= 0.5) & (ib_f < 0.5) & ok).sum())
    L.append(f'Band B, threshold IoU 0.5: fusion FIXES {fixed} frames (hough < 0.5 -> fused >= 0.5) and BREAKS {broken} frames '
             f'(hough >= 0.5 -> fused < 0.5), out of {int(ok.sum())}.\n')
    M['fixed_broken_bandB'] = dict(fixed=fixed, broken=broken, frames=int(ok.sum()))

    # centre error
    L.append('## 3. Lane-centre error against the label (frame pixels; misses counted in miss rate and frac columns)\n')
    body, js = [], {}
    for sname, idx in subsets.items():
        for y in Y_CENTER:
            for m in LINE_METHODS + (('fsnet',) if y < CROP else ()):
                s = center_stats(rows, y, m, idx)
                if s is None:
                    continue
                js[f'{sname}/y{y}/{m}'] = s
                body.append([sname, y, m, s['frames'], fmt(s['miss_rate']), fmt(s['mean_px'], 1), fmt(s['median_px'], 1),
                             fmt(s['p90_px'], 1), fmt(s['frac_err_gt50']), fmt(s['frac_err_gt100'])])
    hdr = ['subset', 'row y', 'method', 'frames with label centre', 'miss rate', 'mean px', 'median px', 'p90 px', 'frac >50 px', 'frac >100 px']
    md_table(L, hdr, body)
    write_csv(out / 'tables' / 'centre_error.csv', hdr, body)
    M['centre_error'] = js

    # status
    L.append('## 4. Lane status per method, and Hough -> fused transitions\n')
    cnt = {m: {c: sum(1 for r in rows if r[f'status_{m}'] == c) for c in codes} for m in ('hough', 'ai', 'fused')}
    body = [[c, cnt['hough'][c], cnt['ai'][c], cnt['fused'][c]] for c in codes]
    md_table(L, ['status', 'hough (6C)', 'ai_lines', 'fused'], body)
    write_csv(out / 'tables' / 'status.csv', ['status', 'hough', 'ai_lines', 'fused'], body)
    md_table(L, ['hough \\ fused'] + list(codes), [[c] + list(trans[i]) for i, c in enumerate(codes)])
    from collections import Counter
    for side in ('src_left', 'src_right'):
        L.append(f'- {side}: ' + ', '.join(f'{k}={v}' for k, v in sorted(Counter(str(r[side]) for r in rows).items())))
    L.append(f"- frames changed by fusion: {sum(r['changed'] for r in rows)}/{N}; FSNet mask usable (ai_ok): "
             f"{sum(r['ai_ok'] for r in rows)}/{N}; obstacle flagged in ego lane: {sum(r['obstacle'] for r in rows)}/{N}\n")
    M['status'] = cnt
    M['transitions'] = trans.tolist()

    # tuning
    L.append('## 5. Tuning tol_px (chosen on even-index frames, reported on odd-index frames)\n')
    tune_idx, rep_idx = allk[allk % 2 == 0], allk[allk % 2 == 1]
    def tstat(idx, j):
        v = tune_iou[idx, j]; v = v[np.isfinite(v)]
        e = tune_cerr[idx, j]; e = e[~np.isnan(e)]
        return (float(v.mean()) if v.size else np.nan, float(np.mean(e > 50)) if e.size else np.nan)
    body, tj = [], []
    for j, t in enumerate(tols):
        (a1, b1), (a2, b2) = tstat(tune_idx, j), tstat(rep_idx, j)
        tj.append(dict(tol=t, tune_iouB=a1, tune_frac_err700_gt50=b1, report_iouB=a2, report_frac_err700_gt50=b2))
        body.append([t, fmt(a1), fmt(b1), fmt(a2), fmt(b2)])
    best = max(range(len(tols)), key=lambda j: (np.nan_to_num(tj[j]['tune_iouB'], nan=-1), -abs(tols[j] - 40)))
    md_table(L, ['tol_px', 'tune: mean IoU_B', 'tune: frac c-err@700 >50', 'report: mean IoU_B', 'report: frac c-err@700 >50'], body)
    write_csv(out / 'tables' / 'tuning_tol.csv', ['tol_px', 'tune_iouB', 'tune_frac_err700_gt50', 'report_iouB', 'report_frac_err700_gt50'], body)
    L.append(f'Best tol_px on the tune split: {tols[best]} (read its "report" columns as the unbiased estimate). '
             f'Hough-only on the report split: mean IoU_B {fmt(float(np.nanmean(ib_h[rep_idx])) if np.isfinite(ib_h[rep_idx]).any() else None)}.\n')
    M['tuning'] = dict(table=tj, best_tol=tols[best])

    # timing
    L.append('## 6. Timing per image on the board (ms: mean / median / p95)\n')
    tb = []
    def add(nm, arr, note=''):
        s = stage_stats(arr); tb.append([nm, f"{s['mean']:.2f}", f"{s['median']:.2f}", f"{s['p95']:.2f}", note])
    add('JPEG decode (A53)', pl['t_decode'][:N], 'not part of a camera pipeline')
    add('Hough: pack BGR -> uint32 (A53)', pl['t_pack'][:N])
    add('Hough: DMA start -> DONE (PL)', pl['t_pl'][:N])
    add('6C lane_post (A53)', pl['t_post'][:N])
    hough_chain = pl['t_pack'][:N] + pl['t_pl'][:N] + pl['t_post'][:N]
    add('Hough chain total (pack + PL + 6C)', hough_chain)
    if dpu is not None:
        add('DPU: preprocess, standard (A53)', dpu['t_pre'][:N])
        add('DPU: run', dpu['t_dpu'][:N])
        add('DPU: postprocess full mask (A53)', dpu['t_post'][:N])
        add('DPU total, standard', dpu['t_pre'][:N] + dpu['t_dpu'][:N] + dpu['t_post'][:N])
        if 't_pre_fast' in dpu and bool(dpu.get('check_fast', True)):
            add('DPU: preprocess, LUT (A53)', dpu['t_pre_fast'][:N], f"int8 input identical {int(dpu['q_equal'][:N].sum())}/{N}")
            add('DPU: postprocess band only (A53)', dpu['t_post_band'][:N], f"band identical {int(dpu['band_equal'][:N].sum())}/{N}")
            fast = dpu['t_pre_fast'][:N] + dpu['t_dpu_fast'][:N] + dpu['t_post_band'][:N]
            add('DPU total, fast path', fast)
            est = hough_chain + fast + t_fu[:N]
            add('ESTIMATE one frame, Hough chain + DPU fast + fusion', est,
                'sum of stages measured in separate runs; NOT a measured end-to-end time (two bitstreams)')
    add(f'fusion fuse_frame ({platform.machine()})', t_fu[:N], 'measured by this script')
    md_table(L, ['stage', 'mean', 'median', 'p95', 'note'], tb)
    write_csv(out / 'tables' / 'timing.csv', ['stage', 'mean_ms', 'median_ms', 'p95_ms', 'note'], tb)
    M['timing_ms'] = {r[0]: dict(mean=float(r[1]), median=float(r[2]), p95=float(r[3])) for r in tb}

    L.append('## 7. Power of the SOM (INA260, W)\n')
    pb = [['Hough overlay + 6C', fmt(nmean(pl['power_idle']), 3), fmt(nmean(pl['power_run']), 3), len(pl['power_run'])]]
    if dpu is not None:
        pb.append(['DPU overlay', fmt(nmean(dpu['power_idle']), 3), fmt(nmean(dpu['power_run']), 3), len(dpu['power_run'])])
    md_table(L, ['run', 'idle (overlay loaded)', 'running', 'samples'], pb)
    write_csv(out / 'tables' / 'power.csv', ['run', 'idle_w', 'run_w', 'samples'], pb)
    L.append(f"PL0 clock: Hough run {float(pl['clk_mhz']):.1f} MHz" + (f", DPU run {float(dpu['clk_mhz']):.1f} MHz." if dpu is not None else '.'))
    L.append('Running power of the DPU run includes the extra fast-path check (two DPU calls per frame). '
             '"-" = no INA260 reading (sensor not found).\n')

    # per image
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for kk in r:
            if kk not in keys:
                keys.append(kk)
    with open(out / 'per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    # panels
    if a.panels_all:
        pick = list(range(N))
    else:
        rng = np.random.default_rng(0)
        d = np.where(ok, ib_f - ib_h, np.nan)
        order = np.argsort(np.nan_to_num(d, nan=0.0))
        q = max(1, a.panels // 4)
        pick = []
        for i in list(order[::-1][:q]) + list(order[:q]):
            if i not in pick:
                pick.append(i)
        dark = [i for i in subsets['dark'] if i not in pick]
        pick += list(rng.permutation(dark)[:q]) if dark else []
        rest = [i for i in range(N) if i not in pick]
        pick += list(rng.permutation(rest)[:a.panels - len(pick)])
    thumbs = []
    for i in pick:
        base, fused, pred = results[int(i)]
        bgr = cv2.imread(str(P / 'images' / names[int(i)]))
        gt_hd = cv2.imread(str(P / 'gt_hd' / f'{Path(names[int(i)]).stem}.png'), cv2.IMREAD_UNCHANGED)
        pan = make_panel(bgr, base, fused, pred, gt_hd, rows[int(i)], lc, fcfg)
        cv2.imwrite(str(out / 'panels' / f'panel_{int(i):05d}.jpg'), pan, [cv2.IMWRITE_JPEG_QUALITY, 88])
        thumbs.append(cv2.resize(pan, (320, pan.shape[0] * 320 // 1280), interpolation=cv2.INTER_AREA))
    if thumbs:
        cols = 6
        while len(thumbs) % cols:
            thumbs.append(np.zeros_like(thumbs[0]))
        sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
        cv2.imwrite(str(out / 'panels' / 'contact_sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    L.append(f'## 8. Images\n\n{len(pick)} panels in panels/ (top-left Hough+6C, top-right FSNet, bottom-left fused, bottom-right label): '
             'largest gains of fusion, largest losses, dark frames, random frames; contact_sheet.jpg shows all of them.\n')

    # figures
    if not a.no_figures:
        try:
            figures(out, M, rows, subsets, tols, tj, dpu is not None)
            L.append('Figures in figures/.\n')
        except ImportError:
            L.append('matplotlib not installed here: run `python eval_fusion.py` on the PC to get figures/.\n')

    (out / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (out / 'metrics.json').write_text(json.dumps(M, indent=1, default=float), encoding='utf-8')
    print('\n'.join(L))
    print(f'-> {out}')
    return out


def figures(out, M, rows, subsets, tols, tj, has_dpu):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if has_dpu and 'fsnet_4class' in M:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        names = list(CLASSES) + ['mIoU']
        ss = [s for s in ('all', 'day', 'dark') if s in M['fsnet_4class']]
        w = 0.8 / len(ss)
        for i, s in enumerate(ss):
            v = [M['fsnet_4class'][s]['iou'][c] for c in CLASSES] + [M['fsnet_4class'][s]['miou']]
            ax.bar(np.arange(len(names)) + i * w, v, w, label=f"{s} ({M['subsets'][s]})")
        ax.set_xticks(np.arange(len(names)) + w * (len(ss) - 1) / 2, names, rotation=15)
        ax.set_ylabel('IoU'); ax.set_ylim(0, 1); ax.legend(); ax.set_title('FSNet B2 (DPU) per-class IoU')
        fig.tight_layout(); fig.savefig(out / 'figures' / 'fsnet_iou_per_class.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    meths = ['hough', 'ai_lines', 'fused', 'fsnet']
    for i, b in enumerate(BANDS):
        v = [M['ego_lane_iou'].get(f'all/{b}/{m}', {}).get('mean', np.nan) for m in meths]
        ax.bar(np.arange(len(meths)) + i * 0.4, v, 0.4, label=f'band {b} rows {BANDS[b][0]}-{BANDS[b][1]}')
    ax.set_xticks(np.arange(len(meths)) + 0.2, meths); ax.set_ylim(0, 1); ax.set_ylabel('mean ego-lane IoU (strict)')
    ax.legend(); ax.set_title('Ego lane against the label (all images)')
    fig.tight_layout(); fig.savefig(out / 'figures' / 'ego_lane_iou.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m in LINE_METHODS:
        e = [r[f'cerr700_{m}'] for r in rows if r['gtc700'] is not None]
        if not e:
            continue
        e = np.sort(np.array([np.inf if x is None else x for x in e]))
        ax.step(e, np.arange(1, len(e) + 1) / len(e), where='post', label=m)
    ax.set_xlim(0, 300); ax.set_ylim(0, 1); ax.set_xlabel('lane-centre error at y = 700 (px)'); ax.set_ylabel('fraction of frames')
    ax.legend(); ax.grid(alpha=0.3); ax.set_title('CDF of centre error (misses never reach 1)')
    fig.tight_layout(); fig.savefig(out / 'figures' / 'centre_error_cdf_y700.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(tols, [t['tune_iouB'] for t in tj], 'o-', label='tune split (even)')
    ax.plot(tols, [t['report_iouB'] for t in tj], 's--', label='report split (odd)')
    ax.set_xlabel('tol_px'); ax.set_ylabel('mean ego IoU, band B'); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / 'figures' / 'tuning_tol.png', dpi=150); plt.close(fig)
    tm = M['timing_ms']
    groups = [('Hough chain', ['Hough: pack BGR -> uint32 (A53)', 'Hough: DMA start -> DONE (PL)', '6C lane_post (A53)']),
              ('DPU standard', ['DPU: preprocess, standard (A53)', 'DPU: run', 'DPU: postprocess full mask (A53)']),
              ('DPU fast path', ['DPU: preprocess, LUT (A53)', 'DPU: run', 'DPU: postprocess band only (A53)'])]
    groups = [(g, st) for g, st in groups if all(x in tm for x in st)]
    parts = ('A53 before the accelerator', 'accelerator (PL Hough / DPU)', 'A53 after the accelerator')
    cols = ('#4c78a8', '#f58518', '#54a24b')
    fig, ax = plt.subplots(figsize=(7, 3.4))
    xmax = 0.0
    for gi, (g, st) in enumerate(groups):
        left = 0.0
        for j, x in enumerate(st):
            v = tm[x]['median']
            ax.barh(gi, v, left=left, color=cols[j], label=parts[j] if gi == 0 else None)
            left += v
        ax.text(left, gi, f' {left:.1f} ms', va='center', fontsize=8)
        xmax = max(xmax, left)
    ax.set_yticks(range(len(groups)), [g for g, _ in groups]); ax.set_xlabel('median ms per frame')
    ax.set_title('Board timing per frame (JPEG decode excluded)'); ax.set_xlim(0, xmax * 1.15)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(out / 'figures' / 'timing.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
