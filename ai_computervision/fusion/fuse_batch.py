#!/usr/bin/env python3
"""fuse_batch.py - chay hop nhat tren ket qua batch cua TV2 (batch_pl.npz + dpu_pred/*.png), sinh bang so va anh kiem tra.

Dung (tren PC hoac tren board, trong thu muc board_batch da giai nen results_batch.zip):
  python fuse_batch.py --batch board_batch [--n 1000] [--overlays 20] [--tol 40]

Doc:  <batch>/results/batch_pl.npz (names, peaks)   <batch>/results/dpu_pred/NNNNN.png (lop 0..3, 320x640)
      <batch>/images/<name> (cho anh overlay; bo qua neu thieu)
Ghi:  <batch>/fusion/summary.md, per_image.csv, fused.npz, overlay_*.png
Khong so sanh voi nhan (khong co nhan trong lo nay): chi thong ke tinh nhat quan va so lan hop nhat THAY DOI ket qua.
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import fuse_lane as fl
import lane_post as lp

CODES = ('both', 'left_only', 'right_only', 'lost')


def draw(bgr, res, lcfg):
    img = lp.draw_ego_lane(bgr, res, lcfg, show_raw=False)
    txt = f"{res['base_status']}->{res['status']} L:{res['src_left']} R:{res['src_right']} obst:{int(res['obstacle_in_lane'])}"
    cv2.rectangle(img, (10, 58), (900, 92), (0, 0, 0), -1)
    cv2.putText(img, txt, (20, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', required=True)
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--overlays', type=int, default=20, help='so anh overlay ghi ra (uu tien khung hop nhat thay doi ket qua)')
    ap.add_argument('--tol', type=float, default=None, help='ghi de FuseConfig.tol_px')
    a = ap.parse_args()
    b = Path(a.batch)
    pl = np.load(b / 'results' / 'batch_pl.npz')
    names, peaks = [str(x) for x in pl['names']], pl['peaks']
    N = len(names) if not a.n else min(a.n, len(names))
    fcfg = fl.FuseConfig()
    if a.tol is not None:
        fcfg.tol_px = a.tol
    lcfg = lp.LaneConfig()
    out = b / 'fusion'
    out.mkdir(exist_ok=True)
    rows, t_f, t_base = [], [], []
    keep = []
    for k in range(N):
        pf = b / 'results' / 'dpu_pred' / f'{k:05d}.png'
        pred = cv2.imread(str(pf), cv2.IMREAD_UNCHANGED) if pf.exists() else None
        ai = fl.AIMask(pred) if pred is not None and pred.shape == (fl.NET_H, fl.NET_W) else None
        t0 = time.perf_counter(); base = lp.detect_ego_lane(peaks[k], lcfg); t1 = time.perf_counter()
        r = fl.fuse_frame(peaks[k], ai, fcfg, lcfg, base=base); t2 = time.perf_counter()
        t_base.append(t1 - t0); t_f.append(t2 - t1)
        row = dict(k=k, name=names[k], base=r['base_status'], fused=r['status'], ai_ok=int(r['ai_ok']),
                   src_left=r['src_left'], src_right=r['src_right'], dx_left=r['dx_left'], dx_right=r['dx_right'],
                   changed=int(r['changed']), obstacle=int(r['obstacle_in_lane']),
                   conf_base=base['confidence'], conf_fused=r['confidence'],
                   off_base=base['offset_px'], off_fused=r['offset_px'],
                   w_base=base['lane_width_bot'], w_fused=r['lane_width_bot'],
                   hdg_base=base['heading_deg'], hdg_fused=r['heading_deg'])
        rows.append(row)
        if r['changed'] and len(keep) < a.overlays:
            keep.append((k, r))
    # overlay
    for k, r in keep:
        img = None
        for d in (b / 'images', b):
            p = d / names[k]
            if p.exists():
                img = cv2.imread(str(p)); break
        if img is not None:
            cv2.imwrite(str(out / f'overlay_{k:05d}.png'), draw(img, r, lcfg))
    keys = list(rows[0])
    with open(out / 'per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    L = [f'# Hop nhat lan Hough/6C + FSNet: {N} anh, tol_px={fcfg.tol_px}', '']
    L.append(f'- Co mat na FSNet dung duoc (ai_ok): {sum(r["ai_ok"] for r in rows)}/{N}')
    L.append(f'- Vat can trong lan (AI bao): {sum(r["obstacle"] for r in rows)}/{N}')
    L.append(f'- Khung hop nhat DOI ket qua so voi lane_post: {sum(r["changed"] for r in rows)}/{N}')
    L.append('')
    L.append('| trang thai | lane_post | sau hop nhat |'); L.append('|---|---|---|')
    cb, cf = Counter(r['base'] for r in rows), Counter(r['fused'] for r in rows)
    for c in CODES:
        L.append(f'| {c} | {cb[c]} | {cf[c]} |')
    L.append('')
    L.append('Nguon cua tung ben sau hop nhat:')
    for side in ('src_left', 'src_right'):
        L.append(f'- {side}: ' + ', '.join(f'{k}={v}' for k, v in sorted(Counter(str(r[side]) for r in rows).items())))
    both = [r for r in rows if r['base'] == 'both' and r['fused'] == 'both' and r['changed']]
    if both:
        d = np.array([abs(r['off_fused'] - r['off_base']) for r in both])
        L.append(f'\nKhung ca hai deu "both" nhung hop nhat doi: {len(both)} khung, do lech tam trung vi {np.median(d):.0f} px, lon nhat {d.max():.0f} px.')
    ms = lambda v: f'trung vi {np.median(v) * 1e3:.2f} ms, p95 {np.percentile(v, 95) * 1e3:.2f} ms'
    L.append(f'\nThoi gian (CPU may dang chay): lane_post {ms(t_base)}; hop nhat them {ms(t_f)}.')
    L.append('\nLUU Y: khong co nhan trong lo nay, nen bang chi cho biet hop nhat DOI bao nhieu khung, khong noi doi dung hay sai.'
             ' Xem overlay_*.png de kiem bang mat; dung `analyze_batch.py --gt` cua TV2 voi nhan de co IoU.')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    np.savez_compressed(out / 'fused.npz', names=np.array(names[:N]),
                        offset_px=np.array([r['off_fused'] if r['off_fused'] is not None else np.nan for r in rows], float),
                        heading_deg=np.array([r['hdg_fused'] if r['hdg_fused'] is not None else np.nan for r in rows], float),
                        conf=np.array([r['conf_fused'] for r in rows], float))
    print('\n'.join(L))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
