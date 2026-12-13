"""fuse_lane.py - hop nhat lan: Hough/6C (lane_post.py, PL + PS cua TV2) + mat na FSNet B2 (DPU hoac IP).

Y tuong (fusion muon, mo hinh van nhan RGB):
  - Hough cho DUONG MANH, chinh xac (1280x720) nhung khong biet dau la mat duong.
  - FSNet cho NGU NGHIA (vung lan ego, vat can trong lan) nhung bien tho (moi o logit = 16 px khung).
  Cach ghep: voi moi ung vien (cum duong Hough) tinh do lech toi bien lan ego cua FSNet. Ung vien khop thi giu,
  ung vien lech (lan can, hang rao, vet nut, bong) bi loai, thieu mot ben thi lay bien cua FSNet (duong ao).

LUU Y QUAN TRONG: FSNet chi nhin hang 0..599 cua khung 1280x720 (crop (0,0,1280,600) -> 640x320).
So sanh chi lam duoc o dai hang [band_top, band_bot] = [450, 599]; phan y > 599 (gan xe) chi co Hough.
Moi nguong mac dinh la GIA TRI DAT TAM, can chinh tren lo 100/1000 anh cua TV2.

Phu thuoc: numpy, cv2, lane_post.py (cung thu muc hoac dat LANE_POST_DIR).
"""
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
# lane_post.py cua TV2: uu tien bien moi truong, roi ban trong repo (../../fpga_ip/board), roi cung thu muc
for _d in (os.environ.get('LANE_POST_DIR'), os.path.join(_here, '..', '..', 'fpga_ip', 'board'), _here):
    if _d and os.path.exists(os.path.join(_d, 'lane_post.py')):
        sys.path.insert(0, os.path.abspath(_d))
        break
import lane_post as lp  # noqa: E402

CROP_ROWS = 600            # FSNet nhin hang 0..599 cua khung
NET_W, NET_H = 640, 320    # luoi mat na (pred)
SX = 1280 / NET_W          # 2.0  pixel khung / pixel luoi (ngang)
SY = CROP_ROWS / NET_H     # 1.875 (doc)
EGO = 2


@dataclass
class FuseConfig:
    band_top: int = 450            # hang khung bat dau so sanh (= lane_post y_top)
    band_bot: int = 599            # hang khung cuoi cung FSNet nhin thay
    n_rows: int = 10               # so hang mau trong dai
    tol_px: float = 40.0           # lech trung vi toi da (pixel khung) de coi Hough khop bien FSNet
    min_rows: int = 4              # so hang hop le toi thieu cua mot ben de tin bien FSNet
    min_ego_px: int = 300          # so pixel ego (luoi 640x320, trong dai) toi thieu de coi FSNet "thay" lan
    ai_conf_cap: float = 0.6       # tran tin cay khi mot ben chi co duong ao tu FSNet
    obstacle_min_frac: float = 0.15  # ti le pixel lop 0 ben trong bien (tren hang) de bao vat can trong lan


@dataclass
class AIMask:
    """pred: uint8 (h, w) lop 0..3 o luoi 640x320; row0 = hang luoi dau tien cua pred (0 neu la mat na day du)."""
    pred: np.ndarray
    row0: int = 0


def ai_band(ai: AIMask, cfg: FuseConfig) -> Dict:
    """Bien trai/phai cua lan ego theo hang mau trong dai [band_top, band_bot] (toa do pixel khung)."""
    ys = np.linspace(cfg.band_top, cfg.band_bot, cfg.n_rows)
    r_lo = int(round(cfg.band_top / SY)) - ai.row0
    r_hi = int(round(cfg.band_bot / SY)) - ai.row0 + 1
    out = dict(ys=ys, left=np.full(cfg.n_rows, np.nan), right=np.full(cfg.n_rows, np.nan),
               ok=False, obstacle=False, n_ego=0)
    if r_lo < 0 or r_hi > ai.pred.shape[0]:
        return out
    sub = ai.pred[r_lo:r_hi]
    ego = (sub == EGO).astype(np.uint8)
    out['n_ego'] = int(ego.sum())
    if out['n_ego'] < cfg.min_ego_px:
        return out
    n, lab, st, _ = cv2.connectedComponentsWithStats(ego, connectivity=8)
    if n < 2:
        return out
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))      # thanh phan ego lon nhat
    comp = lab == k
    W = sub.shape[1]
    for i, y in enumerate(ys):
        r = int(round(y / SY)) - ai.row0 - r_lo
        r = min(max(r, 0), sub.shape[0] - 1)
        xs = np.flatnonzero(comp[r])
        if xs.size == 0:
            continue
        if xs[0] > 0:
            out['left'][i] = xs[0] * SX
        if xs[-1] < W - 1:
            out['right'][i] = (xs[-1] + 1) * SX
    # vat can trong lan: pixel lop 0 nam giua bien trai-phai cua thanh phan (tren cung hang)
    cnt0 = tot = 0
    for r in range(sub.shape[0]):
        xs = np.flatnonzero(comp[r])
        if xs.size < 2:
            continue
        seg = sub[r, xs[0]:xs[-1] + 1]
        cnt0 += int((seg == 0).sum()); tot += seg.size
    out['obstacle'] = tot > 0 and cnt0 / tot >= cfg.obstacle_min_frac
    out['ok'] = bool(np.isfinite(out['left']).sum() >= cfg.min_rows or np.isfinite(out['right']).sum() >= cfg.min_rows)
    return out


def _x_line(c: Dict, y: np.ndarray, y_top: float, y_bot: float) -> np.ndarray:
    return c['x_top'] + (y - y_top) * (c['x_bot'] - c['x_top']) / (y_bot - y_top)


def score_side(c: Optional[Dict], edge: np.ndarray, ys: np.ndarray, cfg: FuseConfig, lcfg) -> float:
    """Do lech trung vi (pixel khung) giua duong Hough c va bien FSNet; inf neu khong so duoc."""
    if c is None:
        return float('inf')
    ok = np.isfinite(edge)
    if ok.sum() < cfg.min_rows:
        return float('inf')
    d = np.abs(_x_line(c, ys[ok], lcfg.y_top, lcfg.y_bot) - edge[ok])
    return float(np.median(d))


def virtual_line(side: str, edge: np.ndarray, ys: np.ndarray, lcfg) -> Optional[Dict]:
    """Duong ao khop bien FSNet (x = a + b*y), keo dai toi y_top va y_bot cua lane_post."""
    ok = np.isfinite(edge)
    if ok.sum() < 3:
        return None
    b, a = np.polyfit(ys[ok], edge[ok], 1)
    xt, xb = a + b * lcfg.y_top, a + b * lcfg.y_bot
    th, rho = lp.line_from_endpoints(xb, xt, lcfg.y_bot, lcfg.y_top, lcfg.W * 0.5, lcfg.H * 0.5)
    return dict(side=side, theta=th, rho=rho, x_bot=float(xb), x_top=float(xt), votes_sum=0, votes_max=0, n_peaks=0, virtual=True)


def _pick_side(side, base, clusters, edge, ys, cfg, lcfg):
    """Chon duong cho mot ben. Tra ve (duong, nguon, do_lech)."""
    ok = np.isfinite(edge).sum() >= cfg.min_rows
    if not ok:                                   # FSNet khong thay ben nay: giu ket qua Hough
        return base, ('hough_unverified' if base is not None else None), float('nan')
    s0 = score_side(base, edge, ys, cfg, lcfg)
    if base is not None and s0 <= cfg.tol_px:
        return base, 'hough', s0
    cands = [(score_side(c, edge, ys, cfg, lcfg), c) for c in clusters if c['side'] == side]
    cands = [(s, c) for s, c in cands if s <= cfg.tol_px]
    if cands:
        s, c = min(cands, key=lambda t: (t[0] - 0.02 * t[1]['votes_max']))
        return c, 'hough_alt', s
    v = virtual_line(side, edge, ys, lcfg)
    if v is not None:
        return v, 'ai', 0.0
    return base, ('hough_unverified' if base is not None else None), float('nan')


def fuse_frame(peaks, ai: Optional[AIMask], cfg: Optional[FuseConfig] = None, lcfg=None, base=None) -> Dict:
    """Mot khung: peaks (16 tu PEAK) + mat na FSNet -> ket qua cung khoa nhu lane_post + cac truong hop nhat.
    base: ket qua lane_post.detect_ego_lane da tinh san (tranh tinh lai)."""
    cfg = cfg or FuseConfig()
    lcfg = lcfg or lp.LaneConfig()
    base = base if base is not None else lp.detect_ego_lane(peaks, lcfg)
    info = dict(fused=False, src_left=None, src_right=None, dx_left=float('nan'), dx_right=float('nan'),
                ai_ok=False, obstacle_in_lane=False, base_status=base['status'], changed=False)
    if ai is None:
        res = dict(base); res.update(info); return res
    band = ai_band(ai, cfg)
    info['ai_ok'] = band['ok']
    info['obstacle_in_lane'] = band['obstacle']
    if not band['ok']:
        res = dict(base); res.update(info); return res
    ys = band['ys']
    L, sl, dl = _pick_side('left', base['left'], base['clusters'], band['left'], ys, cfg, lcfg)
    R, sr, dr = _pick_side('right', base['right'], base['clusters'], band['right'], ys, cfg, lcfg)
    vp = None
    if L is not None and R is not None:
        vp = lp.intersect_lines(L['x_bot'], L['x_top'], R['x_bot'], R['x_top'], lcfg.y_bot, lcfg.y_top)
    res = lp._pair_metrics(L, R, vp, lcfg)
    # tin cay: Hough (votes, be rong, VP) nhan voi muc khop AI; mot ben ao thi bi tran
    if res['status'] == 'both':
        agree = [1.0 - min(1.0, d / cfg.tol_px) for d in (dl, dr) if np.isfinite(d)]
        k = float(np.mean(agree)) if agree else 1.0
        conf = res['confidence'] if (sl and sl.startswith('hough') and sr and sr.startswith('hough')) else min(res['confidence'], cfg.ai_conf_cap)
        res['confidence'] = float(max(0.1, min(1.0, 0.5 * conf + 0.5 * k)))
        if 'ai' in (sl, sr):
            res['confidence'] = min(res['confidence'], cfg.ai_conf_cap)
    elif res['status'] != 'lost':
        res['confidence'] = min(res['confidence'], 0.5)
    res['raw_lines'] = base['raw_lines']
    res['clusters'] = base['clusters']
    info.update(fused=True, src_left=sl, src_right=sr, dx_left=dl, dx_right=dr,
                changed=(sl in ('hough_alt', 'ai')) or (sr in ('hough_alt', 'ai')) or (res['status'] != base['status']))
    res.update(info)
    return res


class FusedTracker(lp.LaneTracker):
    """lane_post.LaneTracker (EMA, chan nhay, giu tam thoi) nhung moi khung dung fuse_frame thay vi detect_ego_lane."""
    fcfg: FuseConfig = FuseConfig()

    def update(self, peaks, ai: Optional[AIMask] = None):
        det = fuse_frame(peaks, ai, self.fcfg, self.cfg)
        self._left, self._miss_l = self._blend(self._left, det['left'], self._miss_l)
        self._right, self._miss_r = self._blend(self._right, det['right'], self._miss_r)
        vp = None
        if self._left is not None and self._right is not None:
            w = self._right['x_bot'] - self._left['x_bot']
            if self.cfg.min_width_px <= w <= self.cfg.max_width_px:
                self._last_width = 0.2 * w + 0.8 * self._last_width
                vp = lp.intersect_lines(self._left['x_bot'], self._left['x_top'], self._right['x_bot'], self._right['x_top'],
                                        self.cfg.y_bot, self.cfg.y_top)
        res = lp._pair_metrics(self._left, self._right, vp, self.cfg, ref_width=self._last_width)
        for k in ('raw_lines', 'clusters', 'fused', 'src_left', 'src_right', 'dx_left', 'dx_right', 'ai_ok',
                  'obstacle_in_lane', 'base_status', 'changed'):
            res[k] = det[k]
        res['confidence'] = min(res['confidence'], det['confidence']) if det['status'] == res['status'] else res['confidence']
        return res
