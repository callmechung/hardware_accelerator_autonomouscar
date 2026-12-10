#!/usr/bin/env python3
"""Golden model of the Hough IP (Flow A, Step 6B) - bit-exact reference for the RTL.

Hardware definition (user decisions, 2026-12-08):
  origin (X0, Y0) = (640, 360):  x' = x - X0,  y' = y - Y0
  theta_k = k deg, k = 0..179
  C_k = floor(cos(theta_k) * 2^14 + 0.5), S_k the same with sin   (16-bit signed, F = 14)
  rho_fixed = x' * C_k + y' * S_k                                  (27-bit signed is enough)
  bin  = (rho_fixed + (1 << F)) >>> (F + 1)                        (drho = 2 px: add half a bin, floor)
  addr = bin + RHO_OFF, RHO_OFF = 367, N_RHO = 735
  only edge pixels with y_cut_top <= y <= y_cut_bot vote (reset 0 and 719: whole frame);
  counters 11 bit, saturate at 2047
Peaks: WIN x WIN window (decided 5; 3 and 7 for comparison), scan order theta (outer) then rho
  (inner). Centre must be > every earlier cell of the window (rows above + left in its row) and
  >= every later cell (right in its row + rows below). For WIN = 3: > the 4 earlier
  cells (row above + left) and >= the 4 later cells (right + row below). Cells outside the
  accumulator are 0 ('zero'), or rows -1 / 180 are rows 179 / 0 with rho mirrored ('wrap').
Top-K: K = 16. Candidates in scan order with votes > FLOOR are inserted at the first i with
  votes > top[i].votes (strict), so a later candidate with equal votes goes behind and loses
  the last seat. Empty slots hold votes 0.
Theta skip: registers (theta_lo, theta_hi); peaks with theta_lo <= theta_k <= theta_hi are not
  candidates (voting still uses all 180 angles). theta_lo > theta_hi means no skip (reset 1, 0).
Valid lines: votes > FLOOR and 4 * votes >= top[0].votes; n_valid = number of valid entries
  (always a prefix of the sorted Top-K).

Usage:
  python hough_golden.py selftest
  python hough_golden.py lut  --out build/hough/hough_lut.hex
  python hough_golden.py run  --src D:/dataset/bdd100k_seg_v1 --out build/hough_img [--max N]
                              [--y-cut-top T] [--y-cut-bot B] [--border zero|wrap]
                              [--theta-skip LO HI] [--k K] [--win 3 5 7]
"""
import argparse, csv, os, random, sys

import numpy as np

F = 14
N_THETA = 180
X0, Y0 = 640, 360
RHO_OFF = 367
N_RHO = 2 * RHO_OFF + 1
CNT_MAX = (1 << 11) - 1
K_TOP = 16                                      # decided 2026-12-08
FLOOR = 60


# ----------------------------------------------------------------------------- LUT and rho
def lut(f=F):
    k = np.arange(N_THETA)
    c = np.floor(np.cos(np.deg2rad(k)) * (1 << f) + 0.5).astype(np.int64)
    s = np.floor(np.sin(np.deg2rad(k)) * (1 << f) + 0.5).astype(np.int64)
    return c, s


C_LUT, S_LUT = lut()


def rho_bin(rho_fixed, f=F):
    """(rho_fixed + (1 << F)) >>> (F + 1); numpy >> on signed ints is arithmetic (floor)."""
    return (np.asarray(rho_fixed, dtype=np.int64) + (1 << f)) >> (f + 1)


# ----------------------------------------------------------------------------- voting
def accumulate(edge, y_cut=(0, 719), x0=X0, y0=Y0, rho_off=RHO_OFF, cnt_max=CNT_MAX):
    """Vectorised accumulator, shape (N_THETA, 2*rho_off+1), saturating counters."""
    ys, xs = np.nonzero(edge)
    keep = (ys >= y_cut[0]) & (ys <= y_cut[1])
    xs = xs[keep].astype(np.int64) - x0
    ys = ys[keep].astype(np.int64) - y0
    n_rho = 2 * rho_off + 1
    acc = np.zeros((N_THETA, n_rho), np.int64)
    for k in range(N_THETA):
        a = rho_bin(xs * C_LUT[k] + ys * S_LUT[k]) + rho_off
        if a.size:
            assert a.min() >= 0 and a.max() < n_rho, 'rho bin out of range'
            acc[k] = np.bincount(a, minlength=n_rho)
    return np.minimum(acc, cnt_max)            # counting then clipping == saturating +1


def accumulate_loop(edge, y_cut=(0, 719), x0=X0, y0=Y0, rho_off=RHO_OFF, cnt_max=CNT_MAX):
    """Independent reference: raster loop, incremental rho (+S per row, +C per pixel),
    saturating read-modify-write. Slow: small frames only."""
    h, w = len(edge), len(edge[0])
    n_rho = 2 * rho_off + 1
    acc = [[0] * n_rho for _ in range(N_THETA)]
    for k in range(N_THETA):
        c, s = int(C_LUT[k]), int(S_LUT[k])
        row = -x0 * c - y0 * s                 # rho_fixed of pixel (0, 0)
        for y in range(h):
            r = row
            for x in range(w):
                if edge[y][x] and y_cut[0] <= y <= y_cut[1]:
                    a = ((r + (1 << F)) >> (F + 1)) + rho_off
                    if acc[k][a] < cnt_max:
                        acc[k][a] += 1
                r += c
            row += s
    return np.array(acc, np.int64)


# ----------------------------------------------------------------------------- peaks
def _pad(acc, border, r=1):
    p = np.zeros((acc.shape[0] + 2 * r, acc.shape[1] + 2 * r), acc.dtype)
    p[r:-r, r:-r] = acc
    if border == 'wrap':                       # (rho, -d deg) == (-rho, 180-d deg); bins symmetric
        p[:r, r:-r] = acc[-r:, ::-1]
        p[-r:, r:-r] = acc[:r, ::-1]
    elif border != 'zero':
        raise ValueError(border)
    return p


def peaks(acc, border='zero', win=3):
    """All local maxima (value > 0) in scan order: list of (theta_k, addr, votes)."""
    r = win // 2
    p = _pad(acc, border, r)
    n_t, n_r = acc.shape
    c = p[r:r + n_t, r:r + n_r]
    m = c > 0
    for dt in range(-r, r + 1):
        for dr in range(-r, r + 1):
            if dt == 0 and dr == 0:
                continue
            nb = p[r + dt:r + dt + n_t, r + dr:r + dr + n_r]
            m &= (c > nb) if (dt, dr) < (0, 0) else (c >= nb)   # earlier in raster: >, later: >=
    t, rr = np.nonzero(m)                      # row-major = theta outer, rho inner
    return [(int(i), int(j), int(acc[i, j])) for i, j in zip(t, rr)]


def peaks_loop(acc, border='zero', win=3):
    n_t, n_r = acc.shape
    r = win // 2

    def get(t, a):
        if not 0 <= a < n_r:
            return 0
        if 0 <= t < n_t:
            return int(acc[t, a])
        if border == 'wrap':
            return int(acc[t + n_t if t < 0 else t - n_t, n_r - 1 - a])
        return 0

    out = []
    for t in range(n_t):
        for a in range(n_r):
            v = int(acc[t, a])
            if v == 0:
                continue
            ok = True
            for dt in range(-r, r + 1):
                for dr in range(-r, r + 1):
                    if dt == 0 and dr == 0:
                        continue
                    earlier = dt < 0 or (dt == 0 and dr < 0)
                    nb = get(t + dt, a + dr)
                    ok &= (v > nb) if earlier else (v >= nb)
            if ok:
                out.append((t, a, v))
    return out


# ----------------------------------------------------------------------------- Top-K
def topk(cands, k=K_TOP, floor=FLOOR):
    """Hardware-style insertion: strict '>' so the earlier of two equal peaks stays ahead."""
    top = [(0, -1, -1)] * k                    # (votes, theta_k, addr); empty slot = 0 votes
    for t, a, v in cands:                      # scan order
        if v <= floor:
            continue
        for i in range(k):
            if v > top[i][0]:
                top = top[:i] + [(v, t, a)] + top[i:k - 1]
                break
    return top


def n_valid(top, floor=FLOOR):
    vmax = top[0][0]
    return sum(1 for v, _, _ in top if v > floor and 4 * v >= vmax)


THETA_SKIP_RESET = (1, 0)                        # lo > hi: no skip


def skip_theta(cands, theta_skip=THETA_SKIP_RESET):
    lo, hi = theta_skip
    if lo > hi:
        return cands
    return [c for c in cands if not lo <= c[0] <= hi]


def hough(edge, y_cut=(0, 719), border='zero', win=5, k=K_TOP, floor=FLOOR, theta_skip=THETA_SKIP_RESET, **kw):
    acc = accumulate(edge, y_cut, **kw)
    top = topk(skip_theta(peaks(acc, border, win), theta_skip), k, floor)
    return {'acc': acc, 'top': top, 'n_valid': n_valid(top, floor)}


def line_points(theta_k, addr, w=1280, h=720, x0=X0, y0=Y0, rho_off=RHO_OFF):
    """End points of the line (rho = 2*bin, theta) for drawing; float maths, display only."""
    rho = 2.0 * (addr - rho_off)
    th = np.deg2rad(theta_k)
    c, s = np.cos(th), np.sin(th)
    p0 = np.array([x0 + rho * c, y0 + rho * s])
    d = np.array([-s, c]) * 2 * (w + h)
    return tuple(int(round(v)) for v in p0 - d), tuple(int(round(v)) for v in p0 + d)


# ----------------------------------------------------------------------------- edge chain
def edges_from_rgb(rgb):
    """gray -> Sobel -> NMS -> Otsu (same frame, for single images) -> double threshold ->
    one-pass feedback hysteresis. The one-pass hysteresis here is temporary: it moves to
    thresh_golden.py with the hysteresis golden."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import thresh_golden as tg
    _, l1, out = tg.chain(rgb)
    t = int(tg.thresholds(l1, out)['sobel_keep0'][0])
    lab = tg.double_threshold(out, t, t >> 1)
    return hysteresis_onepass(lab == tg.STRONG, lab == tg.WEAK), t


def hysteresis_onepass(strong, weak):
    """Weak pixel kept if any of W, NW, N, NE is already kept or any of E, SW, S, SE is Strong."""
    h, w = strong.shape
    o = np.zeros((h + 2, w + 2), bool)
    o[1:-1, 1:-1] = strong
    s = np.pad(strong, 1)
    ys, xs = np.nonzero(weak & ~strong)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if (o[y + 1, x] or o[y, x] or o[y, x + 1] or o[y, x + 2]
                or s[y + 1, x + 2] or s[y + 2, x] or s[y + 2, x + 1] or s[y + 2, x + 2]):
            o[y + 1, x + 1] = True
    return o[1:-1, 1:-1]


# ----------------------------------------------------------------------------- selftest
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(('PASS ' if cond else 'FAIL ') + name)

    c, s = lut()
    check('LUT fits 16-bit signed, C[0]=16384, C[90]=0, S[90]=16384',
          c.min() >= -2**15 and c.max() < 2**15 and s.min() >= -2**15 and s.max() < 2**15
          and c[0] == 16384 and c[90] == 0 and s[90] == 16384)
    ex = {7.25: 4, 7.75: 4, 7.0: 4, 9.0: 5, -7.0: -3, -7.25: -4, 0.99: 0, -1.0: 0, -1.01: -1}
    got = {r: int(rho_bin(int(round(r * (1 << F))))) for r in ex}
    check(f'rounding examples (bin of rho): {got}', got == ex)

    rng = np.random.default_rng(1)
    diff = 0; bad = 0
    for t in range(N_THETA):                   # fixed-point bin vs real-valued bin
        xs = rng.integers(-640, 640, 4000); ys = rng.integers(-360, 360, 4000)
        u = (xs * np.cos(np.deg2rad(t)) + ys * np.sin(np.deg2rad(t))) / 2 + 0.5
        fx = rho_bin(xs * C_LUT[t] + ys * S_LUT[t]); real = np.floor(u)
        d = fx != real
        eps = (np.abs(xs) + np.abs(ys)) * 2.0 ** -(F + 1) / 2 + 1e-9   # error bound in bin units
        diff += int(d.sum())
        bad += int((d & ((np.abs(fx - real) > 1) | (np.abs(u - np.round(u)) > eps))).sum())
    check(f'fixed-point bin vs real-valued bin: {diff}/{N_THETA*4000} differ by 1 bin, '
          f'all within the error bound of a bin edge (violations {bad})', bad == 0)

    small_ok = True
    for i in range(6):                         # vectorised vs incremental loop, small frames
        w_, h_ = [(16, 8), (24, 12), (40, 20), (9, 7), (32, 16), (20, 4)][i]
        e = rng.random((h_, w_)) < [0.05, 0.2, 0.5, 0.9, 0.3, 1.0][i]
        x0, y0 = w_ // 2, h_ // 2
        off = int(np.floor(np.hypot(x0, y0) / 2 + 0.5)) + 1
        for ycut in ((0, h_ - 1), (h_ // 2, h_ - 1), (1, h_ - 2), (0, h_ // 2)):
            for cmax in (CNT_MAX, 3):
                a1 = accumulate(e, ycut, x0, y0, off, cmax)
                a2 = accumulate_loop(e.tolist(), ycut, x0, y0, off, cmax)
                small_ok &= np.array_equal(a1, a2)
    check('accumulator: vectorised (multiply) == raster loop (incremental), y_cut_top/bot, saturation',
          small_ok)

    full = accumulate(np.ones((720, 1280), bool))
    check(f'every pixel an edge: max cell {full.max()} (saturates at {CNT_MAX})', full.max() == CNT_MAX)

    pk_ok = True
    for i in range(300):                       # peaks: vectorised vs loop, many ties
        a = rng.integers(0, [2, 3, 5, 50][i % 4], (N_THETA, rng.integers(3, 12)))
        for b in ('zero', 'wrap'):
            for wn in (3, 5, 7):
                pk_ok &= peaks(a, b, wn) == peaks_loop(a, b, wn)
    check('peaks: vectorised == loop on 300 random accumulators with ties, zero and wrap, 3x3/5x5/7x7', pk_ok)
    a = np.zeros((N_THETA, 9), np.int64); a[10, 2] = a[12, 4] = 7
    check('cells 2 apart: 2 peaks with 3x3, 1 peak (the earlier) with 5x5',
          len(peaks(a, 'zero', 3)) == 2 and peaks(a, 'zero', 5) == [(10, 2, 7)])

    a = np.zeros((N_THETA, 9), np.int64); a[10, 4] = a[10, 5] = 7
    check('plateau of 2 equal cells in a row -> 1 peak, the earlier one', peaks(a) == [(10, 4, 7)])
    a = np.zeros((N_THETA, 9), np.int64); a[10, 4] = a[11, 3] = 7
    check('plateau of 2 equal cells on the diagonal / -> 1 peak, the earlier one', peaks(a) == [(10, 4, 7)])
    a = np.zeros((N_THETA, 9), np.int64); a[0, 2] = 9; a[179, 6] = 9
    check('wrap: (0, addr 2) and (179, mirrored addr 6) touch -> 1 peak with wrap, 2 with zero',
          len(peaks(a, 'wrap')) == 1 and len(peaks(a, 'zero')) == 2)

    tk_ok = True
    for i in range(300):                       # Top-K insertion == stable sort by votes
        cands = [(int(t), int(r), int(v)) for t, r, v in
                 zip(rng.integers(0, 180, 80), rng.integers(0, 735, 80), rng.integers(0, 120, 80))]
        kk = [1, 4, 32][i % 3]
        ref = sorted([x for x in cands if x[2] > FLOOR], key=lambda x: -x[2])[:kk]
        got = [(t, a_, v) for v, t, a_ in topk(cands, kk) if v > 0]
        tk_ok &= got == ref
    check('Top-K insertion (strict >) == stable sort, earlier wins ties and the last seat', tk_ok)
    top = topk([(1, 1, 90), (2, 2, 90)], 1)
    check('two 90-vote peaks for the last seat: the earlier one keeps it', top[0][1] == 1)
    top = [(400, 0, 0), (100, 0, 0), (99, 0, 0), (61, 0, 0), (0, -1, -1)]
    check('n_valid: votes > 60 and 4*votes >= top[0] -> 2', n_valid(top) == 2)

    cands = [(5, 1, 90), (80, 2, 300), (100, 3, 200), (150, 4, 120)]
    check('theta skip 70..110 keeps theta 5 and 150; lo > hi (reset 1, 0) skips nothing',
          [c[0] for c in skip_theta(cands, (70, 110))] == [5, 150] and skip_theta(cands) == cands
          and skip_theta(cands, (110, 70)) == cands)

    print('SELFTEST ' + ('PASS' if ok else 'FAIL'))
    return ok


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('lut'); p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--src', required=True); p.add_argument('--out', required=True)
    p.add_argument('--max', type=int, default=0)
    p.add_argument('--y-cut-top', type=int, default=0); p.add_argument('--y-cut-bot', type=int, default=719)
    p.add_argument('--win', type=int, nargs='+', default=[5], help='peak windows; several -> panels stacked top to bottom')
    p.add_argument('--border', choices=('zero', 'wrap'), default='zero')
    p.add_argument('--theta-skip', type=int, nargs=2, metavar=('LO', 'HI'), default=list(THETA_SKIP_RESET))
    p.add_argument('--k', type=int, default=K_TOP)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    if a.cmd == 'lut':
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w', newline='\n') as f:
            for c, s in zip(C_LUT, S_LUT):     # one line per theta: {C[15:0], S[15:0]}
                f.write(f'{int(c) & 0xFFFF:04x}{int(s) & 0xFFFF:04x}\n')
        print(f'wrote {N_THETA} lines to {a.out}')
        return
    import cv2
    files = sorted(x for x in os.listdir(a.src) if x.lower().endswith(('.jpg', '.png')))
    if a.max:
        files = files[:a.max]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'peaks.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['image', 'win', 'T_high', 'n_edge', 'n_valid', 'rank', 'theta_deg', 'rho_addr', 'rho_px', 'votes'])
        for name in files:
            bgr = cv2.imread(os.path.join(a.src, name))
            edge, t = edges_from_rgb(bgr[:, :, ::-1])
            panels = []
            for wn in a.win:
                r = hough(edge, (a.y_cut_top, a.y_cut_bot), a.border, wn, k=a.k, theta_skip=tuple(a.theta_skip))
                for i, (v, th, ad) in enumerate(r['top']):
                    if v:
                        wr.writerow([name, wn, t, int(edge.sum()), r['n_valid'], i, th, ad, 2 * (ad - RHO_OFF), v])
                img = bgr.copy()
                img[edge] = (0, 0, 255)
                img[:a.y_cut_top] //= 2
                img[a.y_cut_bot + 1:] //= 2
                for i, (v, th, ad) in enumerate(r['top'][:r['n_valid']]):
                    p0, p1 = line_points(th, ad)
                    cv2.line(img, p0, p1, (0, 255, 0), 4 if i == 0 else 2, cv2.LINE_AA)
                cv2.putText(img, f'{wn}x{wn}: {r["n_valid"]} lines', (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.6, (255, 255, 255), 4, cv2.LINE_AA)
                panels.append(img)
            cv2.imwrite(os.path.join(a.out, os.path.splitext(name)[0] + '_hough.jpg'), np.vstack(panels))
            print(f'{name}: T_high={t} edges={int(edge.sum())} n_valid={r["n_valid"]} top={r["top"][0]}')


if __name__ == '__main__':
    main()
