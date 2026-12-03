"""Golden model for the NMS IP (non-maximum suppression = the edge-thinning step of Canny), bit-exact.

Place in the chain (decided 2026-12-02):
    gray -> Sobel IP -> NMS IP -> double threshold -> hysteresis -> Hough
  The NMS IP is a separate IP with its own output skid buffer. It is tested together with the Sobel IP
  in one testbench (gray pixels in, NMS beats out). gen / check for that testbench come with the testbench;
  this file has the function and its selftest.

Function (decisions 2026-12-02):
  Input beat  = TDATA of the Sobel IP for pixel (x, y): {3'b0, dir[1:0], L1[10:0]} (see sobel_golden.py).
  Output beat = {5'b0, L1[10:0]} when the pixel is kept, 16'd0 when it is suppressed.
  One output beat per input beat; TUSER (SOF) and TLAST (EOF) stay on the same pixel.
  The centre c = L1(x, y) is compared with the L1 of the two neighbours that its dir names:
      dir  first neighbour           second neighbour
      0    left       (x-1, y)       right        (x+1, y)
      1    top        (x, y-1)       bottom       (x, y+1)
      2    top-left   (x-1, y-1)     bottom-right (x+1, y+1)
      3    top-right  (x+1, y-1)     bottom-left  (x-1, y+1)
  The pixel is kept when  c > first  and  c >= second.
  "first" = the neighbour that comes earlier in raster order (the row above, or the left on the same row).
  So of two equal pixels next to each other on the compared line, the earlier one is kept.
    - dir 0 and 1 follow cv2.Canny exactly.
    - dir 2 and 3 differ from cv2.Canny, which keeps only when c > both (it suppresses BOTH of two equal
      pixels on a diagonal). Decision 2026-12-02: '>' on the first, '>=' on the second, like dir 0 and 1.
  Neighbours outside the frame count as 0 (decision 2026-12-02; cv2.Canny does the same).
  There is no threshold here. The next stage keeps a pixel when (output > T); "NMS, then output > T"
  marks the same pixels as cv2.Canny's "L1 > T and NMS keeps it".
  A flat pixel (L1 = 0) always gives 0. The output is either 0 or the input L1 (even, 0..1530).

Usage (from the repo root):
    python golden/nms_golden.py selftest [--seed 1]

What selftest checks:
  1. numpy version (shifted arrays) == plain-loop version, on Sobel outputs of random images and on random
     (L1, dir) arrays with many equal values (ties), both diagonal rules, sizes 1..12.
  2. With the sectors and the diagonal rule of OpenCV (tan 22.5 = 13573 / 2^15, diagonal '>' on both sides),
     (output > T) == cv2.Canny(dx, dy, T, T) for T = 0, 50, 200: checks the neighbour positions, the
     tie rule of dir 0 / 1 and the border = 0 against OpenCV.
  3. Small hand-worked cases (listed in cmd_selftest) and the edge pictures of sobel_golden.
  INFO lines: how many pixels the two decisions of the project (shift-add sectors, diagonal '>='
  on the second neighbour) change compared with cv2.Canny.
"""
import argparse
import sys

import numpy as np

from sobel_golden import (DIR_D_TLBR, DIR_D_TRBL, DIR_H, DIR_SHIFT, DIR_V, L1_MAX, TG22,
                          make_image, sobel_dir, sobel_gxgy, sobel_tdata)

L1_MASK = (1 << DIR_SHIFT) - 1             # TDATA[10:0]
DIAG_RULES = ("ours", "cv")                # ours: '>' first, '>=' second;  cv: '>' on both (cv2.Canny)

# (dx, dy) of the (first, second) neighbour for each dir. first = earlier in raster order.
NEIGHBOURS = {
    DIR_H:      ((-1, 0), (1, 0)),         # left,      right
    DIR_V:      ((0, -1), (0, 1)),         # top,       bottom
    DIR_D_TLBR: ((-1, -1), (1, 1)),        # top-left,  bottom-right
    DIR_D_TRBL: ((1, -1), (-1, 1)),        # top-right, bottom-left
}


# ---------------------------------------------------------------- golden function

def split_tdata(t):
    """Sobel TDATA -> (L1, dir) arrays."""
    t = np.asarray(t, dtype=np.int64)
    return t & L1_MASK, (t >> DIR_SHIFT) & 3


def nms_keep(l1, d, diag="ours"):
    """True where the pixel is kept. l1, d: H x W int arrays (H, W >= 1). Outside the frame = 0."""
    l1 = np.asarray(l1, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    m = np.pad(l1, 1, mode="constant")    # one ring of 0 around the frame
    h, w = l1.shape

    def shifted(dx, dy):                  # shifted(dx, dy)[y, x] = L1(x + dx, y + dy), 0 outside
        return m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]

    conds = [d == k for k in NEIGHBOURS]
    first = np.select(conds, [shifted(*NEIGHBOURS[k][0]) for k in NEIGHBOURS])
    second = np.select(conds, [shifted(*NEIGHBOURS[k][1]) for k in NEIGHBOURS])
    keep = (l1 > first) & (l1 >= second)
    if diag == "cv":
        keep = np.where(d >= DIR_D_TLBR, (l1 > first) & (l1 > second), keep)
    elif diag != "ours":
        raise ValueError(diag)
    return keep


def nms_out(l1, d, diag="ours"):
    """Output L1 of every pixel: L1 if kept, else 0."""
    return np.where(nms_keep(l1, d, diag), np.asarray(l1, dtype=np.int64), 0)


def nms_tdata_from_sobel(t, diag="ours"):
    """Output TDATA of the NMS IP for a whole frame of Sobel TDATA (H x W)."""
    l1, d = split_tdata(t)
    return nms_out(l1, d, diag)


def nms_tdata(img):
    """Output TDATA of the chain Sobel IP -> NMS IP for a gray image (what the chain testbench expects)."""
    return nms_tdata_from_sobel(sobel_tdata(img))


def nms_loop(l1, d, diag="ours"):
    """Second, independent implementation (plain loops, explicit bounds check). Used by selftest only."""
    h, w = l1.shape
    out = np.zeros((h, w), dtype=np.int64)

    def at(x, y):
        return int(l1[y, x]) if 0 <= x < w and 0 <= y < h else 0

    for y in range(h):
        for x in range(w):
            c, k = int(l1[y, x]), int(d[y, x])
            (dx1, dy1), (dx2, dy2) = NEIGHBOURS[k]
            a, b = at(x + dx1, y + dy1), at(x + dx2, y + dy2)
            if diag == "cv" and k in (DIR_D_TLBR, DIR_D_TRBL):
                keep = c > a and c > b
            else:
                keep = c > a and c >= b
            out[y, x] = c if keep else 0
    return out


# ---------------------------------------------------------------- selftest

def cmd_selftest(a):
    fails = 0

    def report(name, ok):
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1

    rng = np.random.default_rng(a.seed)

    # 1. two implementations
    imgs = [rng.integers(0, 256, size=(int(rng.integers(2, 13)), int(rng.integers(2, 13))), dtype=np.uint8)
            for _ in range(200)]
    ok = True
    for im in imgs:
        l1, d = split_tdata(sobel_tdata(im))
        for rule in DIAG_RULES:
            ok &= np.array_equal(nms_out(l1, d, rule), nms_loop(l1, d, rule))
    report("200 random images 2..12, Sobel then NMS: numpy == plain loops (both diagonal rules)", ok)
    ok = True
    for _ in range(300):
        h, w = int(rng.integers(1, 13)), int(rng.integers(1, 13))
        l1 = 2 * rng.integers(0, 4, size=(h, w))           # values 0, 2, 4, 6: many equal neighbours
        d = rng.integers(0, 4, size=(h, w))
        for rule in DIAG_RULES:
            ok &= np.array_equal(nms_out(l1, d, rule), nms_loop(l1, d, rule))
    report("300 random (L1 in {0,2,4,6}, any dir) arrays 1..12 x 1..12, many ties: numpy == plain loops", ok)

    # 2. OpenCV, with the OpenCV sectors and diagonal rule
    try:
        import cv2
    except ImportError:
        cv2 = None
    tests = imgs[:100] + [rng.integers(0, 256, size=(40, 64), dtype=np.uint8) for _ in range(5)]
    tests += [make_image(k, 16, 12, rng) for k in ("vedge", "hedge", "diag", "flat")]
    if cv2 is None:
        print("  [SKIP] OpenCV not installed: no comparison with cv2.Canny")
    else:
        same = True
        diff_dir = diff_diag = n_px = 0
        for im in tests:
            gx, gy = sobel_gxgy(im)
            l1 = np.abs(gx).astype(np.int64) + np.abs(gy)
            d_cv, d_ours = sobel_dir(gx, gy, TG22, 15), sobel_dir(gx, gy)
            out_cv = nms_out(l1, d_cv, "cv")
            for thr in (0, 50, 200):
                ref = cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), thr, thr, L2gradient=False) > 0
                same &= np.array_equal(ref, out_cv > thr)
            diff_dir += int(((nms_out(l1, d_ours, "cv") > 0) != (out_cv > 0)).sum())
            diff_diag += int(((nms_out(l1, d_cv, "ours") > 0) != (out_cv > 0)).sum())
            n_px += l1.size
        report(f"OpenCV sectors + diagonal '>' on both sides: (output > T) == cv2.Canny(dx, dy, T, T), "
               f"{len(tests)} images, T = 0, 50, 200 (neighbours, tie rule of dir 0/1, border 0)", same)
        print(f"  [INFO] on those {len(tests)} images ({n_px} pixels), compared with cv2.Canny (T = 0): "
              f"shift-add sectors change {diff_dir} pixels, diagonal '>=' on the second changes {diff_diag}")

    # 3. hand-worked cases: (L1 rows, dir, rule) -> expected output rows
    cases = [
        ("1 row 5 9 7, dir 0: only the peak stays",                [[5, 9, 7]], 0, "ours", [[0, 9, 0]]),
        ("1 row 6 6 6, dir 0: the first of equal pixels stays",     [[6, 6, 6]], 0, "ours", [[6, 0, 0]]),
        ("2 x 2 all 4, dir 1: top row stays (above it = 0)",       [[4, 4], [4, 4]], 1, "ours", [[4, 4], [0, 0]]),
        ("2 x 2 all 4, dir 2: only bottom-right goes (top-left = 4)", [[4, 4], [4, 4]], 2, "ours", [[4, 4], [4, 0]]),
        ("2 x 2 all 4, dir 2, OpenCV rule: top-left goes too",     [[4, 4], [4, 4]], 2, "cv", [[0, 4], [4, 0]]),
        ("2 x 2 all 4, dir 3: only bottom-left goes (top-right = 4)", [[4, 4], [4, 4]], 3, "ours", [[4, 4], [0, 4]]),
        ("3 x 3, two equal 8 on a diagonal (dir 2), rest 0: the upper 8 stays",
         [[0, 0, 0], [0, 8, 0], [0, 0, 8]], 2, "ours", [[0, 0, 0], [0, 8, 0], [0, 0, 0]]),
        ("same 3 x 3, OpenCV rule: both 8 go (the diagonal line is cut)",
         [[0, 0, 0], [0, 8, 0], [0, 0, 8]], 2, "cv", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
    ]
    ok = True
    for name, rows, dval, rule, want in cases:
        l1 = np.array(rows, dtype=np.int64)
        got = nms_out(l1, np.full(l1.shape, dval), rule)
        good = got.tolist() == want and nms_loop(l1, np.full(l1.shape, dval), rule).tolist() == want
        if not good:
            print(f"         {name}: got {got.tolist()}, want {want}")
        ok &= good
    report(f"{len(cases)} hand-worked cases (1-row frames, ties, border 0, both diagonal rules)", ok)

    w, h = 8, 6
    v = nms_tdata(make_image("vedge", w, h, rng))
    hz = nms_tdata(make_image("hedge", w, h, rng))
    want_v = np.zeros((h, w), dtype=np.int64)
    want_v[:, w // 2 - 1] = 1020                          # L1 = 1020 on x = 3 and 4: x = 3 stays
    want_h = np.zeros((h, w), dtype=np.int64)
    want_h[h // 2 - 1, :] = 1020                          # L1 = 1020 on y = 2 and 3: y = 2 stays
    report("8 x 6 vertical edge -> one column (x = 3); horizontal edge -> one row (y = 2); flat -> all 0",
           np.array_equal(v, want_v) and np.array_equal(hz, want_h)
           and not nms_tdata(make_image("flat", w, h, rng)).any())

    ok = True
    for im in imgs:
        t = sobel_tdata(im)
        out = nms_tdata_from_sobel(t)
        l1 = t & L1_MASK
        ok &= bool(np.all((out == 0) | (out == l1))) and int(out.max()) <= L1_MAX and not (out >> DIR_SHIFT).any()
    report("output is 0 or the input L1, <= 1530, bits 15..11 = 0 (200 random images)", ok)

    print("selftest: PASS" if fails == 0 else f"selftest: FAIL ({fails})")
    return 0 if fails == 0 else 1


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    return {"selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())