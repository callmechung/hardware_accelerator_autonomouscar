"""Golden model for the threshold step of Flow A, bit-exact: histogram + Otsu (T_high), T_low, double threshold
and hysteresis. It also models the four histogram sources that Step 6A compares (decision 1 is still open).

Place in the chain (decided 2026-12-01 .. 12-03):
    gray -> Sobel IP -> NMS IP -> double threshold (T_high, T_low, '>') -> hysteresis -> Hough
  T_high comes from a histogram of frame k and is used for frame k+1 (1-frame delay). A still image has no
  frame before it, so golden/img_thresh.py uses the T of the image itself.

Decided, modelled here:
  - The values counted are L1 = |Gx| + |Gy| (0..1530) or the NMS output (0 or L1). Both are always even.
  - Otsu without division. For every candidate t (class 0 = bins <= t):
        N0 = sum of h(b) for b <= t      S0 = sum of b*h(b) for b <= t
        N  = sum of h(b)                 S  = sum of b*h(b)                N1 = N - N0
        f(t) = (S*N0 - N*S0)^2 / (N0*N1)          (f = N^2 * between-class variance)
    t is valid only when N0 > 0 and N1 > 0. Two candidates are compared by cross-multiplication
    (num_a * den_b > num_b * den_a): no division, no rounding.
  - T_high in L1 units = the largest even value of class 0:  T_high = ((t + 1) << shift) - 2.
    With shift = 1 this is 2*t, the number cv2.threshold(THRESH_OTSU) returns on 16-bit data.
  - Double threshold on the NMS output v (the comparisons are '>'):
        strong (2)  v > T_high
        weak   (1)  T_low < v <= T_high
        none   (0)  v <= T_low
  - Hysteresis keeps strong pixels and the weak pixels joined to a strong one (8 neighbours).

Open (Step 6A), so they are options here; the defaults only make the simulations run:
  - Histogram source, decision 1. The four cases, CASES:
        sobel_keep0   Sobel L1 of every pixel
        sobel_drop0   Sobel L1 of the pixels with L1 > 0
        nms_keep0     NMS output of every pixel (about 72 % are 0)
        nms_drop0     NMS output of the pixels NMS keeps (value > 0)
    drop0 takes the zeros out before the histogram (shift = 1: the same as h(0) = 0; S does not change).
    T_high is always applied to the NMS output; only the histogram that gives it changes.
  - Bin size, decision 3: bin = value >> shift. shift 1 -> 766 bins (no loss, default), 2 -> 383, 3 -> 192.
  - Tie rule for equal f: "first" = smallest t (like cv2, default), "last" = largest t.
  - T_low = floor(T_high * a / b) with a/b in LOW_RULES: "1/2" (default), "2/5" (MATLAB edge), "1/3".
  - Hysteresis, K stages (K >= 1, default 1) or exact (K = 0):
        stage k:  S_k = S_(k-1) | (weak & N8(S_(k-1))),  S_0 = strong,  edges = S_K
        N8 = "one of the 8 neighbours is in S"; outside the frame counts as not strong.
      Each stage is a pure 3x3 window on the labels of the stage before (no feedback inside a stage), the
      form a streaming stage can take; one stage reaches one more pixel along a weak chain.
      K = 0 repeats the stage until nothing changes: exact hysteresis, as in cv2.Canny.

Usage (from D:\\autocar\\fpga_ip, venv on):
    python golden/thresh_golden.py selftest [--seed 1]
The runner golden/img_thresh.py imports this file (images: T, double threshold, hysteresis, pictures).

What selftest checks:
   1. Hand case for Otsu with a tie: first -> T = 2, last -> T = 4.
   2. otsu_bin() == an independent exact version (Fraction, class weights and means), random histograms.
   3. otsu_bin() == cv2.threshold(THRESH_OTSU) on 16-bit data (if OpenCV is installed); another t than cv2
      is accepted only on an exact tie (cv2 works in floating point).
   4. drop0 == histogram of the values > 0 (all shifts) == h(0) set to 0 (shift 1).
   5. No valid t (all zero, one value only, empty after drop0) -> None.
   6. Chain gray -> Sobel -> NMS -> four T_high on synthetic images: T even, 0..1528, agrees with cv2.
   7. T_low of the three rules, by hand.
   8. Double threshold by hand ('>' on both thresholds).
   9. Hysteresis by hand: chain of weak pixels (K = 1, 2, exact), diagonal neighbour, no wrap at the border.
  10. K-stage hysteresis == a plain-loop version, random label maps, K = 1..3.
  11. Double threshold + exact hysteresis on NMS with OpenCV sectors and diagonal rule
      == cv2.Canny(dx, dy, T_low, T_high) (if OpenCV is installed).
Python 3.10 syntax; every array has an explicit dtype (NumPy 1.26 and 2.x give the same results).
"""
import argparse
import sys
from fractions import Fraction

import numpy as np

from gray_core_golden import COEFS, gray                                   # bit-exact gray step
from sobel_golden import L1_MAX, TG22, make_image, sobel_dir, sobel_gxgy, sobel_tdata   # bit-exact Sobel
from nms_golden import nms_out, split_tdata                                # bit-exact NMS step

CASES = ("sobel_keep0", "sobel_drop0", "nms_keep0", "nms_drop0")
SHIFTS = (1, 2, 3)                 # bins: 766, 383, 192
TIES = ("first", "last")
LOW_RULES = {"1/2": (1, 2), "2/5": (2, 5), "1/3": (1, 3)}
NONE, WEAK, STRONG = 0, 1, 2


# ---------------------------------------------------------------- histogram + Otsu

def nbins(shift=1):
    return (L1_MAX >> shift) + 1


def histogram(values, shift=1, drop0=False):
    """Histogram of L1-like values (even, 0..1530). bin = value >> shift. drop0: zeros are not counted."""
    v = np.asarray(values, dtype=np.int64).ravel()
    if v.size and (int(v.min()) < 0 or int(v.max()) > L1_MAX or bool((v & 1).any())):
        raise ValueError("values must be even and in 0..1530 (Sobel L1 or NMS output)")
    if drop0:
        v = v[v > 0]
    return np.bincount(v >> shift, minlength=nbins(shift)).astype(np.int64)


def otsu_candidates(h):
    """[(t, num, den)] for every valid t, with f(t) = num / den. Python ints: num needs about 96 bits."""
    h = [int(c) for c in np.asarray(h, dtype=np.int64)]
    n = sum(h)
    s = sum(b * c for b, c in enumerate(h))
    n0 = s0 = 0
    cands = []
    for t, c in enumerate(h):
        n0 += c
        s0 += t * c
        n1 = n - n0
        if n0 == 0 or n1 == 0:
            continue
        d = s * n0 - n * s0
        cands.append((t, d * d, n0 * n1))
    return cands


def otsu_bin(h, tie="first"):
    """Otsu on a histogram, in integers. Returns (t, ties): t = best bin (class 0 = bins <= t), or None when
    no t is valid; ties = how many t share the largest f. One pass in t order, like the hardware scan:
    "first" replaces the best only when f is larger, "last" also when it is equal."""
    if tie not in TIES:
        raise ValueError(tie)
    best = None
    cands = otsu_candidates(h)
    for t, num, den in cands:
        if best is None:
            best = (t, num, den)
            continue
        lhs, rhs = num * best[2], best[1] * den
        if lhs > rhs or (tie == "last" and lhs == rhs):
            best = (t, num, den)
    if best is None:
        return None, 0
    ties = sum(1 for _, num, den in cands if num * best[2] == best[1] * den)
    return best[0], ties


def bin_to_t(t, shift=1):
    """Best bin -> T_high in L1 units (the largest even value of class 0). Strong when value > T_high."""
    return None if t is None else ((t + 1) << shift) - 2


def case_values(case, l1, out):
    """The array a case counts: Sobel L1 or NMS output."""
    if case not in CASES:
        raise ValueError(case)
    return l1 if case.startswith("sobel") else out


def thresholds(l1, out, shift=1, tie="first"):
    """{case: (T_high, ties)} for the four sources. T_high in L1 units, None when no t is valid."""
    res = {}
    for c in CASES:
        h = histogram(case_values(c, l1, out), shift, drop0=c.endswith("drop0"))
        t, ties = otsu_bin(h, tie)
        res[c] = (bin_to_t(t, shift), ties)
    return res


# ---------------------------------------------------------------- T_low, double threshold, hysteresis

def t_low_of(t_high, rule="1/2"):
    """T_low = floor(T_high * a / b). None stays None."""
    a, b = LOW_RULES[rule]
    return None if t_high is None else (t_high * a) // b


def double_threshold(out, t_high, t_low):
    """Labels of the NMS output: STRONG (v > T_high), WEAK (T_low < v <= T_high), NONE. int64 array.
    T_high = None (no threshold yet) gives all NONE."""
    v = np.asarray(out, dtype=np.int64)
    if t_high is None:
        return np.zeros(v.shape, dtype=np.int64)
    if t_low > t_high:
        raise ValueError("T_low must be <= T_high")
    return np.where(v > t_high, STRONG, np.where(v > t_low, WEAK, NONE)).astype(np.int64)


def any8(s):
    """True where at least one of the 8 neighbours is True. Outside the frame = False."""
    h, w = s.shape
    p = np.pad(s, 1, mode="constant")
    r = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                r |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return r


def hysteresis(labels, k=1):
    """Edge map (bool). k >= 1: k window stages; k = 0: repeat until nothing changes (exact)."""
    lab = np.asarray(labels, dtype=np.int64)
    s = lab == STRONG
    weak = lab == WEAK
    n = 0
    while k == 0 or n < k:
        nxt = s | (weak & any8(s))
        n += 1
        if k == 0 and np.array_equal(nxt, s):
            break
        s = nxt
    return s


def binarize(out, t_high, low_rule="1/2", k=1):
    """NMS output -> (T_low, labels, edges) with T_high given."""
    t_low = t_low_of(t_high, low_rule)
    lab = double_threshold(out, t_high, t_low)
    return t_low, lab, hysteresis(lab, k)


def chain(rgb, coef="709"):
    """rgb: H x W x 3 array (R, G, B), 0..255. Returns (y, l1, out): gray, Sobel L1, NMS output (int64)."""
    rgb = np.asarray(rgb, dtype=np.int64)
    y = gray(rgb[..., 0], rgb[..., 1], rgb[..., 2], COEFS[coef])
    l1, d = split_tdata(sobel_tdata(y))
    return y, l1, nms_out(l1, d)


# ---------------------------------------------------------------- OpenCV helpers (information only)

def cv2_t(cv2, values, drop0):
    """T from cv2.threshold(THRESH_OTSU) on 16-bit data, or None for an empty array."""
    v = np.asarray(values, dtype=np.int64).ravel()
    if drop0:
        v = v[v > 0]
    if v.size == 0:
        return None
    thr, _ = cv2.threshold(v.reshape(1, -1).astype(np.uint16), 0, 65535, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return int(thr)


def agrees_with_cv2(h, t, t_cv):
    """True when cv2's threshold (16-bit, shift = 1) gives the same class split as bin t, or an exactly
    equal f (cv2 compares floats, so on an exact tie it may pick another t)."""
    if t is None or t_cv is None:
        return t is None and t_cv in (None, 0)
    b_cv = t_cv >> 1
    if b_cv == t:
        return True
    f = {tt: (num, den) for tt, num, den in otsu_candidates(h)}
    return b_cv in f and f[b_cv][0] * f[t][1] == f[t][0] * f[b_cv][1]


# ---------------------------------------------------------------- independent versions (selftest only)

def otsu_fraction(h, tie="first"):
    """Exact Otsu with Fractions, from class weights and means: w0 * w1 * (m0 - m1)^2."""
    h = [int(c) for c in h]
    n = sum(h)
    best_t, best_v = None, None
    for t in range(len(h)):
        n0 = sum(h[:t + 1])
        n1 = n - n0
        if n0 == 0 or n1 == 0:
            continue
        m0 = Fraction(sum(b * h[b] for b in range(t + 1)), n0)
        m1 = Fraction(sum(b * h[b] for b in range(t + 1, len(h))), n1)
        v = Fraction(n0, n) * Fraction(n1, n) * (m0 - m1) ** 2
        if best_v is None or v > best_v or (tie == "last" and v == best_v):
            best_t, best_v = t, v
    return best_t


def hysteresis_loop(labels, k):
    """K window stages with plain loops and explicit bounds (selftest only)."""
    lab = [[int(v) for v in row] for row in np.asarray(labels)]
    h, w = len(lab), len(lab[0])
    s = [[v == STRONG for v in row] for row in lab]
    for _ in range(k):
        nxt = [row[:] for row in s]
        for y in range(h):
            for x in range(w):
                if lab[y][x] == WEAK and not s[y][x]:
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yy, xx = y + dy, x + dx
                            if (dx or dy) and 0 <= yy < h and 0 <= xx < w and s[yy][xx]:
                                nxt[y][x] = True
        s = nxt
    return np.array(s, dtype=bool)


# ---------------------------------------------------------------- selftest

def cmd_selftest(a):
    fails = 0

    def report(name, ok):
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1

    rng = np.random.default_rng(a.seed)
    try:
        import cv2                                                           # optional
    except ImportError:
        cv2 = None
        print("  [INFO] OpenCV not installed: checks 3, 11 and the cv2 part of 6 are skipped")

    # 1. hand case: 8 pixels 0, 0, 2, 2, 2, 6, 8, 8 -> bins 0, 0, 1, 1, 1, 3, 4, 4 (bin 2 is empty)
    h = histogram(np.array([0, 0, 2, 2, 2, 6, 8, 8], dtype=np.int64))[:5]
    t1, n1 = otsu_bin(h, "first")
    t2, n2 = otsu_bin(h, "last")
    report("1. Otsu hand case: h = [2, 3, 0, 1, 2], f(1) = f(2) -> first T = 2, last T = 4, 2 ties",
           list(h) == [2, 3, 0, 1, 2] and (bin_to_t(t1), bin_to_t(t2), n1, n2) == (2, 4, 2, 2))

    # 2. integer version == Fraction version
    ok = True
    n_tie = 0
    for _ in range(300):
        nb = int(rng.integers(2, 40))
        hh = rng.integers(0, 6, size=nb) * (rng.random(nb) < 0.6)
        for tie in TIES:
            t, ties = otsu_bin(hh, tie)
            ok &= t == otsu_fraction(hh, tie)
            n_tie += ties > 1
    report(f"2. integer Otsu == Fraction Otsu, 300 random histograms x 2 tie rules ({n_tie} with a tie)", ok)

    # 3. == cv2 on 16-bit data
    if cv2 is not None:
        ok = True
        n_cv_tie = 0
        for _ in range(200):
            n = int(rng.integers(1, 400))
            top = int(rng.integers(1, nbins()))
            v = rng.integers(0, top + 1, size=n) * 2
            v[rng.random(n) < rng.random()] = 0
            for drop0 in (False, True):
                hh = histogram(v, drop0=drop0)
                t, _ = otsu_bin(hh)
                t_cv = cv2_t(cv2, v, drop0)
                good = agrees_with_cv2(hh, t, t_cv)
                ok &= good
                n_cv_tie += good and t is not None and t_cv is not None and (t_cv >> 1) != t
        report(f"3. integer Otsu == cv2 THRESH_OTSU (16-bit), 200 arrays x keep0/drop0 "
               f"({n_cv_tie} exact ties where cv2 took another t)", ok)

    # 4. drop0
    ok = True
    for _ in range(100):
        v = rng.integers(0, 766, size=int(rng.integers(1, 300))) * 2
        v[rng.random(v.size) < 0.5] = 0
        for shift in SHIFTS:
            ok &= np.array_equal(histogram(v, shift, drop0=True), histogram(v[v > 0], shift))
        h0 = histogram(v)
        h0[0] = 0
        ok &= np.array_equal(histogram(v, drop0=True), h0)
    report("4. drop0 == histogram of the values > 0 (all shifts) == h(0) set to 0 (shift 1)", ok)

    # 5. no valid t
    z = np.zeros(50, dtype=np.int64)
    report("5. no valid t: all zero, one value only, empty after drop0 -> None",
           otsu_bin(histogram(z))[0] is None and otsu_bin(histogram(z + 300))[0] is None
           and otsu_bin(histogram(z, drop0=True))[0] is None)

    # 6. whole chain on synthetic images
    ok = ok_cv = True
    contents = ("random", "random", "vedge", "hedge", "diag", "flat")
    for k in range(24):
        w, hgt = int(rng.integers(3, 40)), int(rng.integers(3, 30))
        img = make_image(contents[k % len(contents)], w, hgt, rng)
        if k % 3 == 0:                                              # smooth image: many different values
            img = np.cumsum(rng.integers(0, 3, size=(hgt, w)), axis=1).clip(0, 255).astype(np.uint8)
        _, l1, out = chain(np.repeat(img[..., None], 3, axis=2))
        for c, (t_l1, _) in thresholds(l1, out).items():
            ok &= t_l1 is None or (t_l1 % 2 == 0 and 0 <= t_l1 <= L1_MAX - 2)
            if cv2 is not None:
                drop0 = c.endswith("drop0")
                vals = case_values(c, l1, out)
                ok_cv &= agrees_with_cv2(histogram(vals, drop0=drop0), None if t_l1 is None else t_l1 >> 1,
                                         cv2_t(cv2, vals, drop0))
    report("6. chain gray -> Sobel -> NMS -> 4 T_high on 24 synthetic images: T even, 0..1528", ok)
    if cv2 is not None:
        report("6. chain: every T_high agrees with cv2 (same split or exact tie)", ok_cv)

    # 7. T_low
    report("7. T_low of T_high = 144: 1/2 -> 72, 2/5 -> 57, 1/3 -> 48; of 146: 73, 58, 48; None -> None",
           [t_low_of(144, r) for r in ("1/2", "2/5", "1/3")] == [72, 57, 48]
           and [t_low_of(146, r) for r in ("1/2", "2/5", "1/3")] == [73, 58, 48] and t_low_of(None) is None)

    # 8. double threshold
    v = np.array([[0, 50, 52, 100, 102, 200]], dtype=np.int64)
    report("8. double threshold, T_high = 100, T_low = 50: [0 50 52 100 102 200] -> [0 0 1 1 2 2]",
           double_threshold(v, 100, 50).tolist() == [[0, 0, 1, 1, 2, 2]]
           and not double_threshold(v, None, None).any())

    # 9. hysteresis by hand
    row = np.array([[STRONG, WEAK, WEAK, WEAK, WEAK, NONE, WEAK]], dtype=np.int64)
    want = {1: [1, 1, 0, 0, 0, 0, 0], 2: [1, 1, 1, 0, 0, 0, 0], 0: [1, 1, 1, 1, 1, 0, 0]}
    ok = all(hysteresis(row, k).astype(int).tolist() == [want[k]] for k in want)
    diag = np.array([[STRONG, NONE], [NONE, WEAK]], dtype=np.int64)
    wrap = np.array([[WEAK, NONE, NONE, STRONG], [NONE, NONE, NONE, NONE]], dtype=np.int64)
    ok &= hysteresis(diag, 1).astype(int).tolist() == [[1, 0], [0, 1]]
    ok &= hysteresis(wrap, 0).astype(int).tolist() == [[0, 0, 0, 1], [0, 0, 0, 0]]
    report("9. hysteresis: S W W W W . W -> K=1 keeps 1 W, K=2 keeps 2, exact keeps 4; diagonal joins; "
           "no wrap at the border", ok)

    # 10. K stages == plain loops
    ok = True
    for _ in range(150):
        hh, ww = int(rng.integers(1, 13)), int(rng.integers(1, 13))
        lab = rng.choice([NONE, WEAK, STRONG], size=(hh, ww), p=[0.4, 0.45, 0.15]).astype(np.int64)
        for k in (1, 2, 3):
            ok &= np.array_equal(hysteresis(lab, k), hysteresis_loop(lab, k))
        ok &= np.array_equal(hysteresis(lab, 0), hysteresis_loop(lab, hh * ww))
    report("10. K-stage hysteresis (K = 1, 2, 3, exact) == plain-loop version, 150 random label maps", ok)

    # 11. double threshold + exact hysteresis == cv2.Canny (OpenCV sectors and diagonal rule)
    if cv2 is not None:
        ok = True
        imgs = [rng.integers(0, 256, size=(int(rng.integers(8, 48)), int(rng.integers(8, 64))),
                             dtype=np.uint8) for _ in range(20)]
        imgs += [np.cumsum(rng.integers(0, 4, size=(30, 50)), axis=1).clip(0, 255).astype(np.uint8)
                 for _ in range(10)]
        imgs += [make_image(c, 24, 18, rng) for c in ("vedge", "hedge", "diag", "flat")]
        pairs = ((50, 100), (20, 200), (0, 60), (100, 100), (150, 400))
        for im in imgs:
            gx, gy = sobel_gxgy(im)
            l1 = np.abs(gx).astype(np.int64) + np.abs(gy)
            out_cv = nms_out(l1, sobel_dir(gx, gy, TG22, 15), "cv")
            for t_lo, t_hi in pairs:
                ref = cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), t_lo, t_hi, L2gradient=False) > 0
                ok &= np.array_equal(ref, hysteresis(double_threshold(out_cv, t_hi, t_lo), 0))
        report(f"11. double threshold + exact hysteresis == cv2.Canny(dx, dy, T_low, T_high), {len(imgs)} images "
               f"x {len(pairs)} pairs (OpenCV sectors and diagonal rule)", ok)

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