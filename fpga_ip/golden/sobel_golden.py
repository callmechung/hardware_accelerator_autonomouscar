"""Golden model for the Sobel IP (sobel_wrapper), bit-exact.

Function (spec docs/sobel.docx):
  For every input pixel (x, y) of a W x H frame the IP outputs one beat:
    TDATA = {3'b0, dir[1:0], L1[10:0]},  L1 = |Gx| + |Gy|  (0..1530)
    Gx = (p[y-1][x+1] + 2 p[y][x+1] + p[y+1][x+1]) - (p[y-1][x-1] + 2 p[y][x-1] + p[y+1][x-1])
    Gy = (p[y+1][x-1] + 2 p[y+1][x] + p[y+1][x+1]) - (p[y-1][x-1] + 2 p[y-1][x] + p[y-1][x+1])
  Border: reflect-101 (OpenCV BORDER_REFLECT_101 = numpy.pad mode='reflect'): index -1 -> 1, W -> W-2.
  dir (decided 2026-12-02) = the pair of neighbours that NMS compares with the centre, with
  ax = |Gx|, ay = |Gy| and tan(a) = (a >> 2) + (a >> 3) + (a >> 5) + (a >> 7)  (~ a * tan 22.5 deg,
  each shift drops its low bits, exactly like the RTL):
    0  left - right               ay <= tan(ax)     (edge vertical; also a flat pixel)
    1  top - bottom               ax <= tan(ay)     (edge horizontal)
    2  top-left - bottom-right    otherwise, Gx and Gy have the same sign
    3  top-right - bottom-left    otherwise, Gx and Gy have opposite signs
  The sectors of cv2.Canny (tan 22.5 = 13573 / 2^15, no dropped bits) differ for 2 792 of the
  1 042 440 non-zero (ax, ay) pairs (selftest prints the count).
  TUSER = SOF on the beat of pixel (0, 0); TLAST = EOF on the beat of pixel (W-1, H-1).
  The golden works on whole images (numpy.pad + shifted sums). It does not model the line buffer or
  the window, so it shares no structure with the RTL.

Malformed frames (decisions 2026-11-26 and 2026-11-29):
  A frame is malformed when its TLAST comes at x != W-1 ("col"), or at the end of row 0 ("onerow").
  The IP takes that TLAST as EOF, pads the rest of the row, flushes and outputs W x R beats
  (R = number of rows started) with SOF on the first beat and EOF on the last one. sobel_err goes to 1
  at the handshake of that TLAST and stays 1 until reset. The next frame must come out right without a
  reset. TDATA of a malformed frame is not checked (bit 2 of the side digit = 1 in expected.hex);
  TUSER, TLAST and the number of beats are checked.

Usage (from the repo root):
    python golden/sobel_golden.py gen   --dir build/sobel [--seed 1] [--n 12] [--width 16] [--hmax 6]
                                         [--bad 0.25] [--bad-kind mix|col|onerow]
                                         [--pv 0.5] [--pr 0.5] [--cycles 65536]
    python golden/sobel_golden.py check --dir build/sobel [--dut out.hex]
    python golden/sobel_golden.py selftest [--seed 1]
(run_sim.py calls gen and check and passes --dir, --n, --seed, --pv, --pr. Here --n is the number of FRAMES.
 W is a synthesis parameter of the RTL: the testbench parameter W must equal --width; gen writes it to cfg.txt.)

Frames made by gen:
  Frame 0 is always well formed. A well-formed frame has H = 2..--hmax rows and one of these contents:
  random (most often), flat (L1 = 0 everywhere), vertical edge, horizontal edge, diagonal edge
  (reaches the largest value, L1 = 1530). About --bad of the other frames are malformed. With
  --bad-kind mix the malformed frames alternate col, onerow, col, ...; col puts the TLAST in a random row
  0..--hmax-1 at a random column x != W-1. Pixels of malformed frames are random.

Files written by gen (ASCII, LF line endings), one line per item:
    pix.hex       one input pixel per line, 2 hex digits (Y)
    side.hex      one input pixel per line, 1 hex digit: bit1 = TLAST (end of frame), bit0 = 0 (no TUSER in)
    valid.txt     one cycle per line, 0/1: "a source that is idle may start a new beat this cycle"
                  (once TVALID is up it stays up until the handshake). Probability = pv (0..1).
    ready.txt     one cycle per line, 0/1: value of m_axis_tready in that cycle. Probability = pr (0..1).
                  valid.txt and ready.txt have --cycles lines; the testbench wraps around if it runs out.
    expected.hex  one output beat per line, 5 hex digits: side digit, then TDATA (4 digits)
                  side digit: bit0 = TUSER (SOF), bit1 = TLAST (EOF),
                              bit2 = 1: do not compare TDATA (malformed frame; TDATA is written as 0000),
                              bit3 = 0
    cfg.txt       one "KEY value" per line, in this order:
                  W          width used by gen; the testbench stops with FAIL if its parameter W differs
                  FRAMES     number of frames;  BADFRAMES  number of malformed frames
                  BEATS_IN   lines in pix.hex;  BEATS_OUT  lines in expected.hex
                  ERR        value of sobel_err at the end (1 if there is a malformed frame)
                  ERR_BEAT   line of pix.hex (0-based) whose handshake must set sobel_err; -1 if none
                             (sobel_err stays 1 until reset, so only the first malformed frame shows)

The testbench writes one line to out.hex for every output handshake (m_axis_tvalid && m_axis_tready at a
rising edge of aclk, sample the pre-edge values), same 5-digit format with bit2 = 0:
    $fwrite(f, "%01h%04h\\n", {2'b00, m_axis_tlast, m_axis_tuser}, m_axis_tdata);
One line of expected.hex fits logic [19:0]: [18] = flag (do not compare TDATA), [17] = TLAST,
[16] = TUSER, [15:0] = TDATA. Compare TUSER and TLAST on every beat and TDATA only when [18] == 0.
Use !== so that an X coming out of the DUT counts as a mismatch, and treat a word that is still X after
$readmemh (file shorter than expected) as an error.
check compares out.hex with expected.hex line by line and names what differs (count, SOF, EOF, TDATA, X),
with the frame number and the (x, y) of the beat.

Constants set by Claude (change them freely): defaults of --n, --width, --hmax, --bad, --bad-kind, --pv,
--pr, --cycles, and the mix of frame contents (CONTENTS).
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

L1_MAX = 1530              # |Gx| + |Gy| <= 765 + 765
G_MAX = 1020               # |Gx|, |Gy| <= 4 * 255
TG22 = 13573               # round(tan(22.5 deg) * 2^15), as in OpenCV canny.cpp (selftest only)
DIR_SHIFT = 11             # TDATA[12:11] = dir
DIR_H, DIR_V, DIR_D_TLBR, DIR_D_TRBL = 0, 1, 2, 3
SIDE_TUSER = 1             # bit0 of the side digit
SIDE_TLAST = 2             # bit1
SIDE_NOCHECK = 4           # bit2: do not compare TDATA
CONTENTS = ("random", "random", "random", "flat", "vedge", "hedge", "diag")
BAD_KINDS = ("mix", "col", "onerow")


# ---------------------------------------------------------------- golden function

def sobel_gxgy(img):
    """Gx, Gy (int32, same shape as img) with reflect-101 borders. img: H x W, values 0..255, H, W >= 2."""
    p = np.pad(np.asarray(img, dtype=np.int32), 1, mode="reflect")
    tl, tc, tr = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]      # row above the centre
    ml, mr = p[1:-1, :-2], p[1:-1, 2:]                      # centre row (centre pixel has weight 0)
    bl, bc, br = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]         # row below the centre
    gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl)
    gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr)
    return gx, gy


def sobel_l1(img):
    """L1 = |Gx| + |Gy| for every pixel (int32 array, 0..1530)."""
    gx, gy = sobel_gxgy(img)
    return np.abs(gx) + np.abs(gy)


def tan_rshift(a):
    """(a >> 2) + (a >> 3) + (a >> 5) + (a >> 7): the RTL approximation of a * tan(22.5 deg)."""
    a = np.asarray(a, dtype=np.int64)
    return (a >> 2) + (a >> 3) + (a >> 5) + (a >> 7)


def sobel_dir(gx, gy, c=None, k=None):
    """dir 0..3 for every pixel (see the docstring). gx, gy: int arrays with the signs of sobel_gxgy.
    Default (c = None): the RTL rule with tan_rshift. With (c, k) = (13573, 15): exact rule of cv2.Canny,
    ay * 2^k < ax * c (no dropped bits); selftest only."""
    gx = np.asarray(gx, dtype=np.int64)
    gy = np.asarray(gy, dtype=np.int64)
    ax, ay = np.abs(gx), np.abs(gy)
    if c is None:
        lr0, tb0 = ay <= tan_rshift(ax), ax <= tan_rshift(ay)  # '<=': gx = 0 or gy = 0 is never diagonal
    else:
        lr0, tb0 = (ay << k) < ax * c, (ax << k) < ay * c
    lr = lr0 | ((ax == 0) & (ay == 0))                    # compare left - right (edge vertical, or flat)
    tb = ~lr & tb0                                        # compare top - bottom (edge horizontal)
    same = (gx ^ gy) >= 0                                 # same sign (both non-zero in the diagonal case)
    return np.where(lr, DIR_H, np.where(tb, DIR_V, np.where(same, DIR_D_TLBR, DIR_D_TRBL))).astype(np.int64)


def sobel_tdata(img):
    """TDATA of every pixel: (dir << 11) | L1 (int64 array)."""
    gx, gy = sobel_gxgy(img)
    l1 = np.abs(gx).astype(np.int64) + np.abs(gy)
    return (sobel_dir(gx, gy) << DIR_SHIFT) | l1


def nms_cv(gx, gy, thr, c=None, k=None):
    """NMS + one threshold (L1 > thr) driven by sobel_dir(c, k), with the neighbour rule of cv2.Canny:
    left/right and top/bottom: centre > first and >= second; diagonals: centre > both; outside = 0.
    Used by selftest only, to check dir against cv2.Canny(dx, dy, thr, thr)."""
    gx = np.asarray(gx, dtype=np.int64)
    gy = np.asarray(gy, dtype=np.int64)
    d = sobel_dir(gx, gy, c, k)
    m = np.pad(np.abs(gx) + np.abs(gy), 1, mode="constant")
    ctr = m[1:-1, 1:-1]
    left, right, top, bot = m[1:-1, :-2], m[1:-1, 2:], m[:-2, 1:-1], m[2:, 1:-1]
    tl, tr, bl, br = m[:-2, :-2], m[:-2, 2:], m[2:, :-2], m[2:, 2:]
    keep = np.select([d == DIR_H, d == DIR_V, d == DIR_D_TLBR, d == DIR_D_TRBL],
                     [(ctr > left) & (ctr >= right), (ctr > top) & (ctr >= bot),
                      (ctr > tl) & (ctr > br), (ctr > tr) & (ctr > bl)])
    return keep & (ctr > thr)


def _reflect101(i, n):
    if i < 0:
        return -i
    if i >= n:
        return 2 * (n - 1) - i
    return i


def sobel_l1_loop(img):
    """Second, independent implementation (plain loops, explicit index reflection). Used by selftest only."""
    kx = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
    ky = ((-1, -2, -1), (0, 0, 0), (1, 2, 1))
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            gx = gy = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    v = int(img[_reflect101(y + dy, h), _reflect101(x + dx, w)])
                    gx += kx[dy + 1][dx + 1] * v
                    gy += ky[dy + 1][dx + 1] * v
            out[y, x] = abs(gx) + abs(gy)
    return out


# ---------------------------------------------------------------- stimulus

def make_image(content, w, h, rng):
    if content == "random":
        return rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    if content == "flat":
        return np.full((h, w), int(rng.integers(0, 256)), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    if content == "vedge":
        return np.where(xx >= w // 2, 255, 0).astype(np.uint8)
    if content == "hedge":
        return np.where(yy >= h // 2, 255, 0).astype(np.uint8)
    if content == "diag":
        return np.where(xx + yy >= (w + h) // 2, 255, 0).astype(np.uint8)
    raise ValueError(content)


def make_frames(rng, n, w, hmax, bad, bad_kind):
    """List of frames. Good: {"kind": "good", "img", "content"}. Malformed: {"kind": "col"|"onerow", "pix", "rows"}."""
    frames, toggle = [], 0
    for f in range(n):
        if f > 0 and rng.random() < bad:
            if bad_kind == "mix":
                kind = ("col", "onerow")[toggle % 2]
                toggle += 1
            else:
                kind = bad_kind
            if kind == "col":
                r = int(rng.integers(0, hmax))            # row of the early TLAST, 0..hmax-1
                xt = int(rng.integers(0, w - 1))          # its column, 0..W-2 (never W-1)
                n_in, rows = r * w + xt + 1, r + 1
            else:                                         # onerow: one full row, TLAST at (W-1, 0)
                n_in, rows = w, 1
            frames.append({"kind": kind, "pix": rng.integers(0, 256, size=n_in, dtype=np.uint8), "rows": rows})
        else:
            h = int(rng.integers(2, hmax + 1))
            content = "random" if f == 0 else str(rng.choice(CONTENTS))
            frames.append({"kind": "good", "img": make_image(content, w, h, rng), "content": content})
    return frames


def build_streams(frames, w):
    """Input pixels, input side digits, expected (side, tdata) per output beat, index of the first bad TLAST."""
    pix, side, exp, err_beat = [], [], [], -1
    for fr in frames:
        if fr["kind"] == "good":
            img = fr["img"]
            p = img.reshape(-1)
            l1 = sobel_tdata(img).reshape(-1)
            n_out, flag = p.size, 0
        else:
            p = fr["pix"]
            if err_beat < 0:
                err_beat = len(pix) + p.size - 1
            n_out, flag = w * fr["rows"], SIDE_NOCHECK
            l1 = np.zeros(n_out, dtype=np.int32)
        pix.extend(int(v) for v in p)
        side.extend([0] * (p.size - 1) + [SIDE_TLAST])
        for i in range(n_out):
            s = flag | (SIDE_TUSER if i == 0 else 0) | (SIDE_TLAST if i == n_out - 1 else 0)
            exp.append((s, int(l1[i])))
    return pix, side, exp, err_beat


def write_lines(path, lines):
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def cmd_gen(a):
    if a.width < 2:
        sys.exit("gen: --width must be >= 2 (smallest frame is 2 x 2)")
    if a.hmax < 2:
        sys.exit("gen: --hmax must be >= 2")
    if a.n < 1:
        sys.exit("gen: --n (number of frames) must be >= 1")
    rng = np.random.default_rng(a.seed)
    frames = make_frames(rng, a.n, a.width, a.hmax, a.bad, a.bad_kind)
    pix, side, exp, err_beat = build_streams(frames, a.width)
    n_bad = sum(fr["kind"] != "good" for fr in frames)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / "pix.hex", [f"{v:02x}" for v in pix])
    write_lines(out / "side.hex", [f"{s:01x}" for s in side])
    write_lines(out / "expected.hex", [f"{s:01x}{v:04x}" for s, v in exp])
    write_lines(out / "valid.txt", [str(int(x)) for x in (rng.random(size=a.cycles) < a.pv)])
    write_lines(out / "ready.txt", [str(int(x)) for x in (rng.random(size=a.cycles) < a.pr)])
    write_lines(out / "cfg.txt", [f"W {a.width}", f"FRAMES {a.n}", f"BADFRAMES {n_bad}",
                                  f"BEATS_IN {len(pix)}", f"BEATS_OUT {len(exp)}",
                                  f"ERR {int(n_bad > 0)}", f"ERR_BEAT {err_beat}"])
    kinds = ", ".join(f"{fr['content']}(H={fr['img'].shape[0]})" if fr["kind"] == "good"
                      else f"BAD:{fr['kind']}(R={fr['rows']})" for fr in frames)
    print(f"gen: W {a.width}, {a.n} frames ({n_bad} malformed), {len(pix)} beats in, {len(exp)} beats out, "
          f"seed {a.seed}")
    print(f"     frames: {kinds}")
    print(f"     pv {a.pv}, pr {a.pr}, {a.cycles} cycles in valid/ready files, ERR_BEAT {err_beat}")
    return 0


# ---------------------------------------------------------------- check

def read_lines(path):
    return [ln.strip() for ln in Path(path).read_text(encoding="ascii").splitlines() if ln.strip()]


def read_cfg(path):
    cfg = {}
    for ln in read_lines(path):
        key, val = ln.split()
        cfg[key] = int(val)
    return cfg


def beat_positions(exp, w):
    """(frame, x, y) of every expected beat, counted from the SOF beats of expected.hex."""
    pos, f, k = [], -1, 0
    for s, _ in exp:
        if s & SIDE_TUSER:
            f, k = f + 1, 0
        pos.append((f, k % w, k // w))
        k += 1
    return pos


def compare(dut_lines, exp, w, show=10, quiet=False):
    """Number of problems found. exp: list of (side, tdata) ints; dut_lines: strings from out.hex."""
    def say(msg):
        if not quiet:
            print(msg)

    bad = 0
    if len(dut_lines) != len(exp):
        bad += 1
        say(f"check: beat count differs: DUT {len(dut_lines)}, expected {len(exp)}")
    pos = beat_positions(exp, w)
    for i, (d, (es, ev)) in enumerate(zip(dut_lines, exp)):
        names = []
        if len(d) != 5 or any(c not in "0123456789abcdefABCDEFxXzZ" for c in d):
            names.append("format")
        elif d[0] in "xXzZ":
            names.append("TUSER/TLAST = X")
        else:
            ds = int(d[0], 16)
            if ds & ~(SIDE_TUSER | SIDE_TLAST):
                names.append("format (side digit > 3)")
            if (ds ^ es) & SIDE_TUSER:
                names.append("TUSER (SOF)")
            if (ds ^ es) & SIDE_TLAST:
                names.append("TLAST (EOF)")
            if not es & SIDE_NOCHECK:
                if any(c in "xXzZ" for c in d[1:]):
                    names.append("TDATA = X")
                elif int(d[1:], 16) != ev:
                    names.append("TDATA")
        if names:
            bad += 1
            if bad <= show:
                f, x, y = pos[i]
                say(f"check: beat {i} (frame {f}, x {x}, y {y}): DUT {d}, expected {es:01x}{ev:04x}"
                    f"  field(s): {', '.join(names)}")
    return bad


def cmd_check(a):
    out = Path(a.out_dir)
    exp = [(int(ln[0], 16), int(ln[1:], 16)) for ln in read_lines(out / "expected.hex")]
    cfg = read_cfg(out / "cfg.txt")
    dut_path = Path(a.dut) if a.dut else out / "out.hex"
    if not dut_path.exists():
        print(f"check: FAIL, no DUT output file {dut_path}")
        return 1
    if cfg.get("BEATS_OUT") != len(exp):
        print(f"check: FAIL, cfg.txt says BEATS_OUT {cfg.get('BEATS_OUT')} but expected.hex has {len(exp)} lines")
        return 1
    bad = compare(read_lines(dut_path), exp, cfg["W"])
    n_cmp = sum(1 for s, _ in exp if not s & SIDE_NOCHECK)
    if bad:
        print(f"check: FAIL, {bad} problem(s) in {len(exp)} expected beats")
        return 1
    print(f"check: PASS, {len(exp)} beats: TUSER and TLAST on all, TDATA bit-exact on {n_cmp} "
          f"(not compared on {len(exp) - n_cmp} beats of malformed frames)")
    return 0


# ---------------------------------------------------------------- selftest

def cmd_selftest(a):
    fails = 0

    def report(name, ok):
        nonlocal fails
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1

    rng = np.random.default_rng(a.seed)

    # 1. two implementations of the function, and OpenCV when it is installed
    imgs = [rng.integers(0, 256, size=(int(rng.integers(2, 13)), int(rng.integers(2, 13))), dtype=np.uint8)
            for _ in range(200)]
    report("200 random sizes 2..12: numpy (pad + sums) == plain loops (explicit reflect-101)",
           all(np.array_equal(sobel_l1(im), sobel_l1_loop(im)) for im in imgs))
    try:
        import cv2
    except ImportError:
        cv2 = None
    if cv2 is None:
        print("  [SKIP] OpenCV not installed: no comparison with cv2.Sobel")
    else:
        def cv_l1(im):
            f = im.astype(np.float32)
            gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
            return (np.abs(gx) + np.abs(gy)).astype(np.int64)
        report("same 200 images: numpy == cv2.Sobel (ksize 3, BORDER_REFLECT_101)",
               all(np.array_equal(sobel_l1(im), cv_l1(im)) for im in imgs))

    # 2. known values and ranges
    gmax = max(int(np.abs(np.stack(sobel_gxgy(im))).max()) for im in imgs)
    report(f"|Gx|, |Gy| <= {G_MAX} and L1 <= {L1_MAX} on the random images (largest |G| seen: {gmax})",
           gmax <= G_MAX and max(int(sobel_l1(im).max()) for im in imgs) <= L1_MAX)
    report(f"diagonal edge 8 x 6 reaches L1 = {L1_MAX}", int(sobel_l1(make_image("diag", 8, 6, rng)).max()) == L1_MAX)
    report("flat image gives L1 = 0 everywhere", int(sobel_l1(make_image("flat", 7, 5, rng)).max()) == 0)
    ex = np.array([[10, 10, 50, 50], [10, 10, 50, 50]], dtype=np.uint8)
    report("example 10 10 50 50 (2 rows) gives 0 160 160 0 on both rows",
           sobel_l1(ex).tolist() == [[0, 160, 160, 0], [0, 160, 160, 0]])

    # 2b. dir (TDATA[12:11])
    ax, ay = np.meshgrid(np.arange(G_MAX + 1, dtype=np.int64), np.arange(G_MAX + 1, dtype=np.int64), indexing="ij")
    d_ref = sobel_dir(ax, ay)                             # ax, ay >= 0 here: only the sector matters
    def tan_loop(a):                                      # second way: integer division, plain Python
        return a // 4 + a // 8 + a // 32 + a // 128
    tl = {a: tan_loop(a) for a in range(G_MAX + 1)}
    lr_l = np.array([[b <= tl[a] for b in range(G_MAX + 1)] for a in range(G_MAX + 1)])
    tb_l = np.array([[(not lr_l[a, b]) and (a <= tl[b]) for b in range(G_MAX + 1)] for a in range(G_MAX + 1)])
    report(f"every |Gx|, |Gy| in 0..{G_MAX}: sector of sobel_dir == plain-Python a//4 + a//8 + a//32 + a//128 rule",
           np.array_equal(lr_l, d_ref == DIR_H) and np.array_equal(tb_l, d_ref == DIR_V))
    d_cv = sobel_dir(ax, ay, TG22, 15)
    nz = (ax + ay) > 0
    print(f"  [INFO] sectors of the shift rule vs 13573/2^15 (= cv2.Canny): {int(((d_ref != d_cv) & nz).sum())} of "
          f"{int(nz.sum())} non-zero (|Gx|, |Gy|) pairs differ")
    known = {"vedge": DIR_H, "hedge": DIR_V, "diag": DIR_D_TLBR}
    ok = True
    inner = np.zeros((6, 8), dtype=bool)
    inner[1:-1, 1:-1] = True                              # the 1-pixel border is reflected: not a clean edge
    for name, want in known.items():
        im = make_image(name, 8, 6, rng)
        gx_, gy_ = sobel_gxgy(im)
        on = ((np.abs(gx_) + np.abs(gy_)) > 0) & inner
        ok &= bool(np.all(sobel_dir(gx_, gy_)[on] == want)) and bool(on.any())
    anti = np.fliplr(make_image("diag", 8, 6, rng))
    gx_, gy_ = sobel_gxgy(anti)
    on = ((np.abs(gx_) + np.abs(gy_)) > 0) & inner
    ok &= bool(np.all(sobel_dir(gx_, gy_)[on] == DIR_D_TRBL)) and bool(on.any())
    flat = make_image("flat", 5, 4, rng)
    ok &= bool(np.all(sobel_tdata(flat) == 0))
    report("dir inside edge pictures: vertical edge 0, horizontal edge 1, diagonal x+y 2, diagonal x-y 3; flat TDATA 0", ok)
    if cv2 is None:
        print("  [SKIP] OpenCV not installed: no comparison of dir with cv2.Canny")
    else:
        same = True
        for im in imgs[:100] + [rng.integers(0, 256, size=(40, 64), dtype=np.uint8) for _ in range(5)]:
            gx_, gy_ = sobel_gxgy(im)
            dx, dy = gx_.astype(np.int16), gy_.astype(np.int16)
            for thr in (0, 50, 200):
                ref = cv2.Canny(dx, dy, thr, thr, L2gradient=False) > 0
                same &= np.array_equal(ref, nms_cv(gx_, gy_, thr, TG22, 15))
        report("dir with tan = 13573/2^15: NMS driven by dir == cv2.Canny(dx, dy, T, T) "
               "(105 images, T = 0, 50, 200): checks the codes, the signs and the neighbours", same)

    # 3. gen -> files -> check, with malformed frames, for a few widths
    with tempfile.TemporaryDirectory() as tmp:
        for w in (2, 5, 16):
            d = Path(tmp) / f"w{w}"
            gen_args = argparse.Namespace(out_dir=str(d), seed=a.seed, n=24, width=w, hmax=6, bad=0.4,
                                          bad_kind="mix", pv=0.5, pr=0.5, cycles=64)
            frames = make_frames(np.random.default_rng(a.seed), 24, w, 6, 0.4, "mix")
            cmd_gen_quiet(gen_args)
            exp = [(int(ln[0], 16), int(ln[1:], 16)) for ln in read_lines(d / "expected.hex")]
            side = [int(s, 16) for s in read_lines(d / "side.hex")]
            cfg = read_cfg(d / "cfg.txt")
            want_out = sum(fr["img"].size if fr["kind"] == "good" else w * fr["rows"] for fr in frames)
            sof = [i for i, (s, _) in enumerate(exp) if s & SIDE_TUSER]
            eof = [i for i, (s, _) in enumerate(exp) if s & SIDE_TLAST]
            ok = (len(exp) == want_out == cfg["BEATS_OUT"] and len(sof) == len(eof) == 24
                  and all(sof[k + 1] == eof[k] + 1 for k in range(23)) and sof[0] == 0
                  and eof[-1] == len(exp) - 1 and sum(t >> 1 for t in side) == 24
                  and {fr["kind"] for fr in frames} >= {"good", "col", "onerow"}
                  and cfg["ERR"] == 1 and side[cfg["ERR_BEAT"]] == SIDE_TLAST)
            report(f"W {w}: 24 frames (both malformed kinds): beat count, one SOF and one EOF per frame, "
                   f"ERR_BEAT on a TLAST", ok)

            # a perfect DUT: flag bit cleared, TDATA of malformed frames anything (here X)
            good = [f"{s & 3:01x}" + ("xxxx" if s & SIDE_NOCHECK else f"{v:04x}") for s, v in exp]
            report(f"W {w}: check passes a correct output (X in TDATA of malformed frames is ignored)",
                   compare(good, exp, w, quiet=True) == 0)
            i_chk = next(i for i, (s, _) in enumerate(exp) if not s & SIDE_NOCHECK and i > 0)
            i_bad = next(i for i, (s, _) in enumerate(exp) if s & SIDE_NOCHECK)

            def mutate(i, text):
                m = list(good)
                m[i] = text
                return m
            caught = [
                compare(mutate(i_chk, good[i_chk][0] + f"{(exp[i_chk][1] ^ 1):04x}"), exp, w, quiet=True) == 1,
                compare(mutate(i_chk, good[i_chk][0] + "0x00"), exp, w, quiet=True) == 1,
                compare(mutate(i_chk, f"{int(good[i_chk][0], 16) ^ 1:01x}" + good[i_chk][1:]), exp, w, quiet=True) == 1,
                compare(mutate(i_bad, f"{int(good[i_bad][0], 16) ^ 2:01x}" + good[i_bad][1:]), exp, w, quiet=True) == 1,
                compare(good[:-1], exp, w, quiet=True) >= 1,
                compare(good + ["00000"], exp, w, quiet=True) >= 1,
                compare(mutate(i_bad, good[i_bad][0] + "1234"), exp, w, quiet=True) == 0,
            ]
            report(f"W {w}: check catches wrong TDATA, X in TDATA, wrong SOF, wrong EOF in a malformed frame, "
                   f"missing beat, extra beat; ignores TDATA of malformed frames", all(caught))

    print("selftest: PASS" if fails == 0 else f"selftest: FAIL ({fails})")
    return 0 if fails == 0 else 1


def cmd_gen_quiet(a):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return cmd_gen(a)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--n", type=int, default=12, help="number of FRAMES (placeholder default)")
    g.add_argument("--width", type=int, default=16, help="W, must equal the testbench parameter W")
    g.add_argument("--hmax", type=int, default=6, help="largest frame height (placeholder default)")
    g.add_argument("--bad", type=float, default=0.25, help="probability that a frame is malformed (frame 0 never is)")
    g.add_argument("--bad-kind", dest="bad_kind", choices=BAD_KINDS, default="mix",
                   help="mix (alternate col and onerow), col (TLAST at x != W-1) or onerow (1-row frame)")
    g.add_argument("--pv", type=float, default=0.5, help="probability 0..1 (placeholder default)")
    g.add_argument("--pr", type=float, default=0.5, help="probability 0..1 (placeholder default)")
    g.add_argument("--cycles", type=int, default=65536)
    c = sub.add_parser("check")
    c.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    c.add_argument("--dut", default=None, help="DUT output file (default: <out-dir>/out.hex)")
    s = sub.add_parser("selftest")
    s.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    return {"gen": cmd_gen, "check": cmd_check, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())