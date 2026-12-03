"""Real-image test of the chain gray_converter -> sobel_wrapper: images -> hex files -> simulation -> check + PNG.

The chain is the part of the block design sobel_loopback that sits between the two DMA channels:
    AXI DMA MM2S -> gray_converter -> sobel_wrapper -> AXI DMA S2MM
The simulation has no DMA, no PS and no DDR: the testbench plays the two DMA channels.

Usage (from the repo root, venv on; needs numpy and Pillow, OpenCV is optional):
    python golden/img_sobel.py prep --src D:/dataset/bdd100k_seg_v1 --dir build/sobel_img [--max N]
                                    [--width 1280] [--pv 1.0] [--pr 1.0] [--seed 1] [--cycles 65536]
                                    [--coef 709|601] [--view scale|clip]
    (run the simulation of the chain testbench, then run all)
    python golden/img_sobel.py post --dir build/sobel_img [--src D:/dataset/bdd100k_seg_v1] [--view scale|clip]

What the testbench must do (the same as the DMA in sobel_loopback):
    - one image = one DMA transfer: pixels in raster order (row by row, left to right),
      TLAST = 1 on the last pixel of the image only (EOF);
    - no TUSER: the MM2S channel has none, so s_axis_tuser of gray_converter is tied to 0 (what IP
      Integrator does); m_axis_tuser of gray_converter stays open (sobel_wrapper has no s_axis_tuser);
    - the parameter W of sobel_wrapper equals --width (1280 in the block design);
    - the images follow each other without a reset in between; sobel_err must stay 0
      (every image is a well-formed frame).

prep writes, for image k (folders img_00, img_01, ...):
    pix.hex       one pixel per line, 8 hex digits {pad, R, B, G}; the pad byte is random (the IP must ignore it)
    side.hex      one pixel per line, 1 hex digit: bit1 = TLAST (1 on the last pixel only), bit0 = TUSER = 0
    expected.hex  one output beat per line, 5 hex digits: the side digit, then TDATA (4 digits)
                  side digit: bit0 = TUSER (SOF, pixel (0, 0)), bit1 = TLAST (EOF, pixel (W-1, H-1)),
                              bit2 = 0 (TDATA is always compared: no malformed frame here), bit3 = 0
                  Same format as golden/sobel_golden.py: one line fits logic [19:0],
                  [17] = TLAST, [16] = TUSER, [15:0] = TDATA = {3'b0, dir[1:0], L1[10:0]},
                  L1 = |Gx| + |Gy| (0..1530), dir = NMS direction (see sobel_golden.py).
    valid.txt     one cycle per line, 0/1: "a source that is idle may start a new beat this cycle"
                  (once TVALID is up it stays up until the handshake). Probability = pv (0..1).
    ready.txt     one cycle per line, 0/1: value of m_axis_tready of sobel_wrapper in that cycle. Probability = pr.
                  valid.txt and ready.txt have --cycles lines; the testbench wraps around if it runs out.
    info.txt      "W H", then the source file name
    golden.png    the expected Sobel output as an 8-bit picture (see --view)
and, in --dir: count.txt (number of images written by this run; old img_kk folders beyond it are ignored)
and coef.txt (COEF_R COEF_G COEF_B used for the gray step, then BT.xxx).
prep deletes out.hex, ip.png, compare.png and diff.png left in a folder it rewrites, so an old simulation
result can never be checked against new expected files.

The testbench writes img_kk/out.hex: one line per output handshake (m_axis_tvalid && m_axis_tready at a
rising edge of aclk, pre-edge values), same 5-digit format:
    $fwrite(f, "%01h%04h\\n", {2'b00, m_axis_tlast, m_axis_tuser}, m_axis_tdata);

post reads img_kk/out.hex, compares it with expected.hex line by line and names what differs
(number of beats, X, TDATA, SOF, EOF), then writes:
    img_kk/ip.png        the IP output as a picture (only when the beat count is right and there is no X)
    img_kk/compare.png   original | IP output (only with --src)
    img_kk/diff.png      white = pixel whose beat differs or is missing (only when the image fails)
It deletes the pictures of an earlier post first, so a picture on disk always matches the last check.

--view only changes the pictures, never the check:
    scale  maps 0..1530 to 0..255 (the whole range; weak edges look dark)          [default]
    clip   shows min(L1, 255) (strong edges saturate to white, like cv2.convertScaleAbs)

Golden: gray() of gray_core_golden.py (bit-exact with gray_converter), then sobel_l1() of sobel_golden.py
(bit-exact with sobel_wrapper); no code of its own for the arithmetic. If OpenCV is installed, prep also
computes the Sobel step with cv2.Sobel (ksize 3, BORDER_REFLECT_101) on the same gray image and reports
whether it agrees. That is information only: the golden is the reference, not OpenCV.
Every array has an explicit dtype (int64 for the arithmetic, uint8 for pictures), so the results do not
depend on the NumPy casting rules (NumPy 1.26 on the board, 2.x on the laptop). Python 3.10 syntax.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from gray_core_golden import COEFS, gray, check_coefs                 # bit-exact gray step
from sobel_golden import sobel_l1, sobel_tdata, L1_MAX, SIDE_TUSER, SIDE_TLAST      # bit-exact Sobel step

# One image = one MM2S transfer of 4 bytes per pixel. "Width of Buffer Length Register" = 22 bits
# (decision 2026-11-23), so a transfer holds at most (2**22 - 1) // 4 = 1,048,575 pixels.
DMA_MAX_PIXELS = ((1 << 22) - 1) // 4
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIEWS = ("scale", "clip")
OUT_FILES = ("out.hex", "ip.png", "compare.png", "diff.png")   # written after prep (by the testbench or by post)


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def to_view(l1, view):
    """Sobel values (0..1530) -> uint8 picture. Display only."""
    v = np.asarray(l1, dtype=np.int64)
    if view == "clip":
        return np.minimum(v, 255).astype(np.uint8)
    return ((v * 255 + L1_MAX // 2) // L1_MAX).astype(np.uint8)


def opencv_l1(cv2, y_img):
    """Sobel L1 computed by OpenCV on the gray image (information only)."""
    g8 = np.asarray(y_img, dtype=np.uint8)
    gx = cv2.Sobel(g8, cv2.CV_16S, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101).astype(np.int64)
    gy = cv2.Sobel(g8, cv2.CV_16S, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101).astype(np.int64)
    return np.abs(gx) + np.abs(gy)


def cmd_prep(a):
    coef = COEFS[a.coef]
    check_coefs(coef)
    src = sorted(p for p in Path(a.src).iterdir() if p.suffix.lower() in IMG_EXT)[: a.max]
    if not src:
        print(f"prep: no image found in {a.src}")
        return 1
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    try:
        import cv2                                                          # optional
    except ImportError:
        cv2 = None

    n_img = 0                                                               # images written so far
    for p in src:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.int64)    # Pillow gives R, G, B (OpenCV imread gives B, G, R)
        h, w, _ = rgb.shape
        n = w * h
        if w != a.width:
            print(f"prep: {p.name} is {w}x{h}, width {w} != --width {a.width} (W of sobel_wrapper), skipped")
            continue
        if h < 2:
            print(f"prep: {p.name} has {h} row; the Sobel IP needs H >= 2, skipped")
            continue
        if n > DMA_MAX_PIXELS:
            print(f"prep: {p.name} has {n} pixels > {DMA_MAX_PIXELS} (one DMA transfer), skipped")
            continue

        r, g, b = rgb[..., 0].ravel(), rgb[..., 1].ravel(), rgb[..., 2].ravel()   # raster order
        pad = rng.integers(0, 256, size=n, dtype=np.int64)
        word = (pad << 24) | (r << 16) | (b << 8) | g                       # {pad, R, B, G}
        y = gray(r, g, b, coef)                                             # int64, 0..255
        y_img = y.reshape(h, w)
        l1 = np.asarray(sobel_l1(y_img), dtype=np.int64)                    # 0..1530
        tdata = np.asarray(sobel_tdata(y_img), dtype=np.int64)              # (dir << 11) | L1
        assert int(y.min()) >= 0 and int(y.max()) <= 255
        assert int(l1.min()) >= 0 and int(l1.max()) <= L1_MAX

        last = np.zeros(n, dtype=np.int64)
        last[n - 1] = 1
        first = np.zeros(n, dtype=np.int64)
        first[0] = 1
        side_in = last << 1                                                 # TLAST = EOF, TUSER = 0
        side_out = first * SIDE_TUSER + last * SIDE_TLAST                   # SOF on (0, 0), EOF on (W-1, H-1)

        d = out / f"img_{n_img:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for old in OUT_FILES:                                               # results of an earlier run of this folder
            (d / old).unlink(missing_ok=True)
        write_lines(d / "pix.hex", ["%08x" % v for v in word.tolist()])
        write_lines(d / "side.hex", ["%01x" % s for s in side_in.tolist()])
        write_lines(d / "expected.hex", ["%01x%04x" % (s, v) for s, v in zip(side_out.tolist(), tdata.ravel().tolist())])
        write_lines(d / "valid.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pv)])
        write_lines(d / "ready.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pr)])
        write_lines(d / "info.txt", [f"{w} {h}", p.name])
        Image.fromarray(to_view(l1, a.view)).save(d / "golden.png")

        line = f"prep: img_{n_img:02d}  {p.name}  {w}x{h} = {n} pixels, largest L1 {int(l1.max())}"
        if cv2 is not None:
            ref = opencv_l1(cv2, y_img)
            n_diff = int((ref != l1).sum())
            line += " | cv2.Sobel: " + ("same" if n_diff == 0 else f"{n_diff} pixels differ (golden is the reference)")
        print(line)
        n_img += 1

    stale = sorted(d.name for d in out.glob("img_*") if d.is_dir() and d.name[4:].isdigit() and int(d.name[4:]) >= n_img)
    if stale:
        print(f"prep: note, {len(stale)} old folder(s) from an earlier run are ignored: {stale[0]} ... {stale[-1]}")
    write_lines(out / "count.txt", [str(n_img)])
    write_lines(out / "coef.txt", [f"{coef[0]} {coef[1]} {coef[2]}", f"BT.{a.coef}"])
    print(f"prep: {n_img} images in {out}, W {a.width}, pv {a.pv}, pr {a.pr}, coefficients {a.coef} {coef}, view {a.view}")
    return 0 if n_img > 0 else 1


def read_hex(path):
    return [ln.strip().lower() for ln in Path(path).read_text().splitlines() if ln.strip()]


def parse_beats(lines):
    """5-digit lines -> (int64 values, bool 'has X/Z or bad format' mask)."""
    vals = np.zeros(len(lines), dtype=np.int64)
    bad = np.zeros(len(lines), dtype=bool)
    for i, s in enumerate(lines):
        if len(s) != 5:
            bad[i] = True
            continue
        try:
            vals[i] = int(s, 16)
        except ValueError:                                                  # x or z in the line
            bad[i] = True
    return vals, bad


def cmd_post(a):
    out = Path(a.out_dir)
    n_img = int((out / "count.txt").read_text().split()[0])
    total_bad = 0
    for k in range(n_img):
        d = out / f"img_{k:02d}"
        info = (d / "info.txt").read_text().splitlines()
        w, h = (int(v) for v in info[0].split())
        name = info[1] if len(info) > 1 else "?"
        n = w * h
        head = f"img_{k:02d}  {name}  {w}x{h}"
        for old in OUT_FILES[1:]:                                           # pictures of an earlier post
            (d / old).unlink(missing_ok=True)
        if not (d / "out.hex").exists():
            print(f"{head}: FAIL, no out.hex (simulation not run for this image?)")
            total_bad += 1
            continue

        exp, _ = parse_beats(read_hex(d / "expected.hex"))
        dut_lines = read_hex(d / "out.hex")
        dut, dut_x = parse_beats(dut_lines)
        m = min(len(exp), len(dut))
        e, o, ox = exp[:m], dut[:m], dut_x[:m]
        ok = ~ox
        tdata_bad = ok & ((o & 0xFFFF) != (e & 0xFFFF))
        sof_bad = ok & (((o >> 16) & 1) != ((e >> 16) & 1))
        eof_bad = ok & (((o >> 17) & 1) != ((e >> 17) & 1))
        line_bad = ox | tdata_bad | sof_bad | eof_bad
        bad = int(line_bad.sum()) + abs(len(exp) - len(dut))
        total_bad += bad

        line = f"{head}: {'PASS' if bad == 0 else 'FAIL'}, {len(dut)}/{len(exp)} beats"
        if bad:
            line += (f", {bad} problem(s): count {abs(len(exp) - len(dut))}, X {int(ox.sum())}, "
                     f"TDATA {int(tdata_bad.sum())}, SOF {int(sof_bad.sum())}, EOF {int(eof_bad.sum())}")
            idx = np.flatnonzero(line_bad)
            for i in idx[:3].tolist():
                line += f"\n      beat {i} (x {i % w}, y {i // w}): DUT {dut_lines[i]}, expected {int(exp[i]):05x}"
        print(line)

        if len(dut) == n and not dut_x.any():
            ip = to_view(dut & 0x7FF, a.view).reshape(h, w)                 # L1 = TDATA[10:0]
            Image.fromarray(ip).save(d / "ip.png")
            if a.src and (Path(a.src) / name).exists():
                src_rgb = np.asarray(Image.open(Path(a.src) / name).convert("RGB"), dtype=np.uint8)
                side_by_side = np.concatenate([src_rgb, np.repeat(ip[..., None], 3, axis=2)], axis=1)
                Image.fromarray(side_by_side).save(d / "compare.png")
        if bad:
            mask = np.ones(n, dtype=bool)                                   # a missing beat counts as different
            mm = min(m, n)
            mask[:mm] = line_bad[:mm]
            Image.fromarray((mask.reshape(h, w) * 255).astype(np.uint8)).save(d / "diff.png")
    print(f"post: {'PASS' if total_bad == 0 else 'FAIL'}, {n_img} images, {total_bad} problem(s)")
    return 0 if total_bad == 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("prep")
    g.add_argument("--src", required=True, help="folder with the images")
    g.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    g.add_argument("--max", type=int, default=1000, help="most images to use (default: every image in --src, up to 1000)")
    g.add_argument("--width", type=int, default=1280, help="W of sobel_wrapper; images of another width are skipped")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--pv", type=float, default=1.0, help="probability 0..1 that the source offers a pixel")
    g.add_argument("--pr", type=float, default=1.0, help="probability 0..1 that the sink is ready")
    g.add_argument("--cycles", type=int, default=65536)
    g.add_argument("--coef", choices=sorted(COEFS), default="709", help="709 for HD (default), 601 for SD")
    g.add_argument("--view", choices=VIEWS, default="scale", help="how golden.png shows 0..1530 (display only)")
    c = sub.add_parser("post")
    c.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    c.add_argument("--src", default=None, help="folder with the images (for compare.png)")
    c.add_argument("--view", choices=VIEWS, default="scale", help="how ip.png shows 0..1530 (display only)")
    a = p.parse_args()
    return cmd_prep(a) if a.cmd == "prep" else cmd_post(a)


if __name__ == "__main__":
    sys.exit(main())