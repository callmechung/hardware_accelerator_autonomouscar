"""Real-image test for gray_converter: images -> hex files -> simulation -> check + gray PNG.

Usage (from the repo root, venv on; needs numpy and Pillow, OpenCV is optional):
    python golden/img_gray.py prep --src D:/dataset/bdd100k_seg_v1 --dir build/gray_img [--max N]
                                   [--pv 1.0] [--pr 1.0] [--seed 1] [--coef 709|601]
    (run the simulation: top = tb_gray_converter_img, then run -all)
    python golden/img_gray.py post --dir build/gray_img

prep writes, for image k (folders img_00, img_01, ...):
    pix.hex, side.hex, expected.hex, valid.txt, ready.txt   same formats as gray_core_golden.py
    info.txt     "W H" then the source file name
    golden.png   the gray image computed by the golden model (what the IP must produce)
and, in --dir: count.txt (number of images written by this run; old img_kk folders beyond it are ignored) and coef.txt (COEF_R COEF_G COEF_B used by the golden).
Default coefficients: BT.709, the standard for HD video. The testbench must use the same set:
it reads coef.txt and stops with FAIL if its COEF_R/G/B are different.
Pixel order is raster: row by row, left to right, like a camera stream.
TUSER = 1 on the first pixel of the frame (SOF), TLAST = 1 on the last pixel of every row (EOL).
The pad byte is random (the IP must ignore it).

post reads img_kk/out.hex written by the testbench, checks it against expected.hex beat by beat
(Y, TUSER, TLAST), writes img_kk/ip.png (the IP output as an image) and img_kk/compare.png
(original | IP gray), and prints one line per image. If OpenCV is installed it also reports how
far the IP output is from cv2.cvtColor(RGB2GRAY), for information only (not a pass/fail criterion).
OpenCV uses BT.601 weights, so with --coef 709 a difference of tens of gray levels is expected.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from gray_core_golden import COEFS, gray, check_coefs   # same formula as the bit-exact golden

N_MAX = 1 << 20          # must be <= N_MAX of tb_gray_converter_img.sv
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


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

    n_img = 0                                                               # images written so far
    for p in src:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.int64)    # Pillow gives R, G, B (OpenCV imread would give B, G, R)
        h, w, _ = rgb.shape
        n = w * h
        if n > N_MAX:
            print(f"prep: {p.name} has {n} pixels > N_MAX = {N_MAX}, skipped")
            continue
        r, g, b = rgb[..., 0].ravel(), rgb[..., 1].ravel(), rgb[..., 2].ravel()   # raster order
        pad = rng.integers(0, 256, size=n, dtype=np.int64)
        word = (pad << 24) | (r << 16) | (b << 8) | g                       # {pad, R, B, G}
        y = gray(r, g, b, coef)

        idx = np.arange(n)
        tuser = (idx == 0).astype(np.int64)                                 # SOF
        tlast = ((idx % w) == w - 1).astype(np.int64)                       # EOL
        side = tuser | (tlast << 1)

        d = out / f"img_{n_img:02d}"
        d.mkdir(parents=True, exist_ok=True)
        write_lines(d / "pix.hex", [f"{int(v):08x}" for v in word])
        write_lines(d / "side.hex", [f"{int(s):01x}" for s in side])
        write_lines(d / "expected.hex", [f"{int(s):01x}{int(v):02x}" for s, v in zip(side, y)])
        write_lines(d / "valid.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pv)])
        write_lines(d / "ready.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pr)])
        write_lines(d / "info.txt", [f"{w} {h}", p.name])
        Image.fromarray(y.reshape(h, w).astype(np.uint8), mode="L").save(d / "golden.png")
        print(f"prep: img_{n_img:02d}  {p.name}  {w}x{h} = {n} pixels")
        n_img += 1

    stale = sorted(d.name for d in out.glob("img_*") if d.is_dir() and d.name[4:].isdigit() and int(d.name[4:]) >= n_img)
    if stale:
        print(f"prep: note, {len(stale)} old folder(s) from an earlier run are ignored: {stale[0]} ... {stale[-1]}")
    write_lines(out / "count.txt", [str(n_img)])
    write_lines(out / "coef.txt", [f"{coef[0]} {coef[1]} {coef[2]}", f"BT.{a.coef}"])
    print(f"prep: {n_img} images in {out}, pv {a.pv}, pr {a.pr}, coefficients {a.coef} {coef}")
    return 0


def read_hex(path):
    return [ln.strip().lower() for ln in Path(path).read_text().splitlines() if ln.strip()]


def cmd_post(a):
    out = Path(a.out_dir)
    n_img = int((out / "count.txt").read_text().split()[0])
    try:
        import cv2                                                          # optional
    except ImportError:
        cv2 = None
    total_bad = 0
    for k in range(n_img):
        d = out / f"img_{k:02d}"
        info = (d / "info.txt").read_text().splitlines()
        w, h = (int(v) for v in info[0].split())
        name = info[1] if len(info) > 1 else "?"
        exp = read_hex(d / "expected.hex")
        if not (d / "out.hex").exists():
            print(f"img_{k:02d}  {name}: FAIL, no out.hex (simulation not run for this image?)")
            total_bad += 1
            continue
        dut = read_hex(d / "out.hex")
        bad = sum(1 for e, o in zip(exp, dut) if e != o) + abs(len(exp) - len(dut))
        total_bad += bad

        line = f"img_{k:02d}  {name}  {w}x{h}: {'PASS' if bad == 0 else 'FAIL'}, {len(dut)}/{len(exp)} beats, {bad} differ"
        if len(dut) == w * h and all(len(v) == 3 and "x" not in v for v in dut):
            ip = np.array([int(v[1:], 16) for v in dut], dtype=np.uint8).reshape(h, w)
            Image.fromarray(ip, mode="L").save(d / "ip.png")
            src_rgb = None
            src_dir = Path(a.src) if a.src else None
            if src_dir and (src_dir / name).exists():
                src_rgb = np.asarray(Image.open(src_dir / name).convert("RGB"), dtype=np.uint8)
                side_by_side = np.concatenate([src_rgb, np.repeat(ip[..., None], 3, axis=2)], axis=1)
                Image.fromarray(side_by_side).save(d / "compare.png")
            if cv2 is not None and src_rgb is not None:
                ref = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY).astype(np.int64)
                diff = np.abs(ref - ip.astype(np.int64))
                line += f" | vs OpenCV RGB2GRAY (BT.601 weights): max diff {int(diff.max())}, {int((diff > 0).sum())} pixels differ"
        print(line)
    print(f"post: {'PASS' if total_bad == 0 else 'FAIL'}, {n_img} images, {total_bad} problem(s)")
    return 0 if total_bad == 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("prep")
    g.add_argument("--src", required=True, help="folder with the images")
    g.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    g.add_argument("--max", type=int, default=1000, help="most images to use (default: every image in --src, up to 1000)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--pv", type=float, default=1.0, help="probability 0..1 that the source offers a pixel")
    g.add_argument("--pr", type=float, default=1.0, help="probability 0..1 that the sink is ready")
    g.add_argument("--cycles", type=int, default=65536)
    g.add_argument("--coef", choices=sorted(COEFS), default="709", help="709 for HD (default), 601 for SD")
    c = sub.add_parser("post")
    c.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    c.add_argument("--src", default=None, help="folder with the images (for compare.png and the OpenCV numbers)")
    a = p.parse_args()
    return cmd_prep(a) if a.cmd == "prep" else cmd_post(a)


if __name__ == "__main__":
    sys.exit(main())