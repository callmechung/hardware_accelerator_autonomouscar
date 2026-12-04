"""Real-image test of the chain gray_converter -> sobel_wrapper -> nms_wrapper, and golden-only previews.

The chain is the part of the block design nms_loopback between the two DMA channels:
    AXI DMA MM2S -> gray_converter -> sobel_wrapper -> nms_wrapper -> AXI DMA S2MM

Usage (from D:\\autocar\\fpga_ip, venv on; needs numpy and Pillow):
    python golden/img_nms.py prep --src D:/dataset/bdd100k_seg_v1 --dir build/nms_img [--max N]
                                  [--width 1280] [--pv 1.0] [--pr 1.0] [--seed 1] [--cycles 65536]
                                  [--coef 709|601] [--view clip|scale]
    (simulation: top = tb_nms_img, then "run all"; the testbench reads build/nms_img)
    python golden/img_nms.py post --dir build/nms_img [--src D:/dataset/bdd100k_seg_v1] [--view clip|scale]

    python golden/img_nms.py preview --src D:/dataset/bdd100k_seg_v1 --dir build/nms_img [--max 3]
        golden only, no simulation: writes img_NN/compare.png = original | Sobel | NMS

prep and post work exactly like those of img_sobel.py (same files, same 5-digit format, same checks;
see its docstring). The only differences:
    expected.hex  TDATA = output of nms_wrapper = {5'b0, L1} if NMS keeps the pixel, else 0
    golden.png    the expected NMS output;  sobel.png  the Sobel L1 of the same image (golden)
    compare.png   (post, with --src) original | Sobel (golden) | NMS from the simulation (ip.png)
    the testbench must keep sobel_err and nms_err at 0 (every image is a well-formed frame).

--view only changes the pictures, never the check:
    clip   min(L1, 255): strong edges saturate to white, thin NMS lines are easy to see   [default]
    scale  0..1530 -> 0..255: whole range, weak edges look dark

Golden: gray() of gray_core_golden.py, sobel_tdata() of sobel_golden.py, nms_tdata_from_sobel() of
nms_golden.py: what gray_converter -> sobel_wrapper -> nms_wrapper must output, bit for bit.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from gray_core_golden import COEFS, check_coefs, gray
from img_sobel import DMA_MAX_PIXELS, IMG_EXT, OUT_FILES, parse_beats, read_hex, write_lines
from nms_golden import L1_MASK, nms_tdata_from_sobel
from sobel_golden import L1_MAX, SIDE_TLAST, SIDE_TUSER, sobel_tdata

VIEWS = ("clip", "scale")
GAP = 8                                     # white columns between the panels of compare.png


def to_view(l1, view):
    """Values 0..1530 -> uint8 picture. Display only."""
    v = np.asarray(l1, dtype=np.int64)
    if view == "clip":
        return np.minimum(v, 255).astype(np.uint8)
    return ((v * 255 + L1_MAX // 2) // L1_MAX).astype(np.uint8)


def panels(rgb8, *gray8):
    """original | gray picture | gray picture ..., white gaps between them."""
    h = rgb8.shape[0]
    gap = np.full((h, GAP, 3), 255, dtype=np.uint8)
    parts = [rgb8]
    for g in gray8:
        parts += [gap, np.repeat(g[..., None], 3, axis=2)]
    return np.concatenate(parts, axis=1)


def load_images(a):
    src = sorted(p for p in Path(a.src).iterdir() if p.suffix.lower() in IMG_EXT)[: a.max]
    for p in src:
        rgb8 = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)   # Pillow gives R, G, B
        h, w, _ = rgb8.shape
        if w != a.width:
            print(f"{a.cmd}: {p.name} is {w}x{h}, width {w} != --width {a.width} (W of the IPs), skipped")
            continue
        if h < 2:
            print(f"{a.cmd}: {p.name} has {h} row; the Sobel IP needs H >= 2, skipped")
            continue
        if w * h > DMA_MAX_PIXELS:
            print(f"{a.cmd}: {p.name} has {w * h} pixels > {DMA_MAX_PIXELS} (one DMA transfer), skipped")
            continue
        yield p, rgb8


def golden_chain(rgb8, coef):
    """-> (r, g, b flat int64, Sobel L1 (H, W), NMS output (H, W))."""
    h, w, _ = rgb8.shape
    rgb = rgb8.astype(np.int64)
    r, g, b = rgb[..., 0].ravel(), rgb[..., 1].ravel(), rgb[..., 2].ravel()   # raster order
    y = gray(r, g, b, coef).reshape(h, w)                                     # 0..255
    t_sobel = np.asarray(sobel_tdata(y), dtype=np.int64)                      # (dir << 11) | L1
    nms = np.asarray(nms_tdata_from_sobel(t_sobel), dtype=np.int64)          # L1 or 0
    assert int(y.min()) >= 0 and int(y.max()) <= 255 and int(nms.max()) <= L1_MAX
    return r, g, b, t_sobel & L1_MASK, nms


def cmd_prep(a):
    coef = COEFS[a.coef]
    check_coefs(coef)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n_img = 0
    for p, rgb8 in load_images(a):
        h, w, _ = rgb8.shape
        n = w * h
        r, g, b, l1, nms = golden_chain(rgb8, coef)
        pad = rng.integers(0, 256, size=n, dtype=np.int64)
        word = (pad << 24) | (r << 16) | (b << 8) | g                       # {pad, R, B, G}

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
        write_lines(d / "expected.hex", ["%01x%04x" % (s, v) for s, v in zip(side_out.tolist(), nms.ravel().tolist())])
        write_lines(d / "valid.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pv)])
        write_lines(d / "ready.txt", [str(int(x)) for x in (rng.random(a.cycles) < a.pr)])
        write_lines(d / "info.txt", [f"{w} {h}", p.name])
        Image.fromarray(to_view(nms, a.view)).save(d / "golden.png")
        Image.fromarray(to_view(l1, a.view)).save(d / "sobel.png")
        print(f"prep: img_{n_img:02d}  {p.name}  {w}x{h} = {n} pixels, Sobel L1 > 0: {int((l1 > 0).sum())}, "
              f"NMS kept: {int((nms > 0).sum())}")
        n_img += 1

    stale = sorted(d.name for d in out.glob("img_*") if d.is_dir() and d.name[4:].isdigit() and int(d.name[4:]) >= n_img)
    if stale:
        print(f"prep: note, {len(stale)} old folder(s) from an earlier run are ignored: {stale[0]} ... {stale[-1]}")
    write_lines(out / "count.txt", [str(n_img)])
    write_lines(out / "coef.txt", [f"{coef[0]} {coef[1]} {coef[2]}", f"BT.{a.coef}"])
    print(f"prep: {n_img} images in {out}, W {a.width}, pv {a.pv}, pr {a.pr}, coefficients {a.coef} {coef}, view {a.view}")
    return 0 if n_img > 0 else 1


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
            for i in np.flatnonzero(line_bad)[:3].tolist():
                line += f"\n      beat {i} (x {i % w}, y {i // w}): DUT {dut_lines[i]}, expected {int(exp[i]):05x}"
        print(line)

        if len(dut) == n and not dut_x.any():
            ip = to_view(dut & 0x7FF, a.view).reshape(h, w)                 # L1 = TDATA[10:0]
            Image.fromarray(ip).save(d / "ip.png")
            if a.src and (Path(a.src) / name).exists():
                rgb8 = np.asarray(Image.open(Path(a.src) / name).convert("RGB"), dtype=np.uint8)
                coef = COEFS["709"]
                coef_file = out / "coef.txt"
                if coef_file.exists():
                    coef = tuple(int(v) for v in coef_file.read_text().split()[:3])
                _, _, _, l1, _ = golden_chain(rgb8, coef)
                Image.fromarray(panels(rgb8, to_view(l1, a.view), ip)).save(d / "compare.png")
        if bad:
            mask = np.ones(n, dtype=bool)                                   # a missing beat counts as different
            mm = min(m, n)
            mask[:mm] = line_bad[:mm]
            Image.fromarray((mask.reshape(h, w) * 255).astype(np.uint8)).save(d / "diff.png")
    print(f"post: {'PASS' if total_bad == 0 else 'FAIL'}, {n_img} images, {total_bad} problem(s)")
    return 0 if total_bad == 0 else 1


def cmd_preview(a):
    coef = COEFS[a.coef]
    check_coefs(coef)
    out = Path(a.out_dir)
    k = 0
    for p, rgb8 in load_images(a):
        _, _, _, l1, nms = golden_chain(rgb8, coef)
        d = out / f"img_{k:02d}"
        d.mkdir(parents=True, exist_ok=True)
        sob_v, nms_v = to_view(l1, a.view), to_view(nms, a.view)
        Image.fromarray(sob_v).save(d / "sobel.png")
        Image.fromarray(nms_v).save(d / "nms.png")
        Image.fromarray(panels(rgb8, sob_v, nms_v)).save(d / "compare.png")
        print(f"preview: {p.name} -> {d / 'compare.png'}  (Sobel L1 > 0: {int((l1 > 0).sum())} px, "
              f"NMS kept: {int((nms > 0).sum())} px)")
        k += 1
    if k == 0:
        print(f"preview: no usable image in {a.src}")
    return 0 if k > 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("prep")
    g.add_argument("--src", required=True, help="folder with the images")
    g.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    g.add_argument("--max", type=int, default=1000, help="most images to use (default: every image in --src, up to 1000)")
    g.add_argument("--width", type=int, default=1280, help="W of the IPs; images of another width are skipped")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--pv", type=float, default=1.0, help="probability 0..1 that the source offers a pixel")
    g.add_argument("--pr", type=float, default=1.0, help="probability 0..1 that the sink is ready")
    g.add_argument("--cycles", type=int, default=65536)
    g.add_argument("--coef", choices=sorted(COEFS), default="709", help="709 for HD (default), 601 for SD")
    g.add_argument("--view", choices=VIEWS, default="clip", help="how the pictures show 0..1530 (display only)")
    c = sub.add_parser("post")
    c.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    c.add_argument("--src", default=None, help="folder with the images (for compare.png)")
    c.add_argument("--view", choices=VIEWS, default="clip", help="how the pictures show 0..1530 (display only)")
    v = sub.add_parser("preview")
    v.add_argument("--src", required=True, help="folder with the images")
    v.add_argument("--dir", dest="out_dir", default="build/nms_img")
    v.add_argument("--max", type=int, default=3)
    v.add_argument("--width", type=int, default=1280, help="W of the IPs")
    v.add_argument("--coef", choices=sorted(COEFS), default="709")
    v.add_argument("--view", choices=VIEWS, default="clip")
    a = p.parse_args()
    return {"prep": cmd_prep, "post": cmd_post, "preview": cmd_preview}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())