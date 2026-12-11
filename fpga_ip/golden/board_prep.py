#!/usr/bin/env python3
"""board_prep.py - input frames and expected outputs for the KV260 bring-up notebook (Flow A).

Builds a fixed sequence of frames (BDD100K / highway images, optionally one all-black frame) and,
for every frame, the expected output of each bitstream:

  gray_loopback   : Y (uint8)                               gray_core_golden.gray, BT.709
  sobel_loopback  : {3'b0, dir, L1} (uint16)                sobel_golden.sobel_tdata
  nms_loopback    : L1 or 0 (uint16)                        nms_golden.nms_tdata_from_sobel
  hys_loopback    : edge 0/1 (uint8)                        double threshold + one-pass hysteresis
  hough_loopback  : edge 0/1 (S2MM) + FRAME_ID, N_VALID, PEAK[0..15]   hough_golden.hough

Frame-sequence rules (matching RTL after the Otsu flat-frame fix):
  * Otsu T(k) = 2 * best bin of the histogram of Sobel L1 of frame k (zeros counted, tie = first).
  * Flat / all-black frame (no valid candidate, has_best == 0): thr_otsu holds its previous
    t_high_next register instead of resetting to T_INIT_NMS.
  * The NMS IP sends t_high_next (from frame k-1, or T_INIT_NMS before any valid frame) on SOF of frame k.
  * hys_double_thr: first SKIP_FRAMES = 2 frames after reset use T_INIT_HYS = 150; from frame 2 on,
    uses max(T_from_TUSER, T_MIN_HYS) (T_MIN_HYS = 0 means no floor).
  * T_low = T_high >> 1; strong: L1 > T_high; weak: T_low < L1 <= T_high.
  * Hough: one configuration (y_cut_top, y_cut_bot, theta_skip_lo, theta_skip_hi) per frame, written by
    the PS before the frame (latched at SOF); FRAME_ID = 1, 2, ... after the overlay is loaded.

Usage (from D:\\autocar\\fpga_ip, venv on):
  python golden/board_prep.py --src D:/dataset/bdd100k_seg_v1 --max 5 --black-after 2 --zip
  python golden/board_prep.py --src D:/dataset/bdd_highway_30 --files a.jpg,b.jpg --max 6 --black-after -1 --lane-all --zip   (demo)
Output: board/data/frame_XX.npz, board/data/meta.json, board/data/rgb_XX.png,
        board/overlays/*.bit|*.hwh (copied from vivado/), board.zip (with --zip).
"""
import argparse
from datetime import datetime
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gray_core_golden import COEFS, gray                       # noqa: E402
from sobel_golden import sobel_tdata                            # noqa: E402
from nms_golden import nms_tdata_from_sobel                     # noqa: E402
import thresh_golden as tg                                      # noqa: E402
import hough_golden as hg                                       # noqa: E402

W, H = 1280, 720
T_INIT_NMS = 0            # nms_wrapper / thr_otsu parameter T_INIT
T_INIT_HYS = 150          # hys_wrapper / hys_double_thr parameter T_INIT
T_MIN_HYS = 0             # optional floor in hys_double_thr (0 = disabled)
SKIP_FRAMES = 2           # hys_wrapper / hys_double_thr parameter SKIP_FRAMES
CFG_RESET = (0, H - 1, 1, 0)                 # Hough reset values: no cut, no theta skip
CFG_LANE = (380, 699, 70, 110)               # lane-style configuration used in the Hough study
OVERLAYS = (
    "dma_loopback",
    "gray_loopback",
    "sobel_loopback",
    "nms_loopback",
    "hys_loopback",
    "hough_loopback",
)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def otsu_t(l1):
    """T(k) produced by thr_otsu for one frame (L1 units), or None if the frame is flat."""
    t, _ = tg.otsu_bin(tg.histogram(l1, shift=1, drop0=False), tie="first")
    return None if t is None else int(tg.bin_to_t(t, 1))


def edges_hw(nms, t_high):
    lab = tg.double_threshold(nms, t_high, t_high >> 1)
    return hg.hysteresis_onepass(lab == tg.STRONG, lab == tg.WEAK)


def pack_peak(v, theta, addr):
    return 0 if v <= 0 else ((int(v) & 0x7FF) << 18) | ((int(addr) & 0x3FF) << 8) | (int(theta) & 0xFF)


def load_frames(a):
    if a.files:
        srcs = [Path(a.src) / n.strip() for n in a.files.split(",") if n.strip()]
        for p in srcs:
            if not p.is_file():
                sys.exit(f"not found: {p}")
    else:
        srcs = sorted(p for p in Path(a.src).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    frames = []
    for p in srcs:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        if rgb.shape != (H, W, 3):
            print(f"skip {p.name}: {rgb.shape[1]}x{rgb.shape[0]} (need {W}x{H})")
            continue
        frames.append((p.name, rgb))
        if len(frames) == a.max:
            break
    if a.black_after is not None:
        pos = min(a.black_after + 1, len(frames))
        frames.insert(pos, ("black", np.zeros((H, W, 3), np.uint8)))
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--src", required=True, help="folder of 1280x720 images")
    ap.add_argument("--max", type=int, default=5, help="number of images (default 5)")
    ap.add_argument("--files", default="",
                    help="comma-separated file names inside --src, in this order (overrides sorted order)")
    ap.add_argument("--black-after", type=int, default=2,
                    help="insert an all-black frame after image index N (default 2; -1 = none)")
    ap.add_argument("--t-min", type=int, default=T_MIN_HYS,
                    help=f"floor T_MIN in hys_double_thr (default {T_MIN_HYS}; 0 = disabled)")
    ap.add_argument("--t-init-nms", type=int, default=T_INIT_NMS,
                    help=f"T_INIT parameter of nms_wrapper/thr_otsu (default {T_INIT_NMS})")
    ap.add_argument("--lane-all", action="store_true",
                    help="use CFG_LANE for every frame (demo); default: frame 0 uses CFG_RESET (tests reset values)")
    ap.add_argument("--out", default=str(root / "board"))
    ap.add_argument("--vivado", default=str(root / "vivado"))
    ap.add_argument("--zip", action="store_true", help="also write board.zip next to the board folder")
    a = ap.parse_args()
    if a.black_after is not None and a.black_after < 0:
        a.black_after = None

    out = Path(a.out)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for old in data.iterdir():
        if old.is_file():
            old.unlink()

    frames = load_frames(a)
    if not frames:
        sys.exit("no frame")

    coef = COEFS["709"]
    meta = {
        "W": W,
        "H": H,
        "T_INIT_NMS": a.t_init_nms,
        "T_INIT_HYS": T_INIT_HYS,
        "T_MIN_HYS": a.t_min,
        "SKIP_FRAMES": SKIP_FRAMES,
        "otsu_flat_policy": "hold_prev",
        "frames": [],
    }
    t_prev = a.t_init_nms                                   # t_high_next register held in thr_otsu
    for k, (name, rgb) in enumerate(frames):
        r, g, b = (rgb[..., i].astype(np.int64) for i in range(3))
        y = gray(r, g, b, coef)                                             # (H, W) 0..255
        t_sobel = np.asarray(sobel_tdata(y), dtype=np.int64)                # (dir << 11) | L1
        l1 = t_sobel & 0x7FF
        nms = np.asarray(nms_tdata_from_sobel(t_sobel), dtype=np.int64)

        t_used = T_INIT_HYS if k < SKIP_FRAMES else max(t_prev, a.t_min)
        edge = edges_hw(nms, t_used)

        t_own = otsu_t(l1)                                                  # None if flat/black frame
        if t_own is not None:
            t_prev = t_own                                                  # hold previous T when !has_best

        cfg = CFG_LANE if (a.lane_all or k > 0) else CFG_RESET
        res = hg.hough(edge, y_cut=(cfg[0], cfg[1]), border="zero", win=5, theta_skip=(cfg[2], cfg[3]))
        peaks = np.array([pack_peak(v, th, ad) for v, th, ad in res["top"]], dtype=np.uint32)

        word = (r << 16) | (b << 8) | g                                     # {pad = 0, R, B, G}
        np.savez_compressed(
            data / f"frame_{k:02d}.npz",
            inp=word.astype(np.uint32),
            gray=y.astype(np.uint8),
            sobel=t_sobel.astype(np.uint16),
            nms=nms.astype(np.uint16),
            edge=edge.astype(np.uint8),
            peaks=peaks,
            n_valid=np.uint32(res["n_valid"]),
            frame_id=np.uint32(k + 1),
            cfg=np.array(cfg, dtype=np.uint32),
            t_used=np.uint32(t_used),
        )
        Image.fromarray(rgb).save(data / f"rgb_{k:02d}.png")
        meta["frames"].append({
            "k": k,
            "name": name,
            "cfg": list(cfg),
            "t_used_hys": int(t_used),
            "t_otsu_own": t_own,
            "t_otsu_next": int(t_prev),
            "edges": int(edge.sum()),
            "n_valid": int(res["n_valid"]),
        })
        own_str = f"{t_own:4d}" if t_own is not None else "flat"
        print(
            f"frame {k:02d} {name:30s} T_used {t_used:4d} "
            f"(own {own_str} -> next {t_prev:4d}) "
            f"edges {int(edge.sum()):7d}  cfg {cfg}  n_valid {res['n_valid']:2d}  "
            f"peak0 {res['top'][0]}"
        )
    (data / "meta.json").write_text(json.dumps(meta, indent=1))

    ovl = out / "overlays"
    ovl.mkdir(exist_ok=True)
    missing = []
    ovl_files = []
    print("\nOverlays:")
    for n in OVERLAYS:
        mtimes = {}
        notes = []
        for ext in (".bit", ".hwh"):
            src = Path(a.vivado) / f"{n}{ext}"
            dst = ovl / f"{n}{ext}"
            if src.exists():
                shutil.copy2(src, dst)
                ovl_files.append(dst)
                mtimes[ext] = src.stat().st_mtime
            elif dst.exists():
                ovl_files.append(dst)
                mtimes[ext] = dst.stat().st_mtime
                notes.append(f"fallback existing {ext}")
            else:
                missing.append(f"{n}{ext}")
        if ".bit" in mtimes and ".hwh" in mtimes:
            ts_bit = datetime.fromtimestamp(mtimes[".bit"]).strftime("%Y-%m-%d %H:%M")
            ts_hwh = datetime.fromtimestamp(mtimes[".hwh"]).strftime("%Y-%m-%d %H:%M")
            if abs(mtimes[".bit"] - mtimes[".hwh"]) > 600:
                notes.append("WARN: bit/hwh mtime mismatch")
            tail = f"  [{', '.join(notes)}]" if notes else ""
            print(f"  {n:16s} .bit {ts_bit} | .hwh {ts_hwh}{tail}")
    if missing:
        print("WARNING: missing overlay files:", ", ".join(missing))

    if a.zip:
        z = out.parent / f"{out.name}.zip"
        to_zip = sorted(p for p in data.iterdir() if p.is_file())
        to_zip.extend(sorted(ovl_files))
        to_zip.extend(sorted(p for p in out.iterdir() if p.is_file() and p.suffix == ".ipynb"))
        lp = out / "lane_post.py"
        if lp.is_file():
            to_zip.append(lp)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in to_zip:
                zf.write(p, p.relative_to(out.parent))
        print(f"zip: {z} ({len(to_zip)} files, {z.stat().st_size / 1e6:.1f} MB)")
    print(f"done: {len(frames)} frames in {data}")


if __name__ == "__main__":
    main()