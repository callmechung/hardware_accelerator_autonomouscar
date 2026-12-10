#!/usr/bin/env python3
"""Stimulus generator and bit-exact checker for tb_hough (wraps hough_golden.py).

Supports run_sim.py's `gen` and `check` workflow without modifying hough_golden.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hough_golden as hg


def draw_line(img, x0, y0, x1, y1, thickness=1):
    """Rasterize a digital line segment into boolean array img (H, W)."""
    h, w = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.round(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.round(np.linspace(y0, y1, steps + 1)).astype(int)
    for dx in range(-(thickness // 2), thickness - (thickness // 2)):
        for dy in range(-(thickness // 2), thickness - (thickness // 2)):
            xx = np.clip(xs + dx, 0, w - 1)
            yy = np.clip(ys + dy, 0, h - 1)
            img[yy, xx] = True


def make_frames(w, h, n_frames, rng):
    """Build diverse test frames and per-frame CSR configs (y_top, y_bot, skip_lo, skip_hi)."""
    frames = []
    configs = []

    for f in range(n_frames):
        img = np.zeros((h, w), dtype=bool)
        kind = f % 5

        if kind == 0:
            # Frame type 0: default reset config, multiple strong lines + dense burst for FIFO full
            y_top, y_bot = 0, h - 1
            skip_lo, skip_hi = 1, 0  # lo > hi => no skip
            draw_line(img, 2, h - 2, w - 3, 2, thickness=2)          # left-lane style diagonal
            draw_line(img, 4, 3, w - 5, h - 3, thickness=2)          # right-lane style diagonal
            draw_line(img, w // 3, 0, w // 3, h - 1, thickness=1)    # vertical line (theta = 0)
            # Dense horizontal 2-row strip across the middle (saturates > 2047 when W = 1280!)
            mid = h // 2
            img[mid:min(h, mid + 2), :] = True

        elif kind == 1:
            # Frame type 1: ROI y_cut active + theta_skip active (75..105 skips horizontal ~90 deg)
            # Also put edges at (0,0) SOF and row h-1 to verify SOF uses new shadow config immediately!
            y_top = max(2, h // 6)
            y_bot = min(h - 3, h - 1 - h // 6)
            skip_lo, skip_hi = 75, 105
            img[0, :] = True                 # row 0 (including SOF pixel 0,0) -> MUST be cut by y_top!
            img[h - 1, :] = True             # last row -> MUST be cut by y_bot!
            img[h // 2, :] = True            # horizontal inside ROI -> MUST be skipped by theta 75..105!
            draw_line(img, 5, y_bot, w - 6, y_top, thickness=2)
            draw_line(img, w // 2, 0, w // 2, h - 1, thickness=2)

        elif kind == 2:
            # Frame type 2: Empty / below-floor noise frame -> n_valid = 0, all PEAK[0..15] = 0
            # Verifies read-and-clear left zero residual votes from previous frame!
            y_top, y_bot = 0, h - 1
            skip_lo, skip_hi = 130, 60       # lo > hi => no skip
            # Sprinkle only 15 isolated pixels (< FLOOR = 60)
            pts_x = rng.integers(0, w, size=15)
            pts_y = rng.integers(0, h, size=15)
            img[pts_y, pts_x] = True

        elif kind == 3:
            # Frame type 3: Equal-vote tie lines + SOF row included (y_top = 0)
            y_top, y_bot = 0, h - 1
            skip_lo, skip_hi = 0, 5          # skip near-vertical 0..5 deg
            img[0, :min(w, 90)] = True       # SOF pixel (0,0) is an edge and inside ROI!
            c1, c2 = w // 4, (3 * w) // 4
            if h > 70:
                img[2:72, c1] = True         # 70-pixel vertical (theta=0 -> skipped by 0..5!)
                img[10, :min(w, 85)] = True
                img[h - 11, :min(w, 85)] = True
            else:
                draw_line(img, 0, h // 3, w - 1, h // 3, thickness=2)
                draw_line(img, 0, (2 * h) // 3, w - 1, (2 * h) // 3, thickness=2)

        else:
            # Frame type 4: Random lines + random clutter + random ROI & theta_skip
            t0 = int(rng.integers(0, max(1, h // 4)))
            t1 = int(rng.integers(max(t0 + 1, (3 * h) // 4), h))
            y_top, y_bot = t0, t1
            if rng.random() < 0.5:
                skip_lo, skip_hi = 100, 50   # disabled
            else:
                lo = int(rng.integers(10, 120))
                skip_lo, skip_hi = lo, min(179, lo + int(rng.integers(5, 40)))
            for _ in range(4):
                x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
                x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
                draw_line(img, x0, y0, x1, y1, thickness=2)
            img |= (rng.random((h, w)) < 0.04)

        frames.append(img)
        configs.append((y_top, y_bot, skip_lo, skip_hi))

    return frames, configs


def pack_peak(votes, theta, rho_addr):
    """Pack PEAK[i] 32-bit word: [7:0] theta, [17:8] rho_addr, [28:18] votes."""
    if votes <= 0:
        return 0
    return ((int(votes) & 0x7FF) << 18) | ((int(rho_addr) & 0x3FF) << 8) | (int(theta) & 0xFF)


def cmd_gen(args):
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w = args.width
    h = args.height if args.height else (720 if w == 1280 else max(72, (w * 3) // 4))
    n_frames = max(1, args.n)
    rng = np.random.default_rng(args.seed)

    frames, configs = make_frames(w, h, n_frames, rng)

    beats_in = n_frames * w * h

    # Write pix.hex (random upper 7 bits to prove RTL only uses tdata[0]!) and side.hex
    with open(out_dir / "pix.hex", "w", newline="\n") as fp, \
         open(out_dir / "side.hex", "w", newline="\n") as fs:
        for img in frames:
            flat = img.ravel()
            noise_hi = rng.integers(0, 128, size=flat.size, dtype=np.uint8) << 1
            pix_bytes = noise_hi | flat.astype(np.uint8)
            for idx, b in enumerate(pix_bytes):
                sof = 1 if idx == 0 else 0
                eof = 1 if idx == flat.size - 1 else 0
                side = (eof << 1) | sof
                fp.write(f"{int(b):02x}\n")
                fs.write(f"{side:01x}\n")

    # Write per-frame configs and expected outputs using hough_golden.py (WIN = 5, border = 'zero')
    with open(out_dir / "frame_cfg.txt", "w", newline="\n") as fc, \
         open(out_dir / "expected.hex", "w", newline="\n") as fe:
        for f_idx, (img, cfg) in enumerate(zip(frames, configs)):
            y_top, y_bot, skip_lo, skip_hi = cfg
            fc.write(f"{y_top} {y_bot} {skip_lo} {skip_hi}\n")

            res = hg.hough(
                img,
                y_cut=(y_top, y_bot),
                border="zero",
                win=5,
                k=hg.K_TOP,
                floor=hg.FLOOR,
                theta_skip=(skip_lo, skip_hi),
                x0=w // 2,
                y0=h // 2,
                rho_off=hg.RHO_OFF,
                cnt_max=hg.CNT_MAX,
            )
            # Line 0 of frame in expected.hex: frame_id (1-based) and n_valid packed, followed by 16 PEAK words
            fe.write(f"{f_idx + 1:08x} {int(res['n_valid']):02x}\n")
            for v, th, ad in res["top"]:
                fe.write(f"{pack_peak(v, th, ad):08x}\n")

    # valid.txt stream throttling pattern
    v_bits = (rng.random(args.cycles) < args.pv).astype(int)
    if not v_bits.any():
        v_bits[0] = 1
    with open(out_dir / "valid.txt", "w", newline="\n") as fv:
        for b in v_bits:
            fv.write(f"{int(b)}\n")

    with open(out_dir / "cfg.txt", "w", newline="\n") as fcfg:
        fcfg.write(f"W {w}\n")
        fcfg.write(f"H {h}\n")
        fcfg.write(f"FRAMES {n_frames}\n")
        fcfg.write(f"BEATS_IN {beats_in}\n")

    print(f"gen ok: W={w} H={h} FRAMES={n_frames} BEATS_IN={beats_in} pv={args.pv}")


def cmd_check(args):
    out_dir = Path(args.dir)
    exp_lines = [ln.strip().lower() for ln in (out_dir / "expected.hex").read_text().splitlines() if ln.strip()]
    dut_path = out_dir / args.dut
    if not dut_path.exists():
        print(f"ERROR: {dut_path} not found")
        sys.exit(1)
    dut_lines = [ln.strip().lower() for ln in dut_path.read_text().splitlines() if ln.strip()]

    if len(dut_lines) != len(exp_lines):
        print(f"ERROR: line count mismatch: out.hex has {len(dut_lines)}, expected.hex has {len(exp_lines)}")
        sys.exit(1)

    mismatches = 0
    for idx, (got, exp) in enumerate(zip(dut_lines, exp_lines)):
        if got != exp:
            f_no = idx // 17
            slot = idx % 17
            what = "HEADER (FRAME_ID N_VALID)" if slot == 0 else f"PEAK[{slot - 1}]"
            if mismatches < 20:
                print(f"ERROR: frame {f_no} {what}: DUT='{got}' != EXP='{exp}'")
            mismatches += 1

    if mismatches:
        print(f"ERROR: {mismatches} mismatch(es) against hough_golden.py")
        sys.exit(1)

    n_frames = len(exp_lines) // 17
    print(f"check ok: {n_frames} frame(s), all {len(exp_lines)} CSR words bit-exact with hough_golden.py")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen")
    p_gen.add_argument("--dir", required=True)
    p_gen.add_argument("--n", type=int, default=5)
    p_gen.add_argument("--seed", type=int, default=1)
    p_gen.add_argument("--pv", type=float, default=0.8)
    p_gen.add_argument("--pr", type=float, default=1.0)  # placeholder for run_sim.py compatibility
    p_gen.add_argument("--width", type=int, default=128)
    p_gen.add_argument("--height", type=int, default=0)
    p_gen.add_argument("--cycles", type=int, default=65536)

    p_chk = sub.add_parser("check")
    p_chk.add_argument("--dir", required=True)
    p_chk.add_argument("--dut", default="out.hex")

    args = ap.parse_args()
    if args.cmd == "gen":
        cmd_gen(args)
    else:
        cmd_check(args)


if __name__ == "__main__":
    main()
