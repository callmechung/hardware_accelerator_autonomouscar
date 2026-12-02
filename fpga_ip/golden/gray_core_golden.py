"""Golden model for gray_core / gray_converter (RGB -> 8-bit gray), bit-exact.

Formula (spec): Y = (COEF_R*R + COEF_G*G + COEF_B*B + 2**15) >> 16, integer arithmetic only.
  BT.709 (default, HD): 13933 / 46871 / 4732      BT.601 (SD): 19595 / 38470 / 7471   (each set sums to 65536)
Pixel word (32 bit): {pad[31:24], R[23:16], B[15:8], G[7:0]}. The pad byte is random and must not change Y.

Usage (from the repo root):
    python golden/gray_golden.py gen   --dir build/gray_core [--seed 1] [--n 2000] [--width 16] [--height 4]
                                       [--pv 0.5] [--pr 0.5] [--cycles 65536] [--coef 709|601]
    python golden/gray_golden.py check --dir build/gray_core [--dut out.hex]
(run_sim.py calls both for you; the arguments --dir, --n, --seed, --pv, --pr are the ones run_sim.py passes.)

Files written by gen (all LF line endings), one line per item:
    pix.hex       one pixel per line, 8 hex digits {pad,R,B,G}
    side.hex      one pixel per line, 1 hex digit: bit0 = TUSER (SOF), bit1 = TLAST (EOL)
    valid.txt     one cycle per line, 0/1: "a master that is idle may start a new beat this cycle"
                  (once TVALID is up it stays up until the handshake). Probability = pv (0..1).
    ready.txt     one cycle per line, 0/1: value of the sink's TREADY in that cycle. Probability = pr (0..1).
                  valid.txt and ready.txt have --cycles lines; the testbench wraps around if it runs out.
    expected.hex  one output beat per line, 3 hex digits: {side digit, Y[7:4], Y[3:0]}
    coef.txt      COEF_R COEF_G COEF_B used here; the testbench stops with FAIL if its own coefficients differ
The testbench must write the DUT output beats to out.hex in the same 3-digit format:
    $fwrite(f, "%01h%02h\\n", {2'b00, gray_tlast, gray_tuser}, gray_pixel);
check compares out.hex with expected.hex beat by beat and names the field that differs (Y, TUSER, TLAST).

Constants set by Claude (change them freely): defaults of --n, --width, --height, --pv, --pr, --cycles.
If --n is smaller than the number of directed pixels, only the first --n directed pixels are used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

COEFS = {
    "601": (19595, 38470, 7471),
    "709": (13933, 46871, 4732),
}
FLOAT_K = {  # only for the independent sanity check, not for the golden values
    "601": (0.299, 0.587, 0.114),
    "709": (0.2126, 0.7152, 0.0722),
}
ROUND = 1 << 15
MASK24 = (1 << 24) - 1


def gray(r, g, b, coef):
    """Exact integer golden. r, g, b: int or numpy int64 arrays in 0..255."""
    cr, cg, cb = coef
    return (cr * r + cg * g + cb * b + ROUND) >> 16


def check_coefs(coef):
    assert sum(coef) == 1 << 16, f"coefficients must sum to 65536, got {sum(coef)}"


def directed_pixels(coef, rng, per_class=6):
    """Corner pixels plus pixels on the rounding boundary (fraction 0x7FFF / 0x8000 / 0x8001) and Y extremes."""
    cr, cg, cb = coef
    pts = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255),
           (128, 128, 128), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    # search all 2^24 colors once with numpy (cheap), only to PICK directed test pixels
    v = np.arange(256, dtype=np.int64)
    s = (cr * v[:, None, None] + cg * v[None, :, None] + cb * v[None, None, :])  # [R, G, B]
    frac = s & 0xFFFF
    info = {}
    for name, val in (("below-half 0x7FFF", 0x7FFF), ("tie 0x8000", 0x8000), ("above-half 0x8001", 0x8001)):
        idx = np.argwhere(frac == val)
        info[name] = len(idx)
        if len(idx):
            pick = idx[rng.choice(len(idx), size=min(per_class, len(idx)), replace=False)]
            pts += [(int(r), int(g), int(b)) for r, g, b in pick]
    del s, frac
    return pts, info


def cmd_gen(a):
    coef = COEFS[a.coef]
    check_coefs(coef)
    rng = np.random.default_rng(a.seed)
    pts, info = directed_pixels(coef, rng)
    n_dir = len(pts)
    if a.n < n_dir:
        pts, n_dir = pts[:a.n], a.n
    rnd = rng.integers(0, 256, size=(a.n - n_dir, 3), dtype=np.int64)
    rgb = np.vstack([np.array(pts, dtype=np.int64).reshape(-1, 3), rnd])
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    pad = rng.integers(0, 256, size=a.n, dtype=np.int64)
    word = (pad << 24) | (r << 16) | (b << 8) | g
    y = gray(r, g, b, coef)

    # independent sanity check: float formula must agree within 1 (catches a wrong coefficient set)
    kr, kg, kb = FLOAT_K[a.coef]
    yf = np.floor(kr * r + kg * g + kb * b + 0.5).astype(np.int64)
    worst = int(np.abs(y - yf).max())
    assert worst <= 1, f"golden differs from the float formula by {worst} (> 1)"
    assert int(y.min()) >= 0 and int(y.max()) <= 255

    idx = np.arange(a.n)
    in_frame = idx % (a.width * a.height)
    tuser = (in_frame == 0).astype(np.int64)
    tlast = ((in_frame % a.width) == a.width - 1).astype(np.int64)
    side = tuser | (tlast << 1)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, lines):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    write("pix.hex", [f"{int(w):08x}" for w in word])
    write("side.hex", [f"{int(s):01x}" for s in side])
    write("expected.hex", [f"{int(s):01x}{int(v):02x}" for s, v in zip(side, y)])
    write("valid.txt", [str(int(x)) for x in (rng.random(size=a.cycles) < a.pv)])
    write("ready.txt", [str(int(x)) for x in (rng.random(size=a.cycles) < a.pr)])
    write("coef.txt", [f"{coef[0]} {coef[1]} {coef[2]}", f"BT.{a.coef}"])
    print(f"gen: {a.n} pixels ({n_dir} directed + {a.n - n_dir} random), coefficients {a.coef} {coef}, seed {a.seed}")
    print(f"     frame {a.width}x{a.height}, pv {a.pv}, pr {a.pr}, {a.cycles} cycles in valid/ready files, "
          f"max |golden - float formula| = {worst}")


def read_hex_lines(path):
    return [ln.strip().lower() for ln in Path(path).read_text().splitlines() if ln.strip()]


def cmd_check(a):
    out = Path(a.out_dir)
    exp = read_hex_lines(out / "expected.hex")
    dut_path = Path(a.dut) if a.dut else out / "out.hex"
    if not dut_path.exists():
        print(f"check: FAIL, no DUT output file {dut_path}")
        return 1
    dut = read_hex_lines(dut_path)
    bad = 0
    if len(dut) != len(exp):
        print(f"check: FAIL, beat count differs: DUT {len(dut)}, expected {len(exp)}")
        bad += 1
    for i, (d, e) in enumerate(zip(dut, exp)):
        if d == e:
            continue
        names = []
        if len(d) != 3 or "x" in d or "z" in d:
            names.append("format/X")
        else:
            ds, es = int(d[0], 16), int(e[0], 16)
            if int(d[1:], 16) != int(e[1:], 16):
                names.append("Y")
            if (ds ^ es) & 1:
                names.append("TUSER")
            if (ds ^ es) & 2:
                names.append("TLAST")
        bad += 1
        if bad <= 10:
            print(f"check: beat {i}: DUT {d} expected {e}  field(s): {', '.join(names) or '?'}")
    if bad:
        print(f"check: FAIL, {bad} problem(s) in {len(exp)} expected beats")
        return 1
    print(f"check: PASS, {len(exp)} beats bit-exact (Y, TUSER, TLAST)")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--n", type=int, default=2000)
    g.add_argument("--width", type=int, default=16)
    g.add_argument("--height", type=int, default=4)
    g.add_argument("--pv", type=float, default=0.5, help="probability 0..1 (placeholder default)")
    g.add_argument("--pr", type=float, default=0.5, help="probability 0..1 (placeholder default)")
    g.add_argument("--cycles", type=int, default=65536)
    g.add_argument("--coef", choices=sorted(COEFS), default="709", help="709 for HD (default), 601 for SD")
    c = sub.add_parser("check")
    c.add_argument("--dir", "--out-dir", dest="out_dir", required=True)
    c.add_argument("--dut", default=None, help="DUT output file (default: <out-dir>/out.hex)")
    a = p.parse_args()
    if a.cmd == "gen":
        cmd_gen(a)
        return 0
    return cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())