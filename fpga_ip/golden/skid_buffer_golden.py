#!/usr/bin/env python3
"""
skid_buffer_golden.py - golden model (NumPy) and T3 stimulus for tb/tb_skid_buffer.sv.

Golden model: a skid buffer must deliver every accepted beat once, in order, unchanged,
so the expected output is the input sequence itself, compared bit-exact on all W bits
(tdata, tstrb, tkeep, tlast, tid, tdest, tuser). The same gen -> simulate -> check flow
is reused later for IPs whose golden model does real work (gray, resize).

Usage (from the repo root; run_sim.py calls it for you):
    python golden/skid_buffer_golden.py gen   --dir build/skid_buffer --n 12 --seed 1 --pv 0.5 --pr 0.5
    python golden/skid_buffer_golden.py check --dir build/skid_buffer

gen writes into --dir:
    t3_beats.hex     n beats, one per line, 86 hex digits (W = 343 bits)   -> $readmemh
    t3_valid.txt     MAX_CYCLES bits, 1 = an idle master starts a beat in that cycle -> $readmemb
    t3_ready.txt     MAX_CYCLES bits, value of m_axis_tready in that cycle            -> $readmemb
    expected_t3.hex  golden_model(beats), same format as out_t3.hex
check compares out_t3.hex (written by the testbench) with expected_t3.hex.
Exit code: 0 = PASS, 1 = FAIL.
"""
import argparse
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("[golden] NumPy is missing: activate the venv, then: pip install numpy")

# Must match tb_skid_buffer.sv / skid_buffer.sv
DATA_BYTES = 32
ID_W = 8
DEST_W = 4
USER_W = 10
W = 8 * DATA_BYTES + 2 * DATA_BYTES + 1 + ID_W + DEST_W + USER_W   # 343 bits per beat
HEX_DIGITS = (W + 3) // 4                                          # 86
MAX_BEATS = 4096                                                   # MAX_BEATS in the testbench
MAX_CYCLES = 1 << 16                                               # MAX_CYCLES in the testbench

# Field layout of a packed beat, LSB first: {tuser, tdest, tid, tlast, tkeep, tstrb, tdata}
FIELDS = []
_lsb = 0
for _name, _width in (("tdata", 8 * DATA_BYTES), ("tstrb", DATA_BYTES), ("tkeep", DATA_BYTES),
                      ("tlast", 1), ("tid", ID_W), ("tdest", DEST_W), ("tuser", USER_W)):
    FIELDS.append((_name, _lsb, _width))
    _lsb += _width
assert _lsb == W


def golden_model(beats):
    """Reference behaviour of the skid buffer: the same beats, in the same order."""
    return list(beats)


def random_beats(rng, n):
    """n random W-bit beats (Python ints), built from random bytes."""
    raw = rng.integers(0, 256, size=(n, (W + 7) // 8), dtype=np.uint8)
    mask = (1 << W) - 1
    return [int.from_bytes(row.tobytes(), "big") & mask for row in raw]


def write_lines(path, lines):
    """Write with LF line endings on every OS (what $readmemh/$readmemb expect)."""
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))


def write_hex(path, beats, comment):
    write_lines(path, [f"// {comment}"] + [f"{b:0{HEX_DIGITS}x}" for b in beats])


def write_bits(path, bits, comment):
    write_lines(path, [f"// {comment}"] + ["1" if b else "0" for b in bits])


def read_hex(path):
    """Beats from a hex file; a line with x/z becomes None (unknown)."""
    beats = []
    for ln in path.read_text(encoding="ascii", errors="replace").splitlines():
        ln = ln.split("//")[0].strip()
        if not ln:
            continue
        try:
            beats.append(int(ln, 16))
        except ValueError:
            beats.append(None)
    return beats


def field_diff(got, exp):
    """Names of the fields that differ between two beats."""
    return [name for name, lsb, width in FIELDS
            if ((got >> lsb) ^ (exp >> lsb)) & ((1 << width) - 1)]


def cmd_gen(args):
    if not 1 <= args.n <= MAX_BEATS:
        sys.exit(f"[golden] --n must be 1..{MAX_BEATS}")
    if not (0 < args.pv <= 1 and 0 < args.pr <= 1):
        sys.exit("[golden] --pv and --pr must be in (0, 1]")
    rng = np.random.default_rng(args.seed)
    beats = random_beats(rng, args.n)
    # One draw per cycle for the whole schedule (the testbench uses 1 after MAX_CYCLES)
    cycles = MAX_CYCLES
    valid = rng.random(cycles) < args.pv
    ready = rng.random(cycles) < args.pr

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"seed {args.seed}, n {args.n}, pv {args.pv}, pr {args.pr}"
    write_hex(out / "t3_beats.hex", beats, f"T3 input beats, W = {W}, {tag}")
    write_bits(out / "t3_valid.txt", valid, f"T3 valid schedule, {cycles} cycles, {tag}")
    write_bits(out / "t3_ready.txt", ready, f"T3 ready schedule, {cycles} cycles, {tag}")
    write_hex(out / "expected_t3.hex", golden_model(beats), f"T3 expected output, {tag}")
    print(f"[golden] gen: {args.n} beats, {cycles} schedule cycles "
          f"(valid {valid.mean():.2f}, ready {ready.mean():.2f}), {tag}")
    return 0


def cmd_check(args):
    d = Path(args.dir)
    for f in ("expected_t3.hex", "out_t3.hex"):
        if not (d / f).exists():
            print(f"[golden] FAIL: {d / f} not found")
            return 1
    exp = read_hex(d / "expected_t3.hex")
    got = read_hex(d / "out_t3.hex")
    bad = []
    for i in range(min(len(exp), len(got))):
        if got[i] is None:
            bad.append(f"beat {i}: output has X/Z")
        elif got[i] != exp[i]:
            bad.append(f"beat {i}: differs in {', '.join(field_diff(got[i], exp[i]))}")
    if len(got) != len(exp):
        bad.append(f"{len(got)} beats out, {len(exp)} expected")
    if bad:
        print(f"[golden] FAIL: {len(bad)} problem(s)")
        for msg in bad[:10]:
            print(f"[golden]   {msg}")
        return 1
    print(f"[golden] PASS: {len(exp)}/{len(exp)} beats bit-exact (W = {W} bits)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Golden model and T3 stimulus for the skid buffer.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="write the T3 stimulus and the expected output")
    g.add_argument("--dir", required=True)
    g.add_argument("--n", type=int, default=12, help="number of beats (default 12)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--pv", type=float, default=0.5, help="p_valid: chance per cycle that an idle master starts a beat")
    g.add_argument("--pr", type=float, default=0.5, help="p_ready: chance per cycle that m_axis_tready = 1")
    c = sub.add_parser("check", help="compare out_t3.hex with expected_t3.hex, bit-exact")
    c.add_argument("--dir", required=True)
    args = ap.parse_args()
    return cmd_gen(args) if args.cmd == "gen" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())