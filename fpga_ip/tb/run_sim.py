#!/usr/bin/env python3
"""
run_sim.py - run SystemVerilog testbenches with the Vivado simulator (xsim)
in batch mode and print PASS or FAIL for each one.

Usage (from the repo root, with the venv active):
    python tb/run_sim.py                          # run every test listed in TESTS
    python tb/run_sim.py skid_buffer              # run one test
    python tb/run_sim.py skid_buffer --seed 7     # another seed ($urandom and Python stimulus)
    python tb/run_sim.py skid_buffer --n 100 --pv 0.3 --pr 0.7   # T3 size and p_valid/p_ready
    python tb/run_sim.py skid_buffer --gui        # open the xsim GUI (waveforms), no verdict
    python tb/run_sim.py sobel --width 5 --n 20   # Sobel: W = 5 (golden --width, xelab -generic_top W=5), 20 frames
    python tb/run_sim.py sobel --gen-args "--bad-kind onerow --bad 0.3"   # extra options for the golden gen
    python tb/run_sim.py sobel --gen-only         # step 0: only the golden gen (files in build/sobel), no simulation

For each test, inside build/<test>/ (never committed):
    0. golden gen  python <golden> gen  (stimulus files + expected output)  [if the test has one]
    1. compile     xvlog <.v sources> (plain Verilog), then xvlog -sv <other sources>
    2. elaborate   xelab <top> -debug typical -s <top>_snap [-f xelab_opts.txt: -generic_top W=<width>]
    3. simulate    xsim <top>_snap -R -sv_seed <seed> [-f xsim_plusargs.txt]
    4. golden check python <golden> check (bit-exact compare)              [if the test has one]
    Verdict: FAIL on a non-zero exit code or an ERROR/FATAL line in any step;
    PASS only if the testbench printed "TEST PASSED" and the golden check passed.
Exit code: 0 if every test passed, 1 otherwise.
"""
import argparse
import shlex
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV = dict(os.environ)   # environment for the tools; XILINX_VIVADO is added in main()

# Test name -> top module, source files (repo-relative, in compile order) and golden script.
# Add one entry per IP, e.g. "gray": {"top": "tb_gray", "srcs": [...], "golden": "golden/gray_golden.py"}.
TESTS = {
    "skid_buffer": {
        "top": "tb_skid_buffer",
        "srcs": ["rtl/skid_buffer.sv", "tb/tb_skid_buffer.sv"],
        "golden": "golden/skid_buffer_golden.py",
    },
    "sobel": {
        "top": "tb_sobel",
        "srcs": ["rtl/sobel_wrapper.v", "rtl/frame_ctrl.sv", "rtl/line_buffer.sv",
                 "rtl/window.sv", "rtl/sobel_core.sv", "rtl/skid_buffer.sv",
                 "tb/tb_sobel_converter.sv"],
        "golden": "golden/sobel_golden.py",
        "width": 16,                      # default W: golden --width and xelab -generic_top W=...
    },
    "hough": {
        "top": "tb_hough",
        "srcs": ["rtl/hough_wrapper.v", "rtl/hough_pkg.sv", "rtl/hough_axil.sv",
                 "rtl/hough_fifo.sv", "rtl/hough_lane.sv", "rtl/hough_peak.sv",
                 "rtl/hough_core.sv", "tb/tb_hough.sv"],
        "golden": "golden/hough_sim_golden.py",
        "width": 128,
    },
}

# Folders searched for the Vivado tools when xvlog is not on PATH.
VIVADO_BIN_GLOBS = [
    r"C:\Xilinx\2025.1\Vivado\bin",
    r"C:\Xilinx\2025.1\*\bin",
    r"C:\Xilinx\2025.1\*\*\bin",
    r"C:\Xilinx\Vivado\2025.1\bin",
]

# Lines that mean failure: "ERROR: ..." (Vivado tools, testbench), "Error: ..."/"Fatal: ..." (xsim)
BAD_LINE = re.compile(r"\s*(?:ERROR|FATAL|Error:|Fatal:)")
# Testbench lines echoed to the console
ECHO_LINE = re.compile(r"\s*(?:\[T|Summary:|TEST |N_BEATS|\$finish)")


def tool_file(name):
    """Vivado ships xvlog/xelab/xsim as .bat files on Windows."""
    return name + ".bat" if os.name == "nt" else name


def find_vivado_bin(user_bin):
    if user_bin:
        path = Path(user_bin)
        if (path / tool_file("xvlog")).exists():
            return path
        sys.exit(f"xvlog not found in {path}")
    on_path = shutil.which("xvlog")
    if on_path:
        return Path(on_path).parent
    env = os.environ.get("XILINX_VIVADO")
    if env and (Path(env) / "bin" / tool_file("xvlog")).exists():
        return Path(env) / "bin"
    for pattern in VIVADO_BIN_GLOBS:
        for cand in glob.glob(pattern):
            if (Path(cand) / tool_file("xvlog")).exists():
                return Path(cand)
    sys.exit("Cannot find the Vivado tools. Run again with --vivado-bin <folder that contains xvlog.bat>.")


def short(arg):
    """Show paths inside the repo as relative paths, to keep the console readable."""
    try:
        return str(Path(arg).relative_to(REPO))
    except ValueError:
        return arg


def run_step(label, cmd, cwd):
    """Run one tool, save its console output to <label>.out, return (ok, output)."""
    cmd = [str(c) for c in cmd]
    print(f"  [{label}] {Path(cmd[0]).name} {' '.join(short(a) for a in cmd[1:])}")
    result = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, errors="replace")
    output = result.stdout + result.stderr
    (cwd / f"{label}.out").write_text(output, encoding="utf-8")
    lines = output.splitlines()
    bad = [ln for ln in lines if BAD_LINE.match(ln)]
    ok = result.returncode == 0 and not bad
    if not ok:
        print(f"  [{label}] failed (exit code {result.returncode}, {len(bad)} ERROR/FATAL line(s)). Lines to look at:")
        if bad:
            show = bad[:20]
        elif len(lines) > 15:                 # no ERROR line: the cause is usually at the top
            show = lines[:5] + ["..."] + lines[-10:]
        else:
            show = lines
        for ln in show:
            print(f"      {ln}")
        print(f"  full output: {cwd / (label + '.out')}")
    return ok, output


def run_test(name, cfg, tools, args):
    print(f"=== {name} (top {cfg['top']}, seed {args.seed}) ===")
    build = REPO / "build" / name
    if build.exists():
        shutil.rmtree(build)              # start clean so no stale file is reused
    build.mkdir(parents=True)

    srcs = [REPO / s for s in cfg["srcs"]]
    width = (args.width or cfg["width"]) if "width" in cfg else None   # only tests with a W parameter
    golden = REPO / cfg["golden"] if cfg.get("golden") else None
    missing = [str(s) for s in srcs + ([golden] if golden else []) if not s.exists()]
    if missing:
        print(f"  missing file(s): {', '.join(missing)}")
        return False

    plusargs = []
    if golden:                            # stimulus + expected output, before the simulation
        gen_cmd = [sys.executable, golden, "gen", "--dir", build, "--n", args.n,
                   "--seed", args.seed, "--pv", args.pv, "--pr", args.pr]
        if width is not None:
            gen_cmd += ["--width", width]
        gen_cmd += shlex.split(args.gen_args)
        ok, out = run_step("golden_gen", gen_cmd, build)
        if not ok:
            return False
        print(f"      {out.strip()}")
        # Plusargs go in an options file (xsim -f): on Windows, xsim.bat splits command-line
        # arguments at '=' (a batch delimiter), so "-testplusarg N_BEATS=12" would arrive broken.
        opts = f"-testplusarg STIM_FILES -testplusarg N_BEATS={args.n}"
        (build / "xsim_plusargs.txt").write_bytes((opts + "\n").encode("ascii"))
        print(f"      xsim_plusargs.txt: {opts}")
        plusargs = ["-f", "xsim_plusargs.txt"]
        if args.gen_only:
            print(f"  [gen-only] stimulus and expected files are in {build}; no compile, no simulation")
            return True
    elif args.gen_only:
        print("  [gen-only] this test has no golden: nothing to generate")
        return False

    snap = cfg["top"] + "_snap"
    v_srcs = [s for s in srcs if s.suffix == ".v"]       # compiled as plain Verilog (no -sv), like Vivado does
    sv_srcs = [s for s in srcs if s.suffix != ".v"]
    ok = True
    if v_srcs:
        ok, _ = run_step("compile_v", [tools["xvlog"], *v_srcs], build)
    if ok and sv_srcs:
        ok, _ = run_step("compile", [tools["xvlog"], "-sv", *sv_srcs], build)
    if ok:
        elab_cmd = [tools["xelab"], cfg["top"], "-debug", "typical", "-s", snap]
        if width is not None:
            # options file for the same reason as xsim_plusargs.txt: the .bat wrapper splits "W=16" at '='
            (build / "xelab_opts.txt").write_bytes(f"-generic_top W={width}\n".encode("ascii"))
            print(f"      xelab_opts.txt: -generic_top W={width}")
            elab_cmd += ["-f", "xelab_opts.txt"]
        ok, _ = run_step("elaborate", elab_cmd, build)
    if not ok:
        return False

    if args.gui:
        print("  [simulate] opening the xsim GUI: click Run All (or type 'run all' in the Tcl Console);")
        print("             close it when done (no verdict in GUI mode)")
        subprocess.run([str(tools["xsim"]), snap, "-gui", "-sv_seed", str(args.seed), *plusargs],
                       cwd=build, env=ENV)
        return None

    ok, output = run_step("simulate", [tools["xsim"], snap, "-R", "-sv_seed", args.seed, *plusargs], build)
    for ln in output.splitlines():        # echo the testbench's own result lines
        if ECHO_LINE.match(ln):
            print(f"      {ln.strip()}")
    passed = ok and "TEST PASSED" in output and "TEST FAILED" not in output

    if golden:                            # bit-exact compare of the simulation output
        gok, gout = run_step("golden_check", [sys.executable, golden, "check", "--dir", build], build)
        if gok:                           # on failure run_step has already printed the lines
            print(f"      {gout.strip()}")
        passed = passed and gok
    return passed


def main():
    ap = argparse.ArgumentParser(description="Run testbenches with xsim and print PASS/FAIL.")
    ap.add_argument("tests", nargs="*", help=f"tests to run (default: all): {', '.join(TESTS)}")
    ap.add_argument("--seed", type=int, default=1, help="seed for $urandom (xsim -sv_seed) and the golden stimulus")
    ap.add_argument("--n", type=int, default=12, help="beats per test (+N_BEATS), default 12; for sobel: number of frames")
    ap.add_argument("--pv", type=float, default=0.5, help="p_valid for the random test, default 0.5 (placeholder)")
    ap.add_argument("--pr", type=float, default=0.5, help="p_ready for the random test, default 0.5 (placeholder)")
    ap.add_argument("--width", type=int, default=None,
                    help="W for tests that have it (sobel): golden --width and xelab -generic_top W=...")
    ap.add_argument("--gen-args", default="", help='extra options for the golden gen, e.g. "--bad-kind col --bad 0.3"')
    ap.add_argument("--gen-only", action="store_true", help="run only the golden gen (step 0), no compile or simulation")
    ap.add_argument("--gui", action="store_true", help="open the xsim GUI instead of running in batch")
    ap.add_argument("--vivado-bin", help="folder that contains xvlog/xelab/xsim")
    args = ap.parse_args()

    names = args.tests or list(TESTS)
    unknown = [n for n in names if n not in TESTS]
    if unknown:
        sys.exit(f"unknown test(s): {', '.join(unknown)}. Known: {', '.join(TESTS)}")
    if args.gui and len(names) != 1:
        sys.exit("--gui needs exactly one test name")

    if args.gen_only:                     # step 0 needs Python only, not the Vivado tools
        tools = {}
    else:
        bin_dir = find_vivado_bin(args.vivado_bin)
        tools = {t: bin_dir / tool_file(t) for t in ("xvlog", "xelab", "xsim")}
        # UG900: scripts that call xvlog/xelab/xsim should define XILINX_VIVADO (the Vivado install folder)
        ENV.setdefault("XILINX_VIVADO", str(bin_dir.parent))
        print(f"Vivado tools: {bin_dir}")

    results = {n: run_test(n, TESTS[n], tools, args) for n in names}
    if args.gui:
        return 0

    print("=== summary ===")
    for n, passed in results.items():
        print(f"  {('GEN OK' if passed else 'GEN FAIL') if args.gen_only else ('PASS' if passed else 'FAIL')}  {n}")
    all_passed = all(results.values())
    print("PASS" if all_passed else "FAIL")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())