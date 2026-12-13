#!/usr/bin/env python3
"""make_eval_pack.py - (laptop) build eval_pack/ + eval_pack.zip to upload to the KV260 Jupyter.

Usage (from the repo root, venv on):
  python ai_computervision/fusion/make_eval_pack.py --labeled D:/dataset/labeled_test_408 --dpu-dir D:/autocar/fpga_ip/board --zip
  python ai_computervision/fusion/make_eval_pack.py --labeled D:/dataset/labeled_test_408 --n 20 --zip      (small try first)

--labeled : folder made by export_labeled_test.py (images/, gt/, gt_hd/, list.txt, meta.csv)
--dpu-dir : folder with dpu.bit, dpu.hwh, dpu.xclbin, fsnet_b2.xmodel (TV2's L9 folder). If omitted or incomplete, board_dpu.py
            looks on the board in ../board/ and in the pynq_dpu package folder.

Pack layout (one folder, everything the notebook needs):
  eval_pack/
    run_eval.ipynb
    batch_board.py lane_post.py dpu_fsnet_board.py              (TV2, copied unchanged from fpga_ip/)
    fuse_lane.py dpu_fast.py board_dpu.py eval_fusion.py test_fuse.py test_dpu_fast.py
    list.txt meta.csv images/ gt/ gt_hd/
    overlays/hough_loopback.bit .hwh                             (fpga_ip/vivado/)
    dpu/dpu.bit dpu.hwh dpu.xclbin fsnet_b2.xmodel               (if --dpu-dir)
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # ai_computervision/fusion
REPO = HERE.parents[1]
FPGA = REPO / 'fpga_ip'
OWN = ('fuse_lane.py', 'dpu_fast.py', 'board_dpu.py', 'eval_fusion.py', 'test_fuse.py', 'test_dpu_fast.py', 'run_eval.ipynb')
TV2 = (FPGA / 'tools' / 'batch' / 'batch_board.py', FPGA / 'board' / 'lane_post.py', FPGA / 'board' / 'dpu_fsnet_board.py')
DPU = ('dpu.bit', 'dpu.hwh', 'dpu.xclbin', 'fsnet_b2.xmodel')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labeled', required=True)
    ap.add_argument('--dpu-dir', default='')
    ap.add_argument('--out', default=str(FPGA / 'board_eval' / 'eval_pack'))
    ap.add_argument('--n', type=int, default=0, help='first N images of list.txt (0 = all)')
    ap.add_argument('--zip', action='store_true')
    a = ap.parse_args()
    src, out = Path(a.labeled), Path(a.out)
    names = [s.strip() for s in (src / 'list.txt').read_text().splitlines() if s.strip()]
    if a.n:
        names = names[:a.n]
    miss = [n for n in names if not ((src / 'images' / n).exists() and (src / 'gt' / f'{Path(n).stem}.png').exists()
                                     and (src / 'gt_hd' / f'{Path(n).stem}.png').exists())]
    if miss:
        sys.exit(f'{len(miss)} images lack an image or a label in {src}, e.g. {miss[:3]}')
    for p in TV2 + tuple(HERE / f for f in OWN) + (FPGA / 'vivado' / 'hough_loopback.bit', FPGA / 'vivado' / 'hough_loopback.hwh'):
        if not p.exists():
            sys.exit(f'missing {p}')

    if out.exists():
        shutil.rmtree(out)
    for d in ('images', 'gt', 'gt_hd', 'overlays', 'dpu'):
        (out / d).mkdir(parents=True)
    for n in names:
        stem = Path(n).stem
        shutil.copy2(src / 'images' / n, out / 'images' / n)
        shutil.copy2(src / 'gt' / f'{stem}.png', out / 'gt' / f'{stem}.png')
        shutil.copy2(src / 'gt_hd' / f'{stem}.png', out / 'gt_hd' / f'{stem}.png')
    (out / 'list.txt').write_text('\n'.join(names) + '\n', newline='\n')
    if (src / 'meta.csv').exists():
        lines = (src / 'meta.csv').read_text().splitlines()
        (out / 'meta.csv').write_text('\n'.join(lines[:len(names) + 1]) + '\n', newline='\n')
    for p in TV2:
        shutil.copy2(p, out / p.name)
    for f in OWN:
        shutil.copy2(HERE / f, out / f)
    for ext in ('.bit', '.hwh'):
        shutil.copy2(FPGA / 'vivado' / f'hough_loopback{ext}', out / 'overlays' / f'hough_loopback{ext}')
    got = []
    if a.dpu_dir:
        for f in DPU:
            p = Path(a.dpu_dir) / f
            if p.exists():
                shutil.copy2(p, out / 'dpu' / f); got.append(f)
    lack = [f for f in DPU if f not in got]
    print(f'{len(names)} images + labels -> {out}')
    print('DPU files in the pack:', got or 'none')
    if lack:
        print(f'WARNING: {lack} not in the pack; board_dpu.py will look in ../board/ and the pynq_dpu folder on the board')
    if a.zip:
        z = out.parent / f'{out.name}.zip'
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as f:          # jpg/png/bit are already compressed or small
            for p in sorted(out.rglob('*')):
                if p.is_file():
                    f.write(p, p.relative_to(out.parent))
        print(f'zip: {z} ({z.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
