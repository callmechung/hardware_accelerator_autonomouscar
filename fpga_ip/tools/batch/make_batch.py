#!/usr/bin/env python3
"""make_batch.py - pick N images and build board_batch.zip for the batch run on the KV260.

Usage (from D:\\autocar\\fpga_ip, venv on):
  python tools/batch/make_batch.py --src D:/dataset/bdd100k_seg_v1 --n 1000 --seed 0 --day --zip
  python tools/batch/make_batch.py --src D:/dataset/xxx --list my_list.txt --zip       (fixed list, e.g. labeled test set)

Output folder board_batch/ (next to board/): images/ (copied jpg, same names), list.txt (run order; the first 100 / 500
are the 100 / 500 subsets), overlays/hough_loopback.{bit,hwh}, lane_post.py, batch_board.py; board_batch.zip with --zip.
"""
import argparse
import random
import shutil
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]          # fpga_ip/
IMG_EXT = {'.jpg', '.jpeg', '.png'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True)
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--day', action='store_true', help='skip dark images (mean gray < --min-gray), e.g. night')
    ap.add_argument('--min-gray', type=float, default=80.0)
    ap.add_argument('--list', default='', help='text file of image names (keeps this order, ignores --n/--seed)')
    ap.add_argument('--out', default=str(ROOT / 'board_batch'))
    ap.add_argument('--zip', action='store_true')
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if a.list:
        pick = [s.strip() for s in Path(a.list).read_text().splitlines() if s.strip()]
    else:
        allf = sorted(p.name for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        random.Random(a.seed).shuffle(allf)
        pick = []
        for nm in allf:
            im = cv2.imread(str(src / nm), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if im is None or im.shape != (180, 320):          # 1280x720 only
                continue
            if a.day and im.mean() < a.min_gray:
                continue
            pick.append(nm)
            if len(pick) == a.n:
                break
        if len(pick) < a.n:
            print(f'WARNING: only {len(pick)} images qualify')
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'overlays').mkdir(exist_ok=True)
    for nm in pick:
        dst = out / 'images' / nm
        if not dst.exists():
            shutil.copy2(src / nm, dst)
    (out / 'list.txt').write_text('\n'.join(pick) + '\n', newline='\n')
    for ext in ('.bit', '.hwh'):
        shutil.copy2(ROOT / 'vivado' / f'hough_loopback{ext}', out / 'overlays' / f'hough_loopback{ext}')
    shutil.copy2(ROOT / 'board' / 'lane_post.py', out / 'lane_post.py')
    shutil.copy2(Path(__file__).resolve().parent / 'batch_board.py', out / 'batch_board.py')
    print(f'{len(pick)} images -> {out}')
    if a.zip:
        z = out.parent / f'{out.name}.zip'
        files = [out / 'list.txt', out / 'lane_post.py', out / 'batch_board.py',
                 out / 'overlays' / 'hough_loopback.bit', out / 'overlays' / 'hough_loopback.hwh']
        files += [out / 'images' / nm for nm in pick]
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as f:          # jpg is already compressed
            for p in files:
                f.write(p, p.relative_to(out.parent))
        print(f'zip: {z} ({z.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
