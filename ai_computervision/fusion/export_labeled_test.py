#!/usr/bin/env python3
"""export_labeled_test.py - (Colab) export the 408 labeled TEST images as 1280x720 originals + 4-class labels for the board evaluation.

Why a new export: data/v2/hd_test_640x320/ holds only cropped 640x320 images, but the Hough chain of TV2 needs the full 1280x720 frame.

Reads (ROOT = $CAPSTONE_ROOT, default /content/drive/MyDrive/capstone_ai):
  data/v2/pilot_drv_manifest.csv   rows with split_v2 == "test" (408), columns id, v1_split (+ bright, road_frac if present)
  data/bdd100k_seg.tar             .../images_10k/10k/{train|val}/.../{id}.jpg and .../seg_maps/labels/.../{id}_train_id.png (0 road, 255 ignore)
  data/v2/drv_masks_3274.tar       {id}.png (0 background, 1 ego lane, 2 adjacent lane)
Writes OUT (default ROOT/eval/labeled_test_408):
  images/{id}.jpg    original JPEG bytes copied unchanged from the tar (1280x720)
  gt/{id}.png        4-class label 640x320 = crop rows 0..599 + NEAREST resize, the SAME rule as training (make_hd_pilot.py)
  gt_hd/{id}.png     4-class label 1280x720 (no crop, no resize), for lane metrics in frame coordinates (rows 450..719)
  list.txt           {id}.jpg, manifest order
  meta.csv           k, id, v1_split, bright, road_frac
Label values: 0 not_road, 1 road_not_ours, 2 ego_lane, 3 adjacent_lane, 255 ignore.
Check: if data/v2/pilot_drv_y_640x320.npy exists, every gt/{id}.png is compared pixel by pixel with the cache row of that id
(the cache that the 408-image test numbers of the model were computed on). Any difference -> exit code 1.

Usage (Colab, after mounting Drive):
  !python export_labeled_test.py                      # all 408
  !python export_labeled_test.py --n 20               # quick try
  then: !cd /content/drive/MyDrive/capstone_ai/eval && zip -qr0 labeled_test_408.zip labeled_test_408
"""
import argparse
import io
import os
import shutil
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image

CROP = (0, 0, 1280, 600)


def index_tar(path):
    """(split, id) -> (offset, size) of the JPEG and of the road label, as in make_hd_pilot.index_tar."""
    imgs, labs = {}, {}
    with tarfile.open(path, 'r:') as tf:
        for m in tf:
            if not m.isfile():
                continue
            d, b = '/' + os.path.dirname(m.name) + '/', os.path.basename(m.name)
            sp = 'train' if '/train' in d else ('val' if '/val' in d else None)
            if '/images_10k/' in d and b.lower().endswith('.jpg') and sp:
                imgs[(sp, b[:-4])] = (m.offset_data, m.size)
            elif '/seg_maps/labels/' in d and b.endswith('_train_id.png') and sp:
                labs[(sp, b[:-len('_train_id.png')])] = (m.offset_data, m.size)
    return imgs, labs


def index_drv(path):
    drvs = {}
    with tarfile.open(path, 'r:') as tf:
        for m in tf:
            if m.isfile() and m.name.lower().endswith('.png'):
                drvs[os.path.basename(m.name)[:-4]] = (m.offset_data, m.size)
    return drvs


def make_label(s, d):
    """Same rule as make_hd_pilot.make_label: s road mask (0 road, 255 ignore), d drivable mask (0, 1 ego, 2 adjacent)."""
    road, ign = (s == 0), (s == 255)
    lab = road.astype(np.uint8)
    lab[d == 1] = 2
    lab[d == 2] = 3
    lab[((d == 1) | (d == 2)) & ~road & ~ign] = 255
    lab[ign] = 255
    return lab


def read(fh, off, size):
    fh.seek(off)
    return fh.read(size)


def local_copy(src, scratch):
    if not scratch:
        return src
    os.makedirs(scratch, exist_ok=True)
    dst = os.path.join(scratch, os.path.basename(src))
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
        print(f'copying {src} -> {dst} ({os.path.getsize(src) / 1e9:.2f} GB)', flush=True)
        shutil.copyfile(src, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.environ.get('CAPSTONE_ROOT', '/content/drive/MyDrive/capstone_ai'))
    ap.add_argument('--manifest', default='data/v2/pilot_drv_manifest.csv')
    ap.add_argument('--seg_tar', default='data/bdd100k_seg.tar')
    ap.add_argument('--drv_tar', default='data/v2/drv_masks_3274.tar')
    ap.add_argument('--cache_y', default='data/v2/pilot_drv_y_640x320.npy')
    ap.add_argument('--out', default='')
    ap.add_argument('--scratch', default='/content/scratch', help='local copy of the tars (faster than reading Drive); "" = read Drive directly')
    ap.add_argument('--n', type=int, default=0, help='0 = all test rows')
    a = ap.parse_args()
    R = a.root
    out = a.out or os.path.join(R, 'eval', 'labeled_test_408')
    t0 = time.time()

    man = pd.read_csv(os.path.join(R, a.manifest))
    for c in ('id', 'v1_split', 'split_v2'):
        assert c in man.columns, f'manifest lacks column {c}'
    te = man[man.split_v2 == 'test']
    if a.n:
        te = te.iloc[:a.n]
    print(f'{len(te)} test rows in the manifest order', flush=True)

    seg = local_copy(os.path.join(R, a.seg_tar), a.scratch)
    drv = local_copy(os.path.join(R, a.drv_tar), a.scratch)
    imgs, labs = index_tar(seg)
    drvs = index_drv(drv)
    miss = [r.id for r in te.itertuples() if (r.v1_split, r.id) not in imgs or (r.v1_split, r.id) not in labs or r.id not in drvs]
    if miss:
        sys.exit(f'tar members missing for {len(miss)} images, e.g. {miss[:3]}')

    cache = None
    cp = os.path.join(R, a.cache_y)
    if os.path.exists(cp):
        cache = np.load(cp, mmap_mode='r')
        assert len(cache) == len(man), (len(cache), len(man))
    else:
        print(f'NO {cp}: the pixel check against the training cache is skipped')

    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ('images', 'gt', 'gt_hd'):
        os.makedirs(os.path.join(tmp, sub))
    fs, fd = open(seg, 'rb'), open(drv, 'rb')
    names, rows, n_diff, bad_size = [], [], 0, []
    for k, (i, r) in enumerate(zip(te.index, te.itertuples())):
        key = (r.v1_split, r.id)
        jpg = read(fs, *imgs[key])
        im = Image.open(io.BytesIO(jpg))
        sl = Image.open(io.BytesIO(read(fs, *labs[key])))
        dm = Image.open(io.BytesIO(read(fd, *drvs[r.id])))
        if not (im.size == sl.size == dm.size == (1280, 720)):
            bad_size.append(r.id)
            continue
        s_full, d_full = np.asarray(sl), np.asarray(dm)
        if s_full.ndim != 2 or d_full.ndim != 2:
            sys.exit(f'{r.id}: mask is not single-channel')
        gt_hd = make_label(s_full, d_full)
        s = np.asarray(sl.crop(CROP).resize((640, 320), Image.NEAREST))
        d = np.asarray(dm.crop(CROP).resize((640, 320), Image.NEAREST))
        gt = make_label(s, d)
        if cache is not None:
            n_diff += int((np.asarray(cache[i]) != gt).sum())
        with open(os.path.join(tmp, 'images', f'{r.id}.jpg'), 'wb') as f:
            f.write(jpg)
        Image.fromarray(gt).save(os.path.join(tmp, 'gt', f'{r.id}.png'))
        Image.fromarray(gt_hd).save(os.path.join(tmp, 'gt_hd', f'{r.id}.png'))
        names.append(f'{r.id}.jpg')
        rows.append(dict(k=len(rows), id=r.id, v1_split=r.v1_split,
                         bright=getattr(r, 'bright', np.nan), road_frac=getattr(r, 'road_frac', np.nan)))
        if (k + 1) % 50 == 0:
            print(f'  {k + 1}/{len(te)}  {time.time() - t0:.0f}s', flush=True)
    fs.close(); fd.close()
    if bad_size:
        print(f'SKIPPED {len(bad_size)} images that are not 1280x720: {bad_size[:5]}')
    with open(os.path.join(tmp, 'list.txt'), 'w', newline='\n') as f:
        f.write('\n'.join(names) + '\n')
    pd.DataFrame(rows).to_csv(os.path.join(tmp, 'meta.csv'), index=False)
    if cache is not None and n_diff:
        print(f'RESULT: FAIL - {n_diff} label pixels differ from {a.cache_y}; nothing written to {out}')
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit(1)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print(f'wrote {len(names)} images + labels to {out} in {time.time() - t0:.0f}s')
    print('RESULT:', 'PASS (gt 640x320 identical to the training cache)' if cache is not None else 'done (not compared with the cache)')


if __name__ == '__main__':
    main()
