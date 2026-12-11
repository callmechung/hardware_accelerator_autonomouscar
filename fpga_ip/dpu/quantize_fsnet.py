"""Quantize FSNet B2 (fsnet_m_p1s5, 640x320, 4 classes) for the DPU-PYNQ 2.5 overlay on the KV260 (DPUCZDX8G, B4096).

The DPU is only the BASELINE (decision B1): FSNet on the DPU is compared with the lane detection chain on the PL,
with the CPU, and with the team's own INT8 reference (int8_ref.py). The DPU result is NOT bit-exact with int8_ref.py
(power-of-2 scales vs per-channel M0/shift): compare pixel agreement and IoU only.

Run inside the Vitis AI 2.5 docker (xilinx/vitis-ai:2.5), conda env vitis-ai-pytorch. Python 3.7 syntax on purpose.

Weights, one of:
  --npz  fsnet_b2_fused.npz    from onnx_weights.py (the pack's FP32 ONNX, BN folded)   <- path used with the TV2 pack
  --weights W.pt               PyTorch state_dict of the unfused model (models_final/*_weights.pt)

  P=<fpga_test_pack>/handoff_s3b_fsnet_m_p1s5_640x320_s4
  python quantize_fsnet.py --mode float  --npz N --repo R --test_dir <pack>/images_test_100 --list <pack>/list.txt --ref_fp32 $P/test_fp32_logits_quarter.npy
  python quantize_fsnet.py --mode calib  --npz N --repo R --calib_dir D:/dataset/bdd100k_seg_v1 --exclude <pack>/list.txt --n_calib 200
  python quantize_fsnet.py --mode test   --npz N --repo R --test_dir ... --list ... --ref_fp32 ... --ref_int8 $P/test_int8_logits_quarter.npy
  python quantize_fsnet.py --mode deploy --npz N --repo R --test_dir ... --list ...
  vai_c_xir -x quantize_result/FSNet_int.xmodel -a arch.json -o compiled -n fsnet_b2

Images: 1280x720 -> crop (0, 0, 1280, 600), PIL BILINEAR resize to 640x320 (training rule, prep_input.py); 640x320 kept;
other sizes refused. Normalization (pixel - mean) / std on RGB, float32 (the quantizer chooses its own input fix_point).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(1, 3, 1, 1)   # config/preprocess_b.json
STD = np.array([58.395, 57.12, 57.375], np.float32).reshape(1, 3, 1, 1)
CLASSES = ('not_road', 'road_not_ours', 'ego_lane', 'adjacent_lane')       # runtime/types.py
INT8_REF_SCALE = 0.0941187                                                   # README_TV2: logit = q * 0.0941187
IMG_EXT = ('.png', '.jpg', '.jpeg', '.bmp')


def load_img(path, w=640, h=320):
    """Image file -> normalized (1, 3, h, w) float32."""
    img = Image.open(path).convert('RGB')
    if img.size == (1280, 720):
        img = img.crop((0, 0, 1280, 600)).resize((w, h), Image.BILINEAR)
    elif img.size != (w, h):
        raise ValueError('%s: size %s, expected 1280x720 or %dx%d' % (path, img.size, w, h))
    x = np.asarray(img, np.float32).transpose(2, 0, 1)[None]
    return torch.from_numpy((x - MEAN) / STD)


def list_images(folder, list_file=None):
    if list_file:
        names = [ln.strip() for ln in open(list_file) if ln.strip()]
        return [os.path.join(folder, n) for n in names]
    return sorted(p for p in glob.glob(os.path.join(folder, '*')) if p.lower().endswith(IMG_EXT) and not p.endswith('_gt.png'))


def build_model(a):
    sys.path.insert(0, os.path.abspath(a.repo))
    import models_custom as mc
    if a.npz:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import onnx_weights as ow
        return ow.load_npz_into(ow.build_fused(a.repo, a.arch), a.npz)
    m = mc.build_fsnet(a.arch, num_classes=4)
    ck = torch.load(a.weights, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    m.load_state_dict(sd, strict=True)
    m.deploy = True          # output = 1/8 logits (N, 4, 40, 80); upsample + argmax stay on the A53
    return m.eval()


def upsample_argmax(lg, h=320, w=640):
    """(N, 4, hq, wq) logits -> (N, h, w) classes: bilinear (align_corners=False) then argmax."""
    return F.interpolate(torch.as_tensor(lg, dtype=torch.float32), size=(h, w), mode='bilinear',
                         align_corners=False).argmax(1).numpy().astype(np.uint8)


def iou_between(pred, ref):
    """Per-class IoU of pred against ref (ref = labels or another model's argmax); 255 in ref ignored."""
    v = ref < 4
    c = np.bincount(ref[v].astype(np.int64) * 4 + pred[v], minlength=16).reshape(4, 4).astype(float)
    u = [c[k].sum() + c[:, k].sum() - c[k, k] for k in range(4)]
    return {CLASSES[k]: (float(c[k, k] / u[k]) if u[k] > 0 else None) for k in range(4)}      # None: class absent in both


def run_all(model, files):
    out = []
    with torch.no_grad():
        for p in files:
            out.append(model(load_img(p)).numpy()[0])
    return np.stack(out).astype(np.float32)


def report(tag, lg, files, ref_fp32=None, ref_int8=None):
    res = {'n': len(files)}
    P = upsample_argmax(lg)
    if ref_fp32 is not None:
        R = upsample_argmax(ref_fp32)
        res['agree_vs_fp32'] = float((P == R).mean())
        res['iou_vs_fp32'] = iou_between(P, R)
        res['max_abs_logit_diff_vs_fp32'] = float(np.abs(lg - ref_fp32).max())
    if ref_int8 is not None:
        R8 = upsample_argmax(ref_int8)
        res['agree_vs_int8_ref'] = float((P == R8).mean())
    gts = [p.rsplit('.', 1)[0] + '_gt.png' for p in files]
    if all(os.path.exists(g) for g in gts):
        Y = np.stack([np.array(Image.open(g)) for g in gts])
        res['iou_vs_labels'] = iou_between(P, Y)
    print(tag, json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=['float', 'calib', 'test', 'deploy'])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--npz', help='fused weights from onnx_weights.py')
    g.add_argument('--weights', help='unfused PyTorch state_dict')
    ap.add_argument('--repo', required=True, help='folder that holds models_custom.py')
    ap.add_argument('--arch', default='fsnet_m_p1s5')
    ap.add_argument('--calib_dir', default=None)
    ap.add_argument('--exclude', default=None, help='file with image names to keep out of calibration (the test list)')
    ap.add_argument('--n_calib', type=int, default=200)
    ap.add_argument('--test_dir', default=None)
    ap.add_argument('--list', default=None, help='order of the test images (list.txt of the pack)')
    ap.add_argument('--ref_fp32', default=None, help='test_fp32_logits_quarter.npy (N, 4, 40, 80)')
    ap.add_argument('--ref_int8', default=None, help='test_int8_logits_quarter.npy (N, 4, 40, 80) int8, x 0.0941187')
    ap.add_argument('--out', default='quantize_result')
    a = ap.parse_args()

    model = build_model(a)
    dummy = torch.zeros(1, 3, 320, 640)
    with torch.no_grad():
        print('logit shape (deploy):', tuple(model(dummy).shape))
    files = list_images(a.test_dir, a.list) if a.test_dir else []
    ref32 = np.load(a.ref_fp32).astype(np.float32) if a.ref_fp32 else None
    ref8 = np.load(a.ref_int8).astype(np.float32) * INT8_REF_SCALE if a.ref_int8 else None
    for r in (ref32, ref8):
        if r is not None:
            assert len(r) == len(files), 'reference has %d images, test list has %d' % (len(r), len(files))

    if a.mode == 'float':
        t0 = time.time()
        lg = run_all(model, files)
        np.save('logits_float.npy', lg)
        res = report('FP32 (rebuilt PyTorch model, %.1f s)' % (time.time() - t0), lg, files, ref32, ref8)
        json.dump(res, open('float_metrics.json', 'w'), indent=1)
        return

    from pytorch_nndct.apis import torch_quantizer          # only inside the Vitis AI docker
    quant_mode = 'calib' if a.mode == 'calib' else 'test'
    quantizer = torch_quantizer(quant_mode, model, (dummy,), output_dir=a.out, device=torch.device('cpu'))
    qmodel = quantizer.quant_model

    if a.mode == 'calib':
        assert a.calib_dir, '--calib_dir is required for --mode calib'
        skip = set(ln.strip() for ln in open(a.exclude)) if a.exclude else set()
        cands = [p for p in list_images(a.calib_dir) if os.path.basename(p) not in skip]
        rng = np.random.default_rng(0)
        cands = [cands[i] for i in sorted(rng.permutation(len(cands))[:a.n_calib])]
        assert cands, 'no calibration image in %s' % a.calib_dir
        with torch.no_grad():
            for i, p in enumerate(cands):
                qmodel(load_img(p))
                if (i + 1) % 50 == 0:
                    print('calib %d/%d' % (i + 1, len(cands)), flush=True)
        quantizer.export_quant_config()
        open(os.path.join(a.out, 'calib_list.txt'), 'w').write('\n'.join(os.path.basename(p) for p in cands))
        print('calibration done on %d images (%d excluded by --exclude) -> %s' % (len(cands), len(skip), a.out))
    elif a.mode == 'test':
        lg = run_all(qmodel, files)
        np.save('logits_dpu_sim.npy', lg)                  # board DPU output should be close to this
        res = report('INT8 (vai_q simulation of the DPU)', lg, files, ref32, ref8)
        json.dump(res, open('int8_metrics.json', 'w'), indent=1)
    else:   # deploy: batch 1, one forward pass, then export the xmodel for vai_c_xir
        with torch.no_grad():
            qmodel(load_img(files[0]) if files else dummy)
        quantizer.export_xmodel(output_dir=a.out, deploy_check=False)
        print('exported:', sorted(glob.glob(os.path.join(a.out, '*.xmodel'))))


if __name__ == '__main__':
    main()
