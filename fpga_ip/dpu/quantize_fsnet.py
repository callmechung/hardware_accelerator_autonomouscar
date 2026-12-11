"""Quantize FSNet (B2: fsnet_m_p1s5, 640x320, 4 classes) for the DPU-PYNQ 2.5 overlay on the KV260 (DPUCZDX8G, B4096).

The DPU is only the BASELINE (decision B1): FSNet on the DPU is compared with the lane detection chain on the PL and with the CPU.

Run inside the Vitis AI 2.5 docker (xilinx/vitis-ai:2.5), conda env vitis-ai-pytorch. Python 3.7 syntax on purpose.

  # 0) FP32 reference on the test images (same metric as the INT8 step below)
  python quantize_fsnet.py --mode float  --weights W.pt --repo R --test_dir T
  # 1) calibration (fixes the power-of-2 scales; writes quantize_result/)
  python quantize_fsnet.py --mode calib  --weights W.pt --repo R --calib_dir C --test_dir T
  # 2) INT8 accuracy as the DPU will compute it (quantizer simulation)
  python quantize_fsnet.py --mode test   --weights W.pt --repo R --test_dir T
  # 3) export the quantized model for the compiler -> quantize_result/FSNet_int.xmodel
  python quantize_fsnet.py --mode deploy --weights W.pt --repo R --test_dir T
  # 4) compile for the DPU-PYNQ KV260 overlay
  vai_c_xir -x quantize_result/FSNet_int.xmodel -a arch.json -o compiled -n fsnet_b2

W = models_final/B_hd640_p1s5_kdT_s0_weights.pt (state_dict, loaded strictly)
R = ai_computervision/repo (for models_custom.py)
C = data/v2/hd_calib_640x320 (calib_XXX.png, RGB, already cropped (0, 0, 1280, 600) and resized to 640x320)
T = data/v2/hd_test_640x320  (test_XXX.png + test_XXX_gt.png, labels 0..3, 255 ignored)

Metric here: IoU per class at 640x320 on the hd_test images (bilinear upsample of the 1/8 logits, then argmax).
It is NOT the official iou_320 on 408 images of int8_sim.py; it is only used to compare FP32 and INT8 on the same set.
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
CLASSES = ('not road', 'road not ours', 'ego lane', 'adjacent lane')       # runtime/types.py


def load_img(path):
    """RGB PNG (H, W, 3) uint8 -> normalized (1, 3, H, W) float32, as in int8_sim.preprocess."""
    x = np.array(Image.open(path).convert('RGB'), np.float32).transpose(2, 0, 1)[None]
    return torch.from_numpy((x - MEAN) / STD)


def build_model(repo, arch, weights):
    sys.path.insert(0, os.path.abspath(repo))
    import models_custom as mc
    m = mc.build_fsnet(arch, num_classes=4)
    ck = torch.load(weights, map_location='cpu')
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    m.load_state_dict(sd, strict=True)
    bad = mc.contract_violations(m)
    assert not bad, 'operator contract v1 violated: %s' % (bad,)
    m.deploy = True          # output = 1/8 logits (N, 4, H/8, W/8); upsample + argmax stay on the A53
    return m.eval()


def iou_from_conf(c):
    c = np.asarray(c, float).reshape(4, 4)
    iou = [c[k, k] / max(c[k].sum() + c[:, k].sum() - c[k, k], 1) for k in range(4)]
    road = c[1:, 1:].sum() / max(c[1:, 1:].sum() + c[0, 1:].sum() + c[1:, 0].sum(), 1)
    return iou, road


def evaluate(model, test_dir, n_max=0):
    """Returns (metrics dict, list of per-image argmax maps for agreement checks)."""
    files = sorted(p for p in glob.glob(os.path.join(test_dir, 'test_*.png')) if not p.endswith('_gt.png'))
    if n_max:
        files = files[:n_max]
    assert files, 'no test_*.png in %s' % test_dir
    conf = np.zeros(16)
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for p in files:
            x = load_img(p)
            lg = model(x)
            pred = F.interpolate(lg, size=x.shape[2:], mode='bilinear', align_corners=False).argmax(1)[0].numpy().astype(np.uint8)
            y = np.array(Image.open(p[:-4] + '_gt.png'))
            v = y < 4
            conf += np.bincount(y[v].astype(np.int64) * 4 + pred[v], minlength=16)
            preds.append(pred)
    iou, road = iou_from_conf(conf)
    res = dict(n=len(files), seconds=round(time.time() - t0, 1), road_iou=float(road),
               **{CLASSES[k].replace(' ', '_'): float(iou[k]) for k in range(4)})
    return res, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', required=True, choices=['float', 'calib', 'test', 'deploy'])
    ap.add_argument('--weights', required=True)
    ap.add_argument('--repo', required=True, help='folder that holds models_custom.py')
    ap.add_argument('--arch', default='fsnet_m_p1s5')
    ap.add_argument('--w', type=int, default=640)
    ap.add_argument('--h', type=int, default=320)
    ap.add_argument('--calib_dir', default=None)
    ap.add_argument('--n_calib', type=int, default=200, help='number of calibration images (the hd_calib set has 200)')
    ap.add_argument('--test_dir', required=True)
    ap.add_argument('--n_test', type=int, default=0, help='0 = all test images')
    ap.add_argument('--out', default='quantize_result')
    a = ap.parse_args()

    model = build_model(a.repo, a.arch, a.weights)
    dummy = torch.zeros(1, 3, a.h, a.w)
    with torch.no_grad():
        print('logit shape (deploy):', tuple(model(dummy).shape))

    if a.mode == 'float':
        res, _ = evaluate(model, a.test_dir, a.n_test)
        print(json.dumps(res, indent=1))
        json.dump(res, open('float_metrics.json', 'w'), indent=1)
        return

    from pytorch_nndct.apis import torch_quantizer          # only inside the Vitis AI docker
    quant_mode = 'calib' if a.mode == 'calib' else 'test'
    quantizer = torch_quantizer(quant_mode, model, (dummy,), output_dir=a.out, device=torch.device('cpu'))
    qmodel = quantizer.quant_model

    if a.mode == 'calib':
        assert a.calib_dir, '--calib_dir is required for --mode calib'
        files = sorted(glob.glob(os.path.join(a.calib_dir, 'calib_*.png')))[:a.n_calib]
        assert files, 'no calib_*.png in %s' % a.calib_dir
        with torch.no_grad():
            for i, p in enumerate(files):
                qmodel(load_img(p))
                if (i + 1) % 50 == 0:
                    print('calib %d/%d' % (i + 1, len(files)), flush=True)
        quantizer.export_quant_config()
        print('calibration done on %d images -> %s' % (len(files), a.out))
    elif a.mode == 'test':
        res, _ = evaluate(qmodel, a.test_dir, a.n_test)
        print(json.dumps(res, indent=1))
        json.dump(res, open('int8_metrics.json', 'w'), indent=1)
        if os.path.exists('float_metrics.json'):
            f = json.load(open('float_metrics.json'))
            for k in ('ego_lane', 'adjacent_lane', 'road_not_ours', 'road_iou'):
                print('%-14s FP32 %.4f  INT8 %.4f  drop %+.4f' % (k, f[k], res[k], res[k] - f[k]))
    else:   # deploy: batch 1, one forward pass, then export the xmodel for vai_c_xir
        files = sorted(p for p in glob.glob(os.path.join(a.test_dir, 'test_*.png')) if not p.endswith('_gt.png'))
        with torch.no_grad():
            qmodel(load_img(files[0]))
        quantizer.export_xmodel(output_dir=a.out, deploy_check=False)
        print('exported:', sorted(glob.glob(os.path.join(a.out, '*.xmodel'))))


if __name__ == '__main__':
    main()
