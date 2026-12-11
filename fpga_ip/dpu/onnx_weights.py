"""Load the FP32 ONNX of the handoff pack (BN already folded) back into the PyTorch FSNet, for vai_q_pytorch.

Vitis AI 2.5 has no ONNX quantizer for the DPU, so the DPU path rebuilds the network from models_custom.py
(fuse_for_deploy: conv with bias, no BN, deploy=True) and copies the weights of the ONNX Conv nodes, matched
in execution order with the nn.Conv2d modules (shapes are checked one by one).

  python onnx_weights.py --onnx fsnet_m_p1s5_c4_640x320.onnx --repo <ai_computervision/repo> --out fsnet_b2_fused.npz [--check]

--check runs onnxruntime and the rebuilt PyTorch model on the same random input and prints the max difference.
The npz holds the state_dict of the fused model; quantize_fsnet.py loads it with --npz (no onnx needed in the docker).
"""
import argparse
import os
import sys

import numpy as np
import torch


def build_fused(repo, arch='fsnet_m_p1s5'):
    sys.path.insert(0, os.path.abspath(repo))
    import models_custom as mc
    return mc.fuse_for_deploy(mc.build_fsnet(arch, num_classes=4))      # BN folded, deploy=True


def conv_order(model, h, w):
    """nn.Conv2d modules in the order they run in forward()."""
    order, hooks = [], []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            hooks.append(m.register_forward_hook(lambda mod, i, o, n=name: order.append(n)))
    with torch.no_grad():
        model(torch.zeros(1, 3, h, w))
    for hk in hooks:
        hk.remove()
    return order


def onnx_to_state_dict(onnx_path, model, h, w):
    import onnx
    from onnx import numpy_helper
    g = onnx.load(onnx_path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    convs = [n for n in g.node if n.op_type == 'Conv']
    names = conv_order(model, h, w)
    assert len(convs) == len(names), 'ONNX has %d Conv, model has %d' % (len(convs), len(names))
    mods = dict(model.named_modules())
    sd = {}
    for node, name in zip(convs, names):
        m = mods[name]
        wt = init[node.input[1]]
        assert tuple(wt.shape) == tuple(m.weight.shape), '%s: ONNX %s vs model %s' % (name, wt.shape, tuple(m.weight.shape))
        sd[name + '.weight'] = wt
        if len(node.input) > 2:
            sd[name + '.bias'] = init[node.input[2]]
        else:
            sd[name + '.bias'] = np.zeros(wt.shape[0], np.float32)
    return sd


def load_npz_into(model, npz_path):
    z = np.load(npz_path)
    sd = {k: torch.from_numpy(z[k]) for k in z.files}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert not [k for k in missing if k.endswith(('weight', 'bias'))], missing   # only BN buffers may be absent (BN is gone)
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--arch', default='fsnet_m_p1s5')
    ap.add_argument('--w', type=int, default=640)
    ap.add_argument('--h', type=int, default=320)
    ap.add_argument('--out', default='fsnet_b2_fused.npz')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    model = build_fused(a.repo, a.arch)
    sd = onnx_to_state_dict(a.onnx, model, a.h, a.w)
    np.savez(a.out, **sd)
    print('wrote %s: %d tensors' % (a.out, len(sd)))
    if a.check:
        import onnxruntime as ort
        load_npz_into(model, a.out)
        x = np.random.default_rng(0).standard_normal((1, 3, a.h, a.w)).astype(np.float32)
        sess = ort.InferenceSession(a.onnx, providers=['CPUExecutionProvider'])
        ref = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        with torch.no_grad():
            got = model(torch.from_numpy(x)).numpy()
        print('output shape', got.shape, '| max |torch - onnx| =', float(np.abs(got - ref).max()))


if __name__ == '__main__':
    main()
