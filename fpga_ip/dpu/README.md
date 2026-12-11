# DPU baseline: FSNet B2 on the DPU-PYNQ 2.5 overlay (KV260)

The DPU is only the baseline (decision B1). Overlay on the board: DPU-PYNQ 2.5 (`dpu.bit`, B4096, Vitis AI 2.5), installed by Kria-PYNQ v3.0.
The DPU result is NOT bit-exact with the team's `int8_ref.py` (power-of-2 scales vs per-channel M0/shift): compare pixel agreement and IoU only.

## Files

| File | What |
|---|---|
| `onnx_weights.py` | pack ONNX (BN folded) -> `fsnet_b2_fused.npz` for PyTorch; `--check` compares with onnxruntime |
| `quantize_fsnet.py` | float / calib / test / deploy with vai_q_pytorch (Vitis AI 2.5 docker) |
| `arch.json` | `DPUCZDX8G_ISA1_B4096`; compare with `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json` in the docker |
| `dpu_fsnet_board.py` | board: load overlay + xmodel, preprocess, run, postprocess, agreement, overlay image |

## Inputs

- TV2 pack from the AI teammate (Drive: `handoff_s3b_fsnet_m_p1s5_640x320_s4_v1.zip`), unzipped to `D:\dataset\fpga_test_pack\`:
  `handoff_s3b_fsnet_m_p1s5_640x320_s4/` (ONNX `fsnet_m_p1s5_c4_640x320.onnx`, `test_fp32_logits_quarter.npy`, `test_int8_logits_quarter.npy`, `int8_meta.json` ...), `images_test_100/`, `list.txt`.
- Calibration images: the pack has none, so use our own 1280x720 BDD100K frames `D:\dataset\bdd100k_seg_v1` (names in `list.txt` are excluded).

## Steps (PC, Vitis AI 2.5 docker)

```
docker run -it --rm -v D:\autocar:/workspace/autocar -v D:\dataset:/workspace/dataset xilinx/vitis-ai:2.5 bash
conda activate vitis-ai-pytorch
cd /workspace/autocar/fpga_ip/dpu
pip install onnx onnxruntime            # only for step 1 (if missing in the docker)
K=/workspace/dataset/fpga_test_pack
P=$K/handoff_s3b_fsnet_m_p1s5_640x320_s4
R=/workspace/autocar/ai_computervision/repo
T="--test_dir $K/images_test_100 --list $K/list.txt"
python onnx_weights.py --onnx $P/fsnet_m_p1s5_c4_640x320.onnx --repo $R --out fsnet_b2_fused.npz --check
python quantize_fsnet.py --mode float  --npz fsnet_b2_fused.npz --repo $R $T --ref_fp32 $P/test_fp32_logits_quarter.npy --ref_int8 $P/test_int8_logits_quarter.npy
python quantize_fsnet.py --mode calib  --npz fsnet_b2_fused.npz --repo $R --calib_dir /workspace/dataset/bdd100k_seg_v1 --exclude $K/list.txt --n_calib 200
python quantize_fsnet.py --mode test   --npz fsnet_b2_fused.npz --repo $R $T --ref_fp32 $P/test_fp32_logits_quarter.npy --ref_int8 $P/test_int8_logits_quarter.npy
python quantize_fsnet.py --mode deploy --npz fsnet_b2_fused.npz --repo $R $T
vai_c_xir -x quantize_result/FSNet_int.xmodel -a arch.json -o compiled -n fsnet_b2
```

Check after each step:
1. `onnx_weights --check`: max |torch - onnx| about 1e-4 or less.
2. `float`: `agree_vs_fp32` = 1.0 and `max_abs_logit_diff_vs_fp32` small (about 1e-3 or less) -> rebuilt model and preprocessing match the pack. If not, stop: preprocessing or weight mapping is wrong.
3. `calib`: `calibration done on N images`.
4. `test`: `agree_vs_fp32` (the pack's own INT8 reaches 99.27% on 408 images) and `agree_vs_int8_ref`; accepted drop to be confirmed by the user.
5. `vai_c_xir`: log reports 1 DPU subgraph; `compiled/fsnet_b2.xmodel` exists.

## Steps (board)

Copy `compiled/fsnet_b2.xmodel`, `logits_dpu_sim.npy`, the pack's `images_test_100/`, `list.txt`, `test_fp32_logits_quarter.npy` next to the notebook. Run L9 after the PL steps (loading `dpu.bit` replaces the PL overlay):

```python
from pathlib import Path
from dpu_fsnet_board import DpuFsnet, run_list, agreement, postprocess, overlay, preprocess_frame
net = DpuFsnet('fsnet_b2.xmodel')
files = [Path('images_test_100') / n.strip() for n in open('list.txt') if n.strip()]
lg, ts = run_list(net, files)
print('DPU ms median', 1e3 * np.median(ts))
print('agree vs vai_q sim', agreement(lg, np.load('logits_dpu_sim.npy')))
print('agree vs FP32     ', agreement(lg, np.load('test_fp32_logits_quarter.npy')))
```

Status: scripts checked on the cloud (ONNX round trip with a random fused model: max diff 3e-5; float mode; board helper with a fake runner). Not yet run in the Vitis AI docker nor on the board.
