# DPU baseline: FSNet B2 on the DPU-PYNQ 2.5 overlay (KV260)

The DPU is only the baseline (decision B1). Overlay on the board: DPU-PYNQ 2.5 (`dpu.bit`, B4096, Vitis AI 2.5), installed by Kria-PYNQ v3.0.

## Files

| File | What |
|---|---|
| `quantize_fsnet.py` | float / calib / test / deploy with vai_q_pytorch (Vitis AI 2.5 docker) |
| `arch.json` | `DPUCZDX8G_ISA1_B4096` (DPU-PYNQ KV260 overlay); compare with `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json` in the docker |
| `dpu_fsnet_board.py` | board side: load overlay + xmodel, preprocess, run, postprocess, overlay image |

## Inputs (from the AI teammate's Drive `capstone_ai/`, copy to `D:\dataset\capstone_ai\`)

- `models_final/B_hd640_p1s5_kdT_s0_weights.pt` (sha256 starts with `767cf45d`)
- `data/v2/hd_calib_640x320/` (200 calib PNG)
- `data/v2/hd_test_640x320/` (100 test PNG + `_gt.png`)

## Steps (PC)

1. Docker Desktop running ("Engine running"); disk image location on D: (Settings > Resources > Advanced).
2. `docker pull xilinx/vitis-ai:2.5`
3. PowerShell:
   `docker run -it --rm -v D:\autocar:/workspace/autocar -v D:\dataset\capstone_ai:/workspace/data xilinx/vitis-ai:2.5 bash`
4. Inside: `conda activate vitis-ai-pytorch` then `cd /workspace/autocar/fpga_ip/dpu`
5. ```
   W=/workspace/data/models_final/B_hd640_p1s5_kdT_s0_weights.pt
   R=/workspace/autocar/ai_computervision/repo
   C=/workspace/data/data/v2/hd_calib_640x320
   T=/workspace/data/data/v2/hd_test_640x320
   python quantize_fsnet.py --mode float  --weights $W --repo $R --test_dir $T
   python quantize_fsnet.py --mode calib  --weights $W --repo $R --calib_dir $C --test_dir $T
   python quantize_fsnet.py --mode test   --weights $W --repo $R --test_dir $T
   python quantize_fsnet.py --mode deploy --weights $W --repo $R --test_dir $T
   vai_c_xir -x quantize_result/FSNet_int.xmodel -a arch.json -o compiled -n fsnet_b2
   ```
6. Done when: the compile log reports 1 DPU subgraph; `compiled/fsnet_b2.xmodel` exists; INT8 drop of the ego lane vs FP32 within the accepted threshold (default 0.01, to be confirmed by the user).

## Steps (board, next lab)

Copy `compiled/fsnet_b2.xmodel` and `dpu_fsnet_board.py` next to the notebook; run L9 after the PL steps (loading `dpu.bit` replaces the PL overlay).

Status: scripts checked on the cloud (float mode with random weights; board helper with a fake runner). Not yet run in the Vitis AI docker nor on the board.
