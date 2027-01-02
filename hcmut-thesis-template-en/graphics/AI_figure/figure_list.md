# Figure list for LaTeX

All files are in `figures/` at their original resolution. The width is a suggestion as a fraction of `\textwidth`. Citation numbers in captions follow the reference list of draft_thesis_v2_2.docx.

| Figure | File | Pixels | Suggested width | Caption |
|---|---|---|---|---|
| 1.1 | fig1_1_road_deaths_by_user.png | 799×869 | 0.45\textwidth | Distribution of road traffic deaths by road user type, worldwide and by WHO region. Source: [1]. |
| 1.2 | fig1_2_adas_overview.png | 1387×1063 | 0.60\textwidth | Overview of ADAS functions around a vehicle and the sensors that support them. |
| 2.1 | fig2_1_cnn_blocks.png | 1720×750 | 0.70\textwidth | Sequence of convolution, BatchNorm, ReLU, and max pooling blocks. The feature map size decreases while the channel depth increases. |
| 2.2 | fig2_2_convolution.png | 603×423 | 0.55\textwidth | Single-channel convolution. A 3 × 3 filter slides over a 6 × 6 image with padding 1, and each output value is the sum of element-wise products within the window. |
| 2.3 | fig2_3_unet.png | 1620×1140 | 0.60\textwidth | U-Net architecture. |
| 2.4 | fig2_4_receptive_field.png | 2600×1000 | 0.90\textwidth | (a) Theoretical RF growing across each layer of the sequence in Table 2.2. (b) ERF showing the impact of each input pixel on the center output for 5 and 20 stacked 3 × 3 convolutional layers, where the dashed box marks the theoretical RF. |
| 2.5 | fig2_5_dice_label_smoothing.png | 2500×920 | 0.90\textwidth | (a) Dice measures the overlap between the predicted region and the ground-truth region. (b) Label smoothing distributes a small portion of probability across all classes (K = 4, ε = 0.1, illustrative values). |
| 2.6 | fig2_6_knowledge_distillation.png | 2800×1200 | 0.80\textwidth | Knowledge distillation. (a) The frozen teacher network and the student network process the same image. (b) Temperature flattens the distribution (illustrative logits z = [6, 3, 1, 0]). |
| 2.7 | fig2_7_int8_convolution.png | 2400×1172 | 0.70\textwidth | FP32 convolution (left) and INT8 convolution (right). The INT8 path accumulates into a 32-bit integer and requantizes the result to INT8 with an integer multiplication and a bit shift. |
| 2.8 | fig2_8_yolop.png | 1994×1136 | 0.65\textwidth | YOLOP architecture with one shared encoder and three decoders. Adapted from [13]. |
| 2.9 | fig2_9_hybridnets.png | 1946×925 | 0.75\textwidth | HybridNets architecture with the encoder (backbone and neck), the detection head, and the segmentation head. Adapted from [14]. |
| 2.10 | fig2_10_tatar_pipeline.png | 1028×922 | 0.45\textwidth | System pipeline of Tatar and Bayar, with PC training, QAT, DPU compilation, ARM pre- and post-processing, and inference on the KV260 B4096 DPU. Adapted from [15]. |
| 2.11 | fig2_11_tatar_results.png | 1494×480 | 0.90\textwidth | Drivable area segmentation results of Tatar and Bayar on (a) a summer night and (b) a daytime scene. Red and blue mark the two drivable area types. Adapted from [15]. |
| 3.1 | fig3_1_system_overview.png | 2100×1305 | 0.90\textwidth | Overall system block diagram. Dashed blocks are planned and not yet integrated. |
| 3.2 | fig3_2_training_pipeline.png | 1950×865 | 0.80\textwidth | Training pipeline of the AI subsystem. |
| 3.3 | fig3_3_onboard_pipeline.png | 2880×855 | 1.00\textwidth | On-board execution pipeline for a single camera frame. Labels on the arrows show the data passed between blocks. |
| 3.4 | fig3_4_stage_overlap.png | 1950×839 | 0.75\textwidth | Three overlapping pipeline stages across consecutive frames. Each stage must finish within one frame period. |
| 3.5 | fig3_5_fsnet_b2.png | 1852×1610 | 0.55\textwidth | U-shaped block diagram of FSNet B2 with C × H × W tensor dimensions. |
| 4.1 | fig4_1_deployment_flow.png | 1986×416 | 1.00\textwidth | Workflow for deploying FSNet B2 from the training machine to the Kria KV260. |
| 4.2 | fig4_2_training_curves.png | 2497×1043 | 1.00\textwidth | Training curves of FSNet B2 across three seeds: (a) loss, (b) road IoU, and (c) ego-lane IoU on the test set. Open circles show the ego-lane IoU on 408 full-label training images (seed 0). |
| 4.3 | fig4_3_confusion_matrix.png | 1289×1172 | 0.45\textwidth | Row-normalized confusion matrix (%) of FSNet B2, seed 0. |
| 4.4 | fig4_4_int8_dpu_iou.png | 2486×1098 | 0.90\textwidth | (a) Per-class IoU of FP32, the INT8 reference, and INT8 on the DPU. (b) DPU accuracy split between daytime and dark images. |
| 4.5 | fig4_5_ego_iou_histogram.png | 2492×851 | 1.00\textwidth | Per-frame ego-lane IoU distribution on the KV260 (rows 450–599 of the 1280 × 720 frame, 343 frames with an ego lane in the label). |
| 4.6 | fig4_6_qualitative_results.png | 1572×1633 | 0.65\textwidth | KV260 DPU outputs on five test images. The numbers above the right column give the IoU of each image for the classes present in the label. |

Example:

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{figures/fig2_1_cnn_blocks.png}
  \caption{Sequence of convolution, BatchNorm, ReLU, and max pooling blocks. The feature map size decreases while the channel depth increases.}
  \label{fig:fig2_1}
\end{figure}
```

`figures_unused/` holds three images that were removed from the text to keep the length within 50 pages: the SAE levels picture (old Figure 1.3, same content as Table 1.1), the configuration IoU plot (old Figure 4.4, same numbers as Table 4.5) and the latency breakdown plot (old Figure 4.8, same numbers as Table 4.7).
