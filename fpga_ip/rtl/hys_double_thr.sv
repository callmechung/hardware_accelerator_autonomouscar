`timescale 1ns/1ps

// Double threshold front-end for Canny hysteresis (0-cycle combinational pass-through).
//   Receives NMS output from nms_wrapper:
//     s_data = {5'b0, nms_val[10:0]}
//     s_user = {T_high[10:0], SOF}
//   Uses T_INIT for the first SKIP_FRAMES frames after reset (blocking incoming
//   T_high during warm-up / BRAM flush), then latches T_high on each accepted SOF
//   beat so every frame uses one consistent pair (T_high, T_low = T_high >> 1).
//   Outputs 2-bit labels matching OpenCV cv::Canny strict '>' comparison:
//     2'b10 = Strong (nms_val > T_high)
//     2'b01 = Weak   (T_low < nms_val <= T_high)
//     2'b00 = None   (nms_val <= T_low; also safe when T_high == 0 and nms_val == 0)
module hys_double_thr
 #(
    parameter int T_INIT      = 150, // neutral warm-up T_high (~cv2.Canny(75, 150), delta_I ~ 38)
    parameter int SKIP_FRAMES = 2    // frames forced to T_INIT after reset (0, 1 -> Otsu from frame 2)
  ) (
    input  logic        aclk,
    input  logic        aresetn,

    // upstream: from nms_wrapper (s_axis)
    input  logic        s_valid,
    output logic        s_ready,
    input  logic [15:0] s_data,    // {5'b0, nms_val[10:0]}
    input  logic [11:0] s_user,    // {T_high[10:0], SOF}
    input  logic        s_last,    // EOF

    // downstream: to frame_ctrl (DATA_W = 2)
    output logic        m_valid,
    input  logic        m_ready,
    output logic [1:0]  m_data,    // 2'b00 = 0, 2'b01 = W, 2'b10 = S
    output logic        m_last
  );

  localparam int               CNT_W      = (SKIP_FRAMES > 0) ? $clog2(SKIP_FRAMES + 1) : 1;
  localparam logic [CNT_W-1:0] SKIP_VAL   = CNT_W'(SKIP_FRAMES);
  localparam logic [10:0]      T_INIT_VAL = 11'(T_INIT);

  localparam logic [1:0]       LBL_NONE   = 2'b00;
  localparam logic [1:0]       LBL_WEAK   = 2'b01;
  localparam logic [1:0]       LBL_STRONG = 2'b10;

  logic [10:0] nms_val;
  logic [10:0] t_high_in;
  logic        sof_in;

  logic [CNT_W-1:0] sof_cnt;
  logic             use_input;
  logic [10:0]      t_high_reg;
  logic [10:0]      t_high;
  logic [10:0]      t_low;

  assign nms_val   = s_data[10:0];
  assign t_high_in = s_user[11:1];
  assign sof_in    = s_user[0];

  // 0-cycle handshake pass-through
  assign m_valid   = s_valid;
  assign s_ready   = m_ready;
  assign m_last    = s_last;

  // Saturated counter: skip first SKIP_FRAMES frames (force T_INIT), then accept T_high on SOF
  assign use_input = (sof_cnt == SKIP_VAL);

  always_ff @(posedge aclk or negedge aresetn) begin : thr_latch
    if (!aresetn) begin
      sof_cnt    <= '0;
      t_high_reg <= T_INIT_VAL;
    end
    else if (s_valid && s_ready && sof_in) begin
      if (!use_input) begin
        sof_cnt    <= sof_cnt + 1'b1;
        t_high_reg <= T_INIT_VAL;
      end
      else begin
        t_high_reg <= t_high_in;
      end
    end
  end

  // Use incoming T_high immediately on SOF once warm-up is done; fixed 2:1 ratio (T_low = T_high >> 1)
  assign t_high = (sof_in && use_input) ? t_high_in : t_high_reg;
  assign t_low  = {1'b0, t_high[10:1]};

  // Strict '>' classification (matches OpenCV cv::Canny and keeps nms_val==0 as LBL_NONE even if T_high==0)
  always_comb begin : classify
    if (nms_val > t_high)
      m_data = LBL_STRONG;
    else if (nms_val > t_low)
      m_data = LBL_WEAK;
    else
      m_data = LBL_NONE;
  end

endmodule
