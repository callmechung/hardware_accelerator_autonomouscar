`timescale 1ns/1ps

// 1-pass 3x3 feedback hysteresis core (K = 1) for Canny edge detection.
//   Input labels from frame_ctrl (DATA_W = 2): 2'b00 = None, 2'b01 = Weak, 2'b10 = Strong.
//   Internal buffers (top before mid):
//     - top_buf (W x 1-bit): stores updated Strong flag of row r-1 at center_col = wr_col - 1.
//     - mid_buf (W x 2-bit): stores raw 2-bit labels of row r at wr_col.
//   Window borders outside the frame are forced to 0 (ZERO_BORDER).
//   Causal neighbours (top_l, top_c, top_r, mid_l) use updated Strong flags, enabling
//   unlimited propagation in forward raster directions and 1-pixel look-ahead backward.
//   Requires W >= 3 so top_buf read (rd_col = col+1) and write (center_col = col-1) never collide.
//   Latency: 1 cycle (flag_path / output_path registers -> skid_buffer).
module hys_core #(
    parameter  int W     = 1280,
    localparam int COL_W = (W > 1) ? $clog2(W) : 1
  ) (
    input  logic             aclk,
    input  logic             aresetn,

    // pipeline global enable: hys_en = !p_valid | p_ready
    input  logic             hys_en,

    // from frame_ctrl (DATA_W = 2: 2'b00 = 0, 2'b01 = W, 2'b10 = S)
    input  logic             push_en,
    input  logic [1:0]       push_data,
    input  logic [COL_W-1:0] wr_col,
    input  logic [COL_W-1:0] rd_col,

    input  logic             win_valid,
    input  logic             win_top,
    input  logic             win_bot,
    input  logic             win_left,
    input  logic             win_right,
    input  logic             win_sof,
    input  logic             win_eof,

    // to skid_buffer (u_skid_out)
    output logic             p_valid,
    output logic [7:0]       pixel,      // {7'b0, edge}
    output logic             p_sof,
    output logic             p_eof
  );

  // Guard parameter boundary: for W < 3, top_buf rd_col (x+1) collides with center_col (x-1)
  generate
    if (W < 3) begin : g_err_w
      $error("hys_core: W must be >= 3 (got W = %0d) to avoid top_buf read/write address collision.", W);
    end
  endgenerate

  localparam logic [1:0] LBL_NONE   = 2'b00;
  localparam logic [1:0] LBL_WEAK   = 2'b01;
  localparam logic [1:0] LBL_STRONG = 2'b10;

  logic center_strong;

  /* ----- Line Buffers and Window Shift Registers (top -> mid -> bot) ----- */
  localparam logic [COL_W-1:0] X_LAST = COL_W'(W - 1);
  logic [COL_W-1:0] center_col;

  assign center_col = (wr_col == '0) ? X_LAST : (wr_col - 1'b1);

  (* ram_style = "block" *) logic       top_buf [0:W-1];  // row r-1: 1-bit updated Strong flag
  (* ram_style = "block" *) logic [1:0] mid_buf [0:W-1];  // row r  : 2-bit raw label

  // Window shift registers
  logic       top_l, top_c, top_r;      // 1-bit updated Strong flags
  logic       mid_l;                    // 1-bit updated Strong flag (feedback)
  logic [1:0] mid_c, mid_r;             // 2-bit raw labels
  logic [1:0] bot_l, bot_c;             // 2-bit raw labels (bot_r = push_data)

  always_ff @(posedge aclk) begin : window_buffer_prepare
    if (push_en) begin
      // Read pre-fetched column (rd_col = col_x + 1) into right column of window
      top_r <= top_buf[rd_col];
      mid_r <= mid_buf[rd_col];

      // Shift left (top -> mid -> bot)
      top_c <= top_r;
      top_l <= top_c;

      mid_c <= mid_r;
      if (win_valid)
        mid_l <= center_strong;

      bot_c <= push_data;
      bot_l <= bot_c;

      // Write line buffers (top -> mid)
      if (win_valid)
        top_buf[center_col] <= center_strong;
      mid_buf[wr_col] <= push_data;
    end
  end

  /* ----- Build Window (ZERO_BORDER = 1) ----- */
  logic [2:0]      top_row;             // 1-bit Strong: {top_r, top_c, top_l}
  logic            mid_l_s;             // 1-bit Strong (left neighbour)
  logic [1:0]      mid_r_w;             // 2-bit raw (right neighbour)
  logic [2:0][1:0] bot_row;             // 2-bit raw: {push_data, bot_c, bot_l}

  always_comb begin : win_build
    top_row = {top_r, top_c, top_l};
    mid_l_s = mid_l;
    mid_r_w = mid_r;
    bot_row = {push_data, bot_c, bot_l};

    if (win_top)
      top_row = 3'b000;
    if (win_bot)
      bot_row = {LBL_NONE, LBL_NONE, LBL_NONE};
    if (win_left) begin
      top_row[0] = 1'b0;
      mid_l_s    = 1'b0;
      bot_row[0] = LBL_NONE;
    end
    if (win_right) begin
      top_row[2] = 1'b0;
      mid_r_w    = LBL_NONE;
      bot_row[2] = LBL_NONE;
    end
  end

  /* ----- Hysteresis Combinational Logic ----- */
  logic has_strong_nb;

  always_comb begin : hys_logic
    // Check if any of the 8 neighbours is Strong (top_row & mid_l_s are 1-bit Strong; others use bit[1])
    has_strong_nb = (|top_row) | mid_r_w[1] | mid_l_s |
                    bot_row[2][1] | bot_row[1][1] | bot_row[0][1];

    // Keep Strong, or promote Weak when touching at least one Strong neighbour
    center_strong = (mid_c == LBL_STRONG) || ((mid_c == LBL_WEAK) && has_strong_nb);
  end

  /* ----- Output Path (1 stage -> skid_buffer) ----- */
  always_ff @(posedge aclk or negedge aresetn) begin : flag_path
    if (!aresetn) begin
      p_valid <= 1'b0;
      p_sof   <= 1'b0;
      p_eof   <= 1'b0;
    end
    else if (hys_en) begin
      p_valid <= win_valid;
      p_sof   <= win_sof;
      p_eof   <= win_eof;
    end
  end

  always_ff @(posedge aclk) begin : output_path
    if (hys_en) begin
      pixel <= {7'b0, center_strong};
    end
  end

endmodule
