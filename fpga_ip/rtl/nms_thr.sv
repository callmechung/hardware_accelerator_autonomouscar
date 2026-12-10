`timescale 1ns/1ps
// ============================================================================
// nms_thr: NMS + parallel Sobel-L1 histogram + Otsu threshold finder.
//   s_axis_tdata = {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper
//   m_axis_tdata = {5'b00000, L1[10:0]} if kept, 16'd0 if suppressed
//   m_axis_tuser = {T_high[10:0], SOF} (12-bit)
//   m_axis_tlast = EOF
//
//   s_axis --(gate hist_ready)--> u_frame_ctrl --> u_line_buf
//      |                               |               |
//      |                               +------> u_window --> u_core --> u_skid_out --> m_axis
//      |                                                                    ^
//      +--> u_thr_hist --> u_thr_otsu -------------(t_high_next)------------+
// ============================================================================

module nms_thr #(
    parameter int W      = 1280,  // image width in pixels
    parameter int T_INIT = 0      // initial / flat-frame T_high (L1 units)
  ) (
    input  logic        aclk,
    input  logic        aresetn,

    // status to CPU
    output logic        nms_err,

    // upstream: {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper's output skid_buffer
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic [15:0] s_axis_tdata,
    input  logic        s_axis_tlast,

    // downstream: {5'b00000, L1[10:0]} if kept, 16'd0 if suppressed
    output logic        m_axis_tvalid,
    input  logic        m_axis_tready,
    output logic [15:0] m_axis_tdata,
    output logic [11:0] m_axis_tuser,   // {t_high_next[10:0], p_sof}
    output logic        m_axis_tlast    // EOF
  );

  localparam int COL_W  = (W > 1) ? $clog2(W) : 1;
  localparam int N_BINS = 766;
  localparam int MAX_PIX = 921600;
  localparam int BIN_W  = $clog2(N_BINS);
  localparam int CNT_W  = $clog2(MAX_PIX + 1);
  localparam int SUM_W  = $clog2(MAX_PIX * (N_BINS - 1) + 1);
  localparam int THR_W  = BIN_W + 1;

  // ---- pipeline global enable (backpressure from u_skid_out) ----
  logic nms_en;

  // ---- input gating between frame_ctrl and thr_histogram ----
  logic fc_ready;
  logic hist_ready;
  logic pix_valid;

  // ---- frame_ctrl -> line_buffer & window ----
  logic               push_en;
  logic [12:0]        push_data;
  logic [COL_W-1:0]   wr_col;
  logic [COL_W-1:0]   rd_col;

  logic               win_valid;
  logic               win_top;
  logic               win_bot;
  logic               win_left;
  logic               win_right;
  logic               win_sof;
  logic               win_eof;

  // ---- line_buffer -> window ----
  logic [12:0]        top_line;
  logic [12:0]        mid_line;

  // ---- window -> core ----
  logic [2:0][2:0][12:0] window;
  logic                  w_valid;
  logic                  w_sof;
  logic                  w_eof;

  // ---- core -> skid_out ----
  logic               p_valid;
  logic               p_ready;
  logic [15:0]        pixel;
  logic               p_sof;
  logic               p_eof;

  // ---- thr_histogram -> thr_otsu ----
  logic               scan_start;
  logic [CNT_W-1:0]   total_n;
  logic [SUM_W-1:0]   total_s;
  logic               bin_valid;
  logic [BIN_W-1:0]   bin_idx;
  logic [CNT_W-1:0]   bin_cnt;
  logic               bin_last;
  logic               scan_ready;

  // ---- thr_otsu -> skid_out TUSER ----
  logic [THR_W-1:0]   t_high_next;

  // Advance pipeline if output skid_buffer can accept a beat or core output is empty
  assign nms_en        = !p_valid | p_ready;

  // Gate incoming stream with hist_ready; histogram counts only accepted handshakes
  assign s_axis_tready = fc_ready & hist_ready;
  assign pix_valid     = s_axis_tvalid & s_axis_tready;

  // ------------------------------------------------------------------------
  // Frame Controller
  // ------------------------------------------------------------------------
  frame_ctrl #(
    .W      (W),
    .DATA_W (13)
  ) u_frame_ctrl (
    .aclk        (aclk),
    .aresetn     (aresetn),

    .frame_err   (nms_err),
    .en          (nms_en),

    .frame_valid (s_axis_tvalid & hist_ready),
    .frame_ready (fc_ready),
    .frame_data  (s_axis_tdata[12:0]),   // bits 15..13 are 0
    .frame_tlast (s_axis_tlast),

    .push        (push_en),
    .push_data   (push_data),

    .wr_col      (wr_col),
    .rd_col      (rd_col),

    .win_valid   (win_valid),
    .win_top     (win_top),
    .win_bot     (win_bot),
    .win_left    (win_left),
    .win_right   (win_right),
    .win_sof     (win_sof),
    .win_eof     (win_eof)
  );

  // ------------------------------------------------------------------------
  // Line Buffer
  // ------------------------------------------------------------------------
  line_buffer #(
    .W      (W),
    .DATA_W (13)
  ) u_line_buf (
    .aclk    (aclk),

    .push_en (push_en),
    .data_in (push_data),
    .wr_col  (wr_col),
    .rd_col  (rd_col),

    .mid     (mid_line),
    .top     (top_line)
  );

  // ------------------------------------------------------------------------
  // 3x3 Window Generator
  // ------------------------------------------------------------------------
  window #(
    .DATA_W      (13),
    .ZERO_BORDER (1'b1)                  // outside the frame = 0
  ) u_window (
    .aclk      (aclk),
    .aresetn   (aresetn),

    .en        (nms_en),

    .push_en   (push_en),
    .top_line  (top_line),
    .mid_line  (mid_line),
    .push_data (push_data),

    .win_valid (win_valid),
    .win_sof   (win_sof),
    .win_eof   (win_eof),
    .win_top   (win_top),
    .win_bot   (win_bot),
    .win_left  (win_left),
    .win_right (win_right),

    .window    (window),
    .w_valid   (w_valid),
    .w_sof     (w_sof),
    .w_eof     (w_eof)
  );

  // ------------------------------------------------------------------------
  // NMS Core
  // ------------------------------------------------------------------------
  nms_core u_core (
    .aclk        (aclk),
    .aresetn     (aresetn),

    .nms_en      (nms_en),

    .window      (window),
    .w_valid     (w_valid),
    .w_sof       (w_sof),
    .w_eof       (w_eof),

    .p_valid     (p_valid),
    .pixel       (pixel),
    .p_sof       (p_sof),
    .p_eof       (p_eof)
  );

  // ------------------------------------------------------------------------
  // Sobel-L1 Histogram (766 bins, keep0)
  // ------------------------------------------------------------------------
  thr_histogram #(
    .N_BINS  (N_BINS),
    .MAX_PIX (MAX_PIX)
  ) u_thr_hist (
    .aclk       (aclk),
    .aresetn    (aresetn),

    .pix_valid  (pix_valid),
    .pix_bin    (s_axis_tdata[10:1]),    // L1 >> 1
    .pix_eof    (s_axis_tlast),
    .hist_ready (hist_ready),

    .scan_start (scan_start),
    .total_n    (total_n),
    .total_s    (total_s),

    .bin_valid  (bin_valid),
    .bin_idx    (bin_idx),
    .bin_cnt    (bin_cnt),
    .bin_last   (bin_last),
    .scan_ready (scan_ready)
  );

  // ------------------------------------------------------------------------
  // Otsu Threshold Finder (T_high for next frame)
  // ------------------------------------------------------------------------
  thr_otsu #(
    .N_BINS  (N_BINS),
    .MAX_PIX (MAX_PIX),
    .T_INIT  (T_INIT)
  ) u_thr_otsu (
    .aclk        (aclk),
    .aresetn     (aresetn),

    .scan_start  (scan_start),
    .total_n     (total_n),
    .total_s     (total_s),

    .bin_valid   (bin_valid),
    .bin_idx     (bin_idx),
    .bin_cnt     (bin_cnt),
    .bin_last    (bin_last),
    .scan_ready  (scan_ready),

    .thr_valid   (),
    .t_high_next (t_high_next)
  );

  // ------------------------------------------------------------------------
  // Output Skid Buffer: 2-byte beat (16-bit pixel), 12-bit TUSER = {T_high, SOF}
  // ------------------------------------------------------------------------
  skid_buffer #(
    .DATA_BYTES (2),
    .ID_W       (1),
    .DEST_W     (1),
    .USER_W     (12)
  ) u_skid_out (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .s_axis_tvalid (p_valid),
    .s_axis_tready (p_ready),
    .s_axis_tdata  (pixel),
    .s_axis_tuser  ({t_high_next, p_sof}),
    .s_axis_tlast  (p_eof),
    .s_axis_tstrb  (2'b11),
    .s_axis_tkeep  (2'b11),
    .s_axis_tid    (1'b0),
    .s_axis_tdest  (1'b0),

    .m_axis_tvalid (m_axis_tvalid),
    .m_axis_tready (m_axis_tready),
    .m_axis_tdata  (m_axis_tdata),
    .m_axis_tuser  (m_axis_tuser),
    .m_axis_tlast  (m_axis_tlast),
    .m_axis_tstrb  (),
    .m_axis_tkeep  (),
    .m_axis_tid    (),
    .m_axis_tdest  ()
  );

endmodule
