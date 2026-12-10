`timescale 1ns/1ps
// ============================================================================
// hys_wrapper: Canny Double Threshold + 1-pass Feedback Hysteresis (K = 1).
//   Verilog-2001 top wrapper for Vivado IP Integrator.
//
//   s_axis_tdata = {5'b00000, L1[10:0]} from nms_wrapper
//   s_axis_tuser = {T_high[10:0], SOF} (12-bit)
//   s_axis_tlast = EOF
//
//   m_axis_tdata = {7'b0000000, edge} (8-bit: 8'd1 = edge, 8'd0 = non-edge)
//   m_axis_tuser = SOF (1-bit)
//   m_axis_tlast = EOF (1-bit)
//
//   (nms_thr -> skid_out) ==> s_axis --> u_double_thr --> u_frame_ctrl --> u_core --> u_skid_out --> m_axis
//                                         (0-cycle)       (DATA_W=2)     (1 stage)   (1 byte)
//
// Input skid  : None (driven directly by nms_wrapper's output skid_buffer)
// Pipeline    : 2 cycles after priming (core 1 + skid_out 1)
// Backpressure: hys_en = !p_valid | p_ready
// Sideband    : m_axis_tuser = SOF (p_sof), m_axis_tlast = EOF (p_eof)
// ============================================================================

module hys_wrapper #(
    parameter W           = 1280, // image width in pixels (must be >= 3)
    parameter T_INIT      = 150,  // warm-up T_high (L1 units)
    parameter SKIP_FRAMES = 2     // frames forced to T_INIT after reset
) (
    input  wire        aclk,
    input  wire        aresetn,

    // status to CPU
    output wire        hys_err,

    // upstream: from nms_wrapper's output skid_buffer
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [15:0] s_axis_tdata,   // {5'b0, L1[10:0]}
    input  wire [11:0] s_axis_tuser,   // {T_high[10:0], SOF}
    input  wire        s_axis_tlast,   // EOF

    // downstream: to Hough / DMA
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire [7:0]  m_axis_tdata,   // {7'b0, edge}
    output wire        m_axis_tuser,   // SOF
    output wire        m_axis_tlast    // EOF
);

    localparam COL_W = (W > 1) ? $clog2(W) : 1;

    // ---- pipeline global enable (backpressure from u_skid_out) ----
    wire hys_en;

    // ---- double_thr -> frame_ctrl ----
    wire               dt_valid;
    wire               dt_ready;
    wire [1:0]         dt_data;
    wire               dt_last;

    // ---- frame_ctrl -> hys_core ----
    wire               push_en;
    wire [1:0]         push_data;
    wire [COL_W-1:0]   wr_col;
    wire [COL_W-1:0]   rd_col;

    wire               win_valid;
    wire               win_top;
    wire               win_bot;
    wire               win_left;
    wire               win_right;
    wire               win_sof;
    wire               win_eof;

    // ---- hys_core -> skid_out ----
    wire               p_valid;
    wire               p_ready;
    wire [7:0]         pixel;
    wire               p_sof;
    wire               p_eof;

    // Advance pipeline if output skid_buffer can accept a beat or core output is empty
    assign hys_en = !p_valid | p_ready;

    // ------------------------------------------------------------------------
    // Double Threshold Front-End (0-cycle combinational, T_low = T_high >> 1)
    // ------------------------------------------------------------------------
    hys_double_thr #(
        .T_INIT      (T_INIT),
        .SKIP_FRAMES (SKIP_FRAMES)
    ) u_double_thr (
        .aclk    (aclk),
        .aresetn (aresetn),

        .s_valid (s_axis_tvalid),
        .s_ready (s_axis_tready),
        .s_data  (s_axis_tdata),
        .s_user  (s_axis_tuser),
        .s_last  (s_axis_tlast),

        .m_valid (dt_valid),
        .m_ready (dt_ready),
        .m_data  (dt_data),
        .m_last  (dt_last)
    );

    // ------------------------------------------------------------------------
    // Frame Controller (DATA_W = 2: 2-bit S/W/0 labels)
    // ------------------------------------------------------------------------
    frame_ctrl #(
        .W      (W),
        .DATA_W (2)
    ) u_frame_ctrl (
        .aclk        (aclk),
        .aresetn     (aresetn),

        .frame_err   (hys_err),
        .en          (hys_en),

        .frame_valid (dt_valid),
        .frame_ready (dt_ready),
        .frame_data  (dt_data),
        .frame_tlast (dt_last),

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
    // Hysteresis Core (1-pass 3x3 feedback, internal top_buf + mid_buf)
    // ------------------------------------------------------------------------
    hys_core #(
        .W (W)
    ) u_core (
        .aclk      (aclk),
        .aresetn   (aresetn),

        .hys_en    (hys_en),

        .push_en   (push_en),
        .push_data (push_data),
        .wr_col    (wr_col),
        .rd_col    (rd_col),

        .win_valid (win_valid),
        .win_top   (win_top),
        .win_bot   (win_bot),
        .win_left  (win_left),
        .win_right (win_right),
        .win_sof   (win_sof),
        .win_eof   (win_eof),

        .p_valid   (p_valid),
        .pixel     (pixel),
        .p_sof     (p_sof),
        .p_eof     (p_eof)
    );

    // ------------------------------------------------------------------------
    // Output Skid Buffer: 1-byte beat ({7'b0, edge}), 1-bit TUSER = SOF
    // ------------------------------------------------------------------------
    skid_buffer #(
        .DATA_BYTES (1),
        .ID_W       (1),
        .DEST_W     (1),
        .USER_W     (1)
    ) u_skid_out (
        .aclk          (aclk),
        .aresetn       (aresetn),

        .s_axis_tvalid (p_valid),
        .s_axis_tready (p_ready),
        .s_axis_tdata  (pixel),
        .s_axis_tuser  (p_sof),
        .s_axis_tlast  (p_eof),
        .s_axis_tstrb  (1'b1),
        .s_axis_tkeep  (1'b1),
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
