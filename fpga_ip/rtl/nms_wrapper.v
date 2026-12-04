`timescale 1ns/1ps
// ============================================================================
// nms_wrapper: non-maximum suppression (edge thinning of Canny), AXI4-Stream in and out (16-bit).
//   s_axis_tdata = {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper
//   m_axis_tdata = {5'b00000, L1[10:0]} if the pixel is kept, 16'd0 if it is suppressed
//
//   (sobel skid_out) ==> s_axis --> u_frame_ctrl --> u_line_buf
//                                        |               |
//                                        +------> u_window --> u_core --> u_skid_out --> m_axis
//                                                 (1 stage)   (1 stage)   (2 bytes)
//
// Input skid  : None (driven directly by sobel_wrapper's output skid_buffer)
// Window      : 13-bit cells {dir, L1}, cells outside the frame = 0 (ZERO_BORDER = 1)
// Pipeline    : 3 cycles after priming (window 1 + core 1 + skid_out 1)
// Backpressure: nms_en = !p_valid | p_ready
// Sideband    : m_axis_tuser = SOF (p_sof), m_axis_tlast = EOF (p_eof); s_axis_tuser unused
// ============================================================================

module nms_wrapper #(
    parameter W = 1280  // image width in pixels
) (
    input  wire        aclk,
    input  wire        aresetn,

    // status to CPU
    output wire        nms_err,

    // upstream: {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper's output skid_buffer
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [15:0] s_axis_tdata,
    //input  wire        s_axis_tuser,   // unused: frame_ctrl generates SOF internally
    input  wire        s_axis_tlast,

    // downstream: {5'b00000, L1[10:0]} if kept, 16'd0 if suppressed
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire [15:0] m_axis_tdata,
    output wire        m_axis_tuser,   // SOF
    output wire        m_axis_tlast    // EOF
);

    localparam COL_W = (W > 1) ? $clog2(W) : 1;

    // ---- pipeline global enable (backpressure from u_skid_out) ----
    wire nms_en;

    // ---- frame_ctrl -> line_buffer & window ----
    wire               push_en;
    wire [12:0]        push_data;
    wire [COL_W-1:0]   wr_col;
    wire [COL_W-1:0]   rd_col;

    wire               win_valid;
    wire               win_top;
    wire               win_bot;
    wire               win_left;
    wire               win_right;
    wire               win_sof;
    wire               win_eof;

    // ---- line_buffer -> window ----
    wire [12:0]        top_line;
    wire [12:0]        mid_line;

    // ---- window -> core (117-bit flat bus = 3x3x13-bit) ----
    wire [116:0]       window;
    wire               w_valid;
    wire               w_sof;
    wire               w_eof;

    // ---- core -> skid_out ----
    wire               p_valid;
    wire               p_ready;
    wire [15:0]        pixel;
    wire               p_sof;
    wire               p_eof;

    // Advance pipeline if output skid_buffer can accept a beat or core output is empty
    assign nms_en = !p_valid | p_ready;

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

        .frame_valid (s_axis_tvalid),
        .frame_ready (s_axis_tready),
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
        .ZERO_BORDER (1'b1)               // outside the frame = 0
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
    // Output Skid Buffer: 2-byte beat (16-bit pixel)
    // ------------------------------------------------------------------------
    skid_buffer #(
        .DATA_BYTES (2),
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