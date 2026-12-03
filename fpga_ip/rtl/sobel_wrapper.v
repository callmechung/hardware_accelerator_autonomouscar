`timescale 1ns/1ps
// ============================================================================
// sobel_wrapper: 3x3 Sobel edge detector, AXI4-Stream in (8-bit) and out (16-bit).
//   m_axis_tdata = {3'b000, dir[1:0], L1[10:0]}: L1 = |Gx| + |Gy|, dir = NMS direction (sobel_core)
//
//   (gray_core -> skid_out) ==> s_axis --> u_frame_ctrl --> u_line_buf
//                                               |               |
//                                               +------> u_window --> u_core --> u_skid_out --> m_axis
//                                                        (1 stage)   (2 stages)   (2 bytes)
//
// Input skid  : None (driven directly by gray_converter's output skid_buffer)
// Pipeline    : 4 cycles after priming (window 1 + core 2 + skid_out 1)
// Backpressure: sobel_en = !p_valid | p_ready
// Sideband    : m_axis_tuser = SOF (p_sof), m_axis_tlast = EOF (p_eof)
// ============================================================================

module sobel_wrapper #(
    parameter W = 1280  // image width in pixels
) (
    input  wire        aclk,
    input  wire        aresetn,

    // status to CPU
    output wire        sobel_err,

    // upstream: 8-bit gray pixels from gray_converter's output skid_buffer
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [7:0]  s_axis_tdata,
    //input  wire        s_axis_tuser,   // unused: frame_ctrl generates SOF internally
    input  wire        s_axis_tlast,

    // downstream: {3'b000, dir[1:0], L1[10:0]}, L1 = |Gx| + |Gy|
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire [15:0] m_axis_tdata,
    output wire        m_axis_tuser,   // SOF
    output wire        m_axis_tlast    // EOF
);

    localparam COL_W = (W > 1) ? $clog2(W) : 1;

    // ---- pipeline global enable (backpressure from u_skid_out) ----
    wire sobel_en;

    // ---- frame_ctrl -> line_buffer & window ----
    wire               push_en;
    wire [7:0]         push_data;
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
    wire [7:0]         top_line;
    wire [7:0]         mid_line;

    // ---- window -> core (72-bit flat bus = 3x3x8-bit) ----
    wire [71:0]        window;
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
    assign sobel_en = !p_valid | p_ready;

    // ------------------------------------------------------------------------
    // Frame Controller
    // ------------------------------------------------------------------------
    frame_ctrl #(
        .W      (W),
        .DATA_W (8)
    ) u_frame_ctrl (
        .aclk        (aclk),
        .aresetn     (aresetn),

        .frame_err   (sobel_err),
        .en          (sobel_en),

        .frame_valid (s_axis_tvalid),
        .frame_ready (s_axis_tready),
        .frame_data  (s_axis_tdata),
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
        .DATA_W (8)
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
        .DATA_W      (8),
        .ZERO_BORDER (1'b0)               // reflect-101
    ) u_window (
        .aclk      (aclk),
        .aresetn   (aresetn),

        .en        (sobel_en),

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
    // Sobel Core
    // ------------------------------------------------------------------------
    sobel_core u_core (
        .aclk        (aclk),
        .aresetn     (aresetn),

        .sobel_en    (sobel_en),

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