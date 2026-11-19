`timescale 1ns/1ps
// ============================================================================
// gray_converter: RGB -> 8-bit gray, AXI4-Stream in and out.
//
//   s_axis --> u_skid_in --rgb_*--> u_core --gray_*--> u_skid_out --> m_axis
//              (4 bytes)            (4 stages)          (1 byte)
//
// Latency    : 6 cycles (skid 1 + core 4 + skid 1)
// Throughput : 1 pixel per cycle while m_axis_tready = 1
// Reset      : aresetn asynchronous, active low (skid: every register; core: valid bits only)
// Pixel word : s_axis_tdata = {pad[31:24], R[23:16], B[15:8], G[7:0]}; the pad byte is ignored
// Sideband   : TUSER = SOF (1 bit), TLAST = EOL; carried with their own pixel
// ============================================================================

module gray_converter #(
    // BT.709 (default, HD video) BT.601 = 19595 / 38470 / 7471.
    // Sum must be 65536 (checked in gray_core).
    parameter COEF_R = 13933,
    parameter COEF_G = 46871,
    parameter COEF_B = 4732
) (
    input  wire        aclk,
    input  wire        aresetn,

    // upstream: RGB pixels in
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tuser,
    input  wire        s_axis_tlast,

    // downstream: gray pixels out
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire [7:0]  m_axis_tdata,
    output wire        m_axis_tuser,
    output wire        m_axis_tlast
);

    // ---- skid_in -> core ----
    wire        rgb_valid;
    wire        rgb_ready;
    wire [31:0] rgb_pixel;
    wire        rgb_tuser;
    wire        rgb_tlast;

    // ---- core -> skid_out ----
    wire        gray_valid;
    wire        gray_ready;
    wire [7:0]  gray_pixel;
    wire        gray_tuser;
    wire        gray_tlast;

    // ------------------------------------------------------------------------
    // Input skid buffer: 4-byte beat. Cuts the s_axis_tready path (tready comes from a FF).
    // ID_W = DEST_W = 1
    // USER_W = 1: TUSER = SOF.
    // ------------------------------------------------------------------------
    skid_buffer #(
        .DATA_BYTES (4),
        .ID_W       (1),
        .DEST_W     (1),
        .USER_W     (1)
    ) u_skid_in (
        .aclk          (aclk),
        .aresetn       (aresetn),

        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tuser  (s_axis_tuser),
        .s_axis_tlast  (s_axis_tlast),
        .s_axis_tstrb  (4'hF),          // not used: all bytes valid (AXI default when absent)
        .s_axis_tkeep  (4'hF),
        .s_axis_tid    (1'b0),          // not used
        .s_axis_tdest  (1'b0),

        .m_axis_tvalid (rgb_valid),
        .m_axis_tready (rgb_ready),
        .m_axis_tdata  (rgb_pixel),
        .m_axis_tuser  (rgb_tuser),
        .m_axis_tlast  (rgb_tlast),
        .m_axis_tstrb  (),              // not used: left open
        .m_axis_tkeep  (),
        .m_axis_tid    (),
        .m_axis_tdest  ()
    );

    // ------------------------------------------------------------------------
    // Core: 4-stage pipeline, Y = (COEF_R*R + COEF_G*G + COEF_B*B + 32768) >> 16
    // ------------------------------------------------------------------------
    gray_core #(
        .COEF_R (COEF_R),
        .COEF_G (COEF_G),
        .COEF_B (COEF_B)
    ) u_core (
        .aclk       (aclk),
        .aresetn    (aresetn),

        .rgb_valid  (rgb_valid),
        .rgb_ready  (rgb_ready),
        .rgb_pixel  (rgb_pixel),
        .rgb_tuser  (rgb_tuser),
        .rgb_tlast  (rgb_tlast),

        .gray_valid (gray_valid),
        .gray_ready (gray_ready),
        .gray_pixel (gray_pixel),
        .gray_tuser (gray_tuser),
        .gray_tlast (gray_tlast)
    );

    // ------------------------------------------------------------------------
    // Output skid buffer: 1-byte beat. Registers every m_axis output and cuts the
    // m_axis_tready path into the core's enable.
    // ------------------------------------------------------------------------
    skid_buffer #(
        .DATA_BYTES (1),
        .ID_W       (1),
        .DEST_W     (1),
        .USER_W     (1)
    ) u_skid_out (
        .aclk          (aclk),
        .aresetn       (aresetn),

        .s_axis_tvalid (gray_valid),
        .s_axis_tready (gray_ready),
        .s_axis_tdata  (gray_pixel),
        .s_axis_tuser  (gray_tuser),
        .s_axis_tlast  (gray_tlast),
        .s_axis_tstrb  (1'b1),          // not used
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