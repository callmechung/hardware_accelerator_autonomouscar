`timescale 1ns/1ps
// ============================================================================
// nms_wrapper: Verilog-2001 top wrapper for Vivado IP Integrator.
//   Instantiates nms_thr (NMS + parallel Sobel-L1 histogram + Otsu threshold).
//   s_axis_tdata = {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper
//   m_axis_tdata = {5'b00000, L1[10:0]} if kept, 16'd0 if suppressed
//   m_axis_tuser = {T_high[10:0], SOF} (12-bit)
//   m_axis_tlast = EOF
// ============================================================================

module nms_wrapper #(
    parameter W      = 1280,  // image width in pixels
    parameter T_INIT = 0      // initial / flat-frame T_high (L1 units)
) (
    input  wire        aclk,
    input  wire        aresetn,

    // status to CPU
    output wire        nms_err,

    // upstream: {3'b000, dir[1:0], L1[10:0]} from sobel_wrapper's output skid_buffer
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tlast,

    // downstream: {5'b00000, L1[10:0]} if kept, 16'd0 if suppressed
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire [15:0] m_axis_tdata,
    output wire [11:0] m_axis_tuser,   // {T_high[10:0], SOF}
    output wire        m_axis_tlast    // EOF
);

    nms_thr #(
        .W      (W),
        .T_INIT (T_INIT)
    ) u_nms_thr (
        .aclk          (aclk),
        .aresetn       (aresetn),

        .nms_err       (nms_err),

        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tlast  (s_axis_tlast),

        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tuser  (m_axis_tuser),
        .m_axis_tlast  (m_axis_tlast)
    );

endmodule
