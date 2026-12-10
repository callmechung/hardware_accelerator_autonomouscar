`timescale 1ns/1ps
// ============================================================================
// hough_wrapper: Hough Transform Line Detector v1 (endpoint of edge stream).
//   Verilog-2001 top wrapper for Vivado IP Integrator.
//
//   Clock / Reset : single clock aclk (250 MHz), asynchronous active-low aresetn
//   Input stream  : s_axis_tdata = {7'b0, edge} from hys_wrapper
//                   s_axis_tuser = SOF (1-bit), s_axis_tlast = EOF (1-bit)
//                   s_axis_tready = 0 during INIT, when FIFO is full, and in DRAIN/SCAN/DONE
//   Control / Out : s_axi_* AXI4-Lite slave (7-bit address, 32-bit data)
//   Interrupt     : irq = IE & DONE (active-high level)
//   No m_axis     : end of image streaming pipeline
// ============================================================================

module hough_wrapper #(
    parameter W          = 1280,  // frame width in pixels
    parameter H          = 720,   // frame height in pixels
    parameter FIFO_DEPTH = 512    // coordinate FIFO depth
  ) (
    /* ----- tell VIVADO IP Integrator cả 2 bus s_axis + s_axi + irq dùng chung aclk/aresetn ---- */
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:s_axi, ASSOCIATED_RESET aresetn" *)
    input  wire        aclk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        aresetn,

    // upstream: 8-bit edge stream from hys_wrapper (only tdata[0] is used)
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire [7:0]  s_axis_tdata,
    input  wire        s_axis_tuser,   // SOF
    input  wire        s_axis_tlast,   // EOF

    // AXI4-Lite slave CSR interface (7-bit address, 32-bit data)

    /* ----- address write -----*/
    input  wire [6:0]  s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,

    /* ----- write data ----- */
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,

    /* ----- write response ---- */
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,

    /* ----- address read ----- */
    input  wire [6:0]  s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,

    /* ----- read data ----- */
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // level interrupt to PS GIC (IE & DONE)
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire        irq
  );

  hough_core #(
               .W          (W),
               .H          (H),
               .FIFO_DEPTH (FIFO_DEPTH)
             ) u_hough_core (
               .aclk          (aclk),
               .aresetn       (aresetn),

               .s_axis_tvalid (s_axis_tvalid),
               .s_axis_tready (s_axis_tready),
               .s_axis_tdata  (s_axis_tdata),
               .s_axis_tuser  (s_axis_tuser),
               .s_axis_tlast  (s_axis_tlast),

               .s_axi_awaddr  (s_axi_awaddr),
               .s_axi_awprot  (s_axi_awprot),
               .s_axi_awvalid (s_axi_awvalid),
               .s_axi_awready (s_axi_awready),

               .s_axi_wdata   (s_axi_wdata),
               .s_axi_wstrb   (s_axi_wstrb),
               .s_axi_wvalid  (s_axi_wvalid),
               .s_axi_wready  (s_axi_wready),

               .s_axi_bresp   (s_axi_bresp),
               .s_axi_bvalid  (s_axi_bvalid),
               .s_axi_bready  (s_axi_bready),

               .s_axi_araddr  (s_axi_araddr),
               .s_axi_arprot  (s_axi_arprot),
               .s_axi_arvalid (s_axi_arvalid),
               .s_axi_arready (s_axi_arready),

               .s_axi_rdata   (s_axi_rdata),
               .s_axi_rresp   (s_axi_rresp),
               .s_axi_rvalid  (s_axi_rvalid),
               .s_axi_rready  (s_axi_rready),

               .irq           (irq)
             );

endmodule
