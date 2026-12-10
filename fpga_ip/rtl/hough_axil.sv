`timescale 1ns/1ps

// AXI4-Lite slave CSR block for Hough v1 (7-bit address, 32-bit data).
//   Adapted from the Vivado AXI4-Lite slave template with independent AW/W capture
//   so any AW-before-W, W-before-AW, or simultaneous arrival order succeeds cleanly.
//
//   Register map:
//     0x00        CTRL           (RW)  [0] IE (reset 0)
//     0x04        STATUS         (W1C) [0] DONE (W1C), [1] OVERRUN (W1C), [2] BUSY (RO)
//     0x08        FRAME_ID       (RO)  [31:0]
//     0x0C        N_VALID        (RO)  [4:0]
//     0x10        Y_CUT_TOP      (RW)  [9:0], reset 0
//     0x14        Y_CUT_BOT      (RW)  [9:0], reset H - 1 (719)
//     0x18        THETA_SKIP_LO  (RW)  [7:0], reset 1
//     0x1C        THETA_SKIP_HI  (RW)  [7:0], reset 0
//     0x40 + 4*i  PEAK[0..15]    (RO)  [7:0] theta, [17:8] rho_addr, [28:18] votes
module hough_axil
  import hough_pkg::*;
#(
    parameter int H         = 720,
    parameter int ADDR_W    = 7,
    parameter int DATA_W    = 32
  ) (
    input  logic              aclk,
    input  logic              aresetn,

    // AXI4-Lite slave interface
    input  logic [ADDR_W-1:0] s_axi_awaddr,
    input  logic [2:0]        s_axi_awprot,
    input  logic              s_axi_awvalid,
    output logic              s_axi_awready,

    input  logic [DATA_W-1:0] s_axi_wdata,
    input  logic [3:0]        s_axi_wstrb,
    input  logic              s_axi_wvalid,
    output logic              s_axi_wready,

    output logic [1:0]        s_axi_bresp,
    output logic              s_axi_bvalid,
    input  logic              s_axi_bready,

    input  logic [ADDR_W-1:0] s_axi_araddr,
    input  logic [2:0]        s_axi_arprot,
    input  logic              s_axi_arvalid,
    output logic              s_axi_arready,

    output logic [DATA_W-1:0] s_axi_rdata,
    output logic [1:0]        s_axi_rresp,
    output logic              s_axi_rvalid,
    input  logic              s_axi_rready,

    // Shadow configuration outputs (PS writes anytime; core latches at SOF)
    output logic [9:0]        sh_y_cut_top,
    output logic [9:0]        sh_y_cut_bot,
    output logic [7:0]        sh_theta_skip_lo,
    output logic [7:0]        sh_theta_skip_hi,

    // Core status & end-of-frame publish pulse (1 cycle in DONE state)
    input  logic              core_busy,
    input  logic              frame_done_pulse,
    input  peak_t             in_peaks [0:K_TOP-1],
    input  logic [4:0]        in_n_valid,

    // Level interrupt: IE & DONE
    output logic              irq
  );

  localparam logic [9:0] Y_BOT_RST = 10'(H - 1);

  // Unused protection bits (AXI4-Lite slave ignores AWPROT/ARPROT)
  logic [5:0] unused_prot;
  assign unused_prot = {s_axi_awprot, s_axi_arprot};

  /* ----- Write channel capture (handles AW/W in any order) ----- */
  logic              aw_captured;
  logic [ADDR_W-1:0] aw_addr_reg;
  logic              w_captured;
  logic [DATA_W-1:0] w_data_reg;
  logic [3:0]        w_strb_reg;

  logic              aw_hs, w_hs;
  logic              wr_commit;
  logic [ADDR_W-1:0] wr_addr_eff;
  logic [DATA_W-1:0] wr_data_eff;
  logic [3:0]        wr_strb_eff;

  assign s_axi_awready = !aw_captured && (!s_axi_bvalid || s_axi_bready);
  assign s_axi_wready  = !w_captured  && (!s_axi_bvalid || s_axi_bready);

  assign aw_hs     = s_axi_awvalid && s_axi_awready;
  assign w_hs      = s_axi_wvalid  && s_axi_wready;
  assign wr_commit = (aw_captured || aw_hs) && (w_captured || w_hs);

  assign wr_addr_eff = aw_captured ? aw_addr_reg : s_axi_awaddr;
  assign wr_data_eff = w_captured  ? w_data_reg  : s_axi_wdata;
  assign wr_strb_eff = w_captured  ? w_strb_reg  : s_axi_wstrb;
  assign s_axi_bresp = 2'b00;  // OKAY

  always_ff @(posedge aclk or negedge aresetn) begin : axi_wr_fsm
    if (!aresetn) begin
      aw_captured  <= 1'b0;
      aw_addr_reg  <= '0;
      w_captured   <= 1'b0;
      w_data_reg   <= '0;
      w_strb_reg   <= '0;
      s_axi_bvalid <= 1'b0;
    end
    else begin
      if (s_axi_bvalid && s_axi_bready)
        s_axi_bvalid <= 1'b0;

      if (wr_commit) begin
        aw_captured  <= 1'b0;
        w_captured   <= 1'b0;
        s_axi_bvalid <= 1'b1;
      end
      else begin
        if (aw_hs) begin
          aw_captured <= 1'b1;
          aw_addr_reg <= s_axi_awaddr;
        end
        if (w_hs) begin
          w_captured <= 1'b1;
          w_data_reg <= s_axi_wdata;
          w_strb_reg <= s_axi_wstrb;
        end
      end
    end
  end

  /* ----- CSR registers & front buffer ----- */
  logic        reg_ie;
  logic        reg_done;
  logic        reg_overrun;
  logic [31:0] front_frame_id;
  logic [4:0]  front_n_valid;
  peak_t       front_peaks [0:K_TOP-1];

  logic        w1c_done;
  logic        w1c_overrun;

  assign w1c_done    = wr_commit && (wr_addr_eff[6:2] == 5'h01) && wr_strb_eff[0] && wr_data_eff[0];
  assign w1c_overrun = wr_commit && (wr_addr_eff[6:2] == 5'h01) && wr_strb_eff[0] && wr_data_eff[1];

  assign irq = reg_ie & reg_done;

  always_ff @(posedge aclk or negedge aresetn) begin : csr_write_and_publish
    if (!aresetn) begin
      reg_ie           <= 1'b0;
      reg_done         <= 1'b0;
      reg_overrun      <= 1'b0;
      sh_y_cut_top     <= 10'd0;
      sh_y_cut_bot     <= Y_BOT_RST;
      sh_theta_skip_lo <= 8'd1;
      sh_theta_skip_hi <= 8'd0;
      front_frame_id   <= 32'd0;
      front_n_valid    <= 5'd0;
      for (int i = 0; i < K_TOP; i++)
        front_peaks[i] <= '0;
    end
    else begin
      // RW shadow configuration writes
      if (wr_commit && !wr_addr_eff[6]) begin
        case (wr_addr_eff[5:2])
          4'h0: begin // 0x00 CTRL
            if (wr_strb_eff[0])
              reg_ie <= wr_data_eff[0];
          end
          4'h4: begin // 0x10 Y_CUT_TOP [9:0]
            if (wr_strb_eff[0]) sh_y_cut_top[7:0] <= wr_data_eff[7:0];
            if (wr_strb_eff[1]) sh_y_cut_top[9:8] <= wr_data_eff[9:8];
          end
          4'h5: begin // 0x14 Y_CUT_BOT [9:0]
            if (wr_strb_eff[0]) sh_y_cut_bot[7:0] <= wr_data_eff[7:0];
            if (wr_strb_eff[1]) sh_y_cut_bot[9:8] <= wr_data_eff[9:8];
          end
          4'h6: begin // 0x18 THETA_SKIP_LO [7:0]
            if (wr_strb_eff[0]) sh_theta_skip_lo <= wr_data_eff[7:0];
          end
          4'h7: begin // 0x1C THETA_SKIP_HI [7:0]
            if (wr_strb_eff[0]) sh_theta_skip_hi <= wr_data_eff[7:0];
          end
          default: ;
        endcase
      end

      // Atomic end-of-frame publish vs W1C STATUS clear
      if (frame_done_pulse) begin
        front_frame_id <= front_frame_id + 32'd1;
        front_n_valid  <= in_n_valid;
        for (int i = 0; i < K_TOP; i++)
          front_peaks[i] <= in_peaks[i];

        reg_done <= 1'b1;
        if (reg_done)
          reg_overrun <= 1'b1;
        else if (w1c_overrun)
          reg_overrun <= 1'b0;
      end
      else begin
        if (w1c_done)
          reg_done <= 1'b0;
        if (w1c_overrun)
          reg_overrun <= 1'b0;
      end
    end
  end

  /* ----- Read channel (Vivado template style, registered rdata/rvalid) ----- */
  logic [DATA_W-1:0] rd_mux;

  always_comb begin : csr_read_mux
    rd_mux = 32'd0;
    if (s_axi_araddr[6]) begin
      // 0x40 + 4*i : PEAK[i], i = 0..15
      rd_mux = {3'b000,
                front_peaks[s_axi_araddr[5:2]].votes,
                front_peaks[s_axi_araddr[5:2]].rho_addr,
                front_peaks[s_axi_araddr[5:2]].theta};
    end
    else begin
      case (s_axi_araddr[5:2])
        4'h0:    rd_mux = {31'd0, reg_ie};
        4'h1:    rd_mux = {29'd0, core_busy, reg_overrun, reg_done};
        4'h2:    rd_mux = front_frame_id;
        4'h3:    rd_mux = {27'd0, front_n_valid};
        4'h4:    rd_mux = {22'd0, sh_y_cut_top};
        4'h5:    rd_mux = {22'd0, sh_y_cut_bot};
        4'h6:    rd_mux = {24'd0, sh_theta_skip_lo};
        4'h7:    rd_mux = {24'd0, sh_theta_skip_hi};
        default: rd_mux = 32'd0;
      endcase
    end
  end

  assign s_axi_arready = !s_axi_rvalid || s_axi_rready;
  assign s_axi_rresp   = 2'b00;  // OKAY

  always_ff @(posedge aclk or negedge aresetn) begin : axi_rd_fsm
    if (!aresetn) begin
      s_axi_rvalid <= 1'b0;
      s_axi_rdata  <= 32'd0;
    end
    else begin
      if (s_axi_arvalid && s_axi_arready) begin
        s_axi_rvalid <= 1'b1;
        s_axi_rdata  <= rd_mux;
      end
      else if (s_axi_rvalid && s_axi_rready) begin
        s_axi_rvalid <= 1'b0;
      end
    end
  end

endmodule
