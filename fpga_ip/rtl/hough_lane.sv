`timescale 1ns/1ps

// Single voting lane of Hough v1 (1 of 45 parallel lanes).
//   Handles 4 contiguous angles: theta = 4*LANE_ID + sub (sub = 0..3).
//   Datapath (pipelined for 250 MHz, 2026-12-09):
//     V1a: register operands x', y', C, S              (DSP AREG/BREG)
//     V1b: products x'*C and y'*S                        (DSP MREG)
//     V1 : rho_fixed = x'*C + y'*S, 27-bit signed Q1.14  (DSP PREG)
//     V2 : bin = (rho_fixed + (1 << 14)) >>> 15;  addr = sub*735 + (bin + 367)
//     V3 : BRAM read (rd_data)
//     V4 : rd_data registered (rd_data_q); saturating +1 at 2047; BRAM write-back
//   No forwarding: the 4 angles of one pixel use 4 disjoint address regions
//   (sub*735 + 0..734), so two increments of the same cell in one lane are at
//   least 4 cycles apart, while read -> write takes 2 cycles (V2 read, V4 write).
//   Also supports parallel 2940-cycle INIT clear and SCAN read-and-clear.
module hough_lane
  import hough_pkg::*;
#(
    parameter int LANE_ID = 0
  ) (
    input  logic                    aclk,
    input  logic                    aresetn,

    // INIT clear (all 45 lanes clear 0..2939 in parallel)
    input  logic                    init_en,
    input  logic [BANK_AW-1:0]      init_addr,

    // VOTE stream (4 cycles per popped pixel, sub = 0..3)
    input  logic                    vote_valid,
    input  logic [1:0]              vote_sub,
    input  logic signed [10:0]      vote_x,      // x' = x - 640 (-640..+639)
    input  logic signed [9:0]       vote_y,      // y' = y - 360 (-360..+359)

    // SCAN read-and-clear (active only when this lane is selected)
    input  logic                    scan_en,
    input  logic [BANK_AW-1:0]      scan_addr,
    output logic [CNT_W-1:0]        scan_rdata,

    // Pipeline busy flag for DRAIN synchronization
    output logic                    lane_busy
  );

  // 4 angle constants belonging to this lane
  localparam logic signed [15:0] C0 = C_LUT[4*LANE_ID + 0];
  localparam logic signed [15:0] C1 = C_LUT[4*LANE_ID + 1];
  localparam logic signed [15:0] C2 = C_LUT[4*LANE_ID + 2];
  localparam logic signed [15:0] C3 = C_LUT[4*LANE_ID + 3];

  localparam logic signed [15:0] S0 = S_LUT[4*LANE_ID + 0];
  localparam logic signed [15:0] S1 = S_LUT[4*LANE_ID + 1];
  localparam logic signed [15:0] S2 = S_LUT[4*LANE_ID + 2];
  localparam logic signed [15:0] S3 = S_LUT[4*LANE_ID + 3];

  // Accumulator bank: 4 * 735 = 2940 entries x 11-bit (1.5 BRAM36K tiles)
  (* ram_style = "block" *) logic [CNT_W-1:0] acc_bank [0:BANK_DEPTH-1];

  /* ----- Stage V1a: operand registers (maps to DSP AREG/BREG) ----- */
  logic signed [15:0] c_sel, s_sel;
  logic               v1a_valid;
  logic [1:0]         v1a_sub;
  logic signed [10:0] v1a_x;
  logic signed [9:0]  v1a_y;
  logic signed [15:0] v1a_c, v1a_s;

  always_comb begin : lut_mux
    case (vote_sub)
      2'd0:    begin c_sel = C0; s_sel = S0; end
      2'd1:    begin c_sel = C1; s_sel = S1; end
      2'd2:    begin c_sel = C2; s_sel = S2; end
      default: begin c_sel = C3; s_sel = S3; end
    endcase
  end

  // Data registers of V1a/V1b/V1 have no reset so they can be packed into the DSP
  always_ff @(posedge aclk) begin : v1a_datapath
    v1a_sub <= vote_sub;
    v1a_x   <= vote_x;
    v1a_y   <= vote_y;
    v1a_c   <= c_sel;
    v1a_s   <= s_sel;
  end

  /* ----- Stage V1b: products (maps to DSP MREG) ----- */
  logic               v1b_valid;
  logic [1:0]         v1b_sub;
  logic signed [26:0] v1b_px, v1b_py;

  always_ff @(posedge aclk) begin : v1b_datapath
    v1b_sub <= v1a_sub;
    v1b_px  <= v1a_x * v1a_c;   // 11 x 16 -> 27-bit signed
    v1b_py  <= v1a_y * v1a_s;   // 10 x 16 -> 26-bit signed, extended to 27
  end

  /* ----- Stage V1: sum rho_fixed (maps to DSP PREG) ----- */
  logic               v1_valid;
  logic [1:0]         v1_sub;
  logic signed [26:0] v1_rho_fx;

  always_ff @(posedge aclk) begin : v1_datapath
    v1_sub    <= v1b_sub;
    v1_rho_fx <= v1b_px + v1b_py;
  end

  always_ff @(posedge aclk or negedge aresetn) begin : v1_ctrl
    if (!aresetn) begin
      v1a_valid <= 1'b0;
      v1b_valid <= 1'b0;
      v1_valid  <= 1'b0;
    end
    else begin
      v1a_valid <= vote_valid;
      v1b_valid <= v1a_valid;
      v1_valid  <= v1b_valid;
    end
  end

  /* ----- Stage V2: round ((rho_fixed + 2^14) >>> 15) + 367 + sub*735 ----- */
  logic signed [26:0] rho_rounded;
  logic signed [11:0] rho_bin;
  logic [RHO_W-1:0]   rho_addr;
  logic [BANK_AW-1:0] sub_base;

  logic               v2_valid;
  logic [BANK_AW-1:0] v2_addr;

  assign rho_rounded = v1_rho_fx + (27'sd1 <<< F);
  assign rho_bin     = 12'($signed(rho_rounded >>> (F + 1))); // [-367; 367], rounded with delta_rho = 2
  assign rho_addr    = RHO_W'($signed(rho_bin + 12'sd367));   // bin address in the bank [0:734], never negative

  always_comb begin : base_mux
    case (v1_sub)
      2'd0:    sub_base = 12'd0;
      2'd1:    sub_base = 12'd735;
      2'd2:    sub_base = 12'd1470;
      default: sub_base = 12'd2205;
    endcase
  end

  always_ff @(posedge aclk or negedge aresetn) begin : v2_ctrl
    if (!aresetn)
      v2_valid <= 1'b0;
    else
      v2_valid <= v1_valid;
  end

  always_ff @(posedge aclk) begin : v2_datapath
    if (v1_valid)
      v2_addr <= sub_base + BANK_AW'(rho_addr);
  end

  /* ----- Stage V3/V4: BRAM read (V2 -> V3), registered read data, +1, write (V4) ----- */
  logic               write_enable, read_enable;
  logic [BANK_AW-1:0] wr_addr, rd_addr;
  logic [CNT_W-1:0]   wr_data, rd_data;

  logic               v3_valid;
  logic [BANK_AW-1:0] v3_addr;
  logic               v4_valid;
  logic [BANK_AW-1:0] v4_addr;
  logic [CNT_W-1:0]   rd_data_q;
  logic [CNT_W-1:0]   sat_inc;

  assign sat_inc = (rd_data_q == CNT_MAX) ? CNT_MAX : (rd_data_q + CNT_W'(1));

  // Simple Dual-Port BRAM (READ_FIRST, no async reset)
  always_ff @(posedge aclk) begin : bram_inst
    if (write_enable)
      acc_bank[wr_addr] <= wr_data;
    if (read_enable)
      rd_data <= acc_bank[rd_addr];
  end

  // SCAN reads the BRAM output directly (latency 1, unchanged for hough_peak)
  assign scan_rdata = rd_data;
  assign lane_busy  = v1a_valid || v1b_valid || v1_valid || v2_valid || v3_valid || v4_valid;

  always_comb begin : bram_port_mux
    write_enable = 1'b0;
    wr_addr      = '0;
    wr_data      = '0;
    read_enable  = 1'b0;
    rd_addr      = '0;

    if (init_en) begin
      write_enable = 1'b1;
      wr_addr      = init_addr;
      wr_data      = '0;
    end
    else if (scan_en) begin
      // Read-and-clear during SCAN
      read_enable  = 1'b1;
      rd_addr      = scan_addr;
      write_enable = 1'b1;
      wr_addr      = scan_addr;
      wr_data      = '0;
    end
    else begin
      // VOTE / DRAIN RMW pipeline: read at V2, write at V4
      read_enable  = v2_valid;
      rd_addr      = v2_addr;

      write_enable = v4_valid;
      wr_addr      = v4_addr;
      wr_data      = sat_inc;
    end
  end

  always_ff @(posedge aclk or negedge aresetn) begin : rmw_ctrl
    if (!aresetn) begin
      v3_valid <= 1'b0;
      v4_valid <= 1'b0;
    end
    else begin
      v3_valid <= v2_valid;
      v4_valid <= v3_valid;
    end
  end

  always_ff @(posedge aclk) begin : rmw_data
    if (v2_valid)
      v3_addr <= v2_addr;
    if (v3_valid) begin
      v4_addr   <= v3_addr;
      rd_data_q <= rd_data;
    end
  end

  // Simulation-only check of the no-forwarding argument: an in-flight increment
  // (V3 or V4) must never target the cell being read at V2.
  // pragma translate_off
  always_ff @(posedge aclk) begin : no_hazard_check
    if (aresetn && v2_valid &&
        ((v3_valid && (v3_addr == v2_addr)) || (v4_valid && (v4_addr == v2_addr))))
      $error("hough_lane %0d: RMW hazard at addr %0d", LANE_ID, v2_addr);
  end
  // pragma translate_on

endmodule
