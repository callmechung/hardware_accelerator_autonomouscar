`timescale 1ns/1ps

// Hough Transform v1 Core:
//   FSM: INIT (2940 cyc) -> VOTE -> DRAIN -> SCAN -> DONE -> VOTE.
//   - Counts (x, y) on s_axis handshakes; shifts origin to (X0, Y0) = (W/2, H/2).
//   - Latches shadow config on SOF (SOF pixel immediately uses the new shadow values).
//   - Pushes (x', y') into FIFO when edge == 1 and y_cut_top <= y <= y_cut_bot.
//   - 45 parallel voting lanes x 4 angles/lane (4 cycles per popped FIFO pixel).
//   - 5x5 peak scan with read-and-clear, theta_skip, votes > 60, Top-16, n_valid.
//   - AXI4-Lite slave CSR + level irq (IE & DONE).
module hough_core
  import hough_pkg::*;
#(
    parameter int W          = 1280,
    parameter int H          = 720,
    parameter int FIFO_DEPTH = 512
  ) (
    input  logic        aclk,
    input  logic        aresetn,

    // AXI4-Stream slave input (edge stream from hys_wrapper)
    input  logic        s_axis_tvalid,
    output logic        s_axis_tready,
    input  logic [7:0]  s_axis_tdata,   // tdata[0] = edge
    input  logic        s_axis_tuser,   // SOF
    input  logic        s_axis_tlast,   // EOF

    // AXI4-Lite slave CSR interface (7-bit address, 32-bit data)
    input  logic [6:0]  s_axi_awaddr,
    input  logic [2:0]  s_axi_awprot,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,

    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,

    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,

    input  logic [6:0]  s_axi_araddr,
    input  logic [2:0]  s_axi_arprot,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,

    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,

    // Level interrupt to PS GIC
    output logic        irq
  );

  localparam int COL_W = (W > 1) ? $clog2(W) : 1;
  localparam int ROW_W = (H > 1) ? $clog2(H) : 1;
  localparam int X0    = W / 2;
  localparam int Y0    = H / 2;

  localparam logic [COL_W-1:0]   X_LAST    = COL_W'(W - 1);
  localparam logic [ROW_W-1:0]   Y_LAST    = ROW_W'(H - 1);
  localparam logic [BANK_AW-1:0] INIT_LAST = BANK_AW'(BANK_DEPTH - 1); // 2939

  // Unused upper bits of s_axis_tdata
  logic [6:0] unused_tdata;
  assign unused_tdata = s_axis_tdata[7:1];

  /* ----- Main FSM ----- */
  typedef enum logic [2:0] {
    ST_INIT  = 3'd0,   // clear all 45 BRAM banks in parallel (2940 cycles)
    ST_VOTE  = 3'd1,   // accept stream pixels, filter ROI into FIFO, vote 4 cyc/pixel
    ST_DRAIN = 3'd2,   // wait for FIFO, voter sub-counter, and 45 lane pipelines to empty
    ST_SCAN  = 3'd3,   // 5x5 peak scan with read-and-clear -> Top-16
    ST_DONE  = 3'd4    // atomic publish to front CSRs, frame_id++, DONE=1 -> ST_VOTE
  } state_t;

  state_t cur_state, next_state;

  logic [BANK_AW-1:0] init_cnt;
  logic               fifo_full, fifo_empty;
  logic               axis_hs;
  logic               voter_busy;
  logic [N_LANES-1:0] lane_busy_vec;
  logic               drain_complete;
  logic               scan_start;
  logic               scan_done;

  // s_axis_tready = 0 in INIT, when FIFO is full, and in DRAIN / SCAN / DONE
  assign s_axis_tready  = (cur_state == ST_VOTE) && !fifo_full;
  assign axis_hs        = s_axis_tvalid && s_axis_tready;
  assign drain_complete = fifo_empty && !voter_busy && (lane_busy_vec == '0);
  assign scan_start     = (cur_state == ST_DRAIN) && drain_complete;

  always_ff @(posedge aclk or negedge aresetn) begin : fsm_reg
    if (!aresetn)
      cur_state <= ST_INIT;
    else
      cur_state <= next_state;
  end

  always_comb begin : fsm_next
    next_state = cur_state;
    case (cur_state)
      ST_INIT:  if (init_cnt == INIT_LAST)        next_state = ST_VOTE;
      ST_VOTE:  if (axis_hs && s_axis_tlast)      next_state = ST_DRAIN;
      ST_DRAIN: if (drain_complete)               next_state = ST_SCAN;
      ST_SCAN:  if (scan_done)                    next_state = ST_DONE;
      ST_DONE:                                    next_state = ST_VOTE;
      default:                                    next_state = ST_INIT;
    endcase
  end

  /* ----- INIT address counter (0..2939) ----- */
  always_ff @(posedge aclk or negedge aresetn) begin : init_counter
    if (!aresetn)
      init_cnt <= '0;
    else if (cur_state == ST_INIT) begin
      if (init_cnt == INIT_LAST)
        init_cnt <= '0;
      else
        init_cnt <= init_cnt + BANK_AW'(1);
    end
  end

  /* ----- (x, y) tracking, SOF shadow-to-active latch, ROI filter ----- */
  logic [9:0] sh_y_cut_top,  act_y_cut_top,  eff_y_cut_top;
  logic [9:0] sh_y_cut_bot,  act_y_cut_bot,  eff_y_cut_bot;
  logic [7:0] sh_theta_lo,   act_theta_lo;
  logic [7:0] sh_theta_hi,   act_theta_hi;

  logic [COL_W-1:0] x_cnt, x_cur;
  logic [ROW_W-1:0] y_cnt, y_cur;
  logic             in_frame;

  // Snap to (0, 0) on SOF; SOF pixel immediately uses the latest shadow values
  assign x_cur         = s_axis_tuser ? '0 : x_cnt;
  assign y_cur         = s_axis_tuser ? '0 : y_cnt;
  assign eff_y_cut_top = s_axis_tuser ? sh_y_cut_top : act_y_cut_top;
  assign eff_y_cut_bot = s_axis_tuser ? sh_y_cut_bot : act_y_cut_bot;

  always_ff @(posedge aclk or negedge aresetn) begin : xy_and_cfg_latch
    if (!aresetn) begin
      x_cnt         <= '0;
      y_cnt         <= '0;
      in_frame      <= 1'b0;
      act_y_cut_top <= 10'd0;
      act_y_cut_bot <= 10'(H - 1);
      act_theta_lo  <= 8'd1;
      act_theta_hi  <= 8'd0;
    end
    else if (axis_hs) begin
      if (s_axis_tuser) begin
        act_y_cut_top <= sh_y_cut_top;
        act_y_cut_bot <= sh_y_cut_bot;
        act_theta_lo  <= sh_theta_lo;
        act_theta_hi  <= sh_theta_hi;
      end

      if (s_axis_tlast) begin
        x_cnt    <= '0;
        y_cnt    <= '0;
        in_frame <= 1'b0;
      end
      else begin
        in_frame <= 1'b1;
        if (x_cur == X_LAST) begin
          x_cnt <= '0;
          y_cnt <= (y_cur == Y_LAST) ? '0 : (y_cur + ROW_W'(1));
        end
        else begin
          x_cnt <= x_cur + COL_W'(1);
          y_cnt <= y_cur;
        end
      end
    end
  end

  logic signed [10:0] x_prime;
  logic signed [9:0]  y_prime;
  logic               in_roi;
  logic               fifo_wr_en;

  assign x_prime    = 11'($signed({1'b0, x_cur}) - $signed(12'(X0)));
  assign y_prime    = 10'($signed({1'b0, y_cur}) - $signed(11'(Y0)));
  assign in_roi     = (10'(y_cur) >= eff_y_cut_top) && (10'(y_cur) <= eff_y_cut_bot);
  assign fifo_wr_en = axis_hs && s_axis_tdata[0] && in_roi;

  /* ----- Coordinate FIFO (standard 1-cycle-read BRAM FIFO) ----- */
  logic        fifo_r_en;
  logic [20:0] fifo_data_out;

  hough_fifo #(
    .DEPTH  (FIFO_DEPTH),
    .DATA_W (21)
  ) u_fifo (
    .aclk     (aclk),
    .aresetn  (aresetn),
    .w_en     (fifo_wr_en),
    .r_en     (fifo_r_en),
    .data_in  ({y_prime, x_prime}),
    .data_out (fifo_data_out),
    .full     (fifo_full),
    .empty    (fifo_empty)
  );

  /* ----- Voter 4-cycle sub-angle sequencer (sub = 0..3 per pixel, 0-bubble prefetch) ----- */
  logic               prefetch_valid; // 1 = fifo_data_out holds a freshly read pixel
  logic               vote_active;
  logic [1:0]         vote_sub;
  logic signed [10:0] cur_vx;
  logic signed [9:0]  cur_vy;
  logic               load_next_pix;

  // Issue BRAM FIFO read 1 cycle early (when idle, or at sub == 2/3) so data_out arrives in time
  assign fifo_r_en     = !fifo_empty && !prefetch_valid &&
                         (!vote_active || (vote_sub == 2'd2) || (vote_sub == 2'd3));
  assign load_next_pix = prefetch_valid && (!vote_active || (vote_sub == 2'd3));
  assign voter_busy    = vote_active || prefetch_valid;

  always_ff @(posedge aclk or negedge aresetn) begin : voter_seq
    if (!aresetn) begin
      prefetch_valid <= 1'b0;
      vote_active    <= 1'b0;
      vote_sub       <= 2'd0;
    end
    else begin
      // Track 1-cycle FIFO read latency
      if (fifo_r_en)
        prefetch_valid <= 1'b1;
      else if (load_next_pix)
        prefetch_valid <= 1'b0;

      // Advance 4-cycle angle counter (0 -> 1 -> 2 -> 3)
      if (load_next_pix) begin
        vote_active <= 1'b1;
        vote_sub    <= 2'd0;
      end
      else if (vote_active) begin
        if (vote_sub == 2'd3) begin
          vote_active <= 1'b0;
          vote_sub    <= 2'd0;
        end
        else begin
          vote_sub <= vote_sub + 2'd1;
        end
      end
    end
  end

  always_ff @(posedge aclk) begin : voter_coords
    if (load_next_pix) begin
      cur_vx <= $signed(fifo_data_out[10:0]);
      cur_vy <= $signed(fifo_data_out[20:11]);
    end
  end

  /* ----- 45 Parallel Voting Lanes ----- */
  logic                              acc_scan_en;
  logic [5:0]                        acc_scan_lane;
  logic [BANK_AW-1:0]                acc_scan_addr;
  logic [N_LANES-1:0][CNT_W-1:0]     acc_rd_data;

  genvar g;
  generate
    for (g = 0; g < N_LANES; g++) begin : g_lanes
      hough_lane #(
        .LANE_ID (g)
      ) u_lane (
        .aclk       (aclk),
        .aresetn    (aresetn),
        .init_en    (cur_state == ST_INIT),
        .init_addr  (init_cnt),
        .vote_valid (vote_active),
        .vote_sub   (vote_sub),
        .vote_x     (cur_vx),
        .vote_y     (cur_vy),
        .scan_en    (acc_scan_en && (acc_scan_lane == 6'(g))),
        .scan_addr  (acc_scan_addr),
        .scan_rdata (acc_rd_data[g]),
        .lane_busy  (lane_busy_vec[g])
      );
    end
  endgenerate

  /* ----- 5x5 Peak Detector & Top-16 Sorter ----- */
  peak_t      top_peaks [0:K_TOP-1];
  logic [4:0] top_n_valid;

  hough_peak u_peak (
    .aclk          (aclk),
    .aresetn       (aresetn),
    .scan_start    (scan_start),
    .theta_skip_lo (act_theta_lo),
    .theta_skip_hi (act_theta_hi),
    .acc_scan_en   (acc_scan_en),
    .acc_scan_lane (acc_scan_lane),
    .acc_scan_addr (acc_scan_addr),
    .acc_rd_data   (acc_rd_data),
    .scan_done     (scan_done),
    .top_peaks     (top_peaks),
    .top_n_valid   (top_n_valid)
  );

  /* ----- AXI4-Lite Slave CSR & Level IRQ ----- */
  logic core_busy;
  logic frame_done_pulse;

  assign core_busy        = (cur_state != ST_VOTE) || in_frame || !fifo_empty ||
                            voter_busy || (lane_busy_vec != '0);
  assign frame_done_pulse = (cur_state == ST_DONE);

  hough_axil #(
    .H (H)
  ) u_axil (
    .aclk             (aclk),
    .aresetn          (aresetn),

    .s_axi_awaddr     (s_axi_awaddr),
    .s_axi_awprot     (s_axi_awprot),
    .s_axi_awvalid    (s_axi_awvalid),
    .s_axi_awready    (s_axi_awready),

    .s_axi_wdata      (s_axi_wdata),
    .s_axi_wstrb      (s_axi_wstrb),
    .s_axi_wvalid     (s_axi_wvalid),
    .s_axi_wready     (s_axi_wready),

    .s_axi_bresp      (s_axi_bresp),
    .s_axi_bvalid     (s_axi_bvalid),
    .s_axi_bready     (s_axi_bready),

    .s_axi_araddr     (s_axi_araddr),
    .s_axi_arprot     (s_axi_arprot),
    .s_axi_arvalid    (s_axi_arvalid),
    .s_axi_arready    (s_axi_arready),

    .s_axi_rdata      (s_axi_rdata),
    .s_axi_rresp      (s_axi_rresp),
    .s_axi_rvalid     (s_axi_rvalid),
    .s_axi_rready     (s_axi_rready),

    .sh_y_cut_top     (sh_y_cut_top),
    .sh_y_cut_bot     (sh_y_cut_bot),
    .sh_theta_skip_lo (sh_theta_lo),
    .sh_theta_skip_hi (sh_theta_hi),

    .core_busy        (core_busy),
    .frame_done_pulse (frame_done_pulse),
    .in_peaks         (top_peaks),
    .in_n_valid       (top_n_valid),

    .irq              (irq)
  );

endmodule
