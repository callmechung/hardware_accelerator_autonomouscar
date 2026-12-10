`timescale 1ns/1ps

// 5x5 Peak Detector + Theta Skip + Top-16 Insertion Sorter for Hough v1.
//   Scans theta = 0..179 (outer) and rho = 0..734 (inner), issuing read-and-clear
//   to the 45 lane BRAM banks, plus 2 pad rows and 2 pad cols of zeros so all 4
//   borders of the 5x5 window are zero-padded cleanly without border mux trees.
//
//   Peak rule (matches golden/hough_golden.py):
//     - Centre >  every earlier cell in raster order (12 cells: rows dt=-2,-1 and dr=-2,-1 in dt=0)
//     - Centre >= every later cell in raster order   (12 cells: dr=+1,+2 in dt=0 and rows dt=+1,+2)
//     - Skip if (theta_skip_lo <= theta <= theta_skip_hi) when theta_skip_lo <= theta_skip_hi
//     - Skip if votes <= 60
//   Top-16:
//     - Insert at first i where cand.votes > top[i].votes (strict '>'; earlier peak wins ties)
//     - n_valid = count of top[0..15] with (votes > 60) && (4 * votes >= top[0].votes)
module hough_peak
  import hough_pkg::*;
(
    input  logic                              aclk,
    input  logic                              aresetn,

    /* ----- core -> peak -----*/
    // 1-cycle start pulse when entering SCAN 
    input  logic                              scan_start,

    // Active theta skip range for this frame
    input  logic [7:0]                        theta_skip_lo,
    input  logic [7:0]                        theta_skip_hi,

    /* ----- peak -> lane ----*/
    // Read-and-clear address stream to the 45 lane BRAMs
    output logic                              acc_scan_en,
    output logic [5:0]                        acc_scan_lane,
    output logic [BANK_AW-1:0]                acc_scan_addr,
    input  logic [N_LANES-1:0][CNT_W-1:0]     acc_rd_data,

    /* ------ peak -> axi-lite ----- */
    // Completion pulse & sorted Top-16 results
    output logic                              scan_done, // go to core 
    output peak_t                             top_peaks [0:K_TOP-1],
    output logic [4:0]                        top_n_valid
  );

  localparam int SCAN_ROWS = N_THETA + 2;   // 182 (0..179 real + 180..181 zero flush)
  localparam int SCAN_COLS = N_RHO + 2;     // 737 (0..734 real + 735..736 zero flush)

  // 4 line buffers packed into one Simple Dual-Port BRAM (735 x 44-bit -> 1 BRAM36K tile)
  (* ram_style = "block" *) logic [4*CNT_W-1:0] lb_mem [0:N_RHO-1];
  logic [4*CNT_W-1:0] lb_rdata;

  /* ----- Stage S0: Scan address generator (0 multipliers) ----- */
  logic               rd_active;
  logic [7:0]         rd_row;       // 0..181
  logic [9:0]         rd_col;       // 0..736
  logic [5:0]         rd_lane;      // 0..44
  logic [1:0]         rd_sub;       // 0..3
  logic [BANK_AW-1:0] rd_bank_addr; // 0..2939

  logic               real_acc;
  logic               real_col;
  logic               s0_last;

  assign real_col      = rd_active && (rd_col < 10'(N_RHO));
  assign real_acc      = real_col  && (rd_row < 8'(N_THETA));
  assign s0_last       = rd_active && (rd_row == 8'(SCAN_ROWS - 1)) && (rd_col == 10'(SCAN_COLS - 1));

  assign acc_scan_en   = real_acc;
  assign acc_scan_lane = rd_lane;
  assign acc_scan_addr = rd_bank_addr;

  always_ff @(posedge aclk or negedge aresetn) begin : s0_counters
    if (!aresetn) begin
      rd_active    <= 1'b0;
      rd_row       <= '0;
      rd_col       <= '0;
      rd_lane      <= '0;
      rd_sub       <= '0;
      rd_bank_addr <= '0;
    end
    else if (scan_start) begin
      rd_active    <= 1'b1;
      rd_row       <= '0;
      rd_col       <= '0;
      rd_lane      <= '0;
      rd_sub       <= '0;
      rd_bank_addr <= '0;
    end
    else if (rd_active) begin
      if (rd_col == 10'(SCAN_COLS - 1)) begin
        rd_col <= '0;
        if (rd_row == 8'(SCAN_ROWS - 1)) begin
          rd_active <= 1'b0;
        end
        else begin
          rd_row <= rd_row + 8'd1;
          if (rd_row < 8'(N_THETA - 1)) begin
            if (rd_sub == 2'd3) begin
              rd_sub       <= 2'd0;
              rd_lane      <= rd_lane + 6'd1;
              rd_bank_addr <= '0;
            end
            else begin
              rd_sub       <= rd_sub + 2'd1;
              rd_bank_addr <= rd_bank_addr + BANK_AW'(1);
            end
          end
        end
      end
      else begin
        rd_col <= rd_col + 10'd1;
        if ((rd_row < 8'(N_THETA)) && (rd_col < 10'(N_RHO - 1)))
          rd_bank_addr <= rd_bank_addr + BANK_AW'(1);
      end
    end
  end

  /* ----- Stage S1: Wait 1 cycle for lane BRAM & line-buffer BRAM read ----- */
  logic       s1_valid;
  logic       s1_real_acc;
  logic       s1_real_col;
  logic [7:0] s1_row;
  logic [9:0] s1_col;
  logic [5:0] s1_lane;
  logic       s1_last;

  always_ff @(posedge aclk or negedge aresetn) begin : s1_ctrl
    if (!aresetn) begin
      s1_valid    <= 1'b0;
      s1_last     <= 1'b0;
      s1_real_acc <= 1'b0;
      s1_real_col <= 1'b0;
    end
    else begin
      s1_valid    <= rd_active;
      s1_last     <= s0_last;
      s1_real_acc <= real_acc;
      s1_real_col <= real_col;
    end
  end

  always_ff @(posedge aclk) begin : s1_data
    if (rd_active) begin
      s1_row  <= rd_row;
      s1_col  <= rd_col;
      s1_lane <= rd_lane;
    end
  end

  /* ----- Stage S2: Register 45:1 lane mux output (isolates BRAM-to-mux timing) ----- */
  logic               s2_valid;
  logic               s2_real_col;
  logic [7:0]         s2_row;
  logic [9:0]         s2_col;
  logic               s2_last;
  logic [CNT_W-1:0]   s2_in;
  logic [4*CNT_W-1:0] s2_lb;

  always_ff @(posedge aclk or negedge aresetn) begin : s2_ctrl
    if (!aresetn) begin
      s2_valid    <= 1'b0;
      s2_real_col <= 1'b0;
      s2_last     <= 1'b0;
    end
    else begin
      s2_valid    <= s1_valid;
      s2_real_col <= s1_real_col;
      s2_last     <= s1_last;
    end
  end

  always_ff @(posedge aclk) begin : s2_data
    if (s1_valid) begin
      s2_row <= s1_row;
      s2_col <= s1_col;
      s2_in  <= s1_real_acc ? acc_rd_data[s1_lane] : '0;
      s2_lb  <= s1_real_col ? lb_rdata : '0;
    end
  end

  /* ----- Line Buffer BRAM & 5x5 Shift Window (Stage S2 -> Stage S3) ----- */
  logic [CNT_W-1:0] lb_m4, lb_m3, lb_m2, lb_m1;
  logic [CNT_W-1:0] col_vec [0:4];
  logic             lb_wr_en;

  assign {lb_m4, lb_m3, lb_m2, lb_m1} = s2_lb;
  assign lb_wr_en = s2_valid && s2_real_col;

  always_comb begin : build_col_vec
    col_vec[0] = (s2_row >= 8'd4) ? lb_m4 : '0;   // dt = -2
    col_vec[1] = (s2_row >= 8'd3) ? lb_m3 : '0;   // dt = -1
    col_vec[2] = (s2_row >= 8'd2) ? lb_m2 : '0;   // dt =  0 (centre row)
    col_vec[3] = (s2_row >= 8'd1) ? lb_m1 : '0;   // dt = +1
    col_vec[4] = s2_in;                           // dt = +2
  end

  // Line buffer Simple Dual-Port BRAM (rd_col and s2_col are always 2 cols apart)
  always_ff @(posedge aclk) begin : lb_bram
    if (lb_wr_en)
      lb_mem[s2_col[RHO_W-1:0]] <= {col_vec[1], col_vec[2], col_vec[3], col_vec[4]};
    if (real_col)
      lb_rdata <= lb_mem[rd_col[RHO_W-1:0]];
  end

  logic [CNT_W-1:0]   w [0:4][0:4];
  logic               w_valid;
  logic [THETA_W-1:0] w_theta;
  logic [RHO_W-1:0]   w_rho;
  logic               w_last;

  always_ff @(posedge aclk or negedge aresetn) begin : s3_ctrl
    if (!aresetn) begin
      w_valid <= 1'b0;
      w_last  <= 1'b0;
    end
    else begin
      w_valid <= s2_valid && (s2_row >= 8'd2) && (s2_col >= 10'd2);
      w_last  <= s2_last;
    end
  end

  always_ff @(posedge aclk) begin : s3_window_shift
    if (s2_valid) begin
      w_theta <= THETA_W'(s2_row - 8'd2);
      w_rho   <= RHO_W'(s2_col - 10'd2);
      for (int r = 0; r < 5; r++) begin
        w[r][0] <= w[r][1];
        w[r][1] <= w[r][2];
        w[r][2] <= w[r][3];
        w[r][3] <= w[r][4];
        w[r][4] <= col_vec[r];
      end
    end
  end

  /* ----- Stage S3: 5x5 NMS comparators + theta_skip + votes > 60 ----- */
  logic [CNT_W-1:0] c_val;
  logic             gt_earlier;
  logic             ge_later;
  logic             theta_skipped;
  logic             cand_hit;

  assign c_val = w[2][2];

  always_comb begin : peak_check
    // 12 earlier neighbours: rows 0, 1 and left 2 cells of row 2 (strict '>')
    gt_earlier = (c_val > w[0][0]) && (c_val > w[0][1]) && (c_val > w[0][2]) && (c_val > w[0][3]) && (c_val > w[0][4]) &&
                 (c_val > w[1][0]) && (c_val > w[1][1]) && (c_val > w[1][2]) && (c_val > w[1][3]) && (c_val > w[1][4]) &&
                 (c_val > w[2][0]) && (c_val > w[2][1]);

    // 12 later neighbours: right 2 cells of row 2 and rows 3, 4 ('>=')
    ge_later   = (c_val >= w[2][3]) && (c_val >= w[2][4]) &&
                 (c_val >= w[3][0]) && (c_val >= w[3][1]) && (c_val >= w[3][2]) && (c_val >= w[3][3]) && (c_val >= w[3][4]) &&
                 (c_val >= w[4][0]) && (c_val >= w[4][1]) && (c_val >= w[4][2]) && (c_val >= w[4][3]) && (c_val >= w[4][4]);

    theta_skipped = (theta_skip_lo <= theta_skip_hi) &&
                    (w_theta >= theta_skip_lo) && (w_theta <= theta_skip_hi);

    cand_hit = w_valid && (c_val > FLOOR_VOTES) && !theta_skipped && gt_earlier && ge_later;
  end

  logic  s4_cand_valid;
  peak_t s4_cand;
  logic  s4_last;

  always_ff @(posedge aclk or negedge aresetn) begin : s4_ctrl
    if (!aresetn) begin
      s4_cand_valid <= 1'b0;
      s4_last       <= 1'b0;
    end
    else begin
      s4_cand_valid <= cand_hit;
      s4_last       <= w_last;
    end
  end

  always_ff @(posedge aclk) begin : s4_data
    if (cand_hit) begin
      s4_cand.votes    <= c_val;
      s4_cand.rho_addr <= w_rho;
      s4_cand.theta    <= w_theta;
    end
  end

  /* ----- Stage S4: Top-16 Insertion Sorter (strict '>') & n_valid ----- */
  logic [K_TOP-1:0] gt_slot;

  always_comb begin : topk_cmp
    for (int i = 0; i < K_TOP; i++)
      gt_slot[i] = s4_cand.votes > top_peaks[i].votes;
  end

  always_ff @(posedge aclk or negedge aresetn) begin : topk_update
    if (!aresetn) begin
      scan_done <= 1'b0;
      for (int i = 0; i < K_TOP; i++)
        top_peaks[i] <= '0;
    end
    else begin
      scan_done <= s4_last;

      if (scan_start) begin
        for (int i = 0; i < K_TOP; i++)
          top_peaks[i] <= '0;
      end
      else if (s4_cand_valid) begin
        for (int i = 0; i < K_TOP; i++) begin
          if (gt_slot[i] && (i == 0 || !gt_slot[i-1]))
            top_peaks[i] <= s4_cand;
          else if (gt_slot[i])
            top_peaks[i] <= top_peaks[i-1];
        end
      end
    end
  end

  // n_valid: entries with votes > 60 and 4 * votes >= top[0].votes
  always_comb begin : calc_n_valid
    top_n_valid = '0;
    for (int i = 0; i < K_TOP; i++) begin
      if ((top_peaks[i].votes > FLOOR_VOTES) &&
          ({top_peaks[i].votes, 2'b00} >= {2'b00, top_peaks[0].votes}))
        top_n_valid = top_n_valid + 5'd1;
    end
  end

endmodule
