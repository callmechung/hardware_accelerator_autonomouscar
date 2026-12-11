`timescale 1ns/1ps

// Bit-exact integer Otsu threshold finder (division-free, tie = "first").
//   Receives 766-bin histogram stream from thr_histogram (bin = L1 >> 1, 0..765).
//   Registers (bin_idx, bin_cnt) in FETCH before checking/multiplying, breaking the BRAM dout path.
//   Bin 765 (bin_last) is never a candidate (N1 == 0) and is accepted only after bins 0..764 finish,
//   preserving the contract that T(k) is already known when bin 765 handshakes.
//   Reuses 3 parallel mul_chunk instances (3 DSP48E2) + 1 pipelined DSP for cur_t * cur_cnt.
//   Scan cycles from bin 0 in FETCH to IDLE (with mul_chunk latency K + 5):
//     n == 0 valid bins (flat image): 1532 cycles (+1 BRAM read cycle before bin 0)
//     n >= 1 valid bins (1..765)    : 1514 + 39*n cycles (+1 BRAM read cycle before bin 0)
module thr_otsu #(
    parameter  int N_BINS  = 766,                              // L1 is even 0..1530 -> 0..765
    parameter  int MAX_PIX = 921600,                           // 1280 * 720
    parameter  int T_INIT  = 0,                                // initial / flat-frame T_high (L1 units)
    localparam int BIN_W   = $clog2(N_BINS),                   // 10-bit
    localparam int CNT_W   = $clog2(MAX_PIX + 1),              // 20-bit
    localparam int SUM_W   = $clog2(MAX_PIX * (N_BINS-1) + 1), // 30-bit
    localparam int THR_W   = BIN_W + 1                         // 11-bit (0..1530)
  ) (
    input  logic              aclk,
    input  logic              aresetn,

    /* Receive from thr_histogram */
    input  logic              scan_start,   // 1-cycle pulse at DRAIN: latch N, S & reset scan
    input  logic [CNT_W-1:0]  total_n,      // N = sum(h(b))
    input  logic [SUM_W-1:0]  total_s,      // S = sum(b * h(b))

    input  logic              bin_valid,
    input  logic [BIN_W-1:0]  bin_idx,      // 0..765
    input  logic [CNT_W-1:0]  bin_cnt,      // h(bin_idx)
    input  logic              bin_last,     // 1 at bin 765
    output logic              scan_ready,   // 1 = ready to take next bin

    /* Threshold output (carried on m_axis_tuser[11:1] to double_threshold) */
    output logic              thr_valid,    // status flag: 1 if last scan found a valid threshold
    output logic [THR_W-1:0]  t_high_next   // update has best when new value or keep unchange
  );

  localparam logic [THR_W-1:0] T_INIT_VAL = THR_W'(T_INIT);

  typedef enum logic [3:0] {
            IDLE      = 4'd0,   // waiting for scan_start
            FETCH     = 4'd1,   // scan_ready = 1; register bin_idx/bin_cnt (or jump to DONE on bin_last)
            CHECK     = 4'd2,   // compute n0_next, n1_next, cand_valid from FFs; launch cur_t * cur_cnt (MREG)
            MUL_S0    = 4'd3,   // register term_s0 (PREG)
            ACC_S0    = 4'd4,   // s0 <= s0 + term_s0; launch P1, P2, DEN in parallel
            P1_P2_DEN = 4'd5,   // wait 3 mul_chunk: p1=S*N0, p2=N*S0, den=N0*N1 (all K=2 -> same done cycle)
            SUB_D     = 4'd6,   // d = p1 - p2 (48-bit); launch NUM = d*d
            CALC_NUM  = 4'd7,   // wait mul0: num = d*d; launch LHS, RHS if has_best
            CALC_CMP  = 4'd8,   // wait mul0 & mul1: lhs = num*best_den, rhs = best_num*den (both K=12)
            CMP_UPD   = 4'd9,   // strict lhs > rhs (tie="first"), update best
            DONE      = 4'd10   // publish t_high_next and thr_valid
          } state_t;

  // ---- Control registers (with async reset) ----
  state_t cur_state, next_state;
  logic   has_best;

  // ---- Data registers (no reset -> clean DSP48E2 packing & fabric timing) ----
  logic [CNT_W-1:0] n_reg, n0, n1;
  logic [SUM_W-1:0] s_reg, s0;
  logic [BIN_W-1:0] cur_t;
  logic [CNT_W-1:0] cur_cnt;
  logic [SUM_W-1:0] term_s0_m, term_s0;
  logic [49:0]      p1, p2;
  logic [37:0]      den;
  logic [95:0]      num;
  logic [133:0]     lhs, rhs;
  logic [BIN_W-1:0] best_t;
  logic [95:0]      best_num;
  logic [37:0]      best_den;

  // ---- Combinational helpers (all driven by FFs, not BRAM dout) ----
  logic [CNT_W-1:0] n0_next, n1_next;
  logic             cand_valid;
  logic [SUM_W-1:0] s0_next;
  logic [49:0]      d_diff;

  assign n0_next    = n0 + cur_cnt;
  assign n1_next    = n_reg - n0_next;
  assign cand_valid = (cur_cnt != '0) && (n0_next != '0) && (n1_next != '0);
  assign s0_next    = s0 + term_s0;
  assign d_diff     = p1 - p2;            // always >= 0 and < 2^48

  assign scan_ready = (cur_state == FETCH);

  // ---- 3 shared mul_chunk instances (3 DSP48E2) ----
  logic         mul0_start, mul1_start, mul2_start;
  logic [95:0]  mul0_a,     mul1_a,     mul2_a;
  logic [47:0]  mul0_b,     mul1_b,     mul2_b;
  logic [1:0]   mul0_na,    mul1_na,    mul2_na;
  logic [1:0]   mul0_nb,    mul1_nb,    mul2_nb;
  logic         mul0_done,  mul1_done,  mul2_done;
  logic [143:0] mul0_res,   mul1_res,   mul2_res;

  mul_chunk u_mul0 (
              .aclk      (aclk),
              .aresetn   (aresetn),
              .mul_start (mul0_start),
              .op_a      (mul0_a),
              .op_b      (mul0_b),
              .n_a_m1    (mul0_na),
              .n_b_m1    (mul0_nb),
              .mul_done  (mul0_done),
              .mul_res   (mul0_res)
            );

  mul_chunk u_mul1 (
              .aclk      (aclk),
              .aresetn   (aresetn),
              .mul_start (mul1_start),
              .op_a      (mul1_a),
              .op_b      (mul1_b),
              .n_a_m1    (mul1_na),
              .n_b_m1    (mul1_nb),
              .mul_done  (mul1_done),
              .mul_res   (mul1_res)
            );

  mul_chunk u_mul2 (
              .aclk      (aclk),
              .aresetn   (aresetn),
              .mul_start (mul2_start),
              .op_a      (mul2_a),
              .op_b      (mul2_b),
              .n_a_m1    (mul2_na),
              .n_b_m1    (mul2_nb),
              .mul_done  (mul2_done),
              .mul_res   (mul2_res)
            );

  // ---- Multiplier operand mux ----
  always_comb begin : mul_ctrl
    mul0_start = 1'b0;
    mul0_a = '0;
    mul0_b = '0;
    mul0_na = 2'd0;
    mul0_nb = 2'd0;
    mul1_start = 1'b0;
    mul1_a = '0;
    mul1_b = '0;
    mul1_na = 2'd0;
    mul1_nb = 2'd0;
    mul2_start = 1'b0;
    mul2_a = '0;
    mul2_b = '0;
    mul2_na = 2'd0;
    mul2_nb = 2'd0;

    case (cur_state)
      ACC_S0: begin
        // Launch p1 = S * N0 (1x2), p2 = N * S0 (1x2), den = N0 * N1 (1x2)
        mul0_start = 1'b1;
        mul0_a     = 96'(n0);
        mul0_b     = 48'(s_reg);
        mul0_na    = 2'd0;
        mul0_nb    = 2'd1;

        mul1_start = 1'b1;
        mul1_a     = 96'(n_reg);
        mul1_b     = 48'(s0_next);
        mul1_na    = 2'd0;
        mul1_nb    = 2'd1;

        mul2_start = 1'b1;
        mul2_a     = 96'(n0);
        mul2_b     = 48'(n1);
        mul2_na    = 2'd0;
        mul2_nb    = 2'd1;
      end

      SUB_D: begin
        // Launch num = d * d (48b x 48b -> 2x3 chunks)
        mul0_start = 1'b1;
        mul0_a     = {48'd0, d_diff[47:0]};
        mul0_b     = d_diff[47:0];
        mul0_na    = 2'd1;
        mul0_nb    = 2'd2;
      end

      CALC_NUM: begin
        // Back-to-back launch lhs = num * best_den and rhs = best_num * den (4x3 chunks)
        if (mul0_done && has_best) begin
          mul0_start = 1'b1;
          mul0_a     = mul0_res[95:0];
          mul0_b     = {10'd0, best_den};
          mul0_na    = 2'd3;
          mul0_nb    = 2'd2;

          mul1_start = 1'b1;
          mul1_a     = best_num;
          mul1_b     = {10'd0, den};
          mul1_na    = 2'd3;
          mul1_nb    = 2'd2;
        end
      end

      default:
        ;
    endcase
  end

  // ---- FSM next-state logic ----
  always_comb begin : state_compute
    next_state = cur_state;

    case (cur_state)
      IDLE:
        if (scan_start)
          next_state = FETCH;

      FETCH:
        if (bin_valid) begin
          if (bin_last)
            next_state = DONE;
          else
            next_state = CHECK;
        end

      CHECK:
        if (cand_valid)
          next_state = MUL_S0;
        else
          next_state = FETCH;

      MUL_S0:
        next_state = ACC_S0;

      ACC_S0:
        next_state = P1_P2_DEN;

      P1_P2_DEN:
        if (mul0_done && mul1_done && mul2_done)
          next_state = SUB_D;

      SUB_D:
        next_state = CALC_NUM;

      CALC_NUM:
        if (mul0_done)
          next_state = has_best ? CALC_CMP : FETCH;

      CALC_CMP:
        if (mul0_done && mul1_done)
          next_state = CMP_UPD;

      CMP_UPD:
        next_state = FETCH;

      DONE:
        next_state = IDLE;

      default:
        next_state = IDLE;
    endcase
  end

  // ---- Control FF block (with async reset) ----
  always_ff @(posedge aclk or negedge aresetn) begin : ctrl_regs
    if (!aresetn) begin
      cur_state   <= IDLE;
      has_best    <= 1'b0;
      thr_valid   <= 1'b0;
      t_high_next <= T_INIT_VAL;
    end
    else begin
      cur_state <= next_state;

      case (cur_state)
        IDLE: begin
          if (scan_start)
            has_best <= 1'b0;
        end

        CALC_NUM: begin
          if (mul0_done && !has_best)
            has_best <= 1'b1;
        end

        DONE: begin
          thr_valid   <= has_best;
          if (has_best)
            t_high_next <= {best_t, 1'b0};
        end

        default:
          ;
      endcase
    end
  end

  // ---- Data FF block (no reset -> clean DSP48E2 MREG/PREG packing) ----
  always_ff @(posedge aclk) begin : data_regs
    case (cur_state)
      IDLE: begin
        if (scan_start) begin
          n_reg <= total_n;
          s_reg <= total_s;
          n0    <= '0;
          n1    <= '0;
          s0    <= '0;
        end
      end

      FETCH: begin
        // Pure BRAM dout -> FF register stage (no combinational logic on bin_cnt)
        if (bin_valid && !bin_last) begin
          cur_t   <= bin_idx;
          cur_cnt <= bin_cnt;
        end
      end

      CHECK: begin
        n0 <= n0_next;
        if (cand_valid) begin
          n1        <= n1_next;
          term_s0_m <= SUM_W'(cur_t) * SUM_W'(cur_cnt);
        end
      end

      MUL_S0: begin
        term_s0 <= term_s0_m;
      end

      ACC_S0: begin
        s0 <= s0_next;
      end

      P1_P2_DEN: begin
        if (mul0_done && mul1_done && mul2_done) begin
          p1  <= mul0_res[49:0];
          p2  <= mul1_res[49:0];
          den <= mul2_res[37:0];
        end
      end

      CALC_NUM: begin
        if (mul0_done) begin
          num <= mul0_res[95:0];
          if (!has_best) begin
            best_t   <= cur_t;
            best_num <= mul0_res[95:0];
            best_den <= den;
          end
        end
      end

      CALC_CMP: begin
        if (mul0_done && mul1_done) begin
          lhs <= mul0_res[133:0];
          rhs <= mul1_res[133:0];
        end
      end

      CMP_UPD: begin
        // Tie rule = "first": strict '>' keeps the smallest t on equal variance
        if (lhs > rhs) begin
          best_t   <= cur_t;
          best_num <= num;
          best_den <= den;
        end
      end

      default:
        ;
    endcase
  end

endmodule
