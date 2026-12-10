`timescale 1ns/1ps

// Sequential chunked unsigned multiplier: up to 96-bit x 48-bit -> 144-bit.
// Uses 1 DSP48E2 (24x16) with input registers (AREG/BREG) and 2 output registers (MREG/PREG),
// followed by a 2-stage Horner accumulator (no barrel shifter).
// Latency from mul_start pulse to mul_done pulse = (n_a_m1 + 1) * (n_b_m1 + 1) + 5 cycles.
module mul_chunk (
    input  logic         aclk,
    input  logic         aresetn,

    input  logic         mul_start,   // 1-cycle pulse to start (when idle or on mul_done)
    input  logic [95:0]  op_a,        // up to 4 chunks of 24-bit
    input  logic [47:0]  op_b,        // up to 3 chunks of 16-bit
    input  logic [1:0]   n_a_m1,      // 0..3 => 1..4 chunks of 24-bit
    input  logic [1:0]   n_b_m1,      // 0..2 => 1..3 chunks of 16-bit

    output logic         mul_done,    // 1-cycle pulse when mul_res is ready
    output logic [143:0] mul_res      // exact product op_a * op_b
  );

  // ---- Control registers (with async reset) ----
  logic        busy;
  logic [1:0]  na_hold;
  logic [1:0]  idx_a, idx_b;

  logic        s1_valid, s1_first_i, s1_last_i, s1_last_all;  // after AREG/BREG
  logic        s2_valid, s2_first_i, s2_last_i, s2_last_all;  // after MREG
  logic        p_valid,  p_first_i,  p_last_i,  p_last_all;   // after PREG
  logic        row_done, row_last_all;                        // after row_acc

  // ---- Data registers (no reset -> DSP48E2 AREG/BREG/MREG/PREG + clean fabric) ----
  logic [95:0]  a_hold;
  logic [47:0]  b_hold;
  logic [23:0]  a_reg;
  logic [15:0]  b_reg;
  logic [39:0]  m_reg;
  logic [39:0]  prod;
  logic [111:0] row_acc;
  logic [143:0] acc;

  // ---- Chunk selection mux ----
  logic [23:0] chunk_a;
  logic [15:0] chunk_b;

  always_comb begin : chunk_mux
    case (idx_a)
      2'd0:    chunk_a = a_hold[23:0];
      2'd1:    chunk_a = a_hold[47:24];
      2'd2:    chunk_a = a_hold[71:48];
      2'd3:    chunk_a = a_hold[95:72];
      default: chunk_a = '0;
    endcase

    case (idx_b)
      2'd0:    chunk_b = b_hold[15:0];
      2'd1:    chunk_b = b_hold[31:16];
      default: chunk_b = b_hold[47:32];
    endcase
  end

  // ---- Control FF block (async reset) ----
  always_ff @(posedge aclk or negedge aresetn) begin : ctrl_regs
    if (!aresetn) begin
      busy         <= 1'b0;
      na_hold      <= '0;
      idx_a        <= '0;
      idx_b        <= '0;

      s1_valid     <= 1'b0;
      s1_first_i   <= 1'b0;
      s1_last_i    <= 1'b0;
      s1_last_all  <= 1'b0;

      s2_valid     <= 1'b0;
      s2_first_i   <= 1'b0;
      s2_last_i    <= 1'b0;
      s2_last_all  <= 1'b0;

      p_valid      <= 1'b0;
      p_first_i    <= 1'b0;
      p_last_i     <= 1'b0;
      p_last_all   <= 1'b0;

      row_done     <= 1'b0;
      row_last_all <= 1'b0;
      mul_done     <= 1'b0;
    end
    else begin
      // Stage 0: chunk index counters
      if (mul_start) begin
        busy    <= 1'b1;
        na_hold <= n_a_m1;
        idx_a   <= n_a_m1;
        idx_b   <= n_b_m1;
      end
      else if (busy) begin
        if (idx_a == 2'd0) begin
          if (idx_b == 2'd0)
            busy <= 1'b0;
          else begin
            idx_a <= na_hold;
            idx_b <= idx_b - 2'd1;
          end
        end
        else begin
          idx_a <= idx_a - 2'd1;
        end
      end

      // Stage 1: DSP input reg (AREG/BREG)
      s1_valid    <= busy;
      s1_first_i  <= (idx_a == na_hold);
      s1_last_i   <= (idx_a == 2'd0);
      s1_last_all <= (idx_a == 2'd0) && (idx_b == 2'd0);

      // Stage 2: DSP multiply reg (MREG)
      s2_valid    <= s1_valid;
      s2_first_i  <= s1_first_i;
      s2_last_i   <= s1_last_i;
      s2_last_all <= s1_last_all;

      // Stage 3: DSP output reg (PREG)
      p_valid     <= s2_valid;
      p_first_i   <= s2_first_i;
      p_last_i    <= s2_last_i;
      p_last_all  <= s2_last_all;

      // Stage 4: row accumulator done flags
      row_done     <= p_valid && p_last_i;
      row_last_all <= p_valid && p_last_all;

      // Stage 5: full accumulator done pulse
      mul_done <= row_done && row_last_all;
    end
  end

  // ---- Data FF block (no reset -> Vivado packs AREG/BREG/MREG/PREG into DSP48E2) ----
  always_ff @(posedge aclk) begin : data_regs
    // Stage 0: hold input operands
    if (mul_start) begin
      a_hold <= op_a;
      b_hold <= op_b;
    end

    // Stage 1: DSP input registers (AREG/BREG)
    if (busy) begin
      a_reg <= chunk_a;
      b_reg <= chunk_b;
    end

    // Stage 2: DSP multiply register (MREG), explicit matching operand widths
    if (s1_valid)
      m_reg <= 40'(a_reg) * 40'(b_reg);

    // Stage 3: DSP output register (PREG)
    if (s2_valid)
      prod <= m_reg;

    // Stage 4: Horner row accumulator row = op_a * B[j] (112-bit)
    if (p_valid) begin
      if (p_first_i)
        row_acc <= {72'd0, prod};
      else
        row_acc <= {row_acc[87:0] + {72'd0, prod[39:24]}, prod[23:0]};
    end

    // Stage 5: Horner full accumulator acc = (acc << 16) + row_acc (144-bit)
    if (mul_start)
      acc <= '0;
    else if (row_done)
      acc <= {acc[127:0] + {32'd0, row_acc[111:16]}, row_acc[15:0]};
  end

  assign mul_res = acc;

endmodule
