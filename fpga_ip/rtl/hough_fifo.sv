`timescale 1ns/1ps

// Standard 1-cycle-read synchronous coordinate FIFO backed by Block RAM.
//   Interface matches fifo_8_8 style (w_en / r_en / data_in / data_out / full / empty).
//   Stores {y_prime[9:0], x_prime[10:0]} (21-bit) for accepted ROI edge pixels.
//   Memory has no reset so Vivado infers Block RAM (0.5 BRAM18K at DEPTH = 512).
module hough_fifo #(
    parameter  int DEPTH  = 512,
    parameter  int DATA_W = 21,
    localparam int ADDR_W = $clog2(DEPTH),
    localparam int CNT_W  = $clog2(DEPTH + 1)
  ) (
    input  logic              aclk,
    input  logic              aresetn,

    input  logic              w_en,
    input  logic              r_en,
    input  logic [DATA_W-1:0] data_in,
    output logic [DATA_W-1:0] data_out,
    output logic              full,
    output logic              empty
  );

  localparam logic [ADDR_W-1:0] PTR_LAST  = ADDR_W'(DEPTH - 1);
  localparam logic [CNT_W-1:0]  DEPTH_VAL = CNT_W'(DEPTH);

  (* ram_style = "block" *) logic [DATA_W-1:0] mem [0:DEPTH-1];

  logic [ADDR_W-1:0] wr_ptr, rd_ptr;
  logic [CNT_W-1:0]  cnt, next_cnt;
  logic              push_ok, pop_ok;

  assign push_ok  = w_en && !full;
  assign pop_ok   = r_en && !empty;
  assign next_cnt = cnt + CNT_W'(push_ok) - CNT_W'(pop_ok);

  // Simple Dual-Port BRAM (no async reset on mem / data_out)
  always_ff @(posedge aclk) begin : fifo_bram
    if (push_ok)
      mem[wr_ptr] <= data_in;
    if (pop_ok)
      data_out <= mem[rd_ptr];
  end

  // Pointers & registered full / empty flags
  always_ff @(posedge aclk or negedge aresetn) begin : fifo_ctrl
    if (!aresetn) begin
      wr_ptr <= '0;
      rd_ptr <= '0;
      cnt    <= '0;
      full   <= 1'b0;
      empty  <= 1'b1;
    end
    else begin
      if (push_ok)
        wr_ptr <= (wr_ptr == PTR_LAST) ? '0 : (wr_ptr + ADDR_W'(1));
      if (pop_ok)
        rd_ptr <= (rd_ptr == PTR_LAST) ? '0 : (rd_ptr + ADDR_W'(1));

      cnt   <= next_cnt;
      full  <= (next_cnt == DEPTH_VAL);
      empty <= (next_cnt == '0);
    end
  end

endmodule
