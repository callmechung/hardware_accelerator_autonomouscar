`timescale 1ns/1ps

// Shared by the IPs that work on a 3x3 window (Sobel, NMS): keeps the 2 rows above the row being pushed.
module line_buffer # (
    parameter int W      = 1280,
    parameter int DATA_W = 8        // bits of one pixel (Sobel 8, NMS 13)
  )(

    input logic aclk,

    input logic push_en,
    input logic [DATA_W-1:0] data_in,
    input logic [$clog2(W)-1:0] wr_col,
    input logic [$clog2(W)-1:0] rd_col,

    output logic [DATA_W-1:0] mid,
    output logic [DATA_W-1:0] top
  );

  // Tell vivado to use BRAM that has W index, 1 entry = 2 pixels {top, mid} = 2*DATA_W bit
  (* ram_style = "block" *) logic [2*DATA_W-1:0] line_buffer [W-1 : 0];

  always_ff @(posedge aclk) begin : push
    if (push_en) begin

      // READ at x+1
      {top, mid} <= line_buffer[rd_col];

      // WRITE at x
      line_buffer[wr_col] <= {mid, data_in};
    end
  end

endmodule
