`timescale 1ns/1ps

// Non-maximum suppression (edge thinning of Canny), 1 stage.
//   window cell = {dir[1:0], L1[10:0]} from sobel_core; outside the frame = 0 (window ZERO_BORDER = 1)
//   kept when  centre > first  and  centre >= second  (first = neighbour earlier in raster order)
//   pixel = {5'b0, L1} if kept, 16'd0 if suppressed
//
//   window[row][col]: row 2 = top, row 0 = bottom, col 2 = right, col 0 = left, centre = [1][1]
//     dir  line          first (>)          second (>=)
//     0    horizontal    left      [1][0]   right        [1][2]
//     1    vertical      top       [2][1]   bottom       [0][1]
//     2    diagonal \    top-left  [2][0]   bottom-right [0][2]
//     3    diagonal /    top-right [2][2]   bottom-left  [0][0]
module nms_core (
    input logic aclk,
    input logic aresetn,

    input logic nms_en,

    input logic [2:0][2:0][12:0] window,
    input logic w_valid,
    input logic w_sof,
    input logic w_eof,

    output logic p_valid,
    output logic [15:0] pixel,          // {5'b0, L1 or 0}
    output logic p_sof,
    output logic p_eof
  );

  logic [10:0] centre;
  logic [1:0]  dir;
  logic [10:0] first, second;
  logic        keep;

  always_ff @(posedge aclk or negedge aresetn) begin : flag_path
    if (!aresetn) begin
      p_valid <= 1'b0;
      p_sof   <= 1'b0;
      p_eof   <= 1'b0;
    end
    else if (nms_en) begin
      p_valid <= w_valid;
      p_sof   <= w_sof;
      p_eof   <= w_eof;
    end
  end

  always_comb begin : compare
    centre = window[1][1][10:0];
    dir    = window[1][1][12:11];

    // only the L1 part of the neighbours is compared
    case (dir)
      2'd0:    begin
        first = window[1][0][10:0];
        second = window[1][2][10:0];
      end   // left,      right
      2'd1:    begin
        first = window[2][1][10:0];
        second = window[0][1][10:0];
      end   // top,       bottom
      2'd2:    begin
        first = window[2][0][10:0];
        second = window[0][2][10:0];
      end   // top-left,  bottom-right
      default: begin
        first = window[2][2][10:0];
        second = window[0][0][10:0];
      end   // top-right, bottom-left
    endcase

    keep = (centre > first) && (centre >= second);
  end

  always_ff @(posedge aclk) begin : output_path
    if (nms_en) begin
      pixel <= {5'b0, (keep ? centre : 11'd0)};
    end
  end

endmodule
