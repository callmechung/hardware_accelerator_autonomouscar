`timescale 1ns/1ps

module sobel_core(

    input logic aclk,
    input logic aresetn,

    input logic sobel_en,

    input logic [2:0][2:0][7:0] window,
    input logic w_valid,
    input logic w_sof,
    input logic w_eof,

    output logic p_valid,
    output logic [15:0] pixel,
    output logic p_sof,
    output logic p_eof
  );

  /*            -1 |   0    | 1
  kernel Gx     -2 |   0    | 2     
                -1 |   0    | 1
  */

  /*            -1 |   -2   | -1
  kernel Gy      0 |    0   |  0
                 1 |    2   |  1
  */
  /*        [2][2] | [2][1] | [2][0]
  window    [1][2] | [1][1] | [1][0]
            [0][2] | [0][1] | [0][0]
  */

  // postive
  logic signed [10:0] x20, x10, x00;
  logic signed [10:0] y02, y01, y00;
  // negative
  logic signed [10:0] x22, x12, x02;
  logic signed [10:0] y22, y21, y20;
  logic signed [10:0] gx, gy;
  logic unsigned [10:0] abs_gx, abs_gy;

  logic win_valid, win_eof, win_sof;

  always_ff @(posedge aclk or negedge aresetn) begin : flag_path
    if (!aresetn) begin
      p_valid <= 1'b0;
      p_sof   <= 1'b0;
      p_eof   <= 1'b0;

      win_valid <= 1'b0;
      win_sof   <= 1'b0;
      win_eof   <= 1'b0;
    end
    else if (sobel_en) begin
      p_valid <= win_valid;
      p_sof   <= win_sof;        // may go into tuser of skid
      p_eof   <= win_eof;        // may go into tlast of skid

      win_valid <= w_valid;
      win_sof   <= w_sof;
      win_eof   <= w_eof;
    end
  end

  always_comb begin : data_prepare
    /* Gx */
    x22 = signed'(~ {3'b0, window[2][2]}       + 11'd1); // * (-1)
    x12 = signed'(~ {2'b0, window[1][2], 1'b0} + 11'd1); // * (-2)
    x02 = signed'(~ {3'b0, window[0][2]}       + 11'd1); // * (-10

    x20 = signed'({3'b0, window[2][0]});
    x10 = signed'({2'b0, window[1][0], 1'b0});
    x00 = signed'({3'b0, window[0][0]});

    abs_gx = (gx[10]) ? {1'b0, ~{gx[9:0]} + 1'b1} : {1'b0, gx[9:0]};

    /* Gy */
    y22 = signed'(~{3'b0, window[2][2]}       + 11'd1); // * (-1)
    y21 = signed'(~{2'b0, window[2][1], 1'b0} + 11'd1); // * (-2)
    y20 = signed'(~{3'b0, window[2][0]}       + 11'd1); // * (-1)

    y02 = signed'({3'b0, window[0][2]});
    y01 = signed'({2'b0, window[0][1], 1'b0});
    y00 = signed'({3'b0, window[0][0]});

    abs_gy = (gy[10]) ? {1'b0, ~{gy[9:0]} + 1'b1} : {1'b0, gy[9:0]};

  end

  always_ff @(posedge aclk) begin : stage1_add
    if (sobel_en) begin
      gx <= x22 + x12 + x02 + x20 + x10 + x00;
      gy <= y22 + y21 + y20 + y02 + y01 + y00;
    end
  end

  always_ff @(posedge aclk ) begin : stage2_abs_add
    if (sobel_en) begin
      pixel <= {5'b0, abs_gx + abs_gy};
    end
  end

endmodule
