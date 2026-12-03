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


  /*       left     centre    right
  top      [2][0] | [2][1] | [2][2]      row [2] = oldest line  = top
  middle   [1][0] | [1][1] | [1][2]
  bottom   [0][0] | [0][1] | [0][2]      row [0] = line pushed = bottom
  */

  // postive
  logic signed [10:0] x20, x10, x00;
  logic signed [10:0] y02, y01, y00;
  // negative
  logic signed [10:0] x22, x12, x02;
  logic signed [10:0] y22, y21, y20;

  logic signed [10:0] gx, gy;
  logic unsigned [10:0] abs_gx, abs_gy;

  // dir
  logic [10:0] gx_s2, gx_s3, gx_s5, gx_s7;
  logic [10:0] gy_s2, gy_s3, gy_s5, gy_s7;
  logic [10:0] tangx, tangy;            // ~ |gx| * tan22.5, |gy| * tan22.5   (<= 420)
  logic        vert, horz, sx;
  logic [1:0]  dir;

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
    x02 = signed'(~ {3'b0, window[0][2]}       + 11'd1); // * (-10)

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

  always_comb begin : dir_prepare
    gx_s2 = abs_gx >> 2;
    gx_s3 = abs_gx >> 3;
    gx_s5 = abs_gx >> 5;
    gx_s7 = abs_gx >> 7;
    tangx = gx_s2 + gx_s3 + gx_s5 + gx_s7;

    gy_s2 = abs_gy >> 2;
    gy_s3 = abs_gy >> 3;
    gy_s5 = abs_gy >> 5;
    gy_s7 = abs_gy >> 7;
    tangy = gy_s2 + gy_s3 + gy_s5 + gy_s7;

    vert = (abs_gy <= tangx);         // |gy| <= |gx| * tan22.5 : edge vertical
    horz = (abs_gx <= tangy);         // |gx| <= |gy| * tan22.5 : edge horizontal
    sx   = gx[10] ^ gy[10];           // 1 = signs differ here = same sign in cv2 (gx = -Gx)
    
    if (vert)
      dir = 2'd0;                     // left - right
    else if (horz)
      dir = 2'd1;                     // top - bot
    else if (sx)
      dir = 2'd2;                     // top-left - bot_right
    else
      dir = 2'd3;                     // top_right - bot_left
  end

  always_ff @(posedge aclk) begin : stage1_add
    if (sobel_en) begin
      gx <= x22 + x12 + x02 + x20 + x10 + x00;
      gy <= y22 + y21 + y20 + y02 + y01 + y00;
    end
  end

  always_ff @(posedge aclk ) begin : stage2_abs_add
    if (sobel_en) begin
      pixel <= {3'b0, dir, abs_gx + abs_gy};
    end
  end


endmodule
