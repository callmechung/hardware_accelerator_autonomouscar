`timescale 1ns/1ps

module gray_core #(
    // Standard BT.709 default (HD video)
    // BT.601: 19595 / 38470 / 7471
    parameter int unsigned COEF_R = 13933, // red coefficient
    parameter int unsigned COEF_G = 46871, // green coefficient
    parameter int unsigned COEF_B = 4732   // blue coefficient
  ) (
    input logic aclk,
    input logic aresetn,

    /* upstream interface */
    input logic rgb_valid,          // upstream TVALID
    output logic rgb_ready,         // upstream TREADY
    input logic [31:0] rgb_pixel,   // upstream pixel - raw image
    input logic rgb_tuser,          // upstream TUSER
    input logic rgb_tlast,          // upstream TLAST

    /* downstream interface*/
    output logic gray_valid,        // downstream TVALID
    input logic gray_ready,         // downstream TREADY
    output logic [7:0] gray_pixel,  // downstream pixel - gray
    output logic gray_tuser,        // downstream TUSER
    output logic gray_tlast         // downstream TLAST
  );

  // check correctness of param
  localparam int unsigned ROUND = 32768;
  localparam int unsigned SUM = COEF_R + COEF_B + COEF_G;     // 2^16

  if (SUM != 65536) begin : g_check
    $error("gray_code: COEF_R + COEF_G + COEF_B = %0d, must be 65536", SUM);
  end

  logic [3:0] valid_bit;

  logic en;
  assign en = !valid_bit[3] | gray_ready;

  assign rgb_ready = en; // take next pixel it is working

  /*stage 1: assign color*/
  typedef struct packed {
            logic tuser;
            logic tlast;
            logic [7:0] red;
            logic [7:0] green;
            logic [7:0] blue;
          } stage1_t;

  stage1_t s1;

  always_ff @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
      valid_bit <= '0;
    end
    else if (en) begin
      valid_bit[0] <= rgb_valid;
      valid_bit[1] <= valid_bit[0];
      valid_bit[2] <= valid_bit[1];
      valid_bit[3] <= valid_bit[2];
    end
  end

  always_ff @(posedge aclk) begin : S1
    if (en) begin
      s1.tuser <= rgb_tuser;
      s1.tlast <= rgb_tlast;

      s1.red      <= rgb_pixel[23:16];
      s1.blue     <= rgb_pixel[15:8];
      s1.green    <= rgb_pixel[7:0];
    end
  end

  /*stage 2: multiply*/
  typedef struct packed {
            logic tuser;
            logic tlast;
            logic [23:0] red;
            logic [23:0] green;
            logic [23:0] blue;
          } stage2_t;

  stage2_t s2;

  always_ff @(posedge aclk) begin
    if (en) begin
      s2.tuser  <= s1.tuser;
      s2.tlast  <= s1.tlast;

      s2.red    <= 24'(s1.red * COEF_R);
      s2.green  <= 24'(s1.green * COEF_G);
      s2.blue   <= 24'(s1.blue * COEF_B);
    end
  end

  /*stage 3: sum R + B*/
  typedef struct packed {
            logic tuser;
            logic tlast;
            logic [23:0]green;
            logic [23:0] sum;
          } stage3_t;

  stage3_t s3;

  always_ff @(posedge aclk) begin
    if (en) begin
      s3.tuser  <= s2.tuser;
      s3.tlast  <= s2.tlast;
      s3.green  <= 24'(s2.green);
      s3.sum    <= s2.red + s2.blue;
    end
  end

  /*stage 4: shift right*/
  logic [23:0] sum_all;
  assign sum_all    = 24'(s3.sum + s3.green + ROUND);
  assign gray_valid = valid_bit[3];

  always_ff @(posedge aclk) begin
    if (en) begin
      gray_tuser <= s3.tuser;
      gray_tlast <= s3.tlast;
      gray_pixel <= sum_all[23:16];
    end
  end



endmodule