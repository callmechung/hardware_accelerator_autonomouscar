`timescale 1ns/1ps

// Shared by the IPs that work on a 3x3 window: builds the window of the centre pixel and fills the
// cells that fall outside the frame.
//   ZERO_BORDER = 0: reflect-101 (Sobel), cell outside = its mirror inside (x = -1 -> x = 1)
//   ZERO_BORDER = 1: cell outside = 0 (NMS)
module window #(
    parameter int DATA_W      = 8,      // bits of one pixel (Sobel 8, NMS 13)
    parameter bit ZERO_BORDER = 1'b0    // 0: reflect-101, 1: zero
  )(

    input logic aclk,
    input logic aresetn,

    input logic en,

    input logic push_en,            // from frame_ctrl
    input logic [DATA_W-1:0] top_line,
    input logic [DATA_W-1:0] mid_line,
    input logic [DATA_W-1:0] push_data,

    input logic win_valid,
    input logic win_sof,
    input logic win_eof,
    input logic win_top,
    input logic win_bot,
    input logic win_left,
    input logic win_right,

    output logic [2:0][2:0][DATA_W-1:0] window,
    output logic w_valid,
    output logic w_sof,
    output logic w_eof
  );

  logic [2:0][DATA_W-1:0] row_2;
  logic [2:0][DATA_W-1:0] row_1;
  logic [2:0][DATA_W-1:0] row_0;

  logic [2:0][2:0][DATA_W-1:0] raw;   // 9 ô thô: bản đã dịch, CHƯA thay (chỉ để push sau đọc)
  logic [2:0][DATA_W-1:0] sh_2;       // bản đã dịch của từng hàng (tổ hợp)
  logic [2:0][DATA_W-1:0] sh_1;
  logic [2:0][DATA_W-1:0] sh_0;

  always_ff @(posedge aclk or negedge aresetn ) begin : flag_async_reset
    if (!aresetn) begin
      w_valid <= 1'b0;
      w_sof   <= 1'b0;
      w_eof   <= 1'b0;
    end
    else if (en) begin
      w_valid <= win_valid;
      w_eof   <= win_eof;
      w_sof   <= win_sof;
    end
  end


  always_comb begin : data_path

    // 1) dịch: 2 cột cũ lấy từ raw (chưa bao giờ bị thay)
    sh_2 = {top_line,  raw[2][2:1]};
    sh_1 = {mid_line,  raw[1][2:1]};
    sh_0 = {push_data, raw[0][2:1]};

    // 2) bắt đầu từ bản đã dịch, rồi thay ở biên
    row_2 = sh_2;
    row_1 = sh_1;
    row_0 = sh_0;

    if (ZERO_BORDER) begin              // parameter: synthesis keeps only one of the two branches

      if (win_top)
        row_2 = '0;

      if (win_bot)
        row_0 = '0;

      if (win_left) begin
        row_2[0] = '0;
        row_1[0] = '0;
        row_0[0] = '0;
      end

      if (win_right) begin
        row_2[2] = '0;
        row_1[2] = '0;
        row_0[2] = '0;
      end

    end
    else begin

      if (win_top)
        row_2 = row_0;

      if (win_bot)
        row_0 = row_2;

      if (win_left) begin
        row_2[0] = row_2[2];
        row_1[0] = row_1[2];
        row_0[0] = row_0[2];
      end

      if (win_right) begin
        row_2[2] = row_2[0];
        row_1[2] = row_1[0];
        row_0[2] = row_0[0];
      end

    end

  end

  always_ff @(posedge aclk) begin : output_path
    if (push_en) begin
      raw    <= {sh_2, sh_1, sh_0};      // cất bản chưa thay cho push sau
      window <= {row_2, row_1, row_0};   // bản đã thay cho khối tính
    end
  end

endmodule
