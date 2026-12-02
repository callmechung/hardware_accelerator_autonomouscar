`timescale 1ns/1ps

module sobel_window (

    input logic aclk,
    input logic aresetn,

    input logic sobel_en,

    input logic push_en,            // from frame_ctrl
    input logic [7:0] top_line,
    input logic [7:0] mid_line,
    input logic [7:0] push_data,

    input logic win_valid,
    input logic win_sof,
    input logic win_eof,
    input logic win_top,
    input logic win_bot,
    input logic win_left,
    input logic win_right,

    output logic [2:0][2:0][7:0] window,
    output logic w_valid,
    output logic w_sof,
    output logic w_eof
  );

  logic [2:0][7:0] row_2;
  logic [2:0][7:0] row_1;
  logic [2:0][7:0] row_0;

  logic [2:0][2:0][7:0] raw;   // 9 ô thô: bản đã dịch, CHƯA thay (chỉ để push sau đọc)
  logic [2:0][7:0] sh_2;       // bản đã dịch của từng hàng (tổ hợp)
  logic [2:0][7:0] sh_1;
  logic [2:0][7:0] sh_0;

  always_ff @(posedge aclk or negedge aresetn ) begin : flag_async_reset
    if (!aresetn) begin
      w_valid <= 1'b0;
      w_sof   <= 1'b0;
      w_eof   <= 1'b0;
    end
    else if (sobel_en) begin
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

  always_ff @(posedge aclk) begin : output_path
    if (push_en) begin
      raw    <= {sh_2, sh_1, sh_0};      // cất bản chưa thay cho push sau
      window <= {row_2, row_1, row_0};   // bản đã thay cho khối tính
    end
  end

endmodule
