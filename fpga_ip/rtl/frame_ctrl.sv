`timescale 1ns/1ps

// Shared by the IPs that work on a 3x3 window (Sobel, NMS): counts x and y, primes, pads and flushes
// a frame, and tells line_buffer and window when to push and where the borders are.
module frame_ctrl #(
    parameter int W      = 1280,    // number of pixels/column
    parameter int DATA_W = 8        // bits of one pixel (Sobel 8, NMS 13)
  )(
    input logic aclk,
    input logic aresetn,

    output logic frame_err,         // error signals to CPU (malformed frame)
    input logic en,                 // enable from system

    // interface with skid_buffer
    input logic frame_valid,
    output logic frame_ready,
    input logic [DATA_W-1:0] frame_data,
    input logic frame_tlast,

    // interface with line_buffer & window
    output logic push,
    output logic [DATA_W-1:0] push_data,

    // for line_buffer
    output logic [$clog2(W)-1 : 0] wr_col,        // write to buffer
    output logic [$clog2(W)-1 : 0] rd_col,        // read from line 1st, prepare for next push

    // for window
    output logic win_valid,     // center can calculate
    output logic win_top,       // center at row y = 0
    output logic win_bot,       // center at row y = H-1
    output logic win_left,      // center at col x = 0
    output logic win_right,     // center at col x = W-1

    output logic win_sof,       // center is start of frame (0,0)
    output logic win_eof        // center is end of frame (W-1, H-1)
  );

  /*===================================/
  /            Preparing               /
  /===================================*/

  localparam int COL_W = (W > 1) ? $clog2(W) : 1;
  localparam logic [COL_W-1:0] X_LAST = W-1;

  typedef enum logic [1:0] {
            PRIMING = 2'b00,
            RUNNING = 2'b01,
            PADDING = 2'b10,
            FLUSHING = 2'b11} stage_t;

  stage_t cur_stage, next_stage;

  logic [COL_W - 1: 0] col_x;
  logic [1:0] row_y;               // count y = 0,1,2 at the first | saturing counter

  logic last_plush;         // remmeber last status

  always_ff @(posedge aclk or negedge aresetn ) begin : stage_update
    if (!aresetn)
      cur_stage <= PRIMING;
    else
      cur_stage <= next_stage;
  end

  always_comb begin : stage_compute

    next_stage  = cur_stage;

    case (cur_stage)

      PRIMING: begin
        if (push) begin

          // tlast in wrong places
          if (frame_tlast) begin
            if (col_x != X_LAST)
              next_stage = PADDING;
            else
              next_stage = FLUSHING;
          end
          // work normally
          else begin
            if (col_x == 0 && row_y == 1)
              next_stage = RUNNING;
          end
        end

      end

      RUNNING: begin
        if (push) begin

          // tlast in wrong places
          if (frame_tlast) begin
            if (col_x != X_LAST)
              next_stage = PADDING;
            else
              next_stage = FLUSHING;
          end
        end
      end

      PADDING: begin
        if (push && (col_x == X_LAST))
          next_stage = FLUSHING;
      end

      FLUSHING: begin
        if (push && (last_plush))
          next_stage = PRIMING;
      end

      default:
        ;
    endcase
  end

  always_comb begin : stage_data

    push        = 1'b1;
    frame_ready = 1'b1;
    push_data   = frame_data;

    case (cur_stage)
      PRIMING: begin
        push        = frame_valid & en;
        frame_ready = push;
      end

      RUNNING: begin
        push        = en & frame_valid;
        frame_ready = push;
      end

      PADDING: begin
        push        = en;
        frame_ready = 1'b0;
      end

      FLUSHING: begin
        push        = en;
        frame_ready = 1'b0;
      end

      default:
        ;
    endcase

  end

  always_ff @(posedge aclk or negedge aresetn ) begin : counter
    if (!aresetn) begin
      col_x   <= '0;
      row_y   <= '0;
      last_plush <= 0;
    end
    else begin
      if (push) begin
        if (col_x == X_LAST) begin
          if (cur_stage == FLUSHING) begin
            col_x <= '0;
            last_plush <= 1'b1;
          end
          else begin
            col_x <= '0;
          end
          if (row_y != 2'd3)
            row_y <= row_y + 1'b1;
        end
        else if (last_plush == 1'b1) begin
          col_x <= '0;
          row_y <= '0;
          last_plush <= 1'b0;
        end
        else
          col_x <= col_x + 1'b1;
      end
    end
  end

  assign wr_col = col_x;
  assign rd_col = (col_x == X_LAST) ? '0: col_x + 1'b1;

  always_comb begin : win_property
    if (push) begin

      if ((col_x >= 1 & row_y >= 1) || (col_x == 0 & row_y >= 2))
        win_valid = 1;
      else
        win_valid = 0;
      // top border
      if (row_y == 2'd1 | (col_x == 0 & row_y == 2'd2) )
        win_top = 1'b1;
      else
        win_top = 1'b0;

      // bot border
      if (cur_stage == FLUSHING & (last_plush | col_x != 0))
        win_bot = 1'b1;
      else
        win_bot = 1'b0;

      // right border
      if (col_x == 0)
        win_right = 1'b1;
      else
        win_right = 1'b0;

      // left border
      if (col_x == 1)
        win_left = 1'b1;
      else
        win_left = 1'b0;

      // SOF & EOF
      if (win_top && win_left)
        win_sof = 1'b1;
      else
        win_sof = 1'b0;

      if (win_bot && win_right)
        win_eof = 1'b1;
      else
        win_eof = 1'b0;

    end
    else begin
      win_valid = 1'b0;
      win_sof   = 1'b0;
      win_eof   = 1'b0;
      win_top   = 1'b0;
      win_bot   = 1'b0;
      win_left  = 1'b0;
      win_right = 1'b0;
    end
  end

  always_ff @(posedge aclk or negedge aresetn) begin : err_flag
    if (!aresetn)
      frame_err <= 1'b0;
    else if (frame_valid && frame_ready && frame_tlast &&
             ((col_x != X_LAST) || (row_y == 2'd0)))
      frame_err <= 1'b1;
  end


endmodule
