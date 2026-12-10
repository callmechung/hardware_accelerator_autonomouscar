`timescale 1ns/1ps

module thr_histogram #(
    parameter  int N_BINS  = 766,                              // L1 is even
    parameter  int MAX_PIX = 921600,
    localparam int BIN_W   = $clog2(N_BINS),                   // 10-bit
    localparam int CNT_W   = $clog2(MAX_PIX + 1),              // 20-bit
    localparam int SUM_W   = $clog2(MAX_PIX * (N_BINS-1) + 1)  // 30-bit
  ) (
    input logic aclk,
    input logic aresetn,

    /* Receive from Sobel - s_axis*/
    input logic               pix_valid,      // s_axis_tvalid & s_axis_tready
    input logic [BIN_W-1:0]   pix_bin,        // s_axis_tdata[10:1] (L1 >> 1)
    input logic               pix_eof,        // s_axis_tlast
    output logic              hist_ready,     // 1 = can take a beat

    /* Send to Otsu */
    output logic              scan_start,
    output logic [CNT_W-1:0]  total_n,      // if good frame, then total_n = MAX_PIX
    output logic [SUM_W-1:0]  total_s,      // total sum of all pixel

    output logic              bin_valid,    // = 1 when SCAN
    output logic [BIN_W-1:0]  bin_idx,      // addr: 0->765
    output logic [CNT_W-1:0]  bin_cnt,      // value of bin -> h[bin_idx]
    output logic              bin_last,     // = 1 <=> bin_idx = 765
    input logic               scan_ready
  );

  typedef enum logic [1:0] {
            INIT  = 2'b00,      // after reset: write 0 to every bin (N_BINS cycles), no beat taken
            COUNT = 2'b01,      // receive beat and write into BRAM
            DRAIN = 2'b10,      // last write with BRAM d = 1
            SCAN  = 2'b11       // SCAN from OTSU
          } stage_t;

  stage_t cur_stage, next_stage;

  localparam logic [BIN_W-1:0] BIN_LAST = BIN_W'(N_BINS - 1);   // 765

  // tell vivado to use BRAM36 with Depth*Width = 766 bin * 20 bit
  (* ram_style = "block" *) logic [CNT_W-1:0] histogram [N_BINS-1:0];

  // BRAM ports
  logic             write_enable, read_enable;
  logic [BIN_W-1:0] wr_addr, rd_addr;           // address from bin
  logic [CNT_W-1:0] wr_data, rd_data;

  // Stage 1 (write-back) & 1-cycle forwarding registers
  logic             last_valid;
  logic [BIN_W-1:0] last_addr;
  logic             fwd_valid;
  logic [CNT_W-1:0] fwd_data;

  logic             hit_wr;                     // 1 when new read hits current write
  logic [CNT_W-1:0] cur_cnt;                    // true count before +1 (after fwd mux)

  logic [BIN_W-1:0] addr_cnt;

  assign hist_ready = (cur_stage == COUNT);

  logic scan_en;
  logic scan_fire;


  assign scan_en    = !bin_valid || scan_ready;
  assign scan_fire  = (cur_stage == SCAN) && !bin_last && scan_en;

  /* ----- Otsu output -----*/
  assign bin_cnt    = rd_data;
  assign scan_start = (cur_stage == DRAIN);
  always_ff @(posedge aclk or negedge aresetn ) begin : scan_output
    if (!aresetn) begin
      bin_valid <= 1'b0;
      bin_idx   <= '0;
      bin_last  <= 1'b0;
    end
    else if (cur_stage == SCAN) begin
      if (scan_en) begin
        bin_valid <= scan_fire;
        if (scan_fire) begin
          bin_idx <= addr_cnt;
          bin_last <= (addr_cnt == BIN_LAST);
        end
        else
          bin_last <= 1'b0;
      end
    end
    else begin
      bin_valid <= 1'b0;
      bin_last <= 1'b0;
    end
  end


  /* ----- FSM ---- */
  always_ff @(posedge aclk or negedge aresetn) begin : stage_update
    if (!aresetn)
      cur_stage <= INIT;
    else
      cur_stage <= next_stage;
  end

  always_comb begin : stage_compute
    next_stage = cur_stage;

    case (cur_stage)
      INIT:
        if (addr_cnt == BIN_LAST)
          next_stage = COUNT;
      COUNT:
        if (pix_valid && pix_eof)
          next_stage = DRAIN;
      DRAIN:
        next_stage = SCAN;
      SCAN:
        if (bin_last &&  bin_valid && scan_ready)
          next_stage = COUNT;
      default:
        next_stage = INIT;                // unknown code -> reset state
    endcase
  end

  /* ----- address counter ----- */
  always_ff @(posedge aclk or negedge aresetn) begin : addr_counter
    if (!aresetn)
      addr_cnt <= '0;
    else if (cur_stage == INIT || scan_fire) begin
      if (addr_cnt == BIN_LAST)
        addr_cnt <= '0;                   // back to 0, ready for SCAN
      else
        addr_cnt <= addr_cnt + BIN_W'(1);
    end
  end

  /* ----- BRAM (Simple Dual-Port, READ_FIRST, no async reset) ----- */
  always_ff @(posedge aclk) begin : bram
    if (write_enable)
      histogram[wr_addr] <= wr_data;
    if (read_enable)
      rd_data <= histogram[rd_addr];
  end

  /* ----- BRAM ports control ----*/
  always_comb begin : bram_port_ctrl
    // write port defaults
    write_enable = 1'b0;
    wr_addr      = '0;
    wr_data      = '0;
    // read port defaults
    read_enable  = 1'b0;
    rd_addr      = '0;

    // forwarding mux & hazard check
    cur_cnt = fwd_valid ? fwd_data : rd_data;
    hit_wr  = (cur_stage == COUNT) && pix_valid && last_valid && (pix_bin == last_addr);

    case (cur_stage)
      INIT: begin
        write_enable = 1'b1;
        wr_addr      = addr_cnt;
        wr_data      = '0;
      end

      COUNT: begin
        // Stage 0 (read port): skip BRAM read on collision; fwd_data will supply the value
        read_enable  = pix_valid && !hit_wr;
        rd_addr      = pix_bin;

        // Stage 1 (write port): write back previous cycle's pixel
        write_enable = last_valid;
        wr_addr      = last_addr;
        wr_data      = cur_cnt + CNT_W'(1);
      end

      DRAIN: begin
        // Write back the final pixel of the frame
        write_enable = last_valid;
        wr_addr      = last_addr;
        wr_data      = cur_cnt + CNT_W'(1);
      end

      SCAN: begin
        read_enable   = scan_fire;
        rd_addr       = addr_cnt;
        write_enable  = scan_fire;
        wr_addr       = addr_cnt;
        wr_data       = '0;
      end

      default:
        ;
    endcase
  end

  /* ----- Stage 1 & forwarding registers ----- */
  always_ff @(posedge aclk or negedge aresetn) begin : forwarding_pipeline
    if (!aresetn) begin
      last_valid <= 1'b0;
      last_addr  <= '0;
      fwd_valid  <= 1'b0;
      fwd_data   <= '0;
      total_n    <= '0;
      total_s    <= '0;
    end
    else begin
      case (cur_stage)
        COUNT: begin
          last_valid <= pix_valid;
          if (pix_valid) begin
            last_addr <= pix_bin;
            total_n   <= total_n + CNT_W'(1);
            total_s   <= total_s + SUM_W'(pix_bin);
          end

          fwd_valid  <= hit_wr;
          if (hit_wr)
            fwd_data <= wr_data;
        end

        DRAIN: begin
          last_valid <= 1'b0;
          fwd_valid  <= 1'b0;
        end

        default: begin
          last_valid <= 1'b0;
          fwd_valid  <= 1'b0;
          if (bin_valid && bin_last && scan_ready) begin
            total_n <= '0;
            total_s <= '0;
          end
        end
      endcase
    end
  end

endmodule
