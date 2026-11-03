`timescale 1ns/1ps

module tb_skid_buffer;

  localparam int DATA_BYTES   = 32;
  localparam int ID_W         = 8;
  localparam int DEST_W       = 4;
  localparam int USER_W       = 10;
  localparam int W = 8*DATA_BYTES + 2*DATA_BYTES + 1 + ID_W + DEST_W + USER_W;
  localparam int N_BEATS      = 3;

  logic aclk      = 1'b0;
  logic aresetn   = 1'b0;

  logic                       s_axis_tvalid = 1'b0;
  logic                       s_axis_tready;
  logic [8*DATA_BYTES-1 : 0]  s_axis_tdata;
  logic [DATA_BYTES-1 : 0]    s_axis_tstrb, s_axis_tkeep;
  logic                       s_axis_tlast;
  logic [ID_W - 1 : 0]        s_axis_tid;
  logic [DEST_W - 1 : 0]      s_axis_tdest;
  logic [USER_W - 1 : 0]      s_axis_tuser;

  logic                       m_axis_tvalid;
  logic                       m_axis_tready = 1'b0;
  logic [8*DATA_BYTES-1 : 0]  m_axis_tdata;
  logic [DATA_BYTES-1 : 0]    m_axis_tstrb, m_axis_tkeep;
  logic                       m_axis_tlast;
  logic [ID_W-1 : 0]          m_axis_tid;
  logic [DEST_W-1 : 0]        m_axis_tdest;
  logic [USER_W-1 : 0]        m_axis_tuser;

  logic [W-1 : 0] s_beat = '0;    // input into dut
  logic [W-1 : 0] m_beat;         // output from dut

  assign {s_axis_tuser, s_axis_tdest, s_axis_tid, s_axis_tlast,
          s_axis_tkeep, s_axis_tstrb, s_axis_tdata} = s_beat;

  assign m_beat = {m_axis_tuser, m_axis_tdest, m_axis_tid, m_axis_tlast,
                   m_axis_tkeep, m_axis_tstrb, m_axis_tdata};

  initial begin
    forever
      #5 aclk = ~aclk;
  end

  skid_buffer #(
                .DATA_BYTES (DATA_BYTES),
                .ID_W       (ID_W),
                .DEST_W     (DEST_W),
                .USER_W     (USER_W)
              ) dut (.*);

  logic [W-1 : 0] expected [N_BEATS];
  int errors  = 0;
  int rx      = 0;    // beat that received on m_axis

  // checker
  always @(posedge aclk) begin
    if (aresetn && m_axis_tvalid && m_axis_tready) begin
      if (m_beat !== expected[rx]) begin
        errors++;
        $display("ERROR: beat %0d mismatch at %0d ns", rx, $time);
      end
      rx++;
    end
  end

  function automatic logic [W-1 : 0] random_beat();
    logic [W-1 : 0] v = '0;
    for (int j = 0; j < W; j += 32)
      v = (v << 32) | W'($urandom);
    return v;
  endfunction

  initial begin
    #10000;
    $display("TEST FAILED: timeout");
    $finish;
  end

  // test bench
  initial begin
    repeat (3) @(posedge aclk);
    @(negedge aclk) aresetn = 1'b1;
    repeat (2) @(posedge aclk);
    m_axis_tready <= 1'b1;

    for (int k = 0; k < N_BEATS; k++) begin
      expected[k] = random_beat();
      s_beat <= expected[k];
      s_axis_tvalid <= 1'b1;
      @(posedge aclk);
      while (!s_axis_tready)
        @(posedge aclk);
    end
    s_axis_tvalid <= 1'b0;

    repeat (10) @(posedge aclk);
    if (rx != N_BEATS) begin
      errors++;
      $display ("ERROR: received %0d of %0d beats", rx, N_BEATS);
    end

    if (errors == 0)
      $display("TEST PASSED");
    else
      $display("TEST FAILED: %0d errors", errors);

    #100;
    $finish;
  end

endmodule
