`timescale 1ns/1ps
// ============================================================================
// tb_gray_converter: testbench of the IP gray_converter (skid -> gray_core -> skid)
//
// Same tests as tb_gray_core, changed for the IP:
//   - latency 6 (core: 4)        - the IP holds 8 beats when stalled (core: 4)
//   - in reset the IP drives s_axis_tready = 0 and every m_axis output = 0 (core: rgb_ready = 1)
//   - NEW: assertions A1..A5, checked by the simulator at every clock edge, in every test
//
// Names in this testbench: rgb_*  = s_axis side (into the IP)
//                          gray_* = m_axis side (out of the IP)
//
// Tests                                                   
//   4a  values in reset                                   
//   1   corner pixels, one by one and in a stream         
//   2   M pixels back to back: latency 6, 1 pixel/cycle   
//   3   full stall: 8 beats held, then drained in order   
//   4b  reset in mid-stream, no ghost beat, restart       
//   5   random valid/ready, N pixels vs golden (files)    
//   A1..A5 (all tests)                                    
// ============================================================================
module tb_gray_converter;

  // ---- coefficient standard (CHANGE HERE) ----
  // BT.709 = project standard (HD), decided 2026-11-17. BT.601 kept for reference.
  // Test 5 reads coef.txt written by the golden and stops with FAIL if the two sets differ.
  localparam bit          BT709  = 1'b1;                    // 1: BT.709, 0: BT.601
  localparam int unsigned COEF_R = BT709 ? 13933 : 19595;
  localparam int unsigned COEF_G = BT709 ? 46871 : 38470;
  localparam int unsigned COEF_B = BT709 ?  4732 :  7471;

  // ---- settings of the testbench (CHANGE HERE) ----
  localparam int CLK_PERIOD = 10;        // ns, clock period of the simulation (not the 4 ns target)
  localparam int LAT_EXPECT = 6;         // cycles, IP latency: skid 1 + core 4 + skid 1
  localparam int CAP_EXPECT = 8;         // beats the IP holds when m_axis_tready = 0: skid 2 + core 4 + skid 2
  localparam int M          = 32;        // Test 2: pixels sent back to back
  localparam int N3         = 9;         // Test 3: pixels sent (one more than CAP_EXPECT, so one must wait)
  localparam int STALL      = 8;         // Test 3: cycles of the stall
  localparam int MAX_BEATS  = M + 64;    // size of the monitor time arrays (tests 1 to 4b use about 60 beats)
  localparam longint TIMEOUT_NS = 5_000_000;  // whole simulation; a stuck test ends here with TEST FAILED

  logic aclk;
  logic aresetn;

  /* s_axis side: into the IP */
  logic        rgb_valid;
  logic        rgb_ready;
  logic [31:0] rgb_pixel;
  logic        rgb_tuser;
  logic        rgb_tlast;

  /* m_axis side: out of the IP */
  logic        gray_valid;
  logic        gray_ready;
  logic [7:0]  gray_pixel;
  logic        gray_tuser;
  logic        gray_tlast;

  gray_converter #(
              .COEF_R (COEF_R),
              .COEF_G (COEF_G),
              .COEF_B (COEF_B)
            ) dut (
              .aclk          (aclk),
              .aresetn       (aresetn),

              .s_axis_tvalid (rgb_valid),
              .s_axis_tready (rgb_ready),
              .s_axis_tdata  (rgb_pixel),
              .s_axis_tuser  (rgb_tuser),
              .s_axis_tlast  (rgb_tlast),

              .m_axis_tvalid (gray_valid),
              .m_axis_tready (gray_ready),
              .m_axis_tdata  (gray_pixel),
              .m_axis_tuser  (gray_tuser),
              .m_axis_tlast  (gray_tlast)
            );

  // initialize clock with period = CLK_PERIOD
  initial begin
    aclk = '0;
    forever
      #(CLK_PERIOD/2) aclk = ~aclk;
  end

  // input pixel {8'd0, R, B, G}
  localparam logic [31:0] BLACK_PIXEL   = {8'd0, 8'd0,   8'd0,   8'd0};     // (0, 0, 0)
  localparam logic [31:0] WHITE_PIXEL   = {8'd0, 8'd255, 8'd255, 8'd255};   // (255, 255, 255)
  localparam logic [31:0] RED_PIXEL     = {8'd0, 8'd255, 8'd0,   8'd0};     // (255, 0, 0)
  localparam logic [31:0] GREEN_PIXEL   = {8'd0, 8'd0,   8'd0,   8'd255};   // (0, 255, 0)
  localparam logic [31:0] BLUE_PIXEL    = {8'd0, 8'd0,   8'd255, 8'd0};     // (0, 0, 255)
  localparam logic [31:0] YELLOW_PIXEL  = {8'd0, 8'd255, 8'd0,   8'd255};   // (255, 255, 0)
  localparam logic [31:0] MAGENTA_PIXEL = {8'd0, 8'd255, 8'd255, 8'd0};     // (255, 0, 255)
  localparam logic [31:0] CYAN_PIXEL    = {8'd0, 8'd0,   8'd255, 8'd255};   // (0, 255, 255)

  // expected pixel (Y of each corner, for the chosen standard)
  //                                       BT.709  BT.601
  localparam logic [7:0] BLACK_GRAY     = BT709 ? 8'd0   : 8'd0;
  localparam logic [7:0] WHITE_GRAY     = BT709 ? 8'd255 : 8'd255;
  localparam logic [7:0] RED_GRAY       = BT709 ? 8'd54  : 8'd76;
  localparam logic [7:0] GREEN_GRAY     = BT709 ? 8'd182 : 8'd150;
  localparam logic [7:0] BLUE_GRAY      = BT709 ? 8'd18  : 8'd29;
  localparam logic [7:0] YELLOW_GRAY    = BT709 ? 8'd237 : 8'd226;
  localparam logic [7:0] MAGENTA_GRAY   = BT709 ? 8'd73  : 8'd105;
  localparam logic [7:0] CYAN_GRAY      = BT709 ? 8'd201 : 8'd179;

  int errors  = 0;
  int success = 0;

  // ---- counters and records of the monitor ----
  int cnt_in    = 0;                 // input handshakes so far
  int cnt_out   = 0;                 // output handshakes so far
  int stall_cnt = 0;                 // cycles with rgb_valid = 1 but rgb_ready = 0
  int dropped   = 0;                 // beats removed on purpose by a reset
  int lat       = 0;                 // latency of the beat just seen, in cycles
  int lat_min   = 1000;
  int lat_max   = 0;
  bit lat_flag  = 1'b1;              // 1: check latency = LAT_EXPECT on every beat (tests that stall set it to 0)
  int in_time  [MAX_BEATS];          // time (ns) of every input handshake
  int out_time [MAX_BEATS];          // time (ns) of every output handshake

  // values at the start of a test, to count only the beats of that test
  int base_in    = 0;
  int base_out   = 0;
  int base_stall = 0;
  int bad_in     = 0;
  int bad_out    = 0;

  // ---- scoreboard: expected answer of every output beat (Test 3 fills it by hand, Test 5 from a file) ----
  localparam int N5_MAX  = 4096;      // most beats the scoreboard can hold
  logic [11:0] exp_mem [N5_MAX];      // {0, 0, TLAST, TUSER, Y[7:0]}, same format as expected.hex
  bit sb_on  = 1'b0;                  // 1: the monitor compares every output beat with exp_mem
  int sb_bad = 0;                     // output beats that differ from exp_mem (written by the monitor)
  int fout   = 0;                     // handle of out.hex (0 = do not write the file)

  // ---- Test 3 ----
  int t3_i = 0;                       // index of the pixel the source offers

  // ---- Test 5: random valid/ready, pixels and expected results from the golden (files) ----
  // Files written by:  python golden/gray_core_golden.py gen --dir build/gray_converter --n 2000 --pv 0.5 --pr 0.5
  localparam int CYC_MAX = 65536;     // lines in valid.txt and ready.txt (golden default --cycles)
  string data_dir = "D:/autocar/build/gray_converter/";  // folder of the files (change here, or +DATA_DIR=...)
  int    n5       = 2000;             // number of pixels, must equal --n of the gen command (or +N_BEATS=...)

  logic [31:0] pix_mem   [N5_MAX];    // pix.hex   : {pad, R, B, G} of every pixel
  logic [3:0]  side_mem  [N5_MAX];    // side.hex  : bit0 = TUSER, bit1 = TLAST of every pixel
  logic        valid_mem [CYC_MAX];   // valid.txt : 1 = the source MAY start a new pixel this cycle
  logic        ready_mem [CYC_MAX];   // ready.txt : m_axis_tready of every cycle

  int t5_k   = 0;                     // index of the pixel the source offers / will offer next
  int t5_cyc = 0;                     // cycle number inside Test 5 (row of valid.txt / ready.txt)
  int fd     = 0;
  int f_r    = 0;                     // coefficients read from coef.txt
  int f_g    = 0;
  int f_b    = 0;

  // ============================
  // =======    TASKS     =======
  // ============================

  // send one pixel, wait for its result at the output (LAT_EXPECT cycles), check Y, TUSER, TLAST
  task automatic send_rgb_pixel (
      input logic [31:0] rgb_pix,
      input logic [7:0]  exp_gray,
      input logic tuser = 1'b0,
      input logic tlast = 1'b0
    );
    @(posedge aclk);
    rgb_valid <= 1'b1;
    rgb_tuser <= tuser;
    rgb_tlast <= tlast;
    rgb_pixel <= rgb_pix;

    // wait for handshake
    do begin
         @(posedge aclk);
       end
       while (!rgb_ready)
         ;

    // clear handshake
    rgb_valid <= 1'b0;
    rgb_tuser <= 1'b0;
    rgb_tlast <= 1'b0;
    rgb_pixel <= 32'hDEAF_BEEF;

    // result is offered at the output LAT_EXPECT - 1 edges after the input handshake
    repeat (LAT_EXPECT - 1) @(posedge aclk);

    #1 gray_check (gray_pixel, exp_gray, gray_valid);
    if (gray_tuser !== tuser || gray_tlast !== tlast) begin
      $display("[FAIL] TUSER/TLAST: got %b/%b, expected %b/%b at time = %0t", gray_tuser, gray_tlast, tuser, tlast, $time);
      errors++;
    end
  endtask

  function automatic void gray_check (
      input logic [7:0] actual,
      input logic [7:0] expected,
      input logic valid
    );
    if (actual === expected && valid === 1'b1) begin
      $display ("[PASS] Actual: %0d | Expected: %0d at time = %0t", actual, expected, $time);
      success++;
    end
    else begin
      $display ("[FAIL] Actual: %0d | Expected: %0d | valid = %b at time = %0t", actual, expected, valid, $time);
      errors++;
    end
  endfunction

  // a different pixel for every i: {pad, R, B, G}
  function automatic logic [31:0] make_pixel (input int i);
    return {8'(i * 11), 8'(i * 3), 8'(i * 5), 8'(i * 7)};
  endfunction

  // Test 3 pixels and their gray values
  function automatic logic [31:0] t3_pix (input int i);
    case (i)
      0: return RED_PIXEL;     1: return GREEN_PIXEL;   2: return BLUE_PIXEL;
      3: return YELLOW_PIXEL;  4: return MAGENTA_PIXEL; 5: return CYAN_PIXEL;
      6: return WHITE_PIXEL;   7: return BLACK_PIXEL;   default: return GREEN_PIXEL;
    endcase
  endfunction

  function automatic logic [7:0] t3_y (input int i);
    case (i)
      0: return RED_GRAY;      1: return GREEN_GRAY;    2: return BLUE_GRAY;
      3: return YELLOW_GRAY;   4: return MAGENTA_GRAY;  5: return CYAN_GRAY;
      6: return WHITE_GRAY;    7: return BLACK_GRAY;    default: return GREEN_GRAY;
    endcase
  endfunction

  // ============================
  // =======    MONITOR   =======
  // ============================
  // Runs at every rising edge and reads the values BEFORE the edge, which are the
  // values the DUT samples. So "valid && ready" here is exactly a handshake.
  // It checks every beat of every test.

  always @(posedge aclk) begin

    // reset removes every beat inside the IP: forget them so in/out pair up again
    if (!aresetn) begin
      dropped = dropped + (cnt_in - cnt_out);
      cnt_out = cnt_in;
    end

    // source has a pixel but the IP is not ready: the source is stalled
    if (rgb_valid && !rgb_ready) begin
      stall_cnt++;
    end

    // input handshake
    if (rgb_valid && rgb_ready) begin
      if (cnt_in < MAX_BEATS) in_time[cnt_in] = int'($time);
      cnt_in++;
    end

    // output handshake
    if (gray_valid && gray_ready) begin
      if (cnt_out < MAX_BEATS) out_time[cnt_out] = int'($time);
      if (cnt_out >= cnt_in) begin
        $display("[FAIL] output beat %0d has no input beat, at time = %0d ns", cnt_out + 1, $time);
        errors++;
      end
      else if (lat_flag && cnt_out < MAX_BEATS) begin
        lat = (int'($time) - in_time[cnt_out]) / CLK_PERIOD;
        if (lat < lat_min) lat_min = lat;
        if (lat > lat_max) lat_max = lat;
        if (lat != LAT_EXPECT) begin
          $display("[FAIL] beat %0d: latency = %0d cycles, expected %0d", cnt_out + 1, lat, LAT_EXPECT);
          errors++;
        end
      end

      // scoreboard: compare the beat with the expected answer (Test 3, Test 5)
      if (sb_on) begin
        if (fout != 0)
          $fwrite(fout, "%01h%02h\n", {2'b00, gray_tlast, gray_tuser}, gray_pixel);
        if ({2'b00, gray_tlast, gray_tuser, gray_pixel} !== exp_mem[cnt_out - base_out]) begin
          if (sb_bad < 10)
            $display("[FAIL] output beat %0d of the test: DUT %01h%02h, expected %03h",
                     cnt_out - base_out, {2'b00, gray_tlast, gray_tuser}, gray_pixel, exp_mem[cnt_out - base_out]);
          sb_bad++;
        end
      end
      cnt_out++;
    end
  end

  // ============================
  // =======  ASSERTIONS  =======
  // ============================
  // An assertion is a rule written once; the simulator checks it by itself at EVERY clock
  // edge, in every test, and reports the time of the first edge where it is broken.
  //
  //   assert property ( @(posedge aclk) disable iff (!aresetn)  A |=> B )
  //     @(posedge aclk)        : check at every rising edge
  //     disable iff (!aresetn) : do not check during reset
  //     A |-> B                : if A is true at this edge, B must be true at the SAME edge
  //     A |=> B                : if A is true at this edge, B must be true at the NEXT edge
  //     $stable(x)             : x has the same value as at the previous edge
  //     $isunknown(x)          : x has an X or Z bit
  //
  // A1, A2: AXI4-Stream rule on m_axis (ARM IHI 0051A, 2.2.1): once TVALID is 1, the master
  //         keeps TVALID and the data unchanged until the handshake.
  // A3, A4: no X or Z on the outputs (F14).
  // A5:     the same rule as A1/A2, but on s_axis: it checks OUR testbench source, not the IP.
  //         The golden cannot see this kind of mistake, because the data can still come out right.

  int a_fail = 0;

  a1_valid_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (gray_valid && !gray_ready) |=> gray_valid)
    else begin a_fail++; $display("[FAIL] [A1] m_axis_tvalid dropped before the handshake, at %0d ns", $time); end

  a2_data_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (gray_valid && !gray_ready) |=> $stable({gray_pixel, gray_tuser, gray_tlast}))
    else begin a_fail++; $display("[FAIL] [A2] m_axis data changed while waiting for tready, at %0d ns", $time); end

  a3_ctrl_known: assert property (@(posedge aclk) disable iff (!aresetn)
      !$isunknown({gray_valid, rgb_ready}))
    else begin a_fail++; $display("[FAIL] [A3] m_axis_tvalid or s_axis_tready is X/Z, at %0d ns", $time); end

  a4_data_known: assert property (@(posedge aclk) disable iff (!aresetn)
      gray_valid |-> !$isunknown({gray_pixel, gray_tuser, gray_tlast}))
    else begin a_fail++; $display("[FAIL] [A4] m_axis data is X/Z while tvalid = 1, at %0d ns", $time); end

  a5_tb_source: assert property (@(posedge aclk) disable iff (!aresetn)
      (rgb_valid && !rgb_ready) |=> (rgb_valid && $stable({rgb_pixel, rgb_tuser, rgb_tlast})))
    else begin a_fail++; $display("[FAIL] [A5] TESTBENCH source broke the AXI rule on s_axis, at %0d ns", $time); end

  // ============================
  // =======   WATCHDOG   =======
  // ============================
  // If a test waits forever (for example the IP never raises tready), stop with a clear message
  // instead of hanging. Raise TIMEOUT_NS for long runs (one HD frame needs about 9.2 ms at 10 ns per cycle).
  initial begin
    #(TIMEOUT_NS);
    $display("[FAIL] watchdog: simulation still running at %0d ns, a test is stuck", $time);
    $display("TEST FAILED: watchdog");
    $finish;
  end

  // ============================
  // =======  TEST FLOW   =======
  // ============================

  initial begin
    aresetn     <= 1'b0;
    rgb_valid   <= 1'b0;
    rgb_pixel   <= 32'hDEAD_BEEF;
    rgb_tuser   <= 1'b0;
    rgb_tlast   <= 1'b0;
    gray_ready  <= 1'b1;             // always ready, except in Test 3 and Test 5

    // ======== TEST 4a: values in reset ========
    // IP (skid buffers reset every register): s_axis_tready = 0, every m_axis output = 0
    #1;
    if (rgb_ready === 1'b0 && gray_valid === 1'b0 && gray_pixel === 8'd0 &&
        gray_tuser === 1'b0 && gray_tlast === 1'b0) begin
      $display("[4a] [PASS] in reset: s_axis_tready = 0, m_axis_* = 0");
      success++;
    end
    else begin
      $display("[4a] [FAIL] in reset: s_axis_tready = %b, m_axis_tvalid = %b, tdata = %h, tuser = %b, tlast = %b",
               rgb_ready, gray_valid, gray_pixel, gray_tuser, gray_tlast);
      errors++;
    end

    repeat (5) @(posedge aclk);
    aresetn <= 1'b1;                 // release right after a rising edge (synchronous release)
    repeat (5) @(posedge aclk);

    // ============================
    // =======    TEST 1    =======
    // ============================
    $display("========== TEST 1: CORNER PIXELS =========");
    /* single beats */
    send_rgb_pixel(BLACK_PIXEL, BLACK_GRAY);
    send_rgb_pixel(WHITE_PIXEL, WHITE_GRAY, 1, 1);   // TUSER and TLAST must come out with this pixel

    /* stream of 6 pixels: the IP is 6 deep, so when the 6th is taken the 1st waits at the output */
    @(posedge aclk);
    rgb_valid <= 1'b1;
    rgb_pixel <= RED_PIXEL;
    @(posedge aclk);                 // RED taken
    rgb_pixel <= GREEN_PIXEL;
    @(posedge aclk);                 // GREEN taken
    rgb_pixel <= BLUE_PIXEL;
    @(posedge aclk);                 // BLUE taken
    rgb_pixel <= YELLOW_PIXEL;
    @(posedge aclk);                 // YELLOW taken
    rgb_pixel <= MAGENTA_PIXEL;
    @(posedge aclk);                 // MAGENTA taken
    rgb_pixel <= CYAN_PIXEL;
    @(posedge aclk);                 // CYAN taken: 6 pixels inside, RED is offered at the output
    rgb_valid <= 1'b0;               // CYAN was the last one
    rgb_pixel <= 32'hDEAF_BEEF;

    #1 gray_check(gray_pixel, RED_GRAY, gray_valid);
    @(posedge aclk);
    #1 gray_check(gray_pixel, GREEN_GRAY, gray_valid);
    @(posedge aclk);
    #1 gray_check(gray_pixel, BLUE_GRAY, gray_valid);
    @(posedge aclk);
    #1 gray_check(gray_pixel, YELLOW_GRAY, gray_valid);
    @(posedge aclk);
    #1 gray_check(gray_pixel, MAGENTA_GRAY, gray_valid);
    @(posedge aclk);
    #1 gray_check(gray_pixel, CYAN_GRAY, gray_valid);

    repeat (5) @(posedge aclk);

    // ============================
    // =======    TEST 2    =======
    // ============================
    // M pixels back to back, m_axis_tready = 1 all the time.
    // The stimulus only drives the pixels. The numbers come from the monitor.

    $display("========== TEST 2: LATENCY AND THROUGHPUT, M = %0d =========", M);
    lat_flag   = 1;
    base_in    = cnt_in;
    base_out   = cnt_out;
    base_stall = stall_cnt;

    @(posedge aclk);
    rgb_valid <= 1'b1;
    rgb_pixel <= make_pixel(0);

    for (int i = 1; i < M; i++) begin
      @(posedge aclk);               // handshake of pixel i-1
      rgb_pixel <= make_pixel(i);    // pixel i is on the bus for the next edge
    end

    @(posedge aclk);                 // handshake of the last pixel (M-1)
    rgb_valid <= 1'b0;
    rgb_pixel <= 32'hDEAF_BEEF;

    repeat (LAT_EXPECT + 2) @(posedge aclk);   // wait until the last pixel is out

    if (stall_cnt - base_stall == 0) begin
      $display("[PASS] source never stalled");
      success++;
    end
    else begin
      $display("[FAIL] source stalled %0d cycles", stall_cnt - base_stall);
      errors++;
    end

    if (cnt_in - base_in == M && cnt_out - base_out == M) begin
      $display("[PASS] %0d beats in, %0d beats out", cnt_in - base_in, cnt_out - base_out);
      success++;
    end
    else begin
      $display("[FAIL] beats in = %0d, beats out = %0d, expected %0d", cnt_in - base_in, cnt_out - base_out, M);
      errors++;
    end

    bad_in  = 0;
    bad_out = 0;
    for (int j = 0; j < M; j++) begin
      if (in_time[base_in + j]   - in_time[base_in]   != j * CLK_PERIOD) bad_in++;
      if (out_time[base_out + j] - out_time[base_out] != j * CLK_PERIOD) bad_out++;
    end
    if (bad_in == 0 && bad_out == 0) begin
      $display("[PASS] no bubble: 1 pixel per cycle");
      success++;
    end
    else begin
      $display("[FAIL] bubbles: %0d at input, %0d at output", bad_in, bad_out);
      errors++;
    end

    // ============================
    // =======    TEST 3    =======
    // ============================
    // m_axis_tready = 0 while the source keeps offering pixels: the IP must take exactly
    // CAP_EXPECT of them and then hold s_axis_tready = 0. After release, every beat comes out
    // in order. The values are checked by the scoreboard in the monitor (no timing to compute).

    $display("======== TEST 3: full stall, the IP must hold %0d beats ========", CAP_EXPECT);
    lat_flag   = 0;                  // the beats wait, so their latency is longer on purpose
    base_in    = cnt_in;
    base_out   = cnt_out;
    sb_bad     = 0;
    for (int i = 0; i < N3; i++)
      exp_mem[i] = {4'h0, t3_y(i)};  // expected answers, in order
    sb_on      = 1;

    gray_ready <= 1'b0;              // downstream stops taking beats
    @(posedge aclk);
    t3_i = 0;
    rgb_valid <= 1'b1;
    rgb_pixel <= t3_pix(0);

    // fill the IP, then stay stalled
    repeat (CAP_EXPECT + STALL) begin
      @(posedge aclk);
      #1;
      if (cnt_in - base_in > t3_i && t3_i < N3 - 1) begin
        t3_i = cnt_in - base_in;     // the offered pixel was taken at this edge: offer the next one
        rgb_pixel <= t3_pix(t3_i);
      end                            // not taken: keep it on the bus (AXI rule, checked by A5)
    end

    // the IP is full: CAP_EXPECT beats in, none out, s_axis_tready = 0, first pixel offered at m_axis
    if (cnt_in - base_in == CAP_EXPECT && cnt_out == base_out && rgb_ready === 1'b0 && gray_valid === 1'b1) begin
      $display("[PASS] IP holds %0d beats, s_axis_tready = 0, m_axis_tvalid = 1", CAP_EXPECT);
      success++;
    end
    else begin
      $display("[FAIL] hold: in = %0d (expected %0d), out = %0d, s_axis_tready = %b, m_axis_tvalid = %b",
               cnt_in - base_in, CAP_EXPECT, cnt_out - base_out, rgb_ready, gray_valid);
      errors++;
    end
    gray_check(gray_pixel, t3_y(0), gray_valid);   // the first pixel waits at the output

    // release: keep offering the last pixel until it is taken, then stop the source
    gray_ready <= 1'b1;
    while (cnt_in - base_in < N3) begin
      @(posedge aclk);
      #1;
    end
    rgb_valid <= 1'b0;               // right after the edge where the last pixel was taken
    rgb_pixel <= 32'hDEAF_BEEF;

    // wait until every beat is out (the monitor compares each one), then a few more cycles: no extra beat
    while (cnt_out - base_out < N3) begin
      @(posedge aclk);
      #1;
    end
    repeat (LAT_EXPECT + 2) @(posedge aclk);
    #1;
    sb_on = 0;

    if (sb_bad == 0 && cnt_in - base_in == N3 && cnt_out - base_out == N3) begin
      $display("[PASS] all %0d beats came out in order, bit-exact", N3);
      success++;
    end
    else begin
      $display("[FAIL] drain: in = %0d, out = %0d (expected %0d), %0d beats differ",
               cnt_in - base_in, cnt_out - base_out, N3, sb_bad);
      errors++;
    end
    lat_flag = 1;

    // ============================
    // =======   TEST 4b    =======
    // ============================
    // Reset while the IP holds beats: outputs go to 0 at once (asynchronous), no beat from
    // before the reset comes out afterwards, and the IP works again after release.

    $display("======== TEST 4b: reset in mid-stream ========");
    @(posedge aclk);
    rgb_valid <= 1'b1;
    rgb_pixel <= RED_PIXEL;
    @(posedge aclk);                 // RED taken
    rgb_pixel <= GREEN_PIXEL;
    @(posedge aclk);
    rgb_pixel <= BLUE_PIXEL;
    @(posedge aclk);
    rgb_pixel <= YELLOW_PIXEL;
    @(posedge aclk);
    rgb_pixel <= MAGENTA_PIXEL;
    @(posedge aclk);
    rgb_pixel <= CYAN_PIXEL;
    @(posedge aclk);                 // CYAN taken: 6 beats inside, RED offered at the output

    // precondition: m_axis_tvalid = 1, so the check after reset means something
    #1;
    if (gray_valid === 1'b1) begin
      $display("[4b] [PASS] before reset: m_axis_tvalid = 1, the IP holds beats");
      success++;
    end
    else begin
      $display("[4b] [FAIL] before reset: m_axis_tvalid = %b, expected 1", gray_valid);
      errors++;
    end

    #3 aresetn <= 1'b0;              // between two edges (4 ns after the edge)
    rgb_valid  <= 1'b0;              // the source is reset too

    #1;                              // outputs must already be 0: the reset does not wait for a clock edge
    if (gray_valid === 1'b0 && rgb_ready === 1'b0 && gray_pixel === 8'd0 &&
        gray_tuser === 1'b0 && gray_tlast === 1'b0) begin
      $display("[4b] [PASS] right after reset: m_axis_* = 0, s_axis_tready = 0");
      success++;
    end
    else begin
      $display("[4b] [FAIL] right after reset: m_axis_tvalid = %b, s_axis_tready = %b, tdata = %h",
               gray_valid, rgb_ready, gray_pixel);
      errors++;
    end

    // hold the reset 4 cycles: the outputs stay 0 at every edge
    repeat (4) begin
      @(posedge aclk);
      #1;
      if (gray_valid !== 1'b0 || rgb_ready !== 1'b0) begin
        $display("[4b] [FAIL] during reset: m_axis_tvalid = %b, s_axis_tready = %b", gray_valid, rgb_ready);
        errors++;
      end
    end

    @(posedge aclk);
    aresetn <= 1'b1;                 // synchronous release, right after a rising edge

    // no ghost beat: nothing was sent after the reset, so nothing may come out
    repeat (LAT_EXPECT + 2) begin
      @(posedge aclk);
      #1;
      if (gray_valid !== 1'b0) begin
        $display("[4b] [FAIL] ghost beat: m_axis_tvalid = 1 after reset, at time = %0t", $time);
        errors++;
      end
    end

    // the IP works again: one pixel, value and latency checked
    send_rgb_pixel(MAGENTA_PIXEL, MAGENTA_GRAY);
    @(posedge aclk);
    #1;

    // ============================
    // =======    TEST 5    =======
    // ============================
    // N pixels from the golden, source and sink both pause at random (valid.txt, ready.txt).
    // Every output beat goes to out.hex and is compared with expected.hex by the scoreboard.

    void'($value$plusargs("DATA_DIR=%s", data_dir));   // optional overrides from the command line
    void'($value$plusargs("N_BEATS=%d",  n5));
    $display("======== TEST 5: random valid/ready, %0d pixels vs golden ========", n5);

    // the golden files must be made with the same coefficients as the DUT (coef.txt from the golden gen)
    f_r = 0; f_g = 0; f_b = 0;
    fd = $fopen({data_dir, "coef.txt"}, "r");
    if (fd != 0) begin
      void'($fscanf(fd, "%d %d %d", f_r, f_g, f_b));
      $fclose(fd);
    end
    if (f_r != COEF_R || f_g != COEF_G || f_b != COEF_B)
      $display("[FAIL] [5] coefficients differ: files made with %0d/%0d/%0d, DUT uses %0d/%0d/%0d. Run the gen with the matching --coef.",
               f_r, f_g, f_b, COEF_R, COEF_G, COEF_B);

    fd = $fopen({data_dir, "pix.hex"}, "r");          // clear message if the files are not there
    if (fd == 0 || n5 > N5_MAX || f_r != COEF_R || f_g != COEF_G || f_b != COEF_B) begin
      $display("[FAIL] [5] Test 5 skipped: %spix.hex missing, n5 = %0d > N5_MAX, or coefficients differ (see above)", data_dir, n5);
      errors++;
    end
    else begin
      $fclose(fd);
      $readmemh({data_dir, "pix.hex"},      pix_mem);
      $readmemh({data_dir, "side.hex"},     side_mem);
      $readmemh({data_dir, "expected.hex"}, exp_mem);
      $readmemb({data_dir, "valid.txt"},    valid_mem);
      $readmemb({data_dir, "ready.txt"},    ready_mem);
      if ($isunknown(pix_mem[n5 - 1]))                 // file shorter than n5 lines
        $display("[FAIL] [5] pix.hex has fewer than %0d pixels: n5 must equal --n of the gen command", n5);

      lat_flag   = 0;                 // latency changes with backpressure: do not check it here
      base_in    = cnt_in;
      base_out   = cnt_out;
      base_stall = stall_cnt;
      sb_bad     = 0;
      fout       = $fopen({data_dir, "out.hex"}, "w");
      sb_on      = 1;
      t5_k       = 0;
      t5_cyc     = 0;

      // one loop = one clock cycle. We act 1 ns after the edge, so the monitor has already
      // counted the handshakes of this edge (rule: read after #1).
      while (cnt_out - base_out < n5 && t5_cyc <= 50 * n5 + 1000) begin   // second part: watchdog
        @(posedge aclk);
        #1;

        // ---- source ----
        if (rgb_valid && (cnt_in - base_in) == t5_k) begin
          // pixel t5_k is offered but was not taken at this edge: AXI rule, keep valid and data as they are
        end
        else begin
          t5_k = cnt_in - base_in;                     // every pixel before t5_k has been taken
          if (t5_k < n5 && valid_mem[t5_cyc % CYC_MAX]) begin
            rgb_valid <= 1'b1;                         // offer the next pixel
            rgb_pixel <= pix_mem[t5_k];
            rgb_tuser <= side_mem[t5_k][0];
            rgb_tlast <= side_mem[t5_k][1];
          end
          else begin
            rgb_valid <= 1'b0;                         // nothing to offer this cycle
            rgb_pixel <= 32'hDEAF_BEEF;
            rgb_tuser <= 1'b0;
            rgb_tlast <= 1'b0;
          end
        end

        // ---- sink ----
        gray_ready <= ready_mem[t5_cyc % CYC_MAX];     // ready may change freely every cycle

        t5_cyc++;
      end
      if (cnt_out - base_out < n5) begin               // the loop watchdog ended the loop
        $display("[FAIL] [5] timeout after %0d cycles: %0d in, %0d out", t5_cyc, cnt_in - base_in, cnt_out - base_out);
        errors++;
      end

      gray_ready <= 1'b1;
      repeat (LAT_EXPECT + 2) @(posedge aclk);         // no extra (ghost) beat may come out after the last one
      #1;
      sb_on = 0;
      $fclose(fout);
      fout  = 0;
      lat_flag = 1;

      if (sb_bad == 0 && cnt_in - base_in == n5 && cnt_out - base_out == n5) begin
        $display("[PASS] [5] %0d beats in, %0d beats out, all bit-exact with expected.hex (Y, TUSER, TLAST)",
                 cnt_in - base_in, cnt_out - base_out);
        success++;
      end
      else begin
        $display("[FAIL] [5] %0d beats in, %0d beats out (expected %0d), %0d beats differ",
                 cnt_in - base_in, cnt_out - base_out, n5, sb_bad);
        errors++;
      end

      if (stall_cnt - base_stall > 0)
        $display("[5] backpressure happened: source stalled %0d cycles in %0d cycles", stall_cnt - base_stall, t5_cyc);
      else
        $display("[5] note: the source was never stalled (the input skid buffer absorbed every pause)");
      $display("[5] out.hex written. Second opinion: python golden/gray_core_golden.py check --dir build/gray_converter");
    end

    // ============================
    // =======    SUMMARY   =======
    // ============================
    $display("-------- SUMMARY --------");
    $display("beats in = %0d, beats out = %0d, dropped by reset = %0d", cnt_in, cnt_out, dropped);
    $display("latency: min = %0d, max = %0d cycles (expected %0d)", lat_min, lat_max, LAT_EXPECT);
    $display("source stalled: %0d cycles", stall_cnt);
    $display("assertion failures: %0d", a_fail);
    errors = errors + a_fail;

    if (errors == 0)
      $display("TEST PASSED");
    else
      $display("TEST FAILED: %0d errors", errors);

    repeat (5) @(posedge aclk);
    $finish;
  end

endmodule