`timescale 1ns/1ps

module tb_gray_core;

  // ---- coefficient standard ----
  // BT.709 = project standard (HD), decided 2026-11-17. BT.601 kept for reference.
  // Test 5 reads coef.txt written by the golden and stops with FAIL if the two sets differ.
  localparam bit          BT709  = 1'b1;                    // 1: BT.709, 0: BT.601
  localparam int unsigned COEF_R = BT709 ? 13933 : 19595;
  localparam int unsigned COEF_G = BT709 ? 46871 : 38470;
  localparam int unsigned COEF_B = BT709 ?  4732 :  7471;

  // ---- settings of the testbench (CHANGE HERE) ----
  localparam int CLK_PERIOD = 10;     // ns, clock period
  localparam int LAT_EXPECT = 4;      // cycles, gray_core latency (pipeline depth)
  localparam int M          = 32;     // Test 2: pixels sent back to back
  localparam int MAX_BEATS  = M + 64; // size of the monitor arrays (Test 1 uses 8 beats, Test 2 uses M)
  localparam bit VERBOSE    = 1'b1;   // 1: monitor prints every handshake

  logic aclk;
  logic aresetn;

  /* upstream interface */
  logic        rgb_valid;
  logic        rgb_ready;
  logic [31:0] rgb_pixel;
  logic        rgb_tuser;
  logic        rgb_tlast;

  /* downstream interface */
  logic        gray_valid;
  logic        gray_ready;
  logic [7:0]  gray_pixel;
  logic        gray_tuser;
  logic        gray_tlast;

  gray_core #(
              .COEF_R (COEF_R),
              .COEF_G (COEF_G),
              .COEF_B (COEF_B)
            ) dut (
              .aclk       (aclk),
              .aresetn    (aresetn),

              /* upstream interface */
              .rgb_valid  (rgb_valid),
              .rgb_ready  (rgb_ready),
              .rgb_pixel  (rgb_pixel),
              .rgb_tuser  (rgb_tuser),
              .rgb_tlast  (rgb_tlast),

              /* downstream interface */
              .gray_valid (gray_valid),
              .gray_ready (gray_ready),
              .gray_pixel (gray_pixel),
              .gray_tuser (gray_tuser),
              .gray_tlast (gray_tlast)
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

  // ---- counters and records of the monitor (Test 2) ----
  int cnt_in    = 0;                 // input handshakes so far
  int cnt_out   = 0;                 // output handshakes so far
  int stall_cnt = 0;                 // cycles with rgb_valid = 1 but rgb_ready = 0
  int lat       = 0;                 // latency of the beat just seen, in cycles
  int lat_min   = 1000;
  int lat_max   = 0;
  bit lat_flag = 1'b1;
  int in_time  [MAX_BEATS];          // time (ns) of every input handshake
  int out_time [MAX_BEATS];          // time (ns) of every output handshake

  // values at the start of Test 2, to count only the beats of Test 2
  int base_in    = 0;
  int base_out   = 0;
  int base_stall = 0;
  int bad_in     = 0;
  int bad_out    = 0;

  int dropped    = 0;

  // ---- Test 5: random valid/ready, pixels and expected results from the golden (files) ----
  // Files written by:  python golden/gray_golden.py gen --dir build/gray_core --n 2000 --pv 0.5 --pr 0.5
  localparam int N5_MAX  = 4096;      // most pixels the arrays can hold
  localparam int CYC_MAX = 65536;     // lines in valid.txt and ready.txt (golden default --cycles)
  string data_dir = "D:/autocar/build/gray_core/";  // folder of the files (change here, or +DATA_DIR=...)
  int    n5       = 2000;             // number of pixels, must equal --n of the gen command (or +N_BEATS=...)

  logic [31:0] pix_mem   [N5_MAX];    // pix.hex      : {pad, R, B, G} of every pixel
  logic [3:0]  side_mem  [N5_MAX];    // side.hex     : bit0 = TUSER, bit1 = TLAST of every pixel
  logic [11:0] exp_mem   [N5_MAX];    // expected.hex : {0, 0, TLAST, TUSER, Y} the golden answer
  logic        valid_mem [CYC_MAX];   // valid.txt    : 1 = the source MAY start a new pixel this cycle
  logic        ready_mem [CYC_MAX];   // ready.txt    : gray_ready of every cycle

  bit t5_rec = 1'b0;                  // 1 while Test 5 runs: the monitor records and compares output beats
  int t5_bad = 0;                     // output beats that differ from expected.hex (written by the monitor)
  int t5_k   = 0;                     // index of the pixel the source offers / will offer next
  int t5_cyc = 0;                     // cycle number inside Test 5 (row of valid.txt / ready.txt)
  int fout   = 0;                     // handle of out.hex
  int fd     = 0;
  int f_r    = 0;                     // coefficients read from coef.txt
  int f_g    = 0;
  int f_b    = 0;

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

    // wait for handshkae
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

    // wait for next 3 cycle - gray_core pipline 4
    repeat (3) @(posedge aclk);

    // check gray_result
    #1 gray_check (gray_pixel, exp_gray, gray_valid);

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
      $display ("[FAIL] Actual: %0d | Expected: %0d at time = %0t", actual, expected, $time);
      errors++;
    end
  endfunction

  // a different pixel for every i: {pad, R, B, G}
  function automatic logic [31:0] make_pixel (input int i);
    return {8'(i * 11), 8'(i * 3), 8'(i * 5), 8'(i * 7)};
  endfunction

  // ============================
  // =======    MONITOR   =======
  // ============================
  // Runs at every rising edge and reads the values BEFORE the edge, which are the
  // values the DUT samples. So "valid && ready" here is exactly a handshake.
  // It checks every beat of every test, not only Test 2.

  always @(posedge aclk) begin

    if (!aresetn) begin
      dropped = dropped + (cnt_in - cnt_out);
      cnt_out = cnt_in;
    end

    // source has a pixel but the core is not ready: the source is stalled
    if (rgb_valid && !rgb_ready) begin
      stall_cnt++;
    end

    // input handshake
    if (rgb_valid && rgb_ready) begin
      in_time[cnt_in] = int'($time);
      cnt_in++;
      //if (VERBOSE) $display("[TEST 2] Handshake in  %0d, at time = %0d ns", cnt_in, $time);
    end

    // output handshake
    if (gray_valid && gray_ready) begin
      out_time[cnt_out] = int'($time);
      if (cnt_out >= cnt_in) begin
        $display("[FAIL] output beat %0d has no input beat, at time = %0d ns", cnt_out + 1, $time);
        errors++;
      end
      else begin
        if (lat_flag) begin
          lat = (int'($time) - in_time[cnt_out]) / CLK_PERIOD;
          if (lat < lat_min)
            lat_min = lat;
          if (lat > lat_max)
            lat_max = lat;
          if (lat != LAT_EXPECT) begin
            $display("[FAIL] beat %0d: latency = %0d cycles, expected %0d", cnt_out + 1, lat, LAT_EXPECT);
            errors++;
          end
        end
      end
      // Test 5: write the beat to out.hex and compare it with the golden answer right away
      if (t5_rec) begin
        $fwrite(fout, "%01h%02h\n", {2'b00, gray_tlast, gray_tuser}, gray_pixel);
        if ({2'b00, gray_tlast, gray_tuser, gray_pixel} !== exp_mem[cnt_out - base_out]) begin
          if (t5_bad < 10)
            $display("[FAIL] [5] output beat %0d: DUT %01h%02h, expected %03h",
                     cnt_out - base_out, {2'b00, gray_tlast, gray_tuser}, gray_pixel, exp_mem[cnt_out - base_out]);
          t5_bad++;
        end
      end
      cnt_out++;
      //if (VERBOSE) $display("[TEST 2] Handshake out %0d, at time = %0d ns", cnt_out, $time);
    end
  end

  // ============================
  // =======    TEST 1    =======
  // ============================

  initial begin
    aresetn     <= 1'b0;
    rgb_valid   <= 1'b0;
    rgb_pixel   <= 32'hDEAD_BEEF;
    rgb_tuser   <= 1'b0;
    rgb_tlast   <= 1'b0;
    gray_ready  <= 1'b1; // always ready

    // ======== TEST 4a =======
    #1;
    if (gray_valid === 1'b0) begin
      $display("[4a] [PASS] gray_valid is correct");
      success++;
    end
    else begin
      $display("[4a] [FAIL] gray_valid is wrong");
      errors++;
    end

    repeat (5) @(posedge aclk);
    aresetn <= 1'b1;
    repeat (5) @(posedge aclk);

    $display("========== TEST 1: CORNER PIXELS =========");
    /* send single beat */
    send_rgb_pixel(BLACK_PIXEL, BLACK_GRAY);
    send_rgb_pixel(WHITE_PIXEL, WHITE_GRAY, 1, 1); // check tuser and tlast
    /* send multiple beat */
    @(posedge aclk);
    rgb_valid <= 1'b1;
    rgb_tuser <= 1'b0;
    rgb_tlast <= 1'b0;

    /* start streaming */
    rgb_pixel <= RED_PIXEL;     // RED: 1
    @(posedge aclk);

    rgb_pixel <= GREEN_PIXEL;   // RED: 2 - GREEN: 1
    @(posedge aclk);

    rgb_pixel <= BLUE_PIXEL;    // RED: 3 - GREEN: 2 - BLUE: 1
    @(posedge aclk);

    rgb_pixel <= YELLOW_PIXEL;  // RED: 4 - GREEN: 3 - BLUE: 2 - YELLOW: 1
    @(posedge aclk);

    #1 gray_check(gray_pixel, RED_GRAY, gray_valid);

    rgb_pixel <= MAGENTA_PIXEL; // GREEN: 4 - BLUE: 3 - YELLOW: 2 - MAGENTA: 1
    @(posedge aclk);
    #1 gray_check(gray_pixel, GREEN_GRAY, gray_valid);

    rgb_pixel <= CYAN_PIXEL;    // BLUE: 4 - YELLOW: 3 - MAGENTA: 2 - CYAN: 1
    @(posedge aclk);
    #1 gray_check(gray_pixel, BLUE_GRAY, gray_valid);

    /*turn off handshake*/
    rgb_valid <= 1'b0;
    rgb_pixel <= 32'hDEAF_BEEF;

    /*push the left value */
    @(posedge aclk);            // YELLOW: 4 - MAGENTA: 3 - CYAN: 2
    #1 gray_check(gray_pixel, YELLOW_GRAY, gray_valid);

    @(posedge aclk);            // MAGENTA: 4 - CYAN: 3
    #1 gray_check(gray_pixel, MAGENTA_GRAY, gray_valid);

    @(posedge aclk);            // CYAN: 4
    #1 gray_check(gray_pixel, CYAN_GRAY, gray_valid);

    repeat (5) @(posedge aclk);

    // ============================
    // =======    TEST 2    =======
    // ============================
    // M pixels back to back, gray_ready = 1 all the time.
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
      @(posedge aclk);                  // handshake of pixel i-1
      rgb_pixel <= make_pixel(i);       // pixel i is on the bus for the next edge
    end

    @(posedge aclk);                    // handshake of the last pixel (M-1)
    rgb_valid <= 1'b0;
    rgb_pixel <= 32'hDEAF_BEEF;

    repeat (LAT_EXPECT + 2) @(posedge aclk);   // wait until the last pixel is out

    // the source is never stalled
    if (stall_cnt - base_stall == 0) begin
      $display("[PASS] source never stalled");
      success++;
    end
    else begin
      $display("[FAIL] source stalled %0d cycles", stall_cnt - base_stall);
      errors++;
    end

    // no beat lost or added
    if (cnt_in - base_in == M && cnt_out - base_out == M) begin
      $display("[PASS] %0d beats in, %0d beats out", cnt_in - base_in, cnt_out - base_out);
      success++;
    end
    else begin
      $display("[FAIL] beats in = %0d, beats out = %0d, expected %0d", cnt_in - base_in, cnt_out - base_out, M);
      errors++;
    end

    // no bubble, consecutive beats are exactly 1 cycle apart, at input and at output
    bad_in  = 0;
    bad_out = 0;
    for (int j = 0; j < M; j++) begin
      if (in_time[base_in + j]   - in_time[base_in]   != j * CLK_PERIOD)
        bad_in++;
      if (out_time[base_out + j] - out_time[base_out] != j * CLK_PERIOD)
        bad_out++;
    end
    if (bad_in == 0 && bad_out == 0) begin
      $display("[PASS] no bubble: 1 pixel per cycle");
      success++;
    end
    else begin
      $display("[FAIL] bubbles: %0d at input, %0d at output", bad_in, bad_out);
      errors++;
    end

    if (cnt_in != cnt_out) begin
      $display("[FAIL] beats in (%0d) and beats out (%0d) differ", cnt_in, cnt_out);
      errors++;
    end

    // ============================
    // =======    TEST 3    =======
    // ============================

    $display("======== TEST 3: Stall when core FULL ========");
    lat_flag  = 0;
    base_in   = cnt_in;
    base_out  = cnt_out;

    @(posedge aclk);

    rgb_valid <= 1'b1;
    rgb_pixel <= RED_PIXEL; // 1 beat in core
    @(posedge aclk);

    rgb_pixel <= BLUE_PIXEL; // 2 beats in core
    @(posedge aclk);

    rgb_pixel <= GREEN_PIXEL; // 3 beats in core
    @(posedge aclk);

    rgb_pixel <= CYAN_PIXEL; // 4 beats in core
    gray_ready <= 1'b0;      // STALL HERE
    @(posedge aclk);

    /* before release */
    rgb_pixel <= YELLOW_PIXEL;
    repeat (8) @(posedge aclk);

    if (cnt_in - base_in == 4 && cnt_out == base_out) begin
      $display("[PASS] core contains 4 pixels");
      success++;
    end
    else begin
      $display("[FAIL] in_core = %0d, out_core = %0d", cnt_in, cnt_out);
      errors++;
    end

    /* after release*/
    gray_ready <= 1'b1;
    // Beat 1 (RED)
    #1 gray_check(gray_pixel, RED_GRAY, gray_valid);

    // Beat 2 (BLUE)
    @(posedge aclk);
    rgb_valid <= 1'b0;
    rgb_pixel <= 32'hDEAD_BEEF;
    #1 gray_check(gray_pixel, BLUE_GRAY, gray_valid);

    // Beat 3 (GREEN)
    @(posedge aclk);
    #1 gray_check(gray_pixel, GREEN_GRAY, gray_valid);

    // Beat 4 (CYAN)
    @(posedge aclk);
    #1 gray_check(gray_pixel, CYAN_GRAY, gray_valid);

    // Beat 5 (YELLOW)
    @(posedge aclk);
    #1 gray_check(gray_pixel, YELLOW_GRAY, gray_valid);

    @(posedge aclk);
    #1;

    // Check total counts (both input and output must have processed exactly 5 beats)
    if ((cnt_in - base_in == 5) && (cnt_out - base_out == 5)) begin
      $display("[PASS] All 5 pixels processed: cnt_in_diff = %0d, cnt_out_diff = %0d", cnt_in - base_in, cnt_out - base_out);
      success++;
    end
    else begin
      $display("[FAIL] Count mismatch: cnt_in_diff = %0d, cnt_out_diff = %0d (expected 5)", cnt_in - base_in, cnt_out - base_out);
      errors++;
    end

    // ======= Test 4b ======
    rgb_valid <= 1'b1;
    /* send 4 beats in serial*/
    rgb_pixel <= RED_PIXEL;
    @(posedge aclk);
    rgb_pixel <= GREEN_PIXEL;
    @(posedge aclk);
    rgb_pixel <= BLUE_PIXEL;
    @(posedge aclk);
    rgb_pixel <= CYAN_PIXEL;
    @(posedge aclk);
    /* 4 beats in core */
    #1;
    if (gray_valid === 1'b1) begin
      $display("[4b] [PASS] [before reset] gray_valid before reset is correct, core is full");
      success++;
    end
    else begin
      $display("[4b] [FAIL] [before reset] gray_valid before reset is wrong, core arent full");
      errors++;
    end

    /* reset here */
    #3 aresetn  <= 1'b0;
    rgb_valid   <= 1'b0;

    /* check valid logic*/
    #1;
    if (gray_valid === 1'b0) begin
      $display("[4b] [PASS] [after reset] gray_valid is correct");
      success++;
    end
    else begin
      $display("[4b] [FAIL] [after reset] gray_valid is wrong");
      errors++;
    end

    /*
    valid_bit = 1111 -> 0000 after reset
    en = !valid_bit[3] | gray_ready = 1 (always)
    gray_pixel always 
    */
    repeat(4) begin
      @(posedge aclk);
      #1 $display("current out = %0d, the output is: %0b", cnt_out, gray_pixel);
    end

    aresetn <= 1'b1;
    repeat (5) begin
      @(posedge aclk);
      #1;
      if (gray_valid === 1'b0) begin
        $display("[4b] [PASS] gray_valid is correct");
        success++;
      end
      else begin
        $display("[4b] [FAIL] gray_valid is wrong");
        errors++;
      end
    end

    /* check functional after reset */
    lat_flag <= 1'b1;
    send_rgb_pixel(MAGENTA_PIXEL, MAGENTA_GRAY);
    @(posedge aclk);
    #1;


    // ============================
    // =======    TEST 5    =======
    // ============================
    // N pixels from the golden, source and sink both pause at random (valid.txt, ready.txt).
    // Every output beat goes to out.hex and is compared with expected.hex by the monitor.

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
      t5_bad     = 0;
      fout       = $fopen({data_dir, "out.hex"}, "w");
      t5_rec     = 1;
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
      if (cnt_out - base_out < n5) begin               // the watchdog ended the loop: something is stuck
        $display("[FAIL] [5] timeout after %0d cycles: %0d in, %0d out", t5_cyc, cnt_in - base_in, cnt_out - base_out);
        errors++;
      end

      gray_ready <= 1'b1;
      repeat (LAT_EXPECT + 2) @(posedge aclk);         // no extra (ghost) beat may come out after the last one
      #1;
      t5_rec = 0;
      $fclose(fout);
      lat_flag = 1;

      if (t5_bad == 0 && cnt_in - base_in == n5 && cnt_out - base_out == n5) begin
        $display("[PASS] [5] %0d beats in, %0d beats out, all bit-exact with expected.hex (Y, TUSER, TLAST)",
                 cnt_in - base_in, cnt_out - base_out);
        success++;
      end
      else begin
        $display("[FAIL] [5] %0d beats in, %0d beats out (expected %0d), %0d beats differ",
                 cnt_in - base_in, cnt_out - base_out, n5, t5_bad);
        errors++;
      end

      if (stall_cnt - base_stall > 0)
        $display("[5] backpressure happened: source stalled %0d cycles in %0d cycles", stall_cnt - base_stall, t5_cyc);
      else
        $display("[5] WARNING: the source was never stalled, so backpressure was not tested (pr too high?)");
      $display("[5] out.hex written. Second opinion: python golden/gray_golden.py check --dir build/gray_core");
    end

    // ============================
    // =======    SUMMARY   =======
    // ============================
    $display("-------- SUMMARY --------");
    $display("beats in = %0d, beats out = %0d, dropped = %0d", cnt_in, cnt_out, dropped);
    $display("latency: min = %0d, max = %0d cycles (expected %0d)", lat_min, lat_max, LAT_EXPECT);
    $display("source stalled: %0d cycles", stall_cnt);

    if (errors == 0)
      $display("TEST PASSED");
    else
      $display("TEST FAILED: %0d errors", errors);

    repeat (5) @(posedge aclk);
    $finish;
  end

endmodule