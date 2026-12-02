`timescale 1ns/1ps
// ============================================================================
// tb_gray_converter_img: real images through the IP gray_converter (VPLAN F15)
//
// Files come from:   python golden/img_gray.py prep --src D:/dataset/bdd100k_seg_v1 --dir build/gray_img
// After the run:     python golden/img_gray.py post --dir build/gray_img --src D:/dataset/bdd100k_seg_v1
//
// For every image img_kk:
//   1. read info.txt (W H), pix.hex, side.hex, expected.hex, valid.txt, ready.txt
//   2. stream the W*H pixels in raster order (same source and sink as Test 5 of tb_gray_converter)
//   3. the monitor compares every output beat with expected.hex and writes out.hex
//   4. print one line: PASS/FAIL, number of beats, cycles used
// The assertions A1..A5 of tb_gray_converter stay on for the whole run.
//
// Names: rgb_* = s_axis side (into the IP), gray_* = m_axis side (out of the IP)
// ============================================================================
module tb_gray_converter_img;

  // ---- coefficient standard (CHANGE HERE) ----
  // BT.709 is the standard for HD video (1280x720), BT.601 for SD. Must match --coef of img_gray.py prep:
  // the testbench reads coef.txt written by prep and stops with FAIL if the two sets differ.
  localparam bit          BT709  = 1'b1;                    // 1: BT.709, 0: BT.601
  localparam int unsigned COEF_R = BT709 ? 13933 : 19595;
  localparam int unsigned COEF_G = BT709 ? 46871 : 38470;
  localparam int unsigned COEF_B = BT709 ?  4732 :  7471;

  // ---- settings (CHANGE HERE) ----
  localparam int CLK_PERIOD = 4;        // ns, clock period of the simulation
  localparam int N_MAX      = 1 << 20;   // most pixels per image (1048576 >= 1280*720 = 921600)
  localparam int CYC_MAX    = 65536;     // lines in valid.txt and ready.txt (the testbench wraps around)
  string data_dir = "D:/autocar/build/gray_img/";   // folder written by img_gray.py prep (or +DATA_DIR=...)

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

  initial begin
    aclk = '0;
    forever
      #(CLK_PERIOD/2) aclk = ~aclk;
  end

  // ---- image data (one image at a time) ----
  logic [31:0] pix_mem   [N_MAX];     // pix.hex      : {pad, R, B, G}
  logic [3:0]  side_mem  [N_MAX];     // side.hex     : bit0 = TUSER (SOF), bit1 = TLAST (EOL)
  logic [11:0] exp_mem   [N_MAX];     // expected.hex : {0, 0, TLAST, TUSER, Y}
  logic        valid_mem [CYC_MAX];   // valid.txt    : 1 = the source MAY start a new pixel this cycle
  logic        ready_mem [CYC_MAX];   // ready.txt    : m_axis_tready of every cycle

  int errors   = 0;
  int n_img    = 0;                   // number of images (count.txt)
  int img_w    = 0;
  int img_h    = 0;
  int n        = 0;                   // pixels of the current image
  int img_pass = 0;
  string img_dir;
  int fd       = 0;
  int code     = 0;
  int f_r      = 0;                   // coefficients read from coef.txt
  int f_g      = 0;
  int f_b      = 0;

  // ---- monitor records ----
  int cnt_in    = 0;
  int cnt_out   = 0;
  int stall_cnt = 0;
  int base_in   = 0;
  int base_out  = 0;
  int base_stall = 0;
  bit sb_on     = 1'b0;               // 1: compare every output beat with exp_mem and write out.hex
  int sb_bad    = 0;
  int fout      = 0;

  // ---- source ----
  int k      = 0;                     // index of the pixel the source offers / will offer next
  int cyc    = 0;                     // cycle number inside the image (row of valid.txt / ready.txt)

  // ============================
  // =======    MONITOR   =======
  // ============================
  always @(posedge aclk) begin
    if (rgb_valid && !rgb_ready)
      stall_cnt++;

    if (rgb_valid && rgb_ready)
      cnt_in++;

    if (gray_valid && gray_ready) begin
      if (sb_on) begin
        $fwrite(fout, "%01h%02h\n", {2'b00, gray_tlast, gray_tuser}, gray_pixel);
        if (cnt_out - base_out >= n) begin
          if (sb_bad < 10) $display("[FAIL] extra output beat %0d", cnt_out - base_out);
          sb_bad++;
        end
        else if ({2'b00, gray_tlast, gray_tuser, gray_pixel} !== exp_mem[cnt_out - base_out]) begin
          if (sb_bad < 10)
            $display("[FAIL] beat %0d (x = %0d, y = %0d): DUT %01h%02h, expected %03h",
                     cnt_out - base_out, (cnt_out - base_out) % img_w, (cnt_out - base_out) / img_w,
                     {2'b00, gray_tlast, gray_tuser}, gray_pixel, exp_mem[cnt_out - base_out]);
          sb_bad++;
        end
      end
      cnt_out++;
    end
  end

  // ============================
  // =======  ASSERTIONS  =======
  // ============================
  // Same rules as tb_gray_converter (see the comments there).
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
  // =======  TEST FLOW   =======
  // ============================
  initial begin
    aresetn    <= 1'b0;
    rgb_valid  <= 1'b0;
    rgb_pixel  <= 32'hDEAD_BEEF;
    rgb_tuser  <= 1'b0;
    rgb_tlast  <= 1'b0;
    gray_ready <= 1'b1;
    repeat (5) @(posedge aclk);
    aresetn <= 1'b1;
    repeat (5) @(posedge aclk);

    void'($value$plusargs("DATA_DIR=%s", data_dir));

    // number of images
    fd = $fopen({data_dir, "count.txt"}, "r");
    if (fd == 0) begin
      $display("[FAIL] cannot open %scount.txt. Run: python golden/img_gray.py prep ...", data_dir);
      $display("TEST FAILED");
      $finish;
    end
    code = $fscanf(fd, "%d", n_img);
    $fclose(fd);

    // the golden files must be made with the same coefficients as the IP
    fd = $fopen({data_dir, "coef.txt"}, "r");
    if (fd != 0) begin
      code = $fscanf(fd, "%d %d %d", f_r, f_g, f_b);
      $fclose(fd);
    end
    if (f_r != COEF_R || f_g != COEF_G || f_b != COEF_B) begin
      $display("[FAIL] coefficients differ: files made with %0d/%0d/%0d, IP uses %0d/%0d/%0d (BT%s)",
               f_r, f_g, f_b, COEF_R, COEF_G, COEF_B, BT709 ? ".709" : ".601");
      $display("       run img_gray.py prep with the matching --coef, or change BT709 in this testbench");
      $display("TEST FAILED");
      $finish;
    end
    $display("coefficients: BT%s = %0d / %0d / %0d", BT709 ? ".709" : ".601", COEF_R, COEF_G, COEF_B);
    $display("======== REAL IMAGES: %0d images from %s ========", n_img, data_dir);

    for (int img = 0; img < n_img; img++) begin
      img_dir = $sformatf("%simg_%02d/", data_dir, img);

      // ---- 1. read the size and the files ----
      img_w = 0;
      img_h = 0;
      fd = $fopen({img_dir, "info.txt"}, "r");
      if (fd != 0) begin
        code = $fscanf(fd, "%d %d", img_w, img_h);
        $fclose(fd);
      end
      n = img_w * img_h;
      if (n == 0 || n > N_MAX) begin
        $display("[FAIL] img_%02d: cannot read %sinfo.txt, or %0d pixels > N_MAX", img, img_dir, n);
        errors++;
        n = 0;                          // nothing to stream for this image
      end
      else begin
        $readmemh({img_dir, "pix.hex"},      pix_mem,  0, n - 1);
        $readmemh({img_dir, "side.hex"},     side_mem, 0, n - 1);
        $readmemh({img_dir, "expected.hex"}, exp_mem,  0, n - 1);
        $readmemb({img_dir, "valid.txt"},    valid_mem);
        $readmemb({img_dir, "ready.txt"},    ready_mem);
      end

      if (n > 0) begin
        // ---- 2. stream the image ----
        base_in    = cnt_in;
        base_out   = cnt_out;
        base_stall = stall_cnt;
        sb_bad     = 0;
        fout       = $fopen({img_dir, "out.hex"}, "w");
        sb_on      = 1;
        k          = 0;
        cyc        = 0;

        // one loop = one clock cycle; act 1 ns after the edge (the monitor has already counted it)
        while (cnt_out - base_out < n && cyc <= 50 * n + 1000) begin
          @(posedge aclk);
          #1;

          // source: keep a pixel that was not taken (AXI rule), otherwise offer the next one if valid.txt allows
          if (!(rgb_valid && (cnt_in - base_in) == k)) begin
            k = cnt_in - base_in;
            if (k < n && valid_mem[cyc % CYC_MAX]) begin
              rgb_valid <= 1'b1;
              rgb_pixel <= pix_mem[k];
              rgb_tuser <= side_mem[k][0];
              rgb_tlast <= side_mem[k][1];
            end
            else begin
              rgb_valid <= 1'b0;
              rgb_pixel <= 32'hDEAF_BEEF;
              rgb_tuser <= 1'b0;
              rgb_tlast <= 1'b0;
            end
          end

          // sink
          gray_ready <= ready_mem[cyc % CYC_MAX];
          cyc++;
        end

        gray_ready <= 1'b1;
        repeat (8) @(posedge aclk);       // no extra beat may come out after the last one
        #1;
        sb_on = 0;
        $fclose(fout);

        // ---- 3. result of this image ----
        if (sb_bad == 0 && cnt_in - base_in == n && cnt_out - base_out == n) begin
          $display("[IMG %02d] %0dx%0d = %0d pixels: PASS, %0d cycles, source stalled %0d cycles",
                   img, img_w, img_h, n, cyc, stall_cnt - base_stall);
          img_pass++;
        end
        else begin
          $display("[IMG %02d] %0dx%0d = %0d pixels: FAIL, in %0d, out %0d, %0d beats differ",
                   img, img_w, img_h, n, cnt_in - base_in, cnt_out - base_out, sb_bad);
          errors++;
        end
      end   // if (n > 0)
    end

    // ============================
    // =======    SUMMARY   =======
    // ============================
    $display("-------- SUMMARY --------");
    $display("images: %0d PASS of %0d, pixels in = %0d, out = %0d", img_pass, n_img, cnt_in, cnt_out);
    $display("assertion failures: %0d", a_fail);
    errors = errors + a_fail;
    if (errors == 0 && img_pass == n_img)
      $display("TEST PASSED");
    else
      $display("TEST FAILED: %0d errors", errors);
    $finish;
  end

endmodule