`timescale 1ns/1ps
// ============================================================================
// tb_nms_img: real images through the chain gray_converter -> sobel_wrapper -> nms_wrapper
//            (made from tb_sobel_converter_img: same files, same checks, one more IP in the chain)
//
// The chain is the part of the block design nms_loopback between the two DMA channels:
//     AXI DMA MM2S -> gray_converter -> sobel_wrapper -> nms_wrapper -> AXI DMA S2MM
// This testbench plays the two DMA channels: its source sends the pixels of one image as one
// DMA transfer would (TLAST on the last pixel only, no TUSER), its sink takes the NMS output.
//
// Golden: golden/img_nms.py ("prep" writes the files before the simulation, "post" checks
//         out.hex again and turns it into pictures after it). File formats: docstring of img_sobel.py.
// Run   : 1. python golden/img_nms.py prep --src D:/dataset/bdd100k_seg_v1 --dir build/nms_img [--max 1]
//         2. simulation, top = tb_nms_img, then "run all"
//         3. python golden/img_nms.py post --dir build/nms_img --src D:/dataset/bdd100k_seg_v1
//
// Files read, in the folder data_dir (default below, or +IMG_DIR=<folder ending with '/'>):
//   count.txt                number of images (img_00 ... img_<count-1>)
//   coef.txt                 COEF_R COEF_G COEF_B used by the golden for the gray step
//   img_kk/info.txt          "W H", then the name of the source picture
//   img_kk/pix.hex           one pixel per line, 8 hex digits {pad, R, B, G}
//   img_kk/side.hex          one pixel per line, 1 hex digit: bit 1 = TLAST (last pixel of the image)
//   img_kk/expected.hex      one output beat per line, 5 hex digits (see exp_beat_t)
//   img_kk/valid.txt         one cycle per line: 1 = the source may start a new beat in this cycle
//   img_kk/ready.txt         one cycle per line: value of the sink's TREADY in this cycle
// File written:
//   img_kk/out.hex           one line per output handshake, same format as expected.hex
//
// The images are sent one after the other, with no reset in between (the DMA runs again and
// again on the board). After each image the source stops for DRAIN_CYC edges: like the gap
// between two DMA transfers, and it lets the drain check [D] see an extra beat.
//
// Checks (tag in the log):
//   [R]   reset values: every output of the chain is 0 in reset and at the first edge after it
//   [SB]  scoreboard: every output beat against the next line of expected.hex (TUSER, TLAST, TDATA)
//   [E]   sobel_err and nms_err stay 0 for the whole run (every image is a well-formed frame)
//   [TP]  throughput, only for an image whose valid.txt and ready.txt are all 1: the chain takes
//         the W*H pixels in W*H cycles in a row, and gives the W*H beats in W*H cycles in a row
//   [D]   drain: no output beat beyond the W*H beats of the image
//   [A1]..[A7]  assertions: AXI4-Stream rules, no X on control signals
//   [TB]  problems of the testbench or of its files: missing file, wrong W or coefficients, watchdog
// ============================================================================

module tb_nms_img;

  // =========================================================================
  // 1. PARAMETERS
  // =========================================================================
  // W must equal the W of sobel_wrapper and nms_wrapper in the block design (1280) and the width of the images
  // (prep --width). It is a parameter so that a smaller W can be tried at elaboration
  // (xelab -generic_top W=16) with images of that width.
  parameter  int  W           = 1280;

  localparam time CLK_PERIOD  = 4ns;         // 250 MHz, the clock of the block design
  localparam int  N_MAX       = 1 << 20;     // most pixels per image; one DMA transfer holds at most
                                             // 1,048,575 pixels (Buffer Length register 22 bits)
  localparam int  RST_CYC     = 5;           // edges with aresetn = 0 at the start
  localparam int  DRAIN_CYC   = 3*W + 40;    // edges with no input after each image (two IPs with a
                                             // line buffer: about 2 rows from the last pixel in)
  localparam int  TIMEOUT_CYC = 100_000;     // watchdog: edges in a row with no handshake on
                                             // either side = the chain is stuck
  localparam int  SHOW        = 10;          // print at most SHOW failure messages per check

  // =========================================================================
  // 2. DATA TYPES
  // =========================================================================
  // One line of expected.hex = 5 hex digits = 20 bits, same bit order as the golden.
  typedef struct packed {
    logic        rsvd;      // [19]    always 0
    logic        no_check;  // [18]    1 = do not compare TDATA (never set for real images)
    logic        tlast;     // [17]    EOF: last pixel of the image
    logic        tuser;     // [16]    SOF: first pixel of the image
    logic [15:0] tdata;     // [15:0]  {5'b0, L1} if NMS keeps the pixel, else 0
  } exp_beat_t;

  // =========================================================================
  // 3. SIGNALS
  // =========================================================================
  // Names: rgb_*  = s_axis of gray_converter  (testbench source -> chain, the MM2S role)
  //        gray_* = link gray_converter -> sobel_wrapper (inside the chain)
  //        s2n_*  = link sobel_wrapper -> nms_wrapper (inside the chain)
  //        nms_*  = m_axis of nms_wrapper     (chain -> testbench sink, the S2MM role)
  logic        aclk = 1'b0;
  logic        aresetn;

  logic        rgb_valid;
  logic        rgb_ready;
  logic [31:0] rgb_data;       // {pad, R, B, G}
  logic        rgb_last;

  logic        gray_valid;
  logic        gray_ready;
  logic [7:0]  gray_data;      // Y
  logic        gray_user;      // TUSER out of gray_converter: not connected to sobel_wrapper
  logic        gray_last;

  logic        s2n_valid;
  logic        s2n_ready;
  logic [15:0] s2n_data;       // {3'b0, dir, L1}
  logic        s2n_user;       // SOF: not used by nms_wrapper (its frame_ctrl makes its own)
  logic        s2n_last;       // EOF

  logic        nms_valid;
  logic        nms_ready;
  logic [15:0] nms_data;       // {5'b0, L1} or 0
  logic        nms_user;       // SOF
  logic        nms_last;       // EOF

  logic        sobel_err;
  logic        nms_err;

  // A beat moves at a rising edge where TVALID = 1 and TREADY = 1.
  logic        in_hs;          // into the chain
  logic        link_hs;        // from gray to Sobel
  logic        link2_hs;       // from Sobel to NMS
  logic        out_hs;         // out of the chain
  assign in_hs   = rgb_valid  & rgb_ready;
  assign link_hs = gray_valid & gray_ready;
  assign link2_hs = s2n_valid & s2n_ready;
  assign out_hs  = nms_valid  & nms_ready;

  // =========================================================================
  // 4. MEMORY, SCOREBOARD AND TESTBENCH VARIABLES
  // =========================================================================
  // ---- data of the current image (read again for every image) ----
  logic [31:0] pix_mem  [N_MAX];   // pix.hex
  logic [3:0]  side_mem [N_MAX];   // side.hex
  logic [19:0] exp_mem  [N_MAX];   // expected.hex, read as exp_beat_t
  bit          valid_q  [$];       // valid.txt
  bit          ready_q  [$];       // ready.txt

  string data_dir = "D:/autocar/fpga_ip/build/nms_img/";   // folder written by img_nms.py prep
  string img_dir;                  // data_dir + "img_kk/"
  string img_name = "?";           // name of the source picture (line 2 of info.txt)
  int    n_img    = 0;             // images in the run (count.txt)
  int    img      = 0;             // number of the current image
  int    img_w    = 0;             // size of the current image (info.txt)
  int    img_h    = 0;
  int    n        = 0;             // pixels of the current image = beats in = beats out
  int    out_fd   = 0;             // file handle of img_kk/out.hex (0 = not open)
  bit    stuck    = 1'b0;          // 1 = the watchdog fired: the remaining images are skipped

  // ---- counters, updated by the monitor at every rising edge ----
  int cyc_cnt   = 0;               // edges since the end of reset
  int idle_cnt  = 0;               // edges since the last handshake on either side (watchdog)
  int img_in    = 0;               // input handshakes of the current image
  int img_out   = 0;               // output handshakes since the current image started
  int tot_in    = 0;               // input handshakes of the whole run
  int tot_out   = 0;               // output handshakes of the whole run
  int tot_link  = 0;               // handshakes on the gray -> Sobel link
  int tot_link2 = 0;               // handshakes on the Sobel -> NMS link
  int in_stall  = 0;               // edges with rgb_valid = 1 and rgb_ready = 0
  int out_stall = 0;               // edges with nms_valid = 1 and nms_ready = 0
  int max_tdata = 0;               // largest expected TDATA (1530 is the top)

  // ---- edge numbers (cyc_cnt) of the current image, for [TP] and the image report ----
  int first_in_cyc  = 0;           // first input handshake
  int tlast_in_cyc  = 0;           // input handshake that carried TLAST
  int first_out_cyc = 0;           // first output handshake
  int last_out_cyc  = 0;           // last expected output handshake

  // ---- failure counters, one per check ----
  int r_bad  = 0;                  // [R]
  int sb_bad = 0;                  // [SB]
  int e_bad  = 0;                  // [E]
  int tp_bad = 0;                  // [TP]
  int d_bad  = 0;                  // [D]
  int a_fail = 0;                  // [A1]..[A7]
  int tb_bad = 0;                  // [TB]

  // ---- per image results ----
  bit tp_on     = 1'b0;            // [TP] checked for the current image
  int tp_imgs   = 0;               // images measured by [TP]
  int bad_start = 0;               // sum of the failure counters when the current image started
  int img_pass  = 0;               // images that passed

  // =========================================================================
  // 5. DUT: the chain, connected as in the block design
  // =========================================================================
  // gray_converter keeps its default parameters (BT.709), like gray_converter_0 in sobel_loopback.
  gray_converter u_gray (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .s_axis_tvalid (rgb_valid),
    .s_axis_tready (rgb_ready),
    .s_axis_tdata  (rgb_data),
    .s_axis_tuser  (1'b0),          // MM2S has no TUSER: IP Integrator ties the input to 0
    .s_axis_tlast  (rgb_last),

    .m_axis_tvalid (gray_valid),
    .m_axis_tready (gray_ready),
    .m_axis_tdata  (gray_data),
    .m_axis_tuser  (gray_user),     // left open in the block design (sobel_wrapper has no s_axis_tuser)
    .m_axis_tlast  (gray_last)
  );

  sobel_wrapper #(
    .W (W)
  ) u_sobel (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .sobel_err     (sobel_err),

    .s_axis_tvalid (gray_valid),
    .s_axis_tready (gray_ready),
    .s_axis_tdata  (gray_data),
    .s_axis_tlast  (gray_last),

    .m_axis_tvalid (s2n_valid),
    .m_axis_tready (s2n_ready),
    .m_axis_tdata  (s2n_data),
    .m_axis_tuser  (s2n_user),
    .m_axis_tlast  (s2n_last)
  );

  nms_wrapper #(
    .W (W)
  ) u_nms (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .nms_err       (nms_err),

    .s_axis_tvalid (s2n_valid),
    .s_axis_tready (s2n_ready),
    .s_axis_tdata  (s2n_data),
    .s_axis_tlast  (s2n_last),      // s2n_user left open, as in the block design

    .m_axis_tvalid (nms_valid),
    .m_axis_tready (nms_ready),
    .m_axis_tdata  (nms_data),
    .m_axis_tuser  (nms_user),
    .m_axis_tlast  (nms_last)
  );

  // =========================================================================
  // 6. CLOCK
  // =========================================================================
  always #(CLK_PERIOD / 2) aclk = ~aclk;      // first rising edge at CLK_PERIOD / 2

  // =========================================================================
  // 7. MONITOR: every check that runs at each rising edge
  // =========================================================================
  // As in tb_sobel: at a rising edge the monitor reads the values the signals had just before
  // the edge (the flops of the DUT change after this block has run), and the source and sink
  // (task run_image) act 1 ns after the edge, so they read counters that include this edge.
  always @(posedge aclk) begin : monitor
    exp_beat_t e;        // expected beat of the current output handshake
    int        k;        // number of that beat inside the image

    if (!aresetn) begin
      check_reset_values("in reset");                                    // [R]
    end
    else begin
      cyc_cnt++;
      idle_cnt++;
      if (cyc_cnt == 1)
        check_reset_values("at the first edge after reset");             // [R]

      // ---- [E] sobel_err and nms_err stay 0: every image is a well-formed frame ----
      if (sobel_err !== 1'b0 || nms_err !== 1'b0) begin
        e_bad++;
        if (e_bad <= SHOW)
          $display("[FAIL] [E] sobel_err = %b, nms_err = %b at edge %0d (image %0d, %0d pixels taken)",
                   sobel_err, nms_err, cyc_cnt, img, img_in);
      end

      // ---- input handshake ----
      if (in_hs) begin
        idle_cnt = 0;
        if (img_in == 0)
          first_in_cyc = cyc_cnt;
        if (rgb_last === 1'b1)
          tlast_in_cyc = cyc_cnt;
        img_in++;
        tot_in++;
      end

      // ---- link gray -> Sobel: only counted ----
      if (link_hs)
        tot_link++;
      if (link2_hs)
        tot_link2++;

      // ---- output handshake: out.hex, [SB], [D] ----
      if (out_hs) begin
        idle_cnt = 0;
        if (out_fd != 0)
          $fwrite(out_fd, "%01h%04h\n", {2'b00, nms_last, nms_user}, nms_data);

        k = img_out;
        if (k >= n) begin
          // [D] more beats than pixels (also any beat before the first image or between images)
          d_bad++;
          if (d_bad <= SHOW)
            $display("[FAIL] [D] extra output beat %0d of image %0d (only %0d expected): tuser/tlast/tdata = %b/%b/%h",
                     k, img, n, nms_user, nms_last, nms_data);
        end
        else begin
          e = exp_beat_t'(exp_mem[k]);
          if (k == 0)
            first_out_cyc = cyc_cnt;
          last_out_cyc = cyc_cnt;
          if (!e.no_check && e.tdata > max_tdata)
            max_tdata = e.tdata;

          // !== : an X or Z coming out of the DUT counts as a mismatch
          if (nms_user !== e.tuser || nms_last !== e.tlast ||
              (!e.no_check && nms_data !== e.tdata)) begin
            sb_bad++;
            if (sb_bad <= SHOW)
              $display("[FAIL] [SB] image %0d beat %0d (x %0d, y %0d): DUT tuser/tlast/tdata = %b/%b/%h, expected %b/%b/%h",
                       img, k, k % img_w, k / img_w, nms_user, nms_last, nms_data,
                       e.tuser, e.tlast, e.tdata);
          end
        end
        img_out++;
        tot_out++;
      end

      // ---- backpressure statistics ----
      if (rgb_valid && !rgb_ready) in_stall++;
      if (nms_valid && !nms_ready) out_stall++;
    end
  end

  // =========================================================================
  // 8. ASSERTIONS A1..A6: checked at every rising edge outside reset
  // =========================================================================
  //   P |=> Q : if P is true at this edge, Q must be true at the NEXT edge.
  //   P |-> Q : if P is true at this edge, Q must be true at the SAME edge.
  // A1..A5 are the ones of tb_sobel, on the ends of the chain:
  // A1, A2: AXI4-Stream rule on the output (ARM IHI 0051A, 2.2.1): once TVALID is 1, the master
  //         keeps TVALID and the data unchanged until the handshake.
  // A3:     no X or Z on nms_valid, rgb_ready, sobel_err and nms_err.
  // A4:     no X or Z on TUSER and TLAST while nms_valid = 1 (TDATA is checked by [SB]).
  // A5:     the same rule on the input: it checks OUR source, not the DUT.
  // A6:     the same rule on the link gray -> Sobel, which only this testbench sees.
  // A7:     the same rule on the link Sobel -> NMS.
  a1_valid_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (nms_valid && !nms_ready) |=> nms_valid)
    else begin a_fail++; $display("[FAIL] [A1] nms_valid dropped before the handshake, at %0t", $time); end

  a2_data_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (nms_valid && !nms_ready) |=>
        ({nms_data, nms_user, nms_last} === $past({nms_data, nms_user, nms_last})))
    else begin a_fail++; $display("[FAIL] [A2] output data changed while waiting for tready, at %0t", $time); end

  a3_ctrl_known: assert property (@(posedge aclk) disable iff (!aresetn)
      !$isunknown({nms_valid, rgb_ready, sobel_err, nms_err}))
    else begin a_fail++; $display("[FAIL] [A3] nms_valid, rgb_ready, sobel_err or nms_err is X/Z, at %0t", $time); end

  a4_side_known: assert property (@(posedge aclk) disable iff (!aresetn)
      nms_valid |-> !$isunknown({nms_user, nms_last}))
    else begin a_fail++; $display("[FAIL] [A4] nms_user or nms_last is X/Z while nms_valid = 1, at %0t", $time); end

  a5_tb_source: assert property (@(posedge aclk) disable iff (!aresetn)
      (rgb_valid && !rgb_ready) |=>
        (rgb_valid && ({rgb_data, rgb_last} === $past({rgb_data, rgb_last}))))
    else begin a_fail++; $display("[FAIL] [A5] TESTBENCH source broke the AXI rule on the input, at %0t", $time); end

  a6_link_rule: assert property (@(posedge aclk) disable iff (!aresetn)
      (gray_valid && !gray_ready) |=>
        (gray_valid && ({gray_data, gray_last} === $past({gray_data, gray_last}))))
    else begin a_fail++; $display("[FAIL] [A6] gray -> Sobel link broke the AXI rule, at %0t", $time); end

  a7_link2_rule: assert property (@(posedge aclk) disable iff (!aresetn)
      (s2n_valid && !s2n_ready) |=>
        (s2n_valid && ({s2n_data, s2n_user, s2n_last} === $past({s2n_data, s2n_user, s2n_last}))))
    else begin a_fail++; $display("[FAIL] [A7] Sobel -> NMS link broke the AXI rule, at %0t", $time); end

  // =========================================================================
  // 9. HELPER FUNCTIONS AND TASKS
  // =========================================================================
  // [TB] a problem of the testbench or of its input files
  function automatic void tb_fail(input string msg);
    tb_bad++;
    $display("[FAIL] [TB] %s", msg);
  endfunction

  // Sum of the failure counters: an image passes if this sum did not grow while it ran.
  function automatic int all_bad();
    return r_bad + sb_bad + e_bad + tp_bad + d_bad + a_fail + tb_bad;
  endfunction

  // [R] in reset, and at the first edge after it, every output of the chain must be 0.
  // rgb_ready = 0 there because the input skid of gray_converter resets its TREADY flop to 0.
  function automatic void check_reset_values(input string when);
    if ({rgb_ready, gray_valid, s2n_valid, nms_valid, nms_data, nms_user, nms_last, sobel_err, nms_err} !== '0) begin
      r_bad++;
      if (r_bad <= SHOW)
        $display("[FAIL] [R] %s: rgb_ready = %b, gray_valid = %b, s2n_valid = %b, nms_valid = %b, nms tdata/tuser/tlast = %h/%b/%b, sobel_err = %b, nms_err = %b (all must be 0), at %0t",
                 when, rgb_ready, gray_valid, s2n_valid, nms_valid, nms_data, nms_user, nms_last, sobel_err, nms_err, $time);
    end
  endfunction

  // 1 if the file can be opened for reading.
  function automatic bit file_ok(input string path);
    int fd;
    fd = $fopen(path, "r");
    if (fd == 0)
      return 1'b0;
    $fclose(fd);
    return 1'b1;
  endfunction

  // Remove the line end from a line of $fgets: LF (8'h0A), and CR (8'h0D) if the file was saved
  // with Windows line ends. SystemVerilog strings have no "\r" escape, hence the byte values.
  function automatic string chomp(input string s);
    while (s.len() > 0 && (s[s.len() - 1] == 8'h0A || s[s.len() - 1] == 8'h0D))
      s = s.substr(0, s.len() - 2);
    return s;
  endfunction

  // valid.txt or ready.txt: one 0/1 per line. "ref" lets the task fill the queue of the caller.
  task automatic read_bits(input string path, ref bit q[$]);
    int fd;
    int val;

    q.delete();
    fd = $fopen(path, "r");
    if (fd == 0)
      return;                                     // the caller sees an empty queue
    while ($fscanf(fd, "%d", val) == 1)
      q.push_back(val != 0);
    $fclose(fd);
  endtask

  // 1 if every element of the queue is 1.
  function automatic bit all_ones(ref bit q[$]);
    foreach (q[i])
      if (!q[i])
        return 1'b0;
    return 1'b1;
  endfunction

  // =========================================================================
  // 10. STEPS OF THE TEST
  // =========================================================================
  // Step 1: the folder, count.txt and coef.txt.
  task automatic read_run_files();
    int fd;
    int code;
    int has_dir;     // non-zero = +IMG_DIR=... was given on the command line
    int f_r, f_g, f_b;

    has_dir = $value$plusargs("IMG_DIR=%s", data_dir);
    if (has_dir != 0)
      $display("[TB] IMG_DIR = %s", data_dir);

    fd = $fopen({data_dir, "count.txt"}, "r");
    if (fd == 0) begin
      tb_fail({data_dir, "count.txt not found: run python golden/img_nms.py prep first"});
      return;
    end
    code = $fscanf(fd, "%d", n_img);
    $fclose(fd);
    if (code != 1 || n_img <= 0) begin
      tb_fail({data_dir, "count.txt: no image"});
      return;
    end

    // the golden must use the same coefficients as gray_converter (its default parameters)
    f_r = -1;
    f_g = -1;
    f_b = -1;
    fd = $fopen({data_dir, "coef.txt"}, "r");
    if (fd != 0) begin
      code = $fscanf(fd, "%d %d %d", f_r, f_g, f_b);
      $fclose(fd);
    end
    if (f_r != u_gray.COEF_R || f_g != u_gray.COEF_G || f_b != u_gray.COEF_B) begin
      tb_fail($sformatf("coefficients: coef.txt has %0d/%0d/%0d, gray_converter uses %0d/%0d/%0d; run prep with the matching --coef",
                        f_r, f_g, f_b, u_gray.COEF_R, u_gray.COEF_G, u_gray.COEF_B));
      return;
    end
    $display("[TB] W = %0d, %0d image(s) in %s, gray coefficients %0d/%0d/%0d",
             W, n_img, data_dir, f_r, f_g, f_b);
  endtask

  // Step 2: reset, once at the start.
  // aresetn goes 1 -> 0 at 1 ns, before the first clock edge (2 ns), as in tb_sobel.
  task automatic apply_reset();
    #1 aresetn = 1'b0;
    repeat (RST_CYC) @(posedge aclk);
    #1 aresetn = 1'b1;
  endtask

  // Step 3: read the files of image number img. Returns 0 if the image cannot be run.
  task automatic read_image(output bit ok);
    int    fd;
    int    code;
    string line;

    ok       = 1'b0;
    img_dir  = $sformatf("%simg_%02d/", data_dir, img);
    img_w    = 0;
    img_h    = 0;
    img_name = "?";

    fd = $fopen({img_dir, "info.txt"}, "r");
    if (fd == 0) begin
      tb_fail({img_dir, "info.txt not found"});
      return;
    end
    code = $fscanf(fd, "%d %d\n", img_w, img_h);
    if ($fgets(line, fd) > 0)
      img_name = chomp(line);
    $fclose(fd);

    if (img_w != W) begin
      tb_fail($sformatf("image %0d (%s) is %0d pixels wide, the testbench has W = %0d", img, img_name, img_w, W));
      return;
    end
    if (img_h < 2 || img_w * img_h > N_MAX) begin
      tb_fail($sformatf("image %0d (%s): H = %0d, needs 2 <= H and W*H <= %0d", img, img_name, img_h, N_MAX));
      return;
    end
    n = img_w * img_h;

    if (!file_ok({img_dir, "pix.hex"}) || !file_ok({img_dir, "side.hex"}) || !file_ok({img_dir, "expected.hex"})) begin
      tb_fail({img_dir, "pix.hex, side.hex or expected.hex not found"});
      return;
    end
    // The arrays still hold the previous image. Mark their first and last entries with a value
    // the file cannot contain: if a file is shorter than W*H lines (or empty), $readmemh leaves
    // the mark there and the check below sees it.
    //   pix.hex      any 32-bit value is possible, so the mark is X (seen by a 4-state simulator: xsim)
    //   side.hex     prep writes only 0 or 2, so 4'hF cannot come from the file
    //   expected.hex bit 19 is always 0, so 20'hFFFFF cannot come from the file
    pix_mem[0]      = 'x;
    pix_mem[n - 1]  = 'x;
    side_mem[0]     = 4'hF;
    side_mem[n - 1] = 4'hF;
    exp_mem[0]      = 20'hF_FFFF;
    exp_mem[n - 1]  = 20'hF_FFFF;
    $readmemh({img_dir, "pix.hex"},      pix_mem,  0, n - 1);
    $readmemh({img_dir, "side.hex"},     side_mem, 0, n - 1);
    $readmemh({img_dir, "expected.hex"}, exp_mem,  0, n - 1);
    if ($isunknown({pix_mem[0], pix_mem[n - 1], side_mem[0], side_mem[n - 1], exp_mem[0], exp_mem[n - 1]}) ||
        side_mem[0] == 4'hF || side_mem[n - 1] == 4'hF || exp_mem[0][19] || exp_mem[n - 1][19]) begin
      tb_fail($sformatf("image %0d: pix.hex, side.hex or expected.hex has fewer than W*H = %0d lines", img, n));
      return;
    end

    read_bits({img_dir, "valid.txt"}, valid_q);
    read_bits({img_dir, "ready.txt"}, ready_q);
    if (valid_q.size() == 0 || ready_q.size() == 0) begin
      tb_fail({img_dir, "valid.txt or ready.txt missing or empty"});
      return;
    end
    ok = 1'b1;
  endtask

  // Step 4: start the counters of the image and open its out.hex.
  task automatic start_image();
    img_in        = 0;
    img_out       = 0;
    first_in_cyc  = 0;
    tlast_in_cyc  = 0;
    first_out_cyc = 0;
    last_out_cyc  = 0;
    bad_start     = all_bad();
    tp_on     = all_ones(valid_q) && all_ones(ready_q);
    if (tp_on)
      tp_imgs++;
    out_fd = $fopen({img_dir, "out.hex"}, "w");
    if (out_fd == 0)
      tb_fail({img_dir, "cannot write out.hex"});
  endtask

  // Step 5: send the W*H pixels and take the W*H beats. One loop = one clock cycle.
  // Source (the MM2S role): a pixel that has been offered stays on the bus, unchanged, until the
  //   chain takes it (AXI rule, A5). When the bus is free, a new pixel starts only if valid.txt
  //   has 1 for this cycle; otherwise TVALID = 0 and TDATA/TLAST = X (poison data).
  // Sink (the S2MM role): nms_ready follows ready.txt.
  // valid.txt and ready.txt are used again from line 0 when the image is longer than the files.
  task automatic run_image();
    int pix_idx;     // index of the pixel the source offers now
    int cyc;         // cycles since the image started = line of valid.txt and ready.txt
    bit waiting;     // 1 = the pixel on the bus was offered and has not been taken yet

    pix_idx = 0;
    cyc     = 0;
    while (!(img_in == n && img_out >= n)) begin
      @(posedge aclk);
      #1;                                       // act 1 ns after the edge

      if (idle_cnt >= TIMEOUT_CYC) begin
        tb_fail($sformatf("watchdog: no handshake for %0d edges in image %0d; %0d of %0d pixels in, %0d of %0d beats out",
                          TIMEOUT_CYC, img, img_in, n, img_out, n));
        stuck = 1'b1;
        break;
      end

      // ---- source ----
      waiting = rgb_valid && (img_in == pix_idx);
      if (!waiting) begin
        pix_idx = img_in;                       // every pixel before pix_idx has been taken
        if (pix_idx < n && valid_q[cyc % valid_q.size()]) begin
          rgb_valid <= 1'b1;
          rgb_data  <= pix_mem[pix_idx];
          rgb_last  <= side_mem[pix_idx][1];
        end
        else begin
          rgb_valid <= 1'b0;
          rgb_data  <= 'x;
          rgb_last  <= 1'bx;
        end
      end

      // ---- sink ----
      nms_ready <= ready_q[cyc % ready_q.size()];

      cyc++;
    end
  endtask

  // Step 6: gap after the image. The source stops, the sink stays ready: nothing more may come
  // out ([D] in the monitor). Then out.hex is closed.
  task automatic drain_image();
    if (stuck) begin                            // after the watchdog: no more edges, so that the
      if (out_fd != 0)                          // source does not seem to break A5 by withdrawing
        $fclose(out_fd);                        // the pixel it was still offering
      out_fd = 0;
      return;
    end
    rgb_valid <= 1'b0;
    rgb_data  <= 'x;
    rgb_last  <= 1'bx;
    nms_ready <= 1'b1;
    repeat (DRAIN_CYC) @(posedge aclk);
    #1;
    if (out_fd != 0)
      $fclose(out_fd);
    out_fd = 0;
  endtask

  // Step 7: [TP] and the one-line result of the image.
  task automatic image_result();
    bit    pass;
    string verdict;  // "PASS" or "FAIL"
    string tp_txt;   // ", [TP] on" or nothing

    // [TP] at full rate the chain takes one pixel and gives one beat at every edge:
    // W*H pixels in W*H edges in a row, so the first and the last handshake are W*H - 1 edges apart.
    if (tp_on && !stuck && img_in == n && img_out >= n) begin
      if (tlast_in_cyc - first_in_cyc != n - 1) begin
        tp_bad++;
        $display("[FAIL] [TP] image %0d: the %0d pixels went in over %0d edges, expected %0d (1 pixel per edge)",
                 img, n, tlast_in_cyc - first_in_cyc + 1, n);
      end
      if (last_out_cyc - first_out_cyc != n - 1) begin
        tp_bad++;
        $display("[FAIL] [TP] image %0d: the %0d beats came out over %0d edges, expected %0d (1 beat per edge)",
                 img, n, last_out_cyc - first_out_cyc + 1, n);
      end
    end

    pass = (all_bad() == bad_start) && (img_in == n) && (img_out == n);
    if (pass)
      img_pass++;
    // string variables, not "c ? "PASS" : "FAIL"" inside $display: a ?: of two literals of
    // different lengths is padded with zero bytes, which print as spaces
    verdict = "FAIL";
    if (pass)
      verdict = "PASS";
    tp_txt = "";
    if (tp_on)
      tp_txt = ", [TP] on";
    $display("[IMG %02d] %s %0dx%0d: %s, pixels in %0d/%0d, beats out %0d/%0d, first pixel in -> last beat out = %0d edges%s",
             img, img_name, img_w, img_h, verdict, img_in, n, img_out, n,
             last_out_cyc - first_in_cyc + 1, tp_txt);
  endtask

  // Step 8: summary and verdict.
  task automatic report();
    $display("-------- SUMMARY --------");
    $display("Summary: W = %0d, images %0d PASS of %0d, pixels in %0d, link beats gray->Sobel %0d, Sobel->NMS %0d, beats out %0d",
             W, img_pass, n_img, tot_in, tot_link, tot_link2, tot_out);
    $display("Summary: largest TDATA expected = %0d, [TP] measured on %0d image(s)", max_tdata, tp_imgs);
    $display("Summary: backpressure: input waited %0d edges, output waited %0d edges, %0d edges after reset",
             in_stall, out_stall, cyc_cnt);
    $display("Summary: failures: [R] %0d, [SB] %0d, [E] %0d, [TP] %0d, [D] %0d, [A1-A7] %0d, [TB] %0d",
             r_bad, sb_bad, e_bad, tp_bad, d_bad, a_fail, tb_bad);
    if (all_bad() == 0 && n_img > 0 && img_pass == n_img)
      $display("TEST PASSED");
    else
      $display("TEST FAILED");
  endtask

  // =========================================================================
  // 11. MAIN SEQUENCE
  // =========================================================================
  initial begin : main
    bit ok;

    // signals at time 0
    aresetn   = 1'b1;                  // goes to 0 at 1 ns (apply_reset)
    rgb_valid = 1'b0;
    rgb_data  = 'x;                    // poison data: nothing valid on the bus
    rgb_last  = 1'bx;
    nms_ready = 1'b0;

    read_run_files();                  // takes no simulation time
    if (tb_bad == 0) begin
      apply_reset();
      for (img = 0; img < n_img && !stuck; img++) begin
        read_image(ok);                // takes no simulation time
        if (ok) begin
          start_image();
          run_image();
          drain_image();
          image_result();
        end
      end
      img = n_img;                     // after the last image: any output beat is extra ([D])
      n   = 0;
    end
    report();
    $finish;
  end

endmodule