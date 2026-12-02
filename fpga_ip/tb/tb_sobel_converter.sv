`timescale 1ns/1ps
// ============================================================================
// tb_sobel: self-checking testbench of the Sobel IP (sobel_wrapper)
//
// Plan  : docs/sobel_vplan.xlsx (VPLAN v0.1). Every check below names the VPLAN feature it covers.
// Golden: golden/sobel_golden.py. "gen" writes the input files and the expected output before the
//         simulation; "check" compares out.hex with expected.hex after it (second opinion).
//         The file format is described in the docstring of the golden.
// Run   : python tb/run_sim.py sobel [--width 5] [--seed 1] [--pv 0.5 --pr 0.5] [--gen-args "..."]
//         run_sim.py runs the golden gen, then xvlog/xelab/xsim inside build/sobel, then the golden
//         check. The simulation passes only if this testbench prints "TEST PASSED".
//
// Files read (in the folder where xsim runs, or in +DATA_DIR=<folder ending with '/'>):
//   cfg.txt       W, FRAMES, BADFRAMES, BEATS_IN, BEATS_OUT, ERR, ERR_BEAT (one "KEY value" per line)
//   pix.hex       one input pixel per line: 2 hex digits (Y)
//   side.hex      one input pixel per line: 1 hex digit, bit 1 = TLAST
//   expected.hex  one output beat per line: 5 hex digits (see exp_beat_t)
//   valid.txt     one cycle per line: 1 = the source may start a new beat in this cycle
//   ready.txt     one cycle per line: the value of m_axis_tready in this cycle
// File written:
//   out.hex       one line per output handshake, same format as expected.hex (flag bit = 0)
//
// Checks (tag in the log -> VPLAN feature):
//   [R]   reset values: s_axis_tready, m_axis_* and sobel_err are 0 in reset
//         and at the first edge after it                                                F01
//   [SB]  scoreboard: every output beat against the next line of expected.hex;
//         TUSER and TLAST always, TDATA only when the flag bit is 0          F02-F06 F08-F10
//   [E]   sobel_err: 0 until the bad TLAST is taken, 1 after it; final value = ERR      F11
//   [TP]  throughput at full rate without malformed frames: W*H + W + 1 cycles/frame   F07
//   [D]   drain: no output beat after the last expected one                             F14
//   [A1]..[A5]  assertions: AXI4-Stream rules, no X on control signals              F12 F13
//   [TB]  problems of the testbench itself: missing file, wrong W, watchdog             F15
// ============================================================================

module tb_sobel;

  // =========================================================================
  // 1. PARAMETERS
  // =========================================================================
  // W is a parameter, not a localparam, so that run_sim.py can change it at elaboration
  // (xelab -generic_top W=5). It must equal W in cfg.txt (golden gen --width).
  parameter  int  W           = 16;

  localparam time CLK_PERIOD  = 10ns;      // simulation clock (the 4 ns target matters for synthesis only)
  localparam int  RST_CYC     = 5;         // edges with aresetn = 0 at the start              (Q3)
  localparam int  DRAIN_CYC   = 2*W + 20;  // edges with m_axis_tready = 1 after the last beat (Q3)
  localparam int  TIMEOUT_CYC = 100_000;   // watchdog: this many edges in a row with no
                                           // handshake on either side = the run is stuck   (Q3)
  localparam int  SHOW        = 10;        // print at most SHOW failure messages per check

  // =========================================================================
  // 2. DATA TYPES
  // =========================================================================
  // One input beat. It is built from line i of pix.hex and line i of side.hex.
  typedef struct packed {
    logic       tlast;      // bit 1 of the side.hex digit: last pixel of the frame
    logic [7:0] tdata;      // pix.hex: Y value of the pixel
  } stim_beat_t;

  // One line of expected.hex = 5 hex digits = 20 bits, same bit order as the golden.
  typedef struct packed {
    logic        rsvd;      // [19]    always 0
    logic        no_check;  // [18]    1 = do not compare TDATA (beat of a malformed frame)
    logic        tlast;     // [17]    EOF
    logic        tuser;     // [16]    SOF
    logic [15:0] tdata;     // [15:0]  {5'b0, L1}, L1 = |Gx| + |Gy|
  } exp_beat_t;

  // =========================================================================
  // 3. DUT INTERFACE SIGNALS
  // =========================================================================
  logic        aclk = 1'b0;
  logic        aresetn;

  logic        sobel_err;

  // Upstream AXI4-Stream (TB -> DUT)
  logic        s_axis_tvalid;
  logic        s_axis_tready;
  logic [7:0]  s_axis_tdata;
  logic        s_axis_tlast;

  // Downstream AXI4-Stream (DUT -> TB)
  logic        m_axis_tvalid;
  logic        m_axis_tready;
  logic [15:0] m_axis_tdata;
  logic        m_axis_tuser;   // SOF
  logic        m_axis_tlast;   // EOF

  // Handshake helpers: a beat moves at a rising edge where TVALID = 1 and TREADY = 1
  logic        in_hs;
  logic        out_hs;
  assign in_hs  = s_axis_tvalid & s_axis_tready;
  assign out_hs = m_axis_tvalid & m_axis_tready;

  // =========================================================================
  // 4. MEMORY, SCOREBOARD AND TESTBENCH VARIABLES
  // =========================================================================
  // ---- data read from the golden files ----
  // Queues ([$]) grow while a file is read, so no array size has to be chosen in advance.
  stim_beat_t  stim_q  [$];      // input beats, in order (pix.hex + side.hex)
  exp_beat_t   exp_q   [$];      // expected output beats, in order (expected.hex)
  bit          valid_q [$];      // valid.txt
  bit          ready_q [$];      // ready.txt

  // ---- values from cfg.txt ----
  int cfg_w          = -1;       // W        : width used by the golden gen
  int num_frames     = 0;        // FRAMES   : frames in the run
  int num_bad        = 0;        // BADFRAMES: malformed frames among them
  int num_stim_beats = 0;        // BEATS_IN : lines of pix.hex
  int num_exp_beats  = 0;        // BEATS_OUT: lines of expected.hex
  int cfg_err        = 0;        // ERR      : value of sobel_err at the end of the run
  int err_beat       = -1;       // ERR_BEAT : line of pix.hex (0-based) whose handshake sets
                                 //            sobel_err; -1 = no malformed frame

  string data_dir = "";          // folder of the files, from +DATA_DIR=... (default: where xsim runs)
  int    out_fd   = 0;           // file handle of out.hex (0 = not open)

  // ---- counters, updated by the monitor at every rising edge ----
  int tx_beat_cnt = 0;           // input handshakes  (beats the DUT has taken)
  int rx_beat_cnt = 0;           // output handshakes (beats the DUT has given)
  int cyc_cnt     = 0;           // edges since the end of reset
  int idle_cnt    = 0;           // edges since the last handshake on either side (watchdog)
  int in_stall    = 0;           // edges with s_axis_tvalid = 1 and s_axis_tready = 0
  int out_stall   = 0;           // edges with m_axis_tvalid = 1 and m_axis_tready = 0
  int dc_beat_cnt = 0;           // output beats whose TDATA was not compared (malformed frames)
  int max_tdata   = 0;           // largest expected TDATA that was compared (F03: 1530 is the top)

  // ---- failure counters, one per check ----
  int r_bad  = 0;                // [R]
  int sb_bad = 0;                // [SB]
  int e_bad  = 0;                // [E]
  int tp_bad = 0;                // [TP]
  int d_bad  = 0;                // [D]
  int a_fail = 0;                // [A1]..[A5]
  int tb_bad = 0;                // [TB]

  // ---- state of the checks ----
  logic err_seen       = 1'b0;   // [E]  1 once the DUT has taken pix.hex line ERR_BEAT
  logic tp_on          = 1'b0;   // [TP] 1 = check enabled (full rate, no malformed frame)
  int   tp_frames      = 0;      // [TP] frames measured
  int   last_tlast_cyc = -1;     // [TP] cyc_cnt of the previous input TLAST handshake
  int   frame_beats    = 0;      // [TP] input beats of the current frame so far
  int   sb_frame       = -1;     // [SB] number of the current output frame (for the messages)
  int   sb_k           = 0;      // [SB] beat number inside that frame

  // =========================================================================
  // 5. DUT INSTANTIATION
  // =========================================================================
  sobel_wrapper #(
    .W (W)
  ) dut (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .sobel_err     (sobel_err),

    .s_axis_tvalid (s_axis_tvalid),
    .s_axis_tready (s_axis_tready),
    .s_axis_tdata  (s_axis_tdata),
    .s_axis_tlast  (s_axis_tlast),

    .m_axis_tvalid (m_axis_tvalid),
    .m_axis_tready (m_axis_tready),
    .m_axis_tdata  (m_axis_tdata),
    .m_axis_tuser  (m_axis_tuser),
    .m_axis_tlast  (m_axis_tlast)
  );

  // =========================================================================
  // 6. CLOCK
  // =========================================================================
  always #(CLK_PERIOD / 2) aclk = ~aclk;      // first rising edge at CLK_PERIOD / 2

  // =========================================================================
  // 7. MONITOR: every check that runs at each rising edge
  // =========================================================================
  // At a rising edge the monitor reads the values the signals had just before the edge:
  // the flops of the DUT take their new values only after this block has run (non-blocking
  // assignments). The source and sink (task run_stream, section 10) act 1 ns after the edge,
  // so they always read counters that already include the handshakes of this edge.
  always @(posedge aclk) begin : monitor
    exp_beat_t e;        // expected beat of the current output handshake
    string     exp_txt;  // expected TDATA as text, for the messages
    int        x, y;     // position of that beat in its frame, for the messages

    if (!aresetn) begin
      check_reset_values("in reset");                                    // [R] F01
    end
    else begin
      cyc_cnt++;
      idle_cnt++;
      if (cyc_cnt == 1)
        check_reset_values("at the first edge after reset");             // [R] F01

      // ---- [E] sobel_err, F11 ----
      // 0 at every edge up to and including the handshake of the bad TLAST,
      // 1 at every edge after it (the flag is a flop: it rises one edge after the handshake).
      if (!err_seen && sobel_err !== 1'b0) begin
        e_bad++;
        if (e_bad <= SHOW)
          $display("[FAIL] [E] sobel_err = %b before the bad TLAST (pix.hex line %0d) was taken, edge %0d",
                   sobel_err, err_beat, cyc_cnt);
      end
      if (err_seen && sobel_err !== 1'b1) begin
        e_bad++;
        if (e_bad <= SHOW)
          $display("[FAIL] [E] sobel_err = %b after the bad TLAST (pix.hex line %0d) was taken, edge %0d",
                   sobel_err, err_beat, cyc_cnt);
      end

      // ---- input handshake: [E] and [TP] ----
      if (in_hs) begin
        idle_cnt = 0;
        if (tx_beat_cnt == err_beat)
          err_seen = 1'b1;                  // sobel_err must be 1 from the next edge on
        frame_beats++;
        if (s_axis_tlast === 1'b1) begin    // this beat ends a frame
          // [TP] F07: from the TLAST of one frame to the TLAST of the next one the DUT needs
          // W*H cycles to take the H rows, plus W + 1 cycles to flush the previous frame.
          if (tp_on && last_tlast_cyc >= 0) begin
            tp_frames++;
            if (cyc_cnt - last_tlast_cyc != frame_beats + W + 1) begin
              tp_bad++;
              if (tp_bad <= SHOW)
                $display("[FAIL] [TP] frame of %0d beats took %0d cycles, expected %0d (= W*H + W + 1)",
                         frame_beats, cyc_cnt - last_tlast_cyc, frame_beats + W + 1);
            end
          end
          last_tlast_cyc = cyc_cnt;
          frame_beats    = 0;
        end
        tx_beat_cnt++;
      end

      // ---- output handshake: out.hex, [SB], [D] ----
      if (out_hs) begin
        idle_cnt = 0;
        if (out_fd != 0)
          $fwrite(out_fd, "%01h%04h\n", {2'b00, m_axis_tlast, m_axis_tuser}, m_axis_tdata);

        if (rx_beat_cnt >= num_exp_beats) begin
          // [D] F14: the DUT gives more beats than expected
          d_bad++;
          if (d_bad <= SHOW)
            $display("[FAIL] [D] extra output beat %0d (only %0d expected): tuser/tlast/tdata = %b/%b/%h",
                     rx_beat_cnt, num_exp_beats, m_axis_tuser, m_axis_tlast, m_axis_tdata);
        end
        else begin
          // [SB] compare with the next expected beat
          e = exp_q[rx_beat_cnt];
          if (e.tuser) begin                // the expected beat starts a new frame
            sb_frame++;
            sb_k = 0;
          end
          x = sb_k % W;
          y = sb_k / W;

          if (e.no_check)
            dc_beat_cnt++;
          else if (e.tdata > max_tdata)
            max_tdata = e.tdata;

          // !== : an X or Z coming out of the DUT counts as a mismatch
          if (m_axis_tuser !== e.tuser || m_axis_tlast !== e.tlast ||
              (!e.no_check && m_axis_tdata !== e.tdata)) begin
            sb_bad++;
            if (sb_bad <= SHOW) begin
              if (e.no_check)
                exp_txt = "(not compared)";
              else
                exp_txt = $sformatf("%h", e.tdata);
              $display("[FAIL] [SB] beat %0d (frame %0d, x %0d, y %0d): DUT tuser/tlast/tdata = %b/%b/%h, expected %b/%b/%s",
                       rx_beat_cnt, sb_frame, x, y, m_axis_tuser, m_axis_tlast, m_axis_tdata,
                       e.tuser, e.tlast, exp_txt);
            end
          end
          sb_k++;
        end
        rx_beat_cnt++;
      end

      // ---- backpressure statistics, F08 ----
      if (s_axis_tvalid && !s_axis_tready) in_stall++;
      if (m_axis_tvalid && !m_axis_tready) out_stall++;
    end
  end

  // =========================================================================
  // 8. ASSERTIONS A1..A5 (F12, F13): checked by the simulator at every rising edge outside reset
  // =========================================================================
  //   P |=> Q : if P is true at this edge, Q must be true at the NEXT edge.
  //   P |-> Q : if P is true at this edge, Q must be true at the SAME edge.
  //   x === $past(x) is used instead of $stable(x): TDATA of a malformed frame may be X while it
  //   waits, X === X is true (unchanged), but $stable(x) gives X there, which counts as a failure.
  // A1, A2: AXI4-Stream rule on m_axis (ARM IHI 0051A, 2.2.1): once TVALID is 1, the master keeps
  //         TVALID and the data unchanged until the handshake.
  // A3:     no X or Z on m_axis_tvalid, s_axis_tready and sobel_err.
  // A4:     no X or Z on TUSER and TLAST while m_axis_tvalid = 1 (TDATA is checked by [SB]).
  // A5:     the A1 + A2 rule on s_axis: it checks OUR source, not the DUT.

  a1_valid_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (m_axis_tvalid && !m_axis_tready) |=> m_axis_tvalid)
    else begin a_fail++; $display("[FAIL] [A1] m_axis_tvalid dropped before the handshake, at %0t", $time); end

  a2_data_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (m_axis_tvalid && !m_axis_tready) |=>
        ({m_axis_tdata, m_axis_tuser, m_axis_tlast} === $past({m_axis_tdata, m_axis_tuser, m_axis_tlast})))
    else begin a_fail++; $display("[FAIL] [A2] m_axis data changed while waiting for tready, at %0t", $time); end

  a3_ctrl_known: assert property (@(posedge aclk) disable iff (!aresetn)
      !$isunknown({m_axis_tvalid, s_axis_tready, sobel_err}))
    else begin a_fail++; $display("[FAIL] [A3] m_axis_tvalid, s_axis_tready or sobel_err is X/Z, at %0t", $time); end

  a4_side_known: assert property (@(posedge aclk) disable iff (!aresetn)
      m_axis_tvalid |-> !$isunknown({m_axis_tuser, m_axis_tlast}))
    else begin a_fail++; $display("[FAIL] [A4] m_axis_tuser or m_axis_tlast is X/Z while tvalid = 1, at %0t", $time); end

  a5_tb_source: assert property (@(posedge aclk) disable iff (!aresetn)
      (s_axis_tvalid && !s_axis_tready) |=>
        (s_axis_tvalid && ({s_axis_tdata, s_axis_tlast} === $past({s_axis_tdata, s_axis_tlast}))))
    else begin a_fail++; $display("[FAIL] [A5] TESTBENCH source broke the AXI rule on s_axis, at %0t", $time); end

  // =========================================================================
  // 9. HELPER FUNCTIONS AND TASKS
  // =========================================================================
  // [TB] a problem of the testbench or of its input files
  function automatic void tb_fail(input string msg);
    tb_bad++;
    $display("[FAIL] [TB] %s", msg);
  endfunction

  // [R] F01: in reset, and at the first edge after it, every output of the IP must be 0.
  // s_axis_tready = 0 here only because the source keeps s_axis_tvalid = 0 during reset:
  // the IP has no input skid, so s_axis_tready follows s_axis_tvalid.
  function automatic void check_reset_values(input string when);
    if ({s_axis_tready, m_axis_tvalid, m_axis_tdata, m_axis_tuser, m_axis_tlast, sobel_err} !== '0) begin
      r_bad++;
      if (r_bad <= SHOW)
        $display("[FAIL] [R] %s: s_axis_tready = %b, m_axis_tvalid = %b, tdata = %h, tuser = %b, tlast = %b, sobel_err = %b (all must be 0), at %0t",
                 when, s_axis_tready, m_axis_tvalid, m_axis_tdata, m_axis_tuser, m_axis_tlast, sobel_err, $time);
    end
  endfunction

  // cfg.txt: one "KEY value" pair per line.
  task automatic read_cfg();
    int              fd;
    int              val;
    logic [8*16-1:0] key;   // one key, up to 16 characters. %s puts the characters at the right
                            // end of the vector (zeros on the left), so it compares equal to a
                            // string literal such as "W".
    fd = $fopen({data_dir, "cfg.txt"}, "r");
    if (fd == 0) begin
      tb_fail({data_dir, "cfg.txt not found: run the golden gen first (python tb/run_sim.py sobel --gen-only)"});
      return;
    end
    while ($fscanf(fd, "%s %d", key, val) == 2) begin
      case (key)
        "W":         cfg_w          = val;
        "FRAMES":    num_frames     = val;
        "BADFRAMES": num_bad        = val;
        "BEATS_IN":  num_stim_beats = val;
        "BEATS_OUT": num_exp_beats  = val;
        "ERR":       cfg_err        = val;
        "ERR_BEAT":  err_beat       = val;
        default:     $display("[TB] note: unknown key %0s in cfg.txt", key);
      endcase
    end
    $fclose(fd);
  endtask

  // pix.hex and side.hex: line i of both files together make input beat i.
  task automatic read_stim();
    int         fd_pix;
    int         fd_side;
    logic [7:0] pix;
    logic [3:0] side;
    stim_beat_t s;

    fd_pix  = $fopen({data_dir, "pix.hex"},  "r");
    fd_side = $fopen({data_dir, "side.hex"}, "r");
    if (fd_pix == 0 || fd_side == 0) begin
      tb_fail("pix.hex or side.hex not found");
      return;
    end
    while ($fscanf(fd_pix, "%h", pix) == 1) begin
      if ($fscanf(fd_side, "%h", side) != 1) begin
        tb_fail("side.hex has fewer lines than pix.hex");
        break;
      end
      s.tdata = pix;
      s.tlast = side[1];
      stim_q.push_back(s);
    end
    $fclose(fd_pix);
    $fclose(fd_side);
  endtask

  // expected.hex: one 20-bit word per line, used as exp_beat_t.
  task automatic read_exp();
    int          fd;
    logic [19:0] word;

    fd = $fopen({data_dir, "expected.hex"}, "r");
    if (fd == 0) begin
      tb_fail("expected.hex not found");
      return;
    end
    while ($fscanf(fd, "%h", word) == 1)
      exp_q.push_back(word);              // a 20-bit vector fits the 20-bit packed struct as is
    $fclose(fd);
  endtask

  // valid.txt or ready.txt: one 0/1 per line. "ref" lets the task fill the queue of the caller.
  task automatic read_bits(input string fname, ref bit q[$]);
    int fd;
    int val;

    fd = $fopen({data_dir, fname}, "r");
    if (fd == 0) begin
      tb_fail({fname, " not found"});
      return;
    end
    while ($fscanf(fd, "%d", val) == 1)
      q.push_back(val != 0);
    $fclose(fd);
  endtask

  // =========================================================================
  // 10. STEPS OF THE TEST (called one after the other by the main sequence, section 11)
  // =========================================================================
  // Step 1: read every golden file and check that they agree with cfg.txt and with W.
  task automatic read_files();
    void'($value$plusargs("DATA_DIR=%s", data_dir));
    read_cfg();
    if (tb_bad == 0 && cfg_w != W)
      tb_fail($sformatf("cfg.txt has W = %0d but the testbench has W = %0d: give the same value to gen --width and xelab -generic_top W=...",
                        cfg_w, W));
    if (tb_bad == 0) begin
      read_stim();
      read_exp();
      read_bits("valid.txt", valid_q);
      read_bits("ready.txt", ready_q);
    end
    if (tb_bad == 0 && (stim_q.size() != num_stim_beats || exp_q.size() != num_exp_beats ||
                        valid_q.size() == 0 || ready_q.size() == 0))
      tb_fail($sformatf("file lengths: pix.hex %0d (BEATS_IN %0d), expected.hex %0d (BEATS_OUT %0d), valid.txt %0d, ready.txt %0d",
                        stim_q.size(), num_stim_beats, exp_q.size(), num_exp_beats, valid_q.size(), ready_q.size()));
  endtask

  // Step 2: turn the throughput check on or off, print what the run contains, open out.hex.
  task automatic prepare_run();
    bit full_rate;   // 1 = every line of valid.txt and ready.txt is 1

    // [TP] runs only at full rate (valid.txt and ready.txt all 1) and without malformed frames
    full_rate = 1'b1;
    foreach (valid_q[i]) if (!valid_q[i]) full_rate = 1'b0;
    foreach (ready_q[i]) if (!ready_q[i]) full_rate = 1'b0;
    tp_on = full_rate && (num_bad == 0);

    $display("[TB] W = %0d: %0d frames (%0d malformed), %0d beats in, %0d beats out, ERR = %0d, ERR_BEAT = %0d",
             W, num_frames, num_bad, num_stim_beats, num_exp_beats, cfg_err, err_beat);
    if (tp_on)
      $display("[TB] throughput check [TP] is ON (valid.txt and ready.txt all 1, no malformed frame)");
    else
      $display("[TB] throughput check [TP] is off (it needs gen --pv 1 --pr 1 --bad 0)");

    out_fd = $fopen({data_dir, "out.hex"}, "w");
    if (out_fd == 0)
      tb_fail("cannot write out.hex");
  endtask

  // Step 3: reset.
  // aresetn goes 1 -> 0 at 1 ns. At that time every always_ff of the DUT already waits for
  // "negedge aresetn", so the DUT resets at once, before the first clock edge (5 ns).
  // (A 0 already at time 0 could race with the start of those always_ff blocks.)
  task automatic apply_reset();
    #1 aresetn = 1'b0;
    repeat (RST_CYC) @(posedge aclk);
    #1 aresetn = 1'b1;
  endtask

  // Step 4: send every input beat and take every output beat. One loop = one clock cycle.
  // Source (s_axis): a beat that has been offered stays on the bus, unchanged, until the DUT
  //   takes it (AXI rule, checked by A5). When the bus is free, a new beat starts only if
  //   valid.txt has 1 for this cycle; otherwise TVALID = 0 and TDATA/TLAST = X (poison data).
  // Sink (m_axis): m_axis_tready follows ready.txt. A sink may change TREADY at any time.
  // valid.txt and ready.txt are used again from line 0 if the run is longer than the files.
  task automatic run_stream();
    int stim_idx;    // index in stim_q of the beat the source offers now
    int cyc;         // cycles since the run started = line of valid.txt and ready.txt
    bit waiting;     // 1 = the beat on s_axis was offered and has not been taken yet

    stim_idx = 0;
    cyc      = 0;
    while (!(tx_beat_cnt == num_stim_beats && rx_beat_cnt >= num_exp_beats)) begin
      @(posedge aclk);
      #1;                                         // act 1 ns after the edge

      if (idle_cnt >= TIMEOUT_CYC) begin
        tb_fail($sformatf("watchdog: no handshake for %0d edges; %0d of %0d beats in, %0d of %0d beats out",
                          TIMEOUT_CYC, tx_beat_cnt, num_stim_beats, rx_beat_cnt, num_exp_beats));
        break;
      end

      // ---- source ----
      // The monitor has just counted the handshakes of this edge: if beat stim_idx was taken,
      // tx_beat_cnt is now stim_idx + 1.
      waiting = s_axis_tvalid && (tx_beat_cnt == stim_idx);
      if (!waiting) begin
        stim_idx = tx_beat_cnt;                   // every beat before stim_idx has been taken
        if (stim_idx < num_stim_beats && valid_q[cyc % valid_q.size()]) begin
          s_axis_tvalid <= 1'b1;                  // offer the next beat
          s_axis_tdata  <= stim_q[stim_idx].tdata;
          s_axis_tlast  <= stim_q[stim_idx].tlast;
        end
        else begin
          s_axis_tvalid <= 1'b0;                  // nothing to offer in this cycle
          s_axis_tdata  <= 'x;
          s_axis_tlast  <= 1'bx;
        end
      end

      // ---- sink ----
      m_axis_tready <= ready_q[cyc % ready_q.size()];

      cyc++;
    end
  endtask

  // Step 5: drain [D] F14. The source stops and the sink is always ready: nothing more may come out.
  task automatic drain();
    s_axis_tvalid <= 1'b0;
    s_axis_tdata  <= 'x;
    s_axis_tlast  <= 1'bx;
    m_axis_tready <= 1'b1;
    repeat (DRAIN_CYC) @(posedge aclk);
    #1;
    if (out_fd != 0)
      $fclose(out_fd);
    out_fd = 0;
  endtask

  // Step 6: checks that can only be done at the end of the run.
  task automatic end_checks();
    if (sobel_err !== cfg_err[0]) begin
      e_bad++;
      $display("[FAIL] [E] sobel_err = %b at the end of the run, expected %0d (ERR in cfg.txt)", sobel_err, cfg_err);
    end
    if (tp_on && tp_frames == 0) begin
      tp_bad++;
      $display("[FAIL] [TP] the throughput check was on but no frame was measured (it needs 2 frames or more)");
    end
  endtask

  // Step 7: summary and verdict. run_sim.py looks for "TEST PASSED".
  task automatic report();
    int total_bad;

    $display("-------- SUMMARY --------");
    $display("Summary: W = %0d, %0d frames (%0d malformed), beats in %0d/%0d, beats out %0d/%0d",
             W, num_frames, num_bad, tx_beat_cnt, num_stim_beats, rx_beat_cnt, num_exp_beats);
    $display("Summary: [SB] TDATA compared on %0d beats, not compared on %0d; largest TDATA compared = %0d",
             rx_beat_cnt - dc_beat_cnt, dc_beat_cnt, max_tdata);
    if (tp_on)
      $display("Summary: [TP] %0d frames measured", tp_frames);
    $display("Summary: backpressure: s_axis waited %0d edges, m_axis waited %0d edges, %0d edges after reset",
             in_stall, out_stall, cyc_cnt);
    $display("Summary: failures: [R] %0d, [SB] %0d, [E] %0d, [TP] %0d, [D] %0d, [A1-A5] %0d, [TB] %0d",
             r_bad, sb_bad, e_bad, tp_bad, d_bad, a_fail, tb_bad);

    total_bad = r_bad + sb_bad + e_bad + tp_bad + d_bad + a_fail + tb_bad;
    if (total_bad == 0)
      $display("TEST PASSED");
    else
      $display("TEST FAILED");
  endtask

  // =========================================================================
  // 11. MAIN SEQUENCE
  // =========================================================================
  initial begin : main
    // signals at time 0
    aresetn       = 1'b1;              // goes to 0 at 1 ns (apply_reset)
    s_axis_tvalid = 1'b0;
    s_axis_tdata  = 'x;                // poison data: nothing valid on the bus
    s_axis_tlast  = 1'bx;
    m_axis_tready = 1'b0;

    read_files();                      // takes no simulation time
    if (tb_bad == 0) begin             // the files are good: run the test
      prepare_run();
      apply_reset();
      run_stream();
      drain();
      end_checks();
    end
    report();
    $finish;
  end

endmodule