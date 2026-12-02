`timescale 1ns/1ps
// ============================================================================
// tb_skid_buffer.sv - self-checking testbench for rtl/skid_buffer.sv (Task 8)
//
// Tests, in this order:
//   T1a outputs during reset  every output is 0 while aresetn = 0
//   T2  no backpressure       N beats back-to-back, m_axis_tready = 1:
//                             latency 1 for every beat and N beats in N cycles (1 beat/cycle)
//   T4a TREADY toggles        m_axis_tready = 0,1,0,1... while beats arrive every cycle
//   T4b in-flight beat        m_axis_tready falls in the cycle a beat arrives: that beat must
//                             land in the skid register. A has TUSER[0] (SOF), B has TLAST (EOL)
//   T4c long stall            m_axis_tready low for 20 cycles while a third beat waits upstream
//   T1b reset while FULL      reset asserted between clock edges: outputs go 0 at once
//                             (asynchronous reset), and no ghost beat comes out afterwards
//   T3  random                N beats with random TVALID/TREADY, from Python files (+STIM_FILES)
//                             or from $urandom; every output beat is written to out_t3.hex
//
// Checkers, active in every test:
//   scoreboard  every beat accepted on s_axis must come out once, in order, bit-exact (W bits)
//   assertions  AXI4-Stream rules on every clock edge (A1..A4 below)
//   counters    FULL must be entered at least once (xsim has no 'cover')
//   watchdog    no handshake on either side for WATCHDOG cycles = deadlock or lost beat
//
// Plusargs:
//   +N_BEATS=<n>  beats in T2, T4a and T3 (default 12)
//   +STIM_FILES   T3 reads t3_beats.hex, t3_valid.txt, t3_ready.txt (golden/skid_buffer_golden.py)
//   +PV=<1..100>  without +STIM_FILES: % chance per cycle that an idle master starts a beat
//   +PR=<1..100>  without +STIM_FILES: % chance per cycle that m_axis_tready = 1
// Run: python tb/run_sim.py skid_buffer [--seed S] [--n N] [--pv P] [--pr P] [--gui]
// ============================================================================
module tb_skid_buffer;

  // --------------------------------------------------------------------------
  // Parameters and signals (names identical to the DUT ports, for .*)
  // --------------------------------------------------------------------------
  localparam int DATA_BYTES = 32;
  localparam int ID_W       = 8;
  localparam int DEST_W     = 4;
  localparam int USER_W     = 10;
  localparam int W          = 8*DATA_BYTES + 2*DATA_BYTES + 1 + ID_W + DEST_W + USER_W;
  localparam int LAST_BIT   = 8*DATA_BYTES + 2*DATA_BYTES;     // position of tlast in a beat
  localparam int USER0_BIT  = LAST_BIT + 1 + ID_W + DEST_W;    // position of tuser[0] (SOF)
  localparam int MAX_BEATS  = 4096;                            // size of the T3 beat array
  localparam int MAX_CYCLES = 1 << 16;                         // length of the T3 schedules
  localparam int WATCHDOG   = 10_000;                          // cycles without any handshake

  logic aclk    = 1'b0;
  logic aresetn = 1'b0;

  logic                    s_axis_tvalid = 1'b0;
  logic                    s_axis_tready;
  logic [8*DATA_BYTES-1:0] s_axis_tdata;
  logic [DATA_BYTES-1:0]   s_axis_tstrb;
  logic [DATA_BYTES-1:0]   s_axis_tkeep;
  logic                    s_axis_tlast;
  logic [ID_W-1:0]         s_axis_tid;
  logic [DEST_W-1:0]       s_axis_tdest;
  logic [USER_W-1:0]       s_axis_tuser;

  logic                    m_axis_tvalid;
  logic                    m_axis_tready = 1'b0;
  logic [8*DATA_BYTES-1:0] m_axis_tdata;
  logic [DATA_BYTES-1:0]   m_axis_tstrb;
  logic [DATA_BYTES-1:0]   m_axis_tkeep;
  logic                    m_axis_tlast;
  logic [ID_W-1:0]         m_axis_tid;
  logic [DEST_W-1:0]       m_axis_tdest;
  logic [USER_W-1:0]       m_axis_tuser;

  logic [W-1:0] s_beat = '0;   // beat the testbench drives into s_axis
  logic [W-1:0] m_beat;        // beat the DUT drives out of m_axis
  assign {s_axis_tuser, s_axis_tdest, s_axis_tid, s_axis_tlast,
          s_axis_tkeep, s_axis_tstrb, s_axis_tdata} = s_beat;
  assign m_beat = {m_axis_tuser, m_axis_tdest, m_axis_tid, m_axis_tlast,
                   m_axis_tkeep, m_axis_tstrb, m_axis_tdata};

  always #5 aclk = ~aclk;      // 10 ns period (simulation only; the real clock is set in the XDC)

  int cyc = 0;                 // clock edges since time 0, for messages, latency and schedules
  always @(posedge aclk) cyc <= cyc + 1;

  skid_buffer #(
    .DATA_BYTES (DATA_BYTES),
    .ID_W       (ID_W),
    .DEST_W     (DEST_W),
    .USER_W     (USER_W)
  ) dut (.*);

  // --------------------------------------------------------------------------
  // Scoreboard: push every beat accepted on s_axis, pop and compare on m_axis.
  // It also measures the latency of each beat for the current test.
  // --------------------------------------------------------------------------
  logic [W-1:0] sb_beat [$];   // beats inside the DUT, oldest first
  int           sb_cyc  [$];   // edge at which each of them was accepted

  int    errors = 0;
  int    n_in   = 0;           // beats accepted on s_axis (whole run)
  int    n_out  = 0;           // beats delivered on m_axis (whole run)
  string phase  = "T1a outputs during reset";
  int    ph_out, ph_first, ph_last, ph_lat_min, ph_lat_max, ph_fails;   // current test
  time   ph_t0;                // start time of the current test (to find it in the waveform)
  int    dump_fd = 0;          // out_t3.hex, open only during T3

  logic [W-1:0] exp_beat;
  int           lat;

  always @(posedge aclk) begin
    if (aresetn) begin
      if (s_axis_tvalid && s_axis_tready) begin             // handshake on s_axis
        sb_beat.push_back(s_beat);
        sb_cyc.push_back(cyc);
        n_in++;
      end
      if (m_axis_tvalid && m_axis_tready) begin             // handshake on m_axis
        if (sb_beat.size() == 0) begin
          errors++;
          $display("ERROR: [%s] beat on m_axis at edge %0d but none is expected (ghost/duplicate)", phase, cyc);
        end
        else begin
          exp_beat = sb_beat.pop_front();
          lat      = cyc - sb_cyc.pop_front();
          if (m_beat !== exp_beat) begin
            errors++;
            $display("ERROR: [%s] beat %0d differs from the expected beat at edge %0d", phase, ph_out, cyc);
            $display("       got %h", m_beat);
            $display("       exp %h", exp_beat);
          end
          if (lat < ph_lat_min) ph_lat_min = lat;
          if (lat > ph_lat_max) ph_lat_max = lat;
        end
        if (ph_first < 0) ph_first = cyc;
        ph_last = cyc;
        ph_out++;
        n_out++;
        if (dump_fd != 0) $fdisplay(dump_fd, "%h", m_beat);
      end
    end
  end

  // --------------------------------------------------------------------------
  // Counters (xsim has no 'cover'): prove that the hard cases really happened
  // --------------------------------------------------------------------------
  logic tready_q     = 1'b0;
  int   full_entries = 0;      // s_axis_tready 1 -> 0: the DUT entered FULL
  int   stall_cycles = 0;      // m_axis_tvalid = 1 while m_axis_tready = 0

  always @(posedge aclk) begin
    if (aresetn) begin
      if (tready_q && !s_axis_tready)      full_entries++;
      if (m_axis_tvalid && !m_axis_tready) stall_cycles++;
    end
    tready_q <= s_axis_tready;
  end

  // --------------------------------------------------------------------------
  // Watchdog: no handshake on either side for WATCHDOG cycles = deadlock or lost beat
  // --------------------------------------------------------------------------
  int quiet = 0;
  always @(posedge aclk) begin
    if ((s_axis_tvalid && s_axis_tready) || (m_axis_tvalid && m_axis_tready)) quiet <= 0;
    else                                                                       quiet <= quiet + 1;
    if (quiet >= WATCHDOG) begin
      $display("ERROR: [%s] watchdog: no handshake for %0d cycles, %0d beat(s) inside the DUT",
               phase, WATCHDOG, sb_beat.size());
      $display("TEST FAILED: watchdog");
      $finish;
    end
  end

  // --------------------------------------------------------------------------
  // Assertions (IHI 0051A 2.2.1, 2.7.2), module level only (xsim limits).
  // NO_SVA is defined only for simulators without SVA (Icarus); xsim checks them.
  // ('+= 1' instead of '++' in the action blocks: Verilator 5.020 crashes on '++' there)
  // --------------------------------------------------------------------------
  int n_assert_fail = 0;

`ifndef NO_SVA
  // A1: once TVALID is high, the DUT keeps TVALID and the whole beat until the handshake
  a1_m_hold: assert property (@(posedge aclk) disable iff (!aresetn)
               m_axis_tvalid && !m_axis_tready |=> m_axis_tvalid && $stable(m_beat))
    else begin n_assert_fail += 1; $display("ERROR: [A1] m_axis beat changed before its handshake, edge %0d", cyc); end

  // A2: the testbench, as the master on s_axis, obeys the same rule
  a2_s_hold: assert property (@(posedge aclk) disable iff (!aresetn)
               s_axis_tvalid && !s_axis_tready |=> s_axis_tvalid && $stable(s_beat))
    else begin n_assert_fail += 1; $display("ERROR: [A2] s_axis beat changed before its handshake, edge %0d", cyc); end

  // A3: TVALID is low during reset. Edge 0 is skipped: before the first edge the DUT has
  //     not seen reset yet, its registers are X in simulation (0 in hardware, INIT = 0)
  a3_reset_valid: assert property (@(posedge aclk) !aresetn && cyc != 0 |-> !m_axis_tvalid)
    else begin n_assert_fail += 1; $display("ERROR: [A3] m_axis_tvalid high during reset, edge %0d", cyc); end

  // A4: the handshake outputs are never X or Z out of reset
  a4_no_x: assert property (@(posedge aclk) disable iff (!aresetn)
             !$isunknown({m_axis_tvalid, s_axis_tready}))
    else begin n_assert_fail += 1; $display("ERROR: [A4] X/Z on m_axis_tvalid or s_axis_tready, edge %0d", cyc); end
`endif

  // --------------------------------------------------------------------------
  // Helpers
  // --------------------------------------------------------------------------
  function automatic logic [W-1:0] random_beat();
    logic [W-1:0] v = '0;
    for (int j = 0; j < W; j += 32) v = (v << 32) | W'($urandom);
    return v;
  endfunction

  // Master on s_axis: present a beat, hold it until the handshake (AXI rule), then let go.
  // When another send_beat follows at once, its TVALID = 1 overrides the 0 (back-to-back).
  task automatic send_beat(input logic [W-1:0] beat);
    s_beat        <= beat;
    s_axis_tvalid <= 1'b1;
    @(posedge aclk);
    while (!s_axis_tready) @(posedge aclk);
    s_axis_tvalid <= 1'b0;
  endtask

  task automatic start_test(input string name);
    phase      = name;
    ph_out     = 0;
    ph_first   = -1;
    ph_last    = -1;
    ph_lat_min = 1 << 30;
    ph_lat_max = -1;
    ph_fails   = errors + n_assert_fail;
    ph_t0      = $time;
  endtask

  task automatic end_test();
    string stats, verdict;
    if (ph_out == 0) stats = "no beat out";
    else stats = $sformatf("%0d beat(s) out, latency %0d..%0d cycle(s)", ph_out, ph_lat_min, ph_lat_max);
    if (errors + n_assert_fail == ph_fails) verdict = "OK";
    else                                    verdict = "FAILED";
    $display("[%s] %s, %0d..%0d ns -> %s", phase, stats, ph_t0, $time, verdict);
  endtask

  // Slave on m_axis: keep TREADY high until every beat inside the DUT has come out
  task automatic drain(input int max_cycles);
    m_axis_tready <= 1'b1;
    for (int k = 0; k < max_cycles && (sb_beat.size() != 0 || m_axis_tvalid); k++) @(posedge aclk);
    if (sb_beat.size() != 0) begin
      errors++;
      $display("ERROR: [%s] %0d beat(s) never came out", phase, sb_beat.size());
    end
  endtask

  task automatic check_reset_outputs();
    if (m_axis_tvalid !== 1'b0 || s_axis_tready !== 1'b0 || m_beat !== '0) begin
      errors++;
      $display("ERROR: [%s] outputs not 0 during reset (m_axis_tvalid=%b s_axis_tready=%b)",
               phase, m_axis_tvalid, s_axis_tready);
    end
  endtask

  // --------------------------------------------------------------------------
  // T3 stimulus. p_valid: chance per cycle that an idle master starts a beat
  // (it then holds the beat until the handshake). p_ready: chance per cycle that
  // m_axis_tready = 1. From the Python files, or from $urandom with +PV/+PR.
  // --------------------------------------------------------------------------
  logic [W-1:0] stim   [MAX_BEATS];
  logic         vsched [MAX_CYCLES];   // 1 = an idle master starts a beat in that cycle
  logic         rsched [MAX_CYCLES];   // m_axis_tready in that cycle
  bit           use_files;
  int           n_beats, pv, pr, t3_start;

  function automatic bit start_now();
    int idx = cyc - t3_start;
    if (!use_files)        return int'($urandom_range(99, 0)) < pv;
    if (idx >= MAX_CYCLES) return 1'b1;    // past the end of the schedule: always start
    return vsched[idx];
  endfunction

  function automatic bit ready_now();
    int idx = cyc - t3_start;
    if (!use_files)        return int'($urandom_range(99, 0)) < pr;
    if (idx >= MAX_CYCLES) return 1'b1;    // past the end of the schedule: always ready
    return rsched[idx];
  endfunction

  // --------------------------------------------------------------------------
  // Test sequence
  // --------------------------------------------------------------------------
  logic [W-1:0] beat_a, beat_b;

  initial begin
    if (!$value$plusargs("N_BEATS=%d", n_beats)) n_beats = 12;
    if (!$value$plusargs("PV=%d", pv))           pv      = 50;
    if (!$value$plusargs("PR=%d", pr))           pr      = 50;
    use_files = $test$plusargs("STIM_FILES");
    if (n_beats < 1 || n_beats > MAX_BEATS) $fatal(1, "N_BEATS must be 1..%0d", MAX_BEATS);
    if (pv < 1 || pv > 100 || pr < 1 || pr > 100) $fatal(1, "PV and PR must be 1..100");
    if (use_files) begin                   // files written by golden/skid_buffer_golden.py gen
      $readmemh("t3_beats.hex", stim, 0, n_beats - 1);
      $readmemb("t3_valid.txt", vsched);
      $readmemb("t3_ready.txt", rsched);
      if ($isunknown(stim[0]) || $isunknown(stim[n_beats-1]) || $isunknown(vsched[MAX_CYCLES-1])) begin
        errors++;
        $display("ERROR: T3 files missing or too short (need %0d beats, %0d cycles)", n_beats, MAX_CYCLES);
      end
    end
    if (use_files) $display("N_BEATS = %0d, T3 stimulus from files (Python)", n_beats);
    else           $display("N_BEATS = %0d, T3 stimulus from $urandom, PV = %0d%%, PR = %0d%%", n_beats, pv, pr);

    // T1a: outputs during reset ------------------------------------------------
    start_test("T1a outputs during reset");
    repeat (3) @(posedge aclk);
    #1 check_reset_outputs();
    end_test();
    @(negedge aclk) aresetn = 1'b1;        // release away from the active edge
    repeat (2) @(posedge aclk);            // TVALID may rise only after an edge that saw aresetn = 1

    // T2: no backpressure -------------------------------------------------------
    start_test("T2 no backpressure");
    m_axis_tready <= 1'b1;
    for (int i = 0; i < n_beats; i++) send_beat(random_beat());
    drain(50);
    $display("[%s] %0d beat(s) in %0d cycle(s) = %0.2f beat/cycle", phase, ph_out,
             ph_last - ph_first + 1, real'(ph_out) / real'(ph_last - ph_first + 1));
    if (ph_out != n_beats || ph_last - ph_first + 1 != n_beats || ph_lat_min != 1 || ph_lat_max != 1) begin
      errors++;
      $display("ERROR: [%s] expected %0d beats in %0d cycles, latency exactly 1", phase, n_beats, n_beats);
    end
    end_test();

    // T4a: TREADY toggles every cycle --------------------------------------------
    start_test("T4a TREADY toggles");
    fork
      for (int i = 0; i < n_beats; i++) send_beat(random_beat());
      while (ph_out < n_beats) begin
        m_axis_tready <= ~m_axis_tready;
        @(posedge aclk);
      end
    join
    drain(50);
    end_test();

    // T4b: TREADY falls in the cycle a beat arrives ------------------------------
    start_test("T4b in-flight beat");
    beat_a = random_beat();
    beat_a[USER0_BIT] = 1'b1;              // A: TUSER[0] = 1 (SOF)
    beat_a[LAST_BIT]  = 1'b0;
    beat_b = random_beat();
    beat_b[USER0_BIT] = 1'b0;
    beat_b[LAST_BIT]  = 1'b1;              // B: TLAST = 1 (EOL)
    m_axis_tready <= 1'b1;
    send_beat(beat_a);                     // A accepted: now in the output register (ONE)
    m_axis_tready <= 1'b0;                 // TREADY falls while B is on s_axis
    send_beat(beat_b);                     // B accepted at the next edge: ONE -> FULL
    repeat (4) @(posedge aclk);            // A must stay on m_axis, B in the skid register
    drain(10);                             // A, then B, each with its own SOF/EOL bit
    end_test();

    // T4c: long stall with a third beat waiting upstream -------------------------
    start_test("T4c long stall");
    m_axis_tready <= 1'b0;
    fork
      begin
        send_beat(random_beat());
        send_beat(random_beat());
        send_beat(random_beat());          // waits upstream while the DUT is FULL
      end
      begin
        repeat (20) @(posedge aclk);
        m_axis_tready <= 1'b1;
      end
    join
    drain(20);
    end_test();

    // T1b: asynchronous reset while FULL -----------------------------------------
    start_test("T1b reset while FULL");
    m_axis_tready <= 1'b0;
    send_beat(random_beat());
    send_beat(random_beat());              // now FULL
    @(negedge aclk);
    #2 aresetn = 1'b0;                     // reset between two clock edges
    #1 check_reset_outputs();              // asynchronous reset: outputs already 0
    sb_beat.delete();                      // reset discards the two stored beats
    sb_cyc.delete();
    repeat (3) @(posedge aclk);
    @(negedge aclk) aresetn = 1'b1;
    repeat (2) @(posedge aclk);
    m_axis_tready <= 1'b1;
    repeat (10) @(posedge aclk);           // no input now: any beat out is a ghost beat
    end_test();

    // T3: random TVALID / TREADY -------------------------------------------------
    start_test("T3 random");
    if (use_files) dump_fd = $fopen("out_t3.hex", "w");
    t3_start = cyc;
    fork
      for (int i = 0; i < n_beats; i++) begin
        while (!start_now()) @(posedge aclk);
        send_beat(use_files ? stim[i] : random_beat());
      end
      while (ph_out < n_beats) begin
        m_axis_tready <= ready_now();
        @(posedge aclk);
      end
    join
    drain(50);
    if (dump_fd != 0) begin
      $fclose(dump_fd);
      dump_fd = 0;
    end
    end_test();

    // Verdict -------------------------------------------------------------------
    if (sb_beat.size() != 0) begin
      errors++;
      $display("ERROR: %0d beat(s) still inside the DUT at the end", sb_beat.size());
    end
    if (full_entries == 0) begin
      errors++;
      $display("ERROR: coverage: the DUT never entered FULL");
    end
    $display("Summary: %0d beats in, %0d out, FULL entered %0d time(s), %0d stall cycle(s), %0d assertion failure(s)",
             n_in, n_out, full_entries, stall_cycles, n_assert_fail);
    if (errors == 0 && n_assert_fail == 0) $display("TEST PASSED");
    else $display("TEST FAILED: %0d error(s), %0d assertion failure(s)", errors, n_assert_fail);
    $finish;
  end

endmodule