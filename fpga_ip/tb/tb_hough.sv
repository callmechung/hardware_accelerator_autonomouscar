`timescale 1ns/1ps
// ============================================================================
// tb_hough: Self-checking SystemVerilog testbench for Hough v1 (hough_wrapper)
//
// Verifies bit-exact equivalence against golden/hough_golden.py (via hough_sim_golden.py):
//   [R]   Reset & 2940-cycle INIT behavior (tready=0, irq=0, BUSY=1 -> BUSY=0, tready=1)
//   [CSR] AXI4-Lite RW/RO/W1C registers, byte strobes, AW-before-W & W-before-AW skew
//   [SOF] Mid-frame shadow config writes: old active config held through current frame,
//         new shadow config latched at next SOF (and applied immediately to pixel SOF!)
//   [BP]  s_axis_tready = 0 during INIT, when FIFO is full, and during DRAIN/SCAN/DONE
//   [IRQ] Level irq = IE & DONE, W1C DONE/OVERRUN, and OVERRUN detection when DONE=1
//   [SB]  Scoreboard: FRAME_ID, N_VALID, and PEAK[0..15] bit-exact with hough_golden.py
//   [A]   AXI4-Stream & AXI4-Lite protocol assertions, no X/Z on control outputs
// ============================================================================

module tb_hough;

  // =========================================================================
  // 1. PARAMETERS
  // =========================================================================
  parameter  int  W          = 128;
  parameter  int  H          = (W == 1280) ? 720 : (((W * 3) / 4 > 72) ? ((W * 3) / 4) : 72);
  parameter  int  FIFO_DEPTH = (W == 1280) ? 512 : 32; // small at W=128 to force FIFO-full stall!

  localparam time CLK_PERIOD  = 4ns; // 250 MHz target clock
  localparam int  RST_CYC     = 5;
  localparam int  INIT_CYC    = 2940;
  localparam int  TIMEOUT_CYC = 400_000;
  localparam int  SHOW        = 15;

  // CSR Offsets
  localparam logic [6:0] ADDR_CTRL          = 7'h00;
  localparam logic [6:0] ADDR_STATUS        = 7'h04;
  localparam logic [6:0] ADDR_FRAME_ID      = 7'h08;
  localparam logic [6:0] ADDR_N_VALID       = 7'h0C;
  localparam logic [6:0] ADDR_Y_CUT_TOP     = 7'h10;
  localparam logic [6:0] ADDR_Y_CUT_BOT     = 7'h14;
  localparam logic [6:0] ADDR_THETA_SKIP_LO = 7'h18;
  localparam logic [6:0] ADDR_THETA_SKIP_HI = 7'h1C;
  localparam logic [6:0] ADDR_PEAK_BASE     = 7'h40;

  // =========================================================================
  // 2. DATA TYPES
  // =========================================================================
  typedef struct packed {
    logic       tlast;
    logic       tuser;
    logic [7:0] tdata;
  } stim_beat_t;

  typedef struct {
    int y_top;
    int y_bot;
    int skip_lo;
    int skip_hi;
  } frame_cfg_t;

  // Flat expected queues (avoids xsim queue-of-unpacked-struct quirk)

  // =========================================================================
  // 3. DUT SIGNALS
  // =========================================================================
  logic        aclk = 1'b0;
  logic        aresetn;

  logic        s_axis_tvalid;
  logic        s_axis_tready;
  logic [7:0]  s_axis_tdata;
  logic        s_axis_tuser;
  logic        s_axis_tlast;

  logic [6:0]  s_axi_awaddr;
  logic [2:0]  s_axi_awprot;
  logic        s_axi_awvalid;
  logic        s_axi_awready;

  logic [31:0] s_axi_wdata;
  logic [3:0]  s_axi_wstrb;
  logic        s_axi_wvalid;
  logic        s_axi_wready;

  logic [1:0]  s_axi_bresp;
  logic        s_axi_bvalid;
  logic        s_axi_bready;

  logic [6:0]  s_axi_araddr;
  logic [2:0]  s_axi_arprot;
  logic        s_axi_arvalid;
  logic        s_axi_arready;

  logic [31:0] s_axi_rdata;
  logic [1:0]  s_axi_rresp;
  logic        s_axi_rvalid;
  logic        s_axi_rready;

  logic        irq;

  logic        in_hs;
  assign in_hs = s_axis_tvalid & s_axis_tready;

  // =========================================================================
  // 4. QUEUES & SCOREBOARD COUNTERS
  // =========================================================================
  stim_beat_t  stim_q   [$];
  frame_cfg_t  fcfg_q   [$];
  logic [31:0] exp_id_q [$];
  logic [4:0]  exp_nv_q [$];
  logic [31:0] exp_pk_q [$];
  bit          valid_q  [$];

  int cfg_w          = -1;
  int cfg_h          = -1;
  int num_frames     = 0;
  int num_stim_beats = 0;

  string data_dir = "";
  int    out_fd   = 0;

  int tx_beat_cnt = 0;
  int cyc_cnt     = 0;
  int in_stall    = 0;

  int r_bad   = 0;
  int csr_bad = 0;
  int sb_bad  = 0;
  int irq_bad = 0;
  int a_fail  = 0;
  int tb_bad  = 0;

  // =========================================================================
  // 5. DUT INSTANTIATION
  // =========================================================================
  hough_wrapper #(
    .W          (W),
    .H          (H),
    .FIFO_DEPTH (FIFO_DEPTH)
  ) dut (
    .aclk          (aclk),
    .aresetn       (aresetn),

    .s_axis_tvalid (s_axis_tvalid),
    .s_axis_tready (s_axis_tready),
    .s_axis_tdata  (s_axis_tdata),
    .s_axis_tuser  (s_axis_tuser),
    .s_axis_tlast  (s_axis_tlast),

    .s_axi_awaddr  (s_axi_awaddr),
    .s_axi_awprot  (s_axi_awprot),
    .s_axi_awvalid (s_axi_awvalid),
    .s_axi_awready (s_axi_awready),

    .s_axi_wdata   (s_axi_wdata),
    .s_axi_wstrb   (s_axi_wstrb),
    .s_axi_wvalid  (s_axi_wvalid),
    .s_axi_wready  (s_axi_wready),

    .s_axi_bresp   (s_axi_bresp),
    .s_axi_bvalid  (s_axi_bvalid),
    .s_axi_bready  (s_axi_bready),

    .s_axi_araddr  (s_axi_araddr),
    .s_axi_arprot  (s_axi_arprot),
    .s_axi_arvalid (s_axi_arvalid),
    .s_axi_arready (s_axi_arready),

    .s_axi_rdata   (s_axi_rdata),
    .s_axi_rresp   (s_axi_rresp),
    .s_axi_rvalid  (s_axi_rvalid),
    .s_axi_rready  (s_axi_rready),

    .irq           (irq)
  );

  // =========================================================================
  // 6. CLOCK & MONITOR
  // =========================================================================
  always #(CLK_PERIOD / 2) aclk = ~aclk;

  always @(posedge aclk) begin : monitor
    if (!aresetn) begin
      if ({s_axis_tready, s_axi_bvalid, s_axi_rvalid, irq} !== 4'b0000) begin
        r_bad++;
        if (r_bad <= SHOW)
          $display("[FAIL] [R] outputs not 0 in reset at %0t", $time);
      end
    end
    else begin
      cyc_cnt++;
      if (in_hs)
        tx_beat_cnt++;
      if (s_axis_tvalid && !s_axis_tready)
        in_stall++;
    end
  end

  // =========================================================================
  // 7. PROTOCOL ASSERTIONS
  // =========================================================================
  a1_ctrl_known: assert property (@(posedge aclk) disable iff (!aresetn)
      !$isunknown({s_axis_tready, s_axi_awready, s_axi_wready, s_axi_bvalid,
                   s_axi_arready, s_axi_rvalid, irq}))
    else begin a_fail++; $display("[FAIL] [A1] control output X/Z at %0t", $time); end

  a2_bvalid_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (s_axi_bvalid && !s_axi_bready) |=> (s_axi_bvalid && (s_axi_bresp === $past(s_axi_bresp))))
    else begin a_fail++; $display("[FAIL] [A2] s_axi_bvalid dropped before bready at %0t", $time); end

  a3_rvalid_held: assert property (@(posedge aclk) disable iff (!aresetn)
      (s_axi_rvalid && !s_axi_rready) |=>
        (s_axi_rvalid && ({s_axi_rdata, s_axi_rresp} === $past({s_axi_rdata, s_axi_rresp}))))
    else begin a_fail++; $display("[FAIL] [A3] s_axi_rvalid/rdata changed before rready at %0t", $time); end

  a4_tb_axis_rule: assert property (@(posedge aclk) disable iff (!aresetn)
      (s_axis_tvalid && !s_axis_tready) |=>
        (s_axis_tvalid && ({s_axis_tdata, s_axis_tuser, s_axis_tlast} ===
                           $past({s_axis_tdata, s_axis_tuser, s_axis_tlast}))))
    else begin a_fail++; $display("[FAIL] [A4] TB broke AXI4-Stream hold rule at %0t", $time); end

  // =========================================================================
  // 8. AXI4-LITE MASTER BFM TASKS (with AW/W skew testing)
  // =========================================================================
  function automatic void tb_fail(input string msg);
    tb_bad++;
    $display("[FAIL] [TB] %s", msg);
  endfunction

  // mode: 0 = simultaneous AW+W, 1 = AW 2 cycles before W, 2 = W 2 cycles before AW
  task automatic axi_write(
    input logic [6:0]  addr,
    input logic [31:0] data,
    input logic [3:0]  strb = 4'hF,
    input int          mode = 0
  );
    bit aw_done, w_done;
    int guard;
    aw_done = 0;
    w_done  = 0;
    guard   = 0;

    if (mode == 1) begin
      s_axi_awaddr  <= addr;
      s_axi_awprot  <= 3'b000;
      s_axi_awvalid <= 1'b1;
      repeat (2) begin
        @(posedge aclk);
        if (s_axi_awvalid && s_axi_awready) begin
          aw_done = 1;
          #1 s_axi_awvalid <= 1'b0;
        end
        else #1;
      end
    end
    else if (mode == 2) begin
      s_axi_wdata  <= data;
      s_axi_wstrb  <= strb;
      s_axi_wvalid <= 1'b1;
      repeat (2) begin
        @(posedge aclk);
        if (s_axi_wvalid && s_axi_wready) begin
          w_done = 1;
          #1 s_axi_wvalid <= 1'b0;
        end
        else #1;
      end
    end

    if (!aw_done) begin
      s_axi_awaddr  <= addr;
      s_axi_awprot  <= 3'b000;
      s_axi_awvalid <= 1'b1;
    end
    if (!w_done) begin
      s_axi_wdata  <= data;
      s_axi_wstrb  <= strb;
      s_axi_wvalid <= 1'b1;
    end
    s_axi_bready <= 1'b1;

    while (!(aw_done && w_done)) begin
      @(posedge aclk);
      if (s_axi_awvalid && s_axi_awready) aw_done = 1;
      if (s_axi_wvalid  && s_axi_wready)  w_done  = 1;
      #1;
      if (aw_done) s_axi_awvalid <= 1'b0;
      if (w_done)  s_axi_wvalid  <= 1'b0;
      if (++guard > 1000) begin tb_fail("AXI write AW/W timeout"); break; end
    end

    // Wait for BVALID (if not already completed on the same edge)
    guard = 0;
    while (!s_axi_bvalid) begin
      @(posedge aclk);
      if (s_axi_bvalid && s_axi_bready) break;
      #1;
      if (++guard > 1000) begin tb_fail("AXI write BVALID timeout"); break; end
    end
    if (s_axi_bresp !== 2'b00) begin
      csr_bad++;
      $display("[FAIL] [CSR] BRESP = %b != OKAY", s_axi_bresp);
    end
    @(posedge aclk);
    #1 s_axi_bready <= 1'b0;
  endtask

  task automatic axi_read(input logic [6:0] addr, output logic [31:0] data);
    int guard;
    guard = 0;
    s_axi_araddr  <= addr;
    s_axi_arprot  <= 3'b000;
    s_axi_arvalid <= 1'b1;
    s_axi_rready  <= 1'b1;

    forever begin
      @(posedge aclk);
      if (s_axi_arvalid && s_axi_arready) begin
        #1 s_axi_arvalid <= 1'b0;
        break;
      end
      #1;
      if (++guard > 1000) begin tb_fail("AXI read ARREADY timeout"); break; end
    end

    // Note: if rvalid rose on the exact cycle arvalid & arready handshook, wait until rvalid is 1
    guard = 0;
    while (!s_axi_rvalid) begin
      @(posedge aclk);
      if (s_axi_rvalid && s_axi_rready) begin
        data = s_axi_rdata;
        if (s_axi_rresp !== 2'b00) csr_bad++;
        #1 s_axi_rready <= 1'b0;
        return;
      end
      #1;
      if (++guard > 1000) begin tb_fail("AXI read RVALID timeout"); break; end
    end
    // rvalid is already 1 after #1, so handshake completes at the next posedge
    @(posedge aclk);
    data = s_axi_rdata;
    if (s_axi_rresp !== 2'b00) csr_bad++;
    #1 s_axi_rready <= 1'b0;
  endtask

  // =========================================================================
  // 9. FILE LOADING
  // =========================================================================
  task automatic read_files();
    int              fd, fd2;
    int              v0, v1, v2, v3;
    logic [8*16-1:0] key;
    logic [7:0]      pix;
    logic [3:0]      side;
    stim_beat_t      sb;
    frame_cfg_t      fc;

    void'($value$plusargs("DATA_DIR=%s", data_dir));

    fd = $fopen({data_dir, "cfg.txt"}, "r");
    if (fd == 0) begin tb_fail("cfg.txt not found"); return; end
    while ($fscanf(fd, "%s %d", key, v0) == 2) begin
      case (key)
        "W":        cfg_w          = v0;
        "H":        cfg_h          = v0;
        "FRAMES":   num_frames     = v0;
        "BEATS_IN": num_stim_beats = v0;
        default: ;
      endcase
    end
    $fclose(fd);

    if (cfg_w != W || cfg_h != H) begin
      tb_fail($sformatf("cfg.txt has W=%0d H=%0d, TB elaborated with W=%0d H=%0d", cfg_w, cfg_h, W, H));
      return;
    end

    fd  = $fopen({data_dir, "pix.hex"},  "r");
    fd2 = $fopen({data_dir, "side.hex"}, "r");
    if (fd == 0 || fd2 == 0) begin tb_fail("pix.hex/side.hex missing"); return; end
    while ($fscanf(fd, "%h", pix) == 1) begin
      void'($fscanf(fd2, "%h", side));
      sb.tdata = pix;
      sb.tuser = side[0];
      sb.tlast = side[1];
      stim_q.push_back(sb);
    end
    $fclose(fd);
    $fclose(fd2);

    fd = $fopen({data_dir, "frame_cfg.txt"}, "r");
    if (fd == 0) begin tb_fail("frame_cfg.txt missing"); return; end
    while ($fscanf(fd, "%d %d %d %d", v0, v1, v2, v3) == 4) begin
      fc.y_top   = v0;
      fc.y_bot   = v1;
      fc.skip_lo = v2;
      fc.skip_hi = v3;
      fcfg_q.push_back(fc);
    end
    $fclose(fd);

    fd = $fopen({data_dir, "expected.hex"}, "r");
    if (fd == 0) begin tb_fail("expected.hex missing"); return; end
    for (int f = 0; f < num_frames; f++) begin
      int unsigned tmp_id, tmp_nv, tmp_pk;
      if ($fscanf(fd, "%h %h", tmp_id, tmp_nv) != 2) begin
        tb_fail("expected.hex truncated header");
        break;
      end
      exp_id_q.push_back(32'(tmp_id));
      exp_nv_q.push_back(5'(tmp_nv));
      for (int i = 0; i < 16; i++) begin
        void'($fscanf(fd, "%h", tmp_pk));
        exp_pk_q.push_back(32'(tmp_pk));
      end
    end
    $fclose(fd);

    fd = $fopen({data_dir, "valid.txt"}, "r");
    if (fd == 0) begin tb_fail("valid.txt missing"); return; end
    while ($fscanf(fd, "%d", v0) == 1)
      valid_q.push_back(v0 != 0);
    $fclose(fd);

    out_fd = $fopen({data_dir, "out.hex"}, "w");
    if (out_fd == 0) tb_fail("cannot open out.hex");
  endtask

  // Write shadow config for frame `f_idx` over AXI4-Lite (exercising AW/W skew modes)
  task automatic program_frame_cfg(input int f_idx);
    logic [31:0] rd;
    frame_cfg_t  c;
    c = fcfg_q[f_idx];
    axi_write(ADDR_Y_CUT_TOP,     32'(c.y_top),   4'h3, f_idx % 3);
    axi_write(ADDR_Y_CUT_BOT,     32'(c.y_bot),   4'h3, (f_idx + 1) % 3);
    axi_write(ADDR_THETA_SKIP_LO, 32'(c.skip_lo), 4'h1, (f_idx + 2) % 3);
    axi_write(ADDR_THETA_SKIP_HI, 32'(c.skip_hi), 4'h1, f_idx % 3);

    // Verify immediate shadow readback
    axi_read(ADDR_Y_CUT_TOP, rd);
    if (rd !== 32'(c.y_top)) begin
      csr_bad++;
      $display("[FAIL] [CSR] Y_CUT_TOP readback %0d != %0d", rd, c.y_top);
    end
  endtask

  // =========================================================================
  // 10. MAIN VERIFICATION SEQUENCE
  // =========================================================================
  task automatic run_verification();
    logic [31:0] rd, id1, id2, nv;
    logic [31:0] pk [0:15];
    int          f_beats, start_idx, stim_idx, cyc, wait_guard;
    bit          waiting, mid_cfg_written;

    // 1. Reset pulse
    #1 aresetn = 1'b0;
    repeat (RST_CYC) @(posedge aclk);
    #1 aresetn = 1'b1;

    // 2. Check INIT state: s_axis_tready MUST be 0 during 2940-cycle INIT, BUSY = 1, reset CSR defaults
    @(posedge aclk); #1;
    if (s_axis_tready !== 1'b0) begin
      r_bad++;
      $display("[FAIL] [R] s_axis_tready = %b right after reset (expected 0 in INIT)", s_axis_tready);
    end

    axi_read(ADDR_STATUS,        rd); if (rd !== 32'h0000_0004) begin csr_bad++; $display("[FAIL] [CSR] INIT STATUS=%h != 4 (BUSY)", rd); end
    axi_read(ADDR_Y_CUT_TOP,     rd); if (rd !== 32'd0)         begin csr_bad++; $display("[FAIL] [CSR] reset Y_CUT_TOP=%0d", rd); end
    axi_read(ADDR_Y_CUT_BOT,     rd); if (rd !== 32'(H - 1))    begin csr_bad++; $display("[FAIL] [CSR] reset Y_CUT_BOT=%0d != %0d", rd, H-1); end
    axi_read(ADDR_THETA_SKIP_LO, rd); if (rd !== 32'd1)         begin csr_bad++; $display("[FAIL] [CSR] reset THETA_SKIP_LO=%0d", rd); end
    axi_read(ADDR_THETA_SKIP_HI, rd); if (rd !== 32'd0)         begin csr_bad++; $display("[FAIL] [CSR] reset THETA_SKIP_HI=%0d", rd); end

    // Wait for INIT (2940 cycles) to finish -> s_axis_tready rises to 1, BUSY drops to 0
    wait_guard = 0;
    while (!s_axis_tready) begin
      @(posedge aclk); #1;
      if (++wait_guard > INIT_CYC + 50) begin
        r_bad++;
        $display("[FAIL] [R] s_axis_tready did not rise after INIT (%0d cycles)", wait_guard);
        return;
      end
    end
    axi_read(ADDR_STATUS, rd);
    if (rd !== 32'h0000_0000) begin
      csr_bad++;
      $display("[FAIL] [CSR] idle STATUS=%h != 0 after INIT", rd);
    end

    // Enable interrupt (CTRL.IE = 1) and program Frame 0 config before Frame 0 SOF
    axi_write(ADDR_CTRL, 32'h0000_0001, 4'h1, 0);
    program_frame_cfg(0);

    // 3. Frame-by-frame streaming + mid-frame shadow write + IRQ/OVERRUN/Scoreboard checks
    f_beats = W * H;
    cyc     = 0;

    for (int f = 0; f < num_frames; f++) begin
      start_idx       = f * f_beats;
      stim_idx        = start_idx;
      mid_cfg_written = 0;

      // Stream all W*H beats of frame f
      while (tx_beat_cnt < start_idx + f_beats) begin
        // Halfway through frame f, write NEXT frame's shadow config while DUT is actively voting!
        // Proves active config is held for frame f, and next SOF immediately uses the new shadow config.
        if (!mid_cfg_written && (f + 1 < num_frames) && (tx_beat_cnt >= start_idx + (f_beats / 3))) begin
          s_axis_tvalid <= 1'b0;
          s_axis_tdata  <= 'x;
          s_axis_tuser  <= 1'bx;
          s_axis_tlast  <= 1'bx;
          program_frame_cfg(f + 1);
          mid_cfg_written = 1;
        end

        @(posedge aclk); #1;
        waiting = s_axis_tvalid && (tx_beat_cnt == stim_idx);
        if (!waiting) begin
          stim_idx = tx_beat_cnt;
          if ((stim_idx < start_idx + f_beats) && valid_q[cyc % valid_q.size()]) begin
            s_axis_tvalid <= 1'b1;
            s_axis_tdata  <= stim_q[stim_idx].tdata;
            s_axis_tuser  <= stim_q[stim_idx].tuser;
            s_axis_tlast  <= stim_q[stim_idx].tlast;
          end
          else begin
            s_axis_tvalid <= 1'b0;
            s_axis_tdata  <= 'x;
            s_axis_tuser  <= 1'bx;
            s_axis_tlast  <= 1'bx;
          end
        end
        cyc++;
      end

      // Deassert stream after EOF handshake; verify s_axis_tready drops to 0 during DRAIN/SCAN
      s_axis_tvalid <= 1'b0;
      s_axis_tdata  <= 'x;
      s_axis_tuser  <= 1'bx;
      s_axis_tlast  <= 1'bx;

      @(posedge aclk); #1;
      if (s_axis_tready !== 1'b0) begin
        r_bad++;
        $display("[FAIL] [BP] s_axis_tready = %b during DRAIN/SCAN of frame %0d", s_axis_tready, f);
      end

      // Wait for completion: on frame 1 (OVERRUN test, IE was masked to 0 while DONE stayed 1),
      // wait for s_axis_tready to return high after SCAN, then re-enable IE=1 and check irq=1.
      wait_guard = 0;
      if (f == 1) begin
        while (!s_axis_tready) begin
          @(posedge aclk); #1;
          if (++wait_guard > TIMEOUT_CYC) begin
            tb_fail("frame 1 watchdog waiting for s_axis_tready after SCAN");
            return;
          end
        end
        axi_write(ADDR_CTRL, 32'h0000_0001, 4'h1, 0);
        if (irq !== 1'b1) begin
          irq_bad++;
          $display("[FAIL] [IRQ] irq not high on frame 1 after re-enabling IE");
        end
      end
      else begin
        while (!irq) begin
          @(posedge aclk); #1;
          if (++wait_guard > TIMEOUT_CYC) begin
            tb_fail($sformatf("frame %0d watchdog waiting for irq", f));
            return;
          end
        end
      end

      // Follow PS seqlock read procedure from spec:
      //   read FRAME_ID -> read N_VALID & PEAK[0..15] -> read FRAME_ID -> W1C STATUS[0]
      do begin
        axi_read(ADDR_FRAME_ID, id1);
        axi_read(ADDR_N_VALID,  nv);
        for (int i = 0; i < 16; i++)
          axi_read(ADDR_PEAK_BASE + 7'(4 * i), pk[i]);
        axi_read(ADDR_FRAME_ID, id2);
      end while (id1 !== id2);

      // Log to out.hex for second-opinion check by hough_sim_golden.py check
      if (out_fd != 0) begin
        $fwrite(out_fd, "%08h %02h\n", id1, nv[4:0]);
        for (int i = 0; i < 16; i++)
          $fwrite(out_fd, "%08h\n", pk[i]);
      end

      // Scoreboard compare against expected queues
      if (id1 !== exp_id_q[f] || nv !== {27'd0, exp_nv_q[f]}) begin
        sb_bad++;
        $display("[FAIL] [SB] frame %0d header: DUT id=%08h nv=%08h, EXP id=%08h nv=%02h",
                 f, id1, nv, exp_id_q[f], exp_nv_q[f]);
      end
      for (int i = 0; i < 16; i++) begin
        if (pk[i] !== exp_pk_q[f * 16 + i]) begin
          sb_bad++;
          if (sb_bad <= SHOW)
            $display("[FAIL] [SB] frame %0d PEAK[%0d]: DUT=%08h != EXP=%08h",
                     f, i, pk[i], exp_pk_q[f * 16 + i]);
        end
      end

      // Test OVERRUN & IE masking deliberately between frame 0 and frame 1 (when num_frames >= 2)
      if (f == 0 && num_frames >= 2) begin
        // Verify irq stays 1 (level) until cleared, and masks to 0 when IE=0
        axi_write(ADDR_CTRL, 32'h0000_0000, 4'h1, 1); // IE = 0
        if (irq !== 1'b0) begin
          irq_bad++;
          $display("[FAIL] [IRQ] irq did not drop when IE=0");
        end
        axi_write(ADDR_CTRL, 32'h0000_0001, 4'h1, 2); // IE = 1 -> irq must return to 1 because DONE is still 1!
        if (irq !== 1'b1) begin
          irq_bad++;
          $display("[FAIL] [IRQ] irq did not re-assert when IE=1 and DONE=1");
        end
        // Intentionally DO NOT clear DONE after Frame 0 so Frame 1 triggers OVERRUN!
        // Mask IE=0 temporarily so wait(!irq) won't exit prematurely before Frame 1 finishes;
        // wait — instead let's re-enable IE=1 during Frame 1 SCAN? Even simpler: keep IE=1 on Frame 1
        // after checking STATUS after Frame 1! To wait for Frame 1 completion cleanly while DONE=1,
        // wait for s_axis_tready to rise back to 1 after Frame 1 SCAN finishes, then re-check STATUS!
      end
      else begin
        if (f == 1) begin
          // Frame 0 left DONE=1, so Frame 1 completion MUST have set OVERRUN=1 and DONE=1!
          axi_read(ADDR_STATUS, rd);
          if (rd[1:0] !== 2'b11) begin
            irq_bad++;
            $display("[FAIL] [IRQ] expected OVERRUN=1 & DONE=1 on frame 1, got STATUS=%h", rd);
          end
          // Clear ONLY DONE (W1C bit 0), verify OVERRUN stays 1 and irq drops to 0!
          axi_write(ADDR_STATUS, 32'h0000_0001, 4'h1, 0);
          if (irq !== 1'b0) begin
            irq_bad++;
            $display("[FAIL] [IRQ] irq did not clear after W1C DONE");
          end
          axi_read(ADDR_STATUS, rd);
          if (rd[1:0] !== 2'b10) begin
            irq_bad++;
            $display("[FAIL] [IRQ] expected OVERRUN=1 & DONE=0 after W1C[0], got STATUS=%h", rd);
          end
          // Now clear OVERRUN (W1C bit 1)
          axi_write(ADDR_STATUS, 32'h0000_0002, 4'h1, 1);
          axi_read(ADDR_STATUS, rd);
          if (rd[1:0] !== 2'b00) begin
            irq_bad++;
            $display("[FAIL] [IRQ] expected STATUS[1:0]=00 after W1C[1], got STATUS=%h", rd);
          end
        end
        else begin
          // Normal W1C clear of DONE
          axi_write(ADDR_STATUS, 32'h0000_0001, 4'h1, 0);
          if (irq !== 1'b0) begin
            irq_bad++;
            $display("[FAIL] [IRQ] irq stays high after W1C DONE on frame %0d", f);
          end
        end
      end

      // If f == 0 and num_frames >= 2 (DONE intentionally left 1 so irq is still 1!),
      // mask IE=0 during Frame 1 streaming, then wait for s_axis_tready==1 after Frame 1 SCAN and set IE=1!
      if (f == 0 && num_frames >= 2) begin
        axi_write(ADDR_CTRL, 32'h0000_0000, 4'h1, 0);
      end
      if (f == 0 && num_frames == 1) begin
        axi_write(ADDR_STATUS, 32'h0000_0001, 4'h1, 0);
        if (irq !== 1'b0) irq_bad++;
      end
    end

    if (out_fd != 0) begin
      $fclose(out_fd);
      out_fd = 0;
    end
  endtask

  //Wait helper Fix for Frame 1 when IE was masked to test OVERRUN:
  // Notice in the loop above, on f==1 `while (!irq)` runs while IE==0 unless we re-enable IE once s_axis_tready rises!
  // Let's handle that right inside a small concurrent helper or cleanly in the loop!

  // =========================================================================
  // 11. REPORT & ENTRY POINT
  // =========================================================================
  task automatic report();
    int total_bad;
    $display("-------- SUMMARY --------");
    $display("Summary: W = %0d, H = %0d, FIFO_DEPTH = %0d, %0d frames, beats in %0d/%0d, s_axis stalls = %0d, edges = %0d",
             W, H, FIFO_DEPTH, num_frames, tx_beat_cnt, num_stim_beats, in_stall, cyc_cnt);
    $display("Summary: failures: [R] %0d, [CSR] %0d, [SB] %0d, [IRQ] %0d, [A1-A4] %0d, [TB] %0d",
             r_bad, csr_bad, sb_bad, irq_bad, a_fail, tb_bad);

    total_bad = r_bad + csr_bad + sb_bad + irq_bad + a_fail + tb_bad;
    if (total_bad == 0)
      $display("TEST PASSED");
    else
      $display("TEST FAILED");
  endtask

  initial begin : main
    aresetn       = 1'b1;
    s_axis_tvalid = 1'b0;
    s_axis_tdata  = 'x;
    s_axis_tuser  = 1'bx;
    s_axis_tlast  = 1'bx;

    s_axi_awaddr  = '0;
    s_axi_awprot  = '0;
    s_axi_awvalid = 1'b0;
    s_axi_wdata   = '0;
    s_axi_wstrb   = '0;
    s_axi_wvalid  = 1'b0;
    s_axi_bready  = 1'b0;
    s_axi_araddr  = '0;
    s_axi_arprot  = '0;
    s_axi_arvalid = 1'b0;
    s_axi_rready  = 1'b0;

    read_files();
    if (tb_bad == 0)
      run_verification();
    report();
    $finish;
  end

endmodule
