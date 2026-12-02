`timescale 1ns/1ps

module skid_buffer #(
    parameter DATA_BYTES    = 32,   // data bus width in bytes
    parameter ID_W          = 8,
    parameter DEST_W        = 4,
    parameter USER_W        = 10   // users bit configuration
  ) (
    // global signal
    input logic aclk,
    input logic aresetn,
    // slave interface to master
    input logic s_axis_tvalid,
    input logic [8*DATA_BYTES-1 : 0]s_axis_tdata,
    output logic                    s_axis_tready,

    input logic [DATA_BYTES-1 : 0]  s_axis_tstrb,
    input logic [DATA_BYTES-1 : 0]  s_axis_tkeep,
    input logic                     s_axis_tlast,
    input logic [ID_W-1 : 0]        s_axis_tid,
    input logic [DEST_W-1 : 0]      s_axis_tdest,
    input logic [USER_W-1 : 0]      s_axis_tuser,

    // master interface to slave
    output logic                    m_axis_tvalid,
    output logic [8*DATA_BYTES-1 : 0] m_axis_tdata,
    input logic                     m_axis_tready,

    output logic [DATA_BYTES-1 : 0] m_axis_tstrb,
    output logic [DATA_BYTES-1 : 0] m_axis_tkeep,
    output logic                    m_axis_tlast,
    output logic [ID_W-1 : 0]       m_axis_tid,
    output logic [DEST_W-1 : 0]     m_axis_tdest,
    output logic [USER_W-1 : 0]     m_axis_tuser
  );

  localparam int W = 8*DATA_BYTES          // tdata
             + 2*DATA_BYTES          // tstrb + tkeep
             + 1                     // tlast
             + ID_W + DEST_W + USER_W;

  logic [W-1:0] s_payload;      // beat come from master
  logic [W-1:0] buffer_data;    // output register: drives data to slave
  logic [W-1:0] skid_data;      // skid register

  assign s_payload = {s_axis_tuser, s_axis_tdest, s_axis_tid, s_axis_tlast,
                      s_axis_tkeep, s_axis_tstrb, s_axis_tdata};

  // -----------------------------------------
  //                    FSM
  // -----------------------------------------


  typedef enum logic [1:0] {
            EMPTY   = 2'b00,    // no beat
            ONE     = 2'b01,    // 1 beat
            FULL    = 2'b10     // stall: 1 beat in buffer + 1 beat in skid
          } state_t;

  state_t state, next_state;
  logic tready_reg;

  logic in_hs;                  // handshake on s_axis: master -> skid buffer
  logic out_hs;                 // handshake on m_axis: skid buffer -> slave

  assign in_hs = s_axis_tvalid & tready_reg;
  assign out_hs = (state != EMPTY) & m_axis_tready;

  // state register + tready register
  always_ff @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
      state <= EMPTY;
      tready_reg <= 1'b0;
    end
    else begin
      state <= next_state;
      tready_reg <= (next_state != FULL);
    end
  end

  // next-state logic
  always_comb begin
    next_state = state;

    case (state)
      EMPTY:
        if (in_hs)
          next_state = ONE;
      ONE: begin
        if (in_hs && !out_hs)
          next_state = FULL; // stall
        else if (!in_hs && out_hs)
          next_state = EMPTY; // last beat done
      end
      FULL:
        if (out_hs)
          next_state = ONE; // resume: skid beat moves out
      default:
        next_state = EMPTY;
    endcase
  end

  // data registers
  always_ff @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
      buffer_data <= '0;
      skid_data   <= '0;
    end
    else begin
      case (state)
        EMPTY: if (in_hs) buffer_data <= s_payload;
        ONE: begin
            if (in_hs) begin
                if (out_hs) buffer_data <= s_payload;   // 1 in + 1 out
                else        skid_data   <= s_payload;   // stall
            end
        end
        FULL: if (out_hs) buffer_data <= skid_data;
        default: ;
      endcase
    end
  end

  // outputs
  assign s_axis_tready = tready_reg;
  assign m_axis_tvalid = (state != EMPTY);
  assign {m_axis_tuser, m_axis_tdest, m_axis_tid, m_axis_tlast,
          m_axis_tkeep, m_axis_tstrb, m_axis_tdata} = buffer_data;

endmodule
