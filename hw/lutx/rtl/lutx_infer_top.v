// LUTX inference top (Phase 3 CSR-top + DMA): runs a full multi-layer binary
// inference end-to-end, driven only by CSRs + a memory-master port -- exactly
// what the LUTOS kernel does.  On start it:
//   1. reads the descriptor at MODEL_DESC (num_layers, num_inputs, num_classes,
//      group_size, then per-layer {width, conn_addr, tt_addr}),
//   2. for each layer, DMAs connectivity + truth tables into the layer engine's
//      BRAMs, loads the input activations (image bits for layer 0, previous
//      layer's output bits otherwise), and runs the engine,
//   3. runs the class head (per-group popcount + argmax),
//   4. writes the predicted class to OUT_ADDR and raises done.
//
// Memory master: single-outstanding handshake (stb until ack).  Descriptor and
// buffers are word (32-bit) data at byte addresses.  Reuses lutx_layer_infer,
// which is already proven bit-exact against the golden model.
`default_nettype none

module lutx_infer_top #(
    parameter integer MAXN = 2048,
    parameter integer AW   = 16
) (
    input  wire clk, rst,
    // CSRs (driven by the SoC's CSR block / the kernel)
    input  wire        start,
    input  wire [31:0] model_desc,
    input  wire [31:0] in_addr,
    input  wire [31:0] out_addr,
    output reg         busy,
    output reg         done,
    // memory master (to DRAM)
    output reg         mem_stb,
    output reg         mem_we,
    output reg  [31:0] mem_adr,
    output reg  [31:0] mem_dat_w,
    input  wire        mem_ack,
    input  wire [31:0] mem_dat_r
);
    // ---- layer inference engine (verified) ----
    reg         e_load_en;
    reg  [1:0]  e_load_bank;
    reg  [AW-1:0] e_load_addr;
    reg  [31:0] e_load_data;
    reg  [AW-1:0] e_num;
    reg         e_start;
    wire        e_busy, e_done;
    wire [31:0] e_cycles;
    reg  [AW-1:0] e_rd_addr;
    wire        e_rd_data;
    lutx_layer_infer #(.MAXN(MAXN), .AW(AW)) eng (
        .clk(clk), .rst(rst),
        .load_en(e_load_en), .load_bank(e_load_bank),
        .load_addr(e_load_addr), .load_data(e_load_data),
        .num_neurons(e_num), .start(e_start), .busy(e_busy), .done(e_done),
        .cycles(e_cycles), .rd_addr(e_rd_addr), .rd_data(e_rd_data));

    // ---- descriptor / loop state ----
    reg [31:0] num_layers, num_inputs, num_classes, group_size;
    reg [31:0] width, conn_addr, tt_addr, prev_width;
    reg [AW-1:0] li;          // layer index
    reg [AW-1:0] k;           // element counter

    // class head
    reg [31:0] acc, gcnt, cls, maxcnt, maxcls;

    // memory read micro-op: set rd_ptr + ret, go S_MEMRD, result in rd_word
    reg [31:0] rd_ptr, rd_word;
    reg [7:0]  ret;

    localparam  S_IDLE=0, S_HDR=1, S_HDR_W=2, S_REC=3, S_REC_W=4,
                S_CONN=5, S_CONN_W=6, S_TT=7, S_TT_W=8,
                S_AIN0=9, S_AIN0_W=10, S_AINC=11, S_RUN=12, S_RUNW=13,
                S_NEXT=14, S_HEAD=15, S_WROUT=16, S_WROUT_W=17, S_DONE=18,
                S_MEMRD=100, S_MEMWR=101;
    reg [7:0] state;
    reg [2:0] hidx;           // header word index

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 0; done <= 0;
            mem_stb <= 0; mem_we <= 0; e_load_en <= 0; e_start <= 0;
        end else begin
            e_load_en <= 0; e_start <= 0;       // default: single-cycle pulses
            case (state)
            // ---------- shared memory read ----------
            S_MEMRD: begin
                if (!mem_stb) begin
                    mem_adr <= rd_ptr; mem_we <= 0; mem_stb <= 1;
                end else if (mem_ack) begin
                    rd_word <= mem_dat_r; mem_stb <= 0; state <= ret;
                end
            end
            S_MEMWR: begin
                if (!mem_stb) begin
                    mem_adr <= rd_ptr; mem_dat_w <= rd_word;
                    mem_we <= 1; mem_stb <= 1;
                end else if (mem_ack) begin
                    mem_stb <= 0; mem_we <= 0; state <= ret;
                end
            end
            // ---------- control ----------
            S_IDLE: if (start) begin
                busy <= 1; done <= 0; hidx <= 0; state <= S_HDR;
            end
            // read 4 header words
            S_HDR: begin rd_ptr <= model_desc + (hidx<<2); ret <= S_HDR_W;
                         state <= S_MEMRD; end
            S_HDR_W: begin
                case (hidx)
                    0: num_layers  <= rd_word;
                    1: num_inputs  <= rd_word;
                    2: num_classes <= rd_word;
                    3: group_size  <= rd_word;
                endcase
                if (hidx == 3) begin li <= 0; state <= S_REC; end
                else begin hidx <= hidx + 1; state <= S_HDR; end
            end
            // read this layer's 3-word record {width, conn_addr, tt_addr}
            S_REC: begin rd_ptr <= model_desc + 32'd16 + li*32'd12; ret <= S_REC_W;
                         k <= 0; state <= S_MEMRD; end
            S_REC_W: begin
                case (k[1:0])
                    0: begin width <= rd_word; rd_ptr <= model_desc+32'd16+li*32'd12+32'd4;
                             k <= 1; state <= S_MEMRD; end
                    1: begin conn_addr <= rd_word; rd_ptr <= model_desc+32'd16+li*32'd12+32'd8;
                             k <= 2; state <= S_MEMRD; end
                    2: begin tt_addr <= rd_word; k <= 0; state <= S_CONN; end
                endcase
            end
            // DMA connectivity -> engine bank 0
            S_CONN: if (k == width[AW-1:0]) begin k <= 0; state <= S_TT; end
                    else begin rd_ptr <= conn_addr + (k<<2); ret <= S_CONN_W;
                               state <= S_MEMRD; end
            S_CONN_W: begin
                e_load_en <= 1; e_load_bank <= 2'd0; e_load_addr <= k;
                e_load_data <= rd_word; k <= k + 1; state <= S_CONN;
            end
            // DMA truth tables -> engine bank 1
            S_TT: if (k == width[AW-1:0]) begin k <= 0; state <= S_AIN0; end
                  else begin rd_ptr <= tt_addr + (k<<2); ret <= S_TT_W;
                             state <= S_MEMRD; end
            S_TT_W: begin
                e_load_en <= 1; e_load_bank <= 2'd1; e_load_addr <= k;
                e_load_data <= rd_word; k <= k + 1; state <= S_TT;
            end
            // load input activations: layer 0 from DRAM, else from prev aout
            S_AIN0: if (li != 0) begin k <= 0; state <= S_AINC; end
                    else if (k == num_inputs[AW-1:0]) begin state <= S_RUN; end
                    else begin rd_ptr <= in_addr + (k<<2); ret <= S_AIN0_W;
                               state <= S_MEMRD; end
            S_AIN0_W: begin
                e_load_en <= 1; e_load_bank <= 2'd2; e_load_addr <= k;
                e_load_data <= rd_word; k <= k + 1; state <= S_AIN0;
            end
            // copy previous layer's output bits (engine aout) into ain
            S_AINC: begin
                if (k == prev_width[AW-1:0]) begin state <= S_RUN; end
                else begin
                    e_load_en <= 1; e_load_bank <= 2'd2; e_load_addr <= k;
                    e_load_data <= {31'b0, e_rd_data};   // aout[k] (e_rd_addr=k)
                    k <= k + 1;
                end
            end
            // run the layer engine, then wait for it to finish
            S_RUN: begin e_num <= width[AW-1:0]; e_start <= 1; state <= S_RUNW; end
            S_RUNW: if (!e_start && !e_busy && e_done) begin
                        prev_width <= width; state <= S_NEXT;
                    end
            S_NEXT: if (li + 1 == num_layers[AW-1:0]) begin
                        // class head over the last layer's outputs
                        k <= 0; acc <= 0; gcnt <= 0; cls <= 0;
                        maxcnt <= 0; maxcls <= 0; state <= S_HEAD;
                    end else begin li <= li + 1; state <= S_REC; end
            // class head: per-group popcount + argmax over prev_width outputs
            S_HEAD: if (k == prev_width[AW-1:0]) begin
                        state <= S_WROUT;
                    end else begin
                        acc <= acc + e_rd_data;          // e_rd_addr=k (below)
                        gcnt <= gcnt + 1;
                        if (gcnt + 1 == group_size) begin
                            if (acc + e_rd_data > maxcnt) begin
                                maxcnt <= acc + e_rd_data; maxcls <= cls;
                            end
                            acc <= 0; gcnt <= 0; cls <= cls + 1;
                        end
                        k <= k + 1;
                    end
            S_WROUT: begin rd_ptr <= out_addr; rd_word <= maxcls; ret <= S_DONE;
                           state <= S_MEMWR; end
            S_DONE: begin busy <= 0; done <= 1; state <= S_IDLE; end
            default: state <= S_IDLE;
            endcase
        end
    end

    // engine read address: during AINC/HEAD we read aout[k]
    always @(*) e_rd_addr = k;
endmodule
`default_nettype wire
