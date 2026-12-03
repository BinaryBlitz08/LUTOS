// LUTX single-layer binary-inference engine (Phase 3 integration).
// Streams N neurons through one inference PE, time-multiplexed: for each neuron
// it reads its two source indices from the connectivity BRAM, fetches those two
// bits from the input-activation BRAM, looks up the overlay truth table, and
// writes the output bit.  The kernel/driver sequences layers (LAYER_RANGE chunk)
// and ping-pongs the activation buffers; this block is one layer.
//
// BRAMs are filled through a load port (what the DMA does in the SoC); outputs
// are read back through a read port.  One neuron per cycle (P=1; widen later).
`default_nettype none

module lutx_layer_infer #(
    parameter integer MAXN = 2048,   // max neurons / signals per layer
    parameter integer AW   = 16
) (
    input  wire clk, rst,
    // load port: bank 0=conn {idx_a,idx_b}, 1=truth table[3:0], 2=input bit
    input  wire        load_en,
    input  wire [1:0]  load_bank,
    input  wire [AW-1:0] load_addr,
    input  wire [31:0] load_data,
    // control
    input  wire [AW-1:0] num_neurons,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [31:0] cycles,
    // read port for output bits
    input  wire [AW-1:0] rd_addr,
    output wire        rd_data
);
    reg [31:0] conn [0:MAXN-1];   // {idx_a[15:0], idx_b[15:0]}
    reg [3:0]  tt   [0:MAXN-1];
    reg        ain  [0:MAXN-1];
    reg        aout [0:MAXN-1];

    always @(posedge clk) begin
        if (load_en) begin
            case (load_bank)
                2'd0: conn[load_addr] <= load_data;
                2'd1: tt[load_addr]   <= load_data[3:0];
                2'd2: ain[load_addr]  <= load_data[0];
                default: ;
            endcase
        end
    end

    reg [AW-1:0] i;
    // combinational neuron evaluation for index i
    wire [AW-1:0] idx_a = conn[i][31:16];
    wire [AW-1:0] idx_b = conn[i][15:0];
    wire a_bit = ain[idx_a];
    wire b_bit = ain[idx_b];
    wire [1:0] sel = {a_bit, b_bit};
    wire y_bit = tt[i][sel];

    assign rd_data = aout[rd_addr];

    always @(posedge clk) begin
        if (rst) begin
            busy <= 0; done <= 0; i <= 0; cycles <= 0;
        end else if (start && !busy) begin
            busy <= 1; done <= 0; i <= 0; cycles <= 0;
        end else if (busy) begin
            aout[i] <= y_bit;
            cycles <= cycles + 1;
            if (i + 1'b1 == num_neurons) begin
                busy <= 0; done <= 1;
            end else begin
                i <= i + 1'b1;
            end
        end
    end
endmodule
`default_nettype wire
