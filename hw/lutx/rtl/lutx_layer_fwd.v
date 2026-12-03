// LUTX single-layer relaxed-forward engine (Phase 3 integration).
// Streams N neurons through one forward PE: reads the two source activations
// (Q0.16) via the connectivity BRAM and the neuron's four parameters (Q4.12)
// from the parameter BRAM, runs the bilinear PE, writes the Q0.16 activation.
`default_nettype none

module lutx_layer_fwd #(
    parameter integer MAXN = 2048,
    parameter integer AW   = 16
) (
    input  wire clk, rst,
    // load port: bank 0=conn {idx_a,idx_b}, 1=ain (Q0.16),
    //            2=param_lo {w01,w00}, 3=param_hi {w11,w10}
    input  wire        load_en,
    input  wire [1:0]  load_bank,
    input  wire [AW-1:0] load_addr,
    input  wire [31:0] load_data,
    input  wire [AW-1:0] num_neurons,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [31:0] cycles,
    input  wire [AW-1:0] rd_addr,
    output wire [17:0] rd_data
);
    reg [31:0] conn [0:MAXN-1];
    reg [31:0] ain  [0:MAXN-1];     // Q0.16 activation per signal
    reg [31:0] plo  [0:MAXN-1];     // {w01, w00}
    reg [31:0] phi  [0:MAXN-1];     // {w11, w10}
    reg [17:0] aout [0:MAXN-1];

    always @(posedge clk) begin
        if (load_en) begin
            case (load_bank)
                2'd0: conn[load_addr] <= load_data;
                2'd1: ain[load_addr]  <= load_data;
                2'd2: plo[load_addr]  <= load_data;
                2'd3: phi[load_addr]  <= load_data;
                default: ;
            endcase
        end
    end

    reg [AW-1:0] i;
    wire [AW-1:0] idx_a = conn[i][31:16];
    wire [AW-1:0] idx_b = conn[i][15:0];
    wire [17:0] a = ain[idx_a][17:0];
    wire [17:0] b = ain[idx_b][17:0];
    wire [17:0] y;
    lutx_pe_fwd pe (
        .w00(plo[i][15:0]), .w01(plo[i][31:16]),
        .w10(phi[i][15:0]), .w11(phi[i][31:16]),
        .a(a), .b(b), .y(y));

    assign rd_data = aout[rd_addr];

    always @(posedge clk) begin
        if (rst) begin
            busy <= 0; done <= 0; i <= 0; cycles <= 0;
        end else if (start && !busy) begin
            busy <= 1; done <= 0; i <= 0; cycles <= 0;
        end else if (busy) begin
            aout[i] <= y;
            cycles <= cycles + 1;
            if (i + 1'b1 == num_neurons) begin
                busy <= 0; done <= 1;
            end else i <= i + 1'b1;
        end
    end
endmodule
`default_nettype wire
