// LUTX single-layer backward engine (Phase 3 integration): the scatter-add path.
// For each neuron it runs the backward PE and (a) accumulates the four parameter
// gradients into that neuron's accumulators, and (b) scatter-adds the two input
// gradients into the previous layer's gradient accumulators at idx_a/idx_b.
// One neuron per cycle; accumulators persist across passes (batch accumulation)
// and start cleared (zero-initialised; reset the SoC to clear between models).
`default_nettype none

module lutx_layer_bwd #(
    parameter integer MAXN = 2048,
    parameter integer AW   = 16
) (
    input  wire clk, rst,
    // load: bank 0=conn, 1=ain(Q0.16), 2=plo{w01,w00}, 3=phi{w11,w10}, 4=g(Q0.16 signed)
    input  wire        load_en,
    input  wire [2:0]  load_bank,
    input  wire [AW-1:0] load_addr,
    input  wire [31:0] load_data,
    input  wire [AW-1:0] num_neurons,
    input  wire        start,
    output reg         busy,
    output reg         done,
    output reg  [31:0] cycles,
    // read: bank 0=g_prev[addr], 1..4=gacc_j[addr]
    input  wire [2:0]  rd_bank,
    input  wire [AW-1:0] rd_addr,
    output wire signed [31:0] rd_data
);
    reg [31:0] conn [0:MAXN-1];
    reg [31:0] ain  [0:MAXN-1];
    reg [31:0] plo  [0:MAXN-1];
    reg [31:0] phi  [0:MAXN-1];
    reg signed [31:0] g    [0:MAXN-1];
    reg signed [31:0] gacc0 [0:MAXN-1], gacc1 [0:MAXN-1],
                      gacc2 [0:MAXN-1], gacc3 [0:MAXN-1];
    reg signed [31:0] gprev [0:MAXN-1];

    always @(posedge clk) begin
        if (load_en) begin
            case (load_bank)
                3'd0: conn[load_addr] <= load_data;
                3'd1: ain[load_addr]  <= load_data;
                3'd2: plo[load_addr]  <= load_data;
                3'd3: phi[load_addr]  <= load_data;
                3'd4: g[load_addr]    <= load_data;
                default: ;
            endcase
        end
    end

    reg [AW-1:0] i;
    wire [AW-1:0] idx_a = conn[i][31:16];
    wire [AW-1:0] idx_b = conn[i][15:0];
    wire [17:0] a = ain[idx_a][17:0];
    wire [17:0] b = ain[idx_b][17:0];
    wire signed [31:0] ga, gb, p00, p01, p10, p11;
    lutx_pe_bwd pe (
        .w00(plo[i][15:0]), .w01(plo[i][31:16]),
        .w10(phi[i][15:0]), .w11(phi[i][31:16]),
        .a(a), .b(b), .g(g[i]),
        .ga(ga), .gb(gb), .p00(p00), .p01(p01), .p10(p10), .p11(p11));

    assign rd_data = (rd_bank == 3'd0) ? gprev[rd_addr] :
                     (rd_bank == 3'd1) ? gacc0[rd_addr] :
                     (rd_bank == 3'd2) ? gacc1[rd_addr] :
                     (rd_bank == 3'd3) ? gacc2[rd_addr] : gacc3[rd_addr];

    always @(posedge clk) begin
        if (rst) begin
            busy <= 0; done <= 0; i <= 0; cycles <= 0;
        end else if (start && !busy) begin
            busy <= 1; done <= 0; i <= 0; cycles <= 0;
        end else if (busy) begin
            gacc0[i] <= gacc0[i] + p00;  gacc1[i] <= gacc1[i] + p01;
            gacc2[i] <= gacc2[i] + p10;  gacc3[i] <= gacc3[i] + p11;
            gprev[idx_a] <= gprev[idx_a] + ga;   // scatter-add (idx_a != idx_b)
            gprev[idx_b] <= gprev[idx_b] + gb;
            cycles <= cycles + 1;
            if (i + 1'b1 == num_neurons) begin
                busy <= 0; done <= 1;
            end else i <= i + 1'b1;
        end
    end
endmodule
`default_nettype wire
