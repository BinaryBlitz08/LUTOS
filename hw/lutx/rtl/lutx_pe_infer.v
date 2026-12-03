// LUTX binary-inference PE and the discretization rule, bit-exact with golden.
//   infer : out = TT[(a<<1)|b]   (TT column order [00,01,10,11] = index 0..3)
//   discretize (model_commit): tt_bit = 1 iff w >= 0  (q >= 0.5)
`default_nettype none

module lutx_pe_infer (
    input  wire [3:0] tt,          // truth table, bit i = T for corner i=(a<<1)|b
    input  wire       a, b,         // input bits
    output wire       y             // output bit
);
    wire [1:0] sel = {a, b};        // (a<<1)|b
    assign y = tt[sel];
endmodule

module lutx_discretize (
    input  wire signed [15:0] w,    // Q4.12
    output wire               tt_bit // 1 iff w >= 0
);
    assign tt_bit = ~w[15];
endmodule
`default_nettype wire
