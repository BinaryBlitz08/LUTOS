// LUTX single-neuron training datapath (engine-level integration): composes the
// backward PE, 32-bit gradient accumulators and the SGD+momentum update.
//
// Protocol: pulse `load` with w*_in/m*_in to seed the neuron; pulse
// `sample_valid` with (a,b,g) for each micro-batch sample to accumulate the four
// parameter-gradient contributions; pulse `commit` with (shift,mu,lr) to apply
// one SGD+momentum step and clear the accumulators.  Bit-exact with one
// GoldenLUTNet parameter update for the neuron.
`default_nettype none

module lutx_neuron (
    input  wire clk, rst,
    input  wire load,
    input  wire signed [15:0] w0_in, w1_in, w2_in, w3_in,
    input  wire signed [31:0] m0_in, m1_in, m2_in, m3_in,
    input  wire sample_valid,
    input  wire [17:0] a, b,
    input  wire signed [31:0] g,
    input  wire commit,
    input  wire [4:0]  shift,
    input  wire signed [15:0] mu, lr,
    output reg  signed [15:0] w0, w1, w2, w3,
    output reg  signed [31:0] m0, m1, m2, m3,
    output reg  signed [31:0] acc0, acc1, acc2, acc3
);
    // backward PE over the registered weights and the streamed sample
    wire signed [31:0] p00, p01, p10, p11, ga, gb;
    lutx_pe_bwd bwd (
        .w00(w0), .w01(w1), .w10(w2), .w11(w3),
        .a(a), .b(b), .g(g),
        .ga(ga), .gb(gb), .p00(p00), .p01(p01), .p10(p10), .p11(p11));

    // four parallel update units fed from the accumulators
    wire signed [31:0] m0n, m1n, m2n, m3n;
    wire signed [15:0] w0n, w1n, w2n, w3n;
    lutx_update u0 (.gacc(acc0), .m_old(m0), .w_old(w0), .mu(mu), .lr(lr),
                    .shift(shift), .m_new(m0n), .w_new(w0n));
    lutx_update u1 (.gacc(acc1), .m_old(m1), .w_old(w1), .mu(mu), .lr(lr),
                    .shift(shift), .m_new(m1n), .w_new(w1n));
    lutx_update u2 (.gacc(acc2), .m_old(m2), .w_old(w2), .mu(mu), .lr(lr),
                    .shift(shift), .m_new(m2n), .w_new(w2n));
    lutx_update u3 (.gacc(acc3), .m_old(m3), .w_old(w3), .mu(mu), .lr(lr),
                    .shift(shift), .m_new(m3n), .w_new(w3n));

    always @(posedge clk) begin
        if (rst) begin
            {acc0, acc1, acc2, acc3} <= 0;
        end else if (load) begin
            w0 <= w0_in; w1 <= w1_in; w2 <= w2_in; w3 <= w3_in;
            m0 <= m0_in; m1 <= m1_in; m2 <= m2_in; m3 <= m3_in;
            acc0 <= 0; acc1 <= 0; acc2 <= 0; acc3 <= 0;
        end else if (sample_valid) begin
            acc0 <= acc0 + p00; acc1 <= acc1 + p01;
            acc2 <= acc2 + p10; acc3 <= acc3 + p11;
        end else if (commit) begin
            w0 <= w0n; w1 <= w1n; w2 <= w2n; w3 <= w3n;
            m0 <= m0n; m1 <= m1n; m2 <= m2n; m3 <= m3n;
            acc0 <= 0; acc1 <= 0; acc2 <= 0; acc3 <= 0;
        end
    end
endmodule
`default_nettype wire
