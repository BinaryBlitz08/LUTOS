// LUTX PE — backward pass, bit-exact with the golden model's backward.
// Given the upstream gradient g (Q0.16, loss-scaled) and the neuron's inputs
// a,b and parameters w, produces:
//   * input gradients ga = g*dy/da, gb = g*dy/db   (scatter-added upstream)
//   * the four per-sample parameter-gradient contributions p_ij = g*c_ij*q_ij(1-q_ij)
// All multiply-adds are round-to-nearest Q0.16, matching fixedpt.fxmul.
`default_nettype none

module lutx_pe_bwd (
    input  wire signed [15:0] w00, w01, w10, w11,   // Q4.12
    input  wire        [17:0] a, b,                   // Q0.16 (0..65536)
    input  wire signed [31:0] g,                      // upstream grad, Q0.16 (scaled)
    output wire signed [31:0] ga, gb,                 // input grads, Q0.16
    output wire signed [31:0] p00, p01, p10, p11       // param-grad contributions
);
    function signed [31:0] fxmul16(input signed [31:0] x, input signed [31:0] z);
        reg signed [63:0] p;
        begin
            p = x * z;
            p = p + 64'sd32768;
            fxmul16 = p >>> 16;
        end
    endfunction

    wire [16:0] q00u, q01u, q10u, q11u;
    sigmoid_rom r00 (.w(w00), .q(q00u));
    sigmoid_rom r01 (.w(w01), .q(q01u));
    sigmoid_rom r10 (.w(w10), .q(q10u));
    sigmoid_rom r11 (.w(w11), .q(q11u));

    wire signed [31:0] q00 = $signed({15'b0, q00u});
    wire signed [31:0] q01 = $signed({15'b0, q01u});
    wire signed [31:0] q10 = $signed({15'b0, q10u});
    wire signed [31:0] q11 = $signed({15'b0, q11u});
    wire signed [31:0] as  = $signed({14'b0, a});
    wire signed [31:0] bs  = $signed({14'b0, b});
    wire signed [31:0] ONE = 32'sd65536;

    wire signed [31:0] d10 = q10 - q00;
    wire signed [31:0] d11 = q11 - q01;

    // u, v recomputed exactly as in the forward pass (for dy/db = v - u)
    wire signed [31:0] u = q00 + fxmul16(as, d10);
    wire signed [31:0] v = q01 + fxmul16(as, d11);

    wire signed [31:0] dyda = fxmul16(ONE - bs, d10) + fxmul16(bs, d11);
    wire signed [31:0] dydb = v - u;
    assign ga = fxmul16(g, dyda);
    assign gb = fxmul16(g, dydb);

    // bilinear coefficients and sigmoid derivatives
    wire signed [31:0] c00 = fxmul16(ONE - as, ONE - bs);
    wire signed [31:0] c01 = fxmul16(ONE - as, bs);
    wire signed [31:0] c10 = fxmul16(as, ONE - bs);
    wire signed [31:0] c11 = fxmul16(as, bs);
    wire signed [31:0] s00 = fxmul16(q00, ONE - q00);
    wire signed [31:0] s01 = fxmul16(q01, ONE - q01);
    wire signed [31:0] s10 = fxmul16(q10, ONE - q10);
    wire signed [31:0] s11 = fxmul16(q11, ONE - q11);

    assign p00 = fxmul16(fxmul16(g, c00), s00);
    assign p01 = fxmul16(fxmul16(g, c01), s01);
    assign p10 = fxmul16(fxmul16(g, c10), s10);
    assign p11 = fxmul16(fxmul16(g, c11), s11);
endmodule
`default_nettype wire
