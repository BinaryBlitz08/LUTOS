// LUTX PE — relaxed forward pass (bilinear interpolation), bit-exact with the
// golden model's forward: q_ij = sigmoid(w_ij); two nested lerps with
// round-to-nearest Q0.16 multiply-adds.
//
//   u = q00 + a*(q10-q00)
//   v = q01 + a*(q11-q01)
//   y = u  + b*(v-u)        clipped to [0, 1.0]  (1.0 == 65536 in Q0.16)
`default_nettype none

module lutx_pe_fwd (
    input  wire signed [15:0] w00, w01, w10, w11,   // Q4.12
    input  wire        [17:0] a, b,                   // Q0.16 (0..65536)
    output wire        [17:0] y                       // Q0.16 (0..65536)
);
    // round-to-nearest fixed-point multiply with a 16-bit right shift
    function signed [31:0] fxmul16(input signed [31:0] x, input signed [31:0] z);
        reg signed [63:0] p;
        begin
            p = x * z;
            p = p + 64'sd32768;          // + (1<<15): round half up, matches golden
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

    wire signed [31:0] u = q00 + fxmul16(as, q10 - q00);
    wire signed [31:0] v = q01 + fxmul16(as, q11 - q01);
    wire signed [31:0] y_raw = u + fxmul16(bs, v - u);

    wire signed [31:0] y_clip = (y_raw < 0)       ? 32'sd0 :
                                (y_raw > 32'sd65536) ? 32'sd65536 : y_raw;
    assign y = y_clip[17:0];
endmodule
`default_nettype wire
