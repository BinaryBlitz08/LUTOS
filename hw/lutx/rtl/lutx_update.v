// LUTX SGD+momentum parameter update, bit-exact with the golden optimizer.
//   grad_q412 = round_shift(gacc, shift)        shift = 4 + loss_scale_bits
//   m_new     = mu*m_old (Q4.12) + grad_q412
//   w_new     = sat16(w_old - lr*m_new (Q4.12))
// Momentum is kept wide (Q4.12 in a 32-bit reg) to match the golden accumulator;
// only w is saturated to the 16-bit Q4.12 parameter format.
`default_nettype none

module lutx_update (
    input  wire signed [31:0] gacc,       // accumulated grad (grad*ONE*loss_scale)
    input  wire signed [31:0] m_old,      // momentum, Q4.12 (wide)
    input  wire signed [15:0] w_old,      // parameter, Q4.12
    input  wire signed [15:0] mu,         // momentum coeff, Q4.12
    input  wire signed [15:0] lr,         // learning rate, Q4.12
    input  wire        [4:0]  shift,      // 4 + loss_scale_bits
    output wire signed [31:0] m_new,      // updated momentum, Q4.12 (wide)
    output wire signed [15:0] w_new        // updated parameter, Q4.12 (saturated)
);
    function signed [31:0] fxmul12(input signed [31:0] x, input signed [31:0] z);
        reg signed [63:0] p;
        begin
            p = x * z;
            p = p + 64'sd2048;           // + (1<<11): round half up
            fxmul12 = p >>> 12;
        end
    endfunction

    // round-to-nearest right shift by a variable amount (shift >= 1)
    wire signed [63:0] half = 64'sd1 <<< (shift - 5'd1);
    wire signed [63:0] gshift = ($signed({{32{gacc[31]}}, gacc}) + half) >>> shift;
    wire signed [31:0] grad_q412 = gshift[31:0];

    assign m_new = fxmul12($signed({{16{mu[15]}}, mu}), m_old) + grad_q412;
    wire signed [31:0] upd = fxmul12($signed({{16{lr[15]}}, lr}), m_new);
    wire signed [31:0] wn = $signed({{16{w_old[15]}}, w_old}) - upd;
    wire signed [31:0] wsat = (wn >  32'sd32767)  ? 32'sd32767 :
                              (wn < -32'sd32768)  ? -32'sd32768 : wn;
    assign w_new = wsat[15:0];
endmodule
`default_nettype wire
