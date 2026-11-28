// LUTX training top (Phase 4 caveat #3): a real on-chip training step for one
// layer, composing the verified engines lutx_layer_bwd (backward: param-grad
// accumulators + scatter-added input gradients) and lutx_update (SGD+momentum).
// Driven over CSRs + a memory-master port: DMA the layer in, run backward,
// apply the update per parameter, write back the new weights/momentum and the
// input gradients (the upstream g for the previous layer).  Bit-exact with
// GoldenLUTNet's per-layer backward + optimizer; the kernel sequences layers
// (forward via lutx_layer_fwd/lutx_infer_top produces each layer's inputs).
//
// descriptor (byte addrs, 32-bit words):
//   [width, num_prev, shift, lr_q, mom_q, conn_addr, w_addr, m_addr,
//    ain_addr, g_addr, gprev_addr]                                  (11 words)
//   conn : width words (idx_a<<16)|idx_b
//   w    : 2 words/neuron {w01,w00} then {w11,w10}  (Q4.12)
//   m    : 4 words/neuron momentum (Q4.12 in int32)
//   ain  : num_prev words, layer input activations (Q0.16)
//   g    : width words, upstream gradient per neuron (Q0.16 signed, loss-scaled)
//   gprev: num_prev words out, input gradients for the previous layer
`default_nettype none

module lutx_train_top #(
    parameter integer MAXN = 2048,
    parameter integer AW   = 16
) (
    input  wire clk, rst,
    input  wire        start,
    input  wire [31:0] desc_addr,
    output reg         busy, done,
    output reg         mem_stb, mem_we,
    output reg  [31:0] mem_adr, mem_dat_w,
    input  wire        mem_ack,
    input  wire [31:0] mem_dat_r
);
    // backward engine
    reg        b_le; reg [2:0] b_lb; reg [AW-1:0] b_la; reg [31:0] b_ld;
    reg [AW-1:0] b_num; reg b_start; wire b_busy, b_done;
    reg [2:0] b_rbank; reg [AW-1:0] b_ra; wire signed [31:0] b_rd;
    lutx_layer_bwd #(.MAXN(MAXN), .AW(AW)) bwd (
        .clk(clk), .rst(rst), .load_en(b_le), .load_bank(b_lb), .load_addr(b_la),
        .load_data(b_ld), .num_neurons(b_num), .start(b_start), .busy(b_busy),
        .done(b_done), .cycles(), .rd_bank(b_rbank), .rd_addr(b_ra), .rd_data(b_rd));

    // update unit (combinational)
    reg signed [31:0] u_gacc, u_mold; reg signed [15:0] u_wold, u_mu, u_lr;
    reg [4:0] u_shift; wire signed [31:0] u_mnew; wire signed [15:0] u_wnew;
    lutx_update upd (.gacc(u_gacc), .m_old(u_mold), .w_old(u_wold), .mu(u_mu),
                     .lr(u_lr), .shift(u_shift), .m_new(u_mnew), .w_new(u_wnew));

    reg [31:0] width, num_prev, shift, lr_q, mom_q;
    reg [31:0] conn_a, w_a, m_a, ain_a, g_a, gprev_a;
    reg [AW-1:0] k, nn; reg [1:0] jj;
    reg [31:0] rd_ptr, rd_word; reg [7:0] ret;
    reg [31:0] plo_r, phi_r;                 // this neuron's packed weights
    reg [15:0] wnew[0:3];                     // updated weights, by corner

    localparam S_IDLE=0, S_MEMRD=1, S_MEMWR=2, S_HDR=3, S_HDR_W=4,
      L_CONN=10, L_CONN_W=11, L_W=12, L_W_W=13, L_AIN=14, L_AIN_W=15,
      L_G=16, L_G_W=17, L_RUN=18, L_RUNW=19,
      U_PLO=30, U_PLO_W=31, U_PHI=32, U_PHI_W=33, U_RDM=34, U_RDM_W=35,
      U_STEP=36, U_WRM=37, U_WRM_W=38, U_WRPLO=39, U_WRPHI=40, U_NEXTN=41,
      G_OUT=50, G_OUT_W=51, G_OUT_RD=52, DONE=60;
    reg [7:0] state, hidx;

    // combinational: weight of corner jj from the packed registers
    reg [15:0] wsel;
    always @(*) begin
        case (jj)
            2'd0: wsel = plo_r[15:0];   // w00
            2'd1: wsel = plo_r[31:16];  // w01
            2'd2: wsel = phi_r[15:0];   // w10
            default: wsel = phi_r[31:16];// w11
        endcase
    end

    always @(posedge clk) begin
      if (rst) begin
        state<=S_IDLE; busy<=0; done<=0; mem_stb<=0; mem_we<=0; b_le<=0; b_start<=0;
      end else begin
        b_le<=0; b_start<=0;
        case (state)
        S_MEMRD: if(!mem_stb) begin mem_adr<=rd_ptr; mem_we<=0; mem_stb<=1; end
                 else if(mem_ack) begin rd_word<=mem_dat_r; mem_stb<=0; state<=ret; end
        S_MEMWR: if(!mem_stb) begin mem_adr<=rd_ptr; mem_dat_w<=rd_word; mem_we<=1; mem_stb<=1; end
                 else if(mem_ack) begin mem_stb<=0; mem_we<=0; state<=ret; end

        S_IDLE: if(start) begin busy<=1; done<=0; hidx<=0; state<=S_HDR; end
        S_HDR: begin rd_ptr<=desc_addr+(hidx<<2); ret<=S_HDR_W; state<=S_MEMRD; end
        S_HDR_W: begin
            case(hidx) 0:width<=rd_word; 1:num_prev<=rd_word; 2:shift<=rd_word;
              3:lr_q<=rd_word; 4:mom_q<=rd_word; 5:conn_a<=rd_word; 6:w_a<=rd_word;
              7:m_a<=rd_word; 8:ain_a<=rd_word; 9:g_a<=rd_word; 10:gprev_a<=rd_word; endcase
            if(hidx==10) begin k<=0; state<=L_CONN; end
            else begin hidx<=hidx+1; state<=S_HDR; end
        end
        // ---- load the backward engine ----
        L_CONN: if(k==width[AW-1:0]) begin k<=0; state<=L_W; end
                else begin rd_ptr<=conn_a+(k<<2); ret<=L_CONN_W; state<=S_MEMRD; end
        L_CONN_W: begin b_le<=1; b_lb<=3'd0; b_la<=k; b_ld<=rd_word; k<=k+1; state<=L_CONN; end
        L_W: if(k==width[AW-1:0]*2) begin k<=0; state<=L_AIN; end
             else begin rd_ptr<=w_a+(k<<2); ret<=L_W_W; state<=S_MEMRD; end
        L_W_W: begin b_le<=1; b_lb<=(k[0]?3'd3:3'd2); b_la<=k>>1; b_ld<=rd_word; k<=k+1; state<=L_W; end
        L_AIN: if(k==num_prev[AW-1:0]) begin k<=0; state<=L_G; end
               else begin rd_ptr<=ain_a+(k<<2); ret<=L_AIN_W; state<=S_MEMRD; end
        L_AIN_W: begin b_le<=1; b_lb<=3'd1; b_la<=k; b_ld<=rd_word; k<=k+1; state<=L_AIN; end
        L_G: if(k==width[AW-1:0]) begin k<=0; state<=L_RUN; end
             else begin rd_ptr<=g_a+(k<<2); ret<=L_G_W; state<=S_MEMRD; end
        L_G_W: begin b_le<=1; b_lb<=3'd4; b_la<=k; b_ld<=rd_word; k<=k+1; state<=L_G; end
        L_RUN: begin b_num<=width[AW-1:0]; b_start<=1; state<=L_RUNW; end
        L_RUNW: if(!b_start && !b_busy && b_done) begin nn<=0; state<=U_PLO; end

        // ---- per-neuron SGD+momentum update ----
        U_PLO: begin rd_ptr<=w_a+(nn<<3); ret<=U_PLO_W; state<=S_MEMRD; end     // nn*8 bytes
        U_PLO_W: begin plo_r<=rd_word; rd_ptr<=w_a+(nn<<3)+32'd4; ret<=U_PHI_W; state<=S_MEMRD; end
        U_PHI_W: begin phi_r<=rd_word; jj<=0; state<=U_RDM; end
        U_RDM: begin rd_ptr<=m_a+(nn<<4)+({30'b0,jj}<<2); ret<=U_RDM_W; state<=S_MEMRD; end  // m[nn*4+jj]
        U_RDM_W: begin u_mold<=$signed(rd_word); b_rbank<=jj+3'd1; b_ra<=nn; state<=U_STEP; end
        U_STEP: begin
            // gacc from engine (b_rd, combinational on b_rbank/b_ra), w from wsel
            u_gacc<=b_rd; u_wold<=wsel; u_mu<=mom_q[15:0]; u_lr<=lr_q[15:0]; u_shift<=shift[4:0];
            // register the update results next cycle (combinational upd settles)
            state<=U_WRM;
        end
        U_WRM: begin
            wnew[jj]<=u_wnew;                 // collect new corner weight
            rd_ptr<=m_a+(nn<<4)+({30'b0,jj}<<2); rd_word<=u_mnew; ret<=U_WRM_W; state<=S_MEMWR;
        end
        U_WRM_W: begin
            if(jj==2'd3) state<=U_WRPLO;
            else begin jj<=jj+1; state<=U_RDM; end
        end
        U_WRPLO: begin rd_ptr<=w_a+(nn<<3); rd_word<={wnew[1],wnew[0]}; ret<=U_WRPHI; state<=S_MEMWR; end
        U_WRPHI: begin rd_ptr<=w_a+(nn<<3)+32'd4; rd_word<={wnew[3],wnew[2]}; ret<=U_NEXTN; state<=S_MEMWR; end
        U_NEXTN: if(nn+1==width[AW-1:0]) begin k<=0; state<=G_OUT; end
                 else begin nn<=nn+1; state<=U_PLO; end

        // ---- write out input gradients (gprev) for the previous layer ----
        G_OUT: if(k==num_prev[AW-1:0]) begin state<=DONE; end
               else begin b_rbank<=3'd0; b_ra<=k; state<=G_OUT_RD; end  // set addr first
        G_OUT_RD: begin rd_ptr<=gprev_a+(k<<2); rd_word<=b_rd; ret<=G_OUT_W;
                        state<=S_MEMWR; end                              // now b_rd valid
        G_OUT_W: begin k<=k+1; state<=G_OUT; end

        DONE: begin busy<=0; done<=1; state<=S_IDLE; end
        default: state<=S_IDLE;
        endcase
      end
    end
endmodule
`default_nettype wire
