// DSV4 engine: MoE decode, GGUF expert mode: the decode GEMV dispatch of the pool experts. Lines 342-377 of load_gguf_hooks.h before refactor/role-renames.
// Holds: g_gg_fp32 (DSV4_GG_FP32), gg_moe (picks k_moe_gq8 / gg_moe_launch_q2 / gg_moe_launch per matrix format; called by moe_decode.cuh).
// A piece of engine.cu, included by load_util.cuh inside namespace dsv4 right after load_gguf_hooks.h; not a standalone header.
// R21 [dsv4-r21-dp4a]: 1 = the R16 fp32 kernel (DSV4_GG_FP32=1 at start, or the job "set gg_fp32 1" between jobs);
// review r21 L10: the value counts (DSV4_GG_FP32=0 = dp4a)
static int g_gg_fp32 = getenv("DSV4_GG_FP32") && atoi(getenv("DSV4_GG_FP32")) != 0;
// decode GEMV of layer l's pool experts on card k (gate / up: which 0, down: which 1); tbl = card k's table: split =
// in-layer indices (W.d_dls[k], pool_lidx) from the region at ploff[l]; no split = card-local ids (W.d_dslot) from s0
static void gg_moe(Engine* E, int k, int l, int which, const float* x, const int* ids, const int* tbl, float* out, int R,
                   cudaStream_t st) {
    const XFmt xf = E->gg->fmt[l];
    Card& c = E->cards[k];
    const uint8_t* base = E->psplit ? c.dpool + c.ploff[l] : c.dpool + E->gg->poff[l];
    const int s0 = E->psplit ? 0 : E->gg->s0[l];
    // R21 [dsv4-r21-dp4a]: default = int8 x per 32 + dp4a, a lane per 32-weight sub-block (not bit-identical: the CPU
    // lane's activation level); DSV4_GG_FP32=1 = the R16 fp32 kernel (exact reference)
    if (g_gq8 && g_gg_fp32) {   // review N2
        static std::atomic<bool> once{false};
        if (!once.exchange(true)) logf_("DSV4_GQ8=1: gg_fp32 ignored (the pool is in R4s; the fp32 GGUF kernel cannot read it)\n");
    }
    if ((!g_gg_fp32 || g_gq8) && c.d_q8) {   // (gq8: the pool is in R4s, the fp32 kernel cannot read it)
        const int n = which ? R * TOPK * INTER : R * D;
        int8_t* q = c.d_q8 + (which ? (size_t)MAXR * D : 0);
        float* sc = c.d_q8s + (which ? (size_t)MAXR * D / 32 : 0);
        gg_q8x_launch(x, n, q, sc, st);
        // [d14-200-i2a-wire] DSV4_GQ8=1: k_moe_gq8 on the R4s pool; false = a matrix format it does not cover (IQ3_S,
        // left in GGUF order): k_moe_gq2
        if (g_gq8) {
            const int mf = mat_fmt(xf, which ? 2 : 0);
            if (gq8_launch<2, 0, 0, 0>(which, mf, q, sc, ids, tbl, base, s0, gg_xb(E, l), xf, c.d_gg, c.d_gq8t, out, R, st)) return;
            // review L3: refused, so k_moe_gq2 reads GGUF order: only right for a matrix the pool did not repack
            DCHECK(!gq8_mat_ok(mf, which ? D : INTER, which ? INTER : D),
                   "gq8: layer %d matrix %d is held in R4s but k_moe_gq8 refused R = %d", l, which, R);
        }
        gg_moe_launch_q2<4, 1>(which, mat_fmt(xf, which ? 2 : 0), q, sc, ids, tbl, base, s0, gg_xb(E, l), xf, c.d_gg, out, R, st);
        return;
    }
    gg_moe_launch<GG_RPW, GG_U>(which, mat_fmt(xf, which ? 2 : 0), x, ids, tbl, base, s0, gg_xb(E, l), xf, c.d_gg, out, R, st);
}
