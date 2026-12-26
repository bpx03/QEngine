// Flash-Next / Qwen4 engine: weight-format branches of the host code ( "format table", [r5-qtypes]).
// Piece of the engine.cu TU (inside namespace flash, before load_weights.cuh). The format table itself (block
// sizes, bytes, host dequant references) is src/common/qtypes.h; the n-gram row formats are format_ngram.h; the
// device kernels of each format stay in kernels/ (moe*, prefill_quant) and src/common/kernels/gemv_h16.cuh.
// Expert formats per layer (Layer::wf): 0 INT4, 1 NF4, 4 INT6, 5 kf (qtypes QT_INT4_G128 / NF4 / INT6 / KF).

// the expert group bytes of engine.h are the shared table's (the sizes are computed there from qtypes::code_bytes)
static_assert(GRP_BYTES4 == qtypes::bytes(qtypes::QT_INT4_G128, (size_t)3 * GRP * H), "INT4 group = 3 x 128 x H weights");
#ifdef QE_Q35
static_assert(GRP_BYTES6 == qtypes::bytes(qtypes::QT_INT6_G128, (size_t)3 * GRP * H), "INT6 group = 3 x 128 x H weights");
static_assert(SH8_BYTES == qtypes::bytes(qtypes::QT_INT8_G128, (size_t)3 * GRP * H), "INT8 shared record = 3 x 128 x H");
// the kf decode kernels' level bytes (gemv_h16.cuh kKf*) = qtypes::KF_TAG, at compile time
constexpr bool kf_kernels_match_qtypes() {
    const uint32_t lo[2] = {kKfLo0, kKfLo1}, hi[2] = {kKfHi0, kKfHi1};
    for (int m = 0; m < 8; m++) {
        const uint16_t h = (uint16_t)(((lo[m / 4] >> (8 * (m % 4))) & 0xFFu) | (((hi[m / 4] >> (8 * (m % 4))) & 0xFFu) << 8));
        if (qtypes::KF_TAG[8 + m] != h || qtypes::KF_TAG[7 - m] != (uint16_t)(h | 0x8000u)) return false;
    }
    return true;
}
static_assert(kf_kernels_match_qtypes(), "kf levels: kernels = qtypes::KF_TAG");
// the NF4 decode kernels' byte planes (gemv_h16.cuh kNf4Lo* / kNf4Hi*: byte k % 4 of plane k / 4 = entry k) =
// qtypes::NF4_TAG (the __constant__ kNf4Half copy is checked by the NF4 kernel tests, not here)
constexpr bool nf4_kernels_match_qtypes() {
    const uint32_t lo[4] = {kNf4Lo0, kNf4Lo1, kNf4Lo2, kNf4Lo3}, hi[4] = {kNf4Hi0, kNf4Hi1, kNf4Hi2, kNf4Hi3};
    for (int k = 0; k < 16; k++) {
        const uint16_t h = (uint16_t)(((lo[k / 4] >> (8 * (k % 4))) & 0xFFu) | (((hi[k / 4] >> (8 * (k % 4))) & 0xFFu) << 8));
        if (qtypes::NF4_TAG[k] != h) return false;
    }
    return true;
}
static_assert(nf4_kernels_match_qtypes(), "NF4 levels: kernels = qtypes::NF4_TAG");

// [q35-nf4] the layer's routed-expert format from its tag tensor (tools/q35_nf4_build.py): 1 = NF4 (the stored levels
// must equal the kernels' table bit for bit), 0 = INT4 (no tag); and whether its shared expert comes as BF16 tensors
// (INT8 g128 at load). The WF 1 kernels read every non-INT8 group as NF4: an NF4 layer's shared expert is either BF16
// (INT8 records, A-NF4) or NF4 codes in A's INT4 container ([q35-nf4-lite], groups in slots like A's); INT4 layers
// need the INT4 shared expert. [q35-kf] 5 = kf (tag mlp.experts.kf_levels, tools/q35_nf4_build.py --kf): the WF 5 kernels,
// BF16 shared expert required (no kf-lite build exists; review L2)
// [q35-int6] 4 = INT6 (tag: the high-bit tensors `weight_hi`, tools/q35_int6_build.py; needs the INT6 group size,
// ckpt_format_init). One expert format per checkpoint for the group size: INT6 layers need an INT6 checkpoint (layer 0),
// NF4 / kf layers an INT4-size one (INT4 layers of an INT6 checkpoint load as INT6 codes)
static int nf4_layer_format(const SafeTensors& st, const std::string& pre, bool& sh8) {
    const std::string tag = pre + "mlp.experts.nf4_levels", tkf = pre + "mlp.experts.kf_levels", sp = pre + "mlp.shared_expert.";
    sh8 = !st.has(sp + "gate_up_proj.weight_packed") && st.has(sp + "gate_proj.weight");
    int wf = 0;
    const bool i6 = st.has(pre + "mlp.experts.gate_up_proj.weight_hi") || st.has(pre + "mlp.experts.down_proj.weight_hi");
    CHECK(!(st.has(tag) && st.has(tkf)), "flash: %smlp.experts: both nf4_levels and kf_levels tags", pre.c_str());
    CHECK(!(i6 && (st.has(tag) || st.has(tkf))), "flash: %s: both NF4 / kf levels and INT6 high bits", pre.c_str());
    if (i6) {
        CHECK(g_grp_bytes == GRP_BYTES6, "flash: %s: INT6 experts, but the checkpoint's layer 0 is not INT6 (one expert format "
              "per checkpoint)", pre.c_str());
        wf = 4;
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 6; i++) {  // packed low nibbles, high bits, fp16 scales: gate_up [NE, 2 INTER, H / 8 | 16 | 128], down
            const bool gu = i < 3;
            const int kind = i % 3;    // 0 packed, 1 hi, 2 scale
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (kind == 0 ? ".weight_packed" : kind == 1 ? ".weight_hi" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (kind == 0 ? 8 : kind == 1 ? 16 : 128);
            const char* dt = kind == 2 ? "F16" : "I32";
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == dt && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "flash: %s: %s [%d x %lld x %lld] expected", n.c_str(), dt, NE, r, c);
        }
    } else if (st.has(tag) || st.has(tkf)) {
        CHECK(g_grp_bytes == GRP_BYTES4, "flash: %s: %s experts in an INT6 checkpoint (one expert format per checkpoint)",
              pre.c_str(), st.has(tag) ? "NF4" : "kf");
        const uint16_t* want = qtypes::NF4_TAG;   // [r5-qtypes] fp16(8 x NF4 level), the shared table
        if (st.has(tag)) {
            const TensorInfo& t = st.get(tag);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, want, 32) == 0,
                  "flash: %s: NF4 level table differs from this build's (F16 [16] = 8 x the NF4 levels expected)", tag.c_str());
            wf = 1;
        } else {
            const uint16_t* wkf = qtypes::KF_TAG;   // = the kf kernels' levels (static_assert above)
            const TensorInfo& t = st.get(tkf);
            CHECK(t.dtype == "F16" && t.nbytes == 32 && memcmp(t.data, wkf, 32) == 0,
                  "flash: %s: kf level table differs from this build's (F16 [16] = 8 x the kf levels, ascending, expected)", tkf.c_str());
            wf = 5;
        }
        // [q35-nf4 L5] the expert tensors' dtype and shape (a transposed or regrouped tensor of the same bytes would load
        // as garbage): gate_up [NE, 2 INTER, H / 8 | H / 128], down [NE, H, INTER / 8 | INTER / 128]
        const std::string ep = pre + "mlp.experts.";
        for (int i = 0; i < 4; i++) {
            const bool gu = i < 2, pk = (i & 1) == 0;
            const std::string n = ep + (gu ? "gate_up_proj" : "down_proj") + (pk ? ".weight_packed" : ".weight_scale");
            const long long r = gu ? 2 * INTER : H, c = (gu ? H : INTER) / (pk ? 8 : 128);
            const TensorInfo& x = st.get(n);
            CHECK(x.dtype == (pk ? "I32" : "F16") && x.shape.size() == 3 && x.shape[0] == NE && x.shape[1] == r && x.shape[2] == c,
                  "flash: %s: %s [%d x %lld x %lld] expected", n.c_str(), pk ? "I32" : "F16", NE, r, c);
        }
    }
    CHECK(wf != 0 || !sh8, "flash: %s: a BF16 shared expert (INT8 at load) needs this layer's experts as NF4 / kf / INT6 "
          "(they are INT4; [q35-int6-rev L8] also in an INT6 checkpoint)", pre.c_str());
    // [q35-kf-rev L2] no converter makes kf-coded shared experts: a packed (INT4) shared expert next to kf experts would be
    // decoded through the kf table (silent quality loss), so a kf layer needs the BF16 shared expert
    CHECK(wf != 5 || sh8, "flash: %s: kf experts need the BF16 shared expert (%sgate_proj.weight; a packed shared expert would be "
          "read as kf codes)", pre.c_str(), sp.c_str());
    CHECK(sh8 || st.has(sp + "gate_up_proj.weight_packed"), "flash: %s: no shared expert (%sgate_up_proj.weight_packed or "
          "gate_proj.weight)", pre.c_str(), sp.c_str());
    if (sh8)
        for (const char* n : {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}) {
            const TensorInfo& t = st.get(sp + n);
            const long long r = n[0] == 'd' ? H : INTER, c = n[0] == 'd' ? INTER : H;  // ([q35-nf4 L7] shape, not only bytes)
            CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == r && t.shape[1] == c, "flash: %s%s: BF16 [%lld x %lld] expected",
                  sp.c_str(), n, r, c);
        }
    return wf;
}
#endif
