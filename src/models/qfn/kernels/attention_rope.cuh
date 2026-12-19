// Flash-Next / Qwen4 kernels: RoPE positions and multimodal rows. Lines 57-122 of flash_kernels.cuh before the R4 split.
// Holds: g_img / emb_row (image rows), YarnTab (YaRN), QE_KV4_EMU switch, rope_freq, rope_sc.
// A piece of kernels.cuh, included there inside namespace flash after the helpers above; not a standalone header.
// ------------------------------------------------------------------ multimodal prompts
// Image rows: device-side ids >= kImgToken select rows of the image embedding table (vision encoder output, mapped
// host memory; Worker::set_image_table) in place of the token embedding, for the trunk and the MTP input.
__device__ const bf16* g_img = nullptr;
__device__ __forceinline__ const bf16* emb_row(const bf16* emb, int tok) {
    return tok >= kImgToken ? g_img + (size_t)(tok - kImgToken) * H : emb + (size_t)tok * H;
}
// Qwen M-RoPE positions (Worker::set_rope_slot / set_rope_chunk): rows of a multimodal prompt chunk take the (t, h, w)
// position of their table row, every other cache index p of slot s the text position p + shift(s) (text after
// images; 0 for text-only sequences, so text rows are bit-identical to the plain RoPE). The bound slot (cur) serves
// the single-sequence kernels, del[slot] the batched ones. Every worker has its own tables (struct MmPos, engine.h) and
// passes them to its kernels (Worker::mm_): a card can hold two workers (TP rank + D3 C worker or pipeline stage) that
// run different sequences at the same time, so a per-card variable would give one worker the other's positions.
// YaRN RoPE scaling (opt-in, Worker::set_yarn): per-frequency inverse frequencies (NTK-by-parts blend of the
// interpolated / extrapolated ones) and the attention factor; on = 0 keeps the native RoPE
struct YarnTab {
    int on = 0;
    float m = 1.f;
    float inv[ROT / 2] = {};
};
__device__ YarnTab g_yarn;
// QE_KV4_EMU (compile-time, off in the engine; tools/mb/kv4_rt.cu and gate builds define it): the FP8 writer can round
// rows through the 4-bit format (FLASH_KV4_EMU, [qfn-kv4-gate]); without it the default FP8 k_qsa_prep is master's
#ifndef QE_KV4_EMU
#define QE_KV4_EMU 0
#endif
#if QE_KV4_EMU
// FLASH_KV4_EMU (quality gate only, [qfn-kv4-gate]): the KV writer rounds each K / V row through the planned 4-bit format
// before the fp8 store: randomised 256-point Hadamard, groups of 32 with fp16 scales, 16 levels at half offsets
// ((n - 7.5) s, n = 0..15), the best of 4 clip ratios, then rotated back. Bit 0: K, bit 1: V, bit 2: no rotation,
// bit 3: 256 levels instead of 16 (sanity check of the rotation path: KL ~ fp8's own rounding), bit 4: V without
// rotation (K rotated: q.k needs no rotate-back; V rotated needs it before the output gate)
__device__ int g_kv4emu;
#endif
// angle of rotary frequency i (of ROT / 2) at cache index pos of slot `slot` (-1: the bound slot). Interleaved
// sections 11/11/10: frequency i uses the h position if i % 3 == 1, w if i % 3 == 2 (i < 30), else t
__device__ __forceinline__ float rope_freq(const MmPos& m, int pos, int i, int slot = -1) {
    int rp = pos;
    if (m.cur) {
        const int s = slot < 0 ? m.cur[0] : slot;
        const int r = pos - m.tab[1];
        if (m.tab[2] == s && r >= 0 && r < m.tab[0]) rp = m.tab[3 + 3 * r + (i % 3 == 1 ? 1 : (i % 3 == 2 && i < 30 ? 2 : 0))];
        else rp = pos + (slot < 0 ? m.cur[1] : m.del[slot]);
    }
    if (g_yarn.on) return (float)rp * g_yarn.inv[i];
    return (float)rp * powf((float)THETA, -2.f * i / ROT);
}
// sin / cos of a RoPE angle. YaRN (opt-in, FLASH_YARN / a context above 262,144): the fp32 angle reduced in double
// (the fast-math sincosf loses the phase of the high-frequency dims at 1M positions), times the attention factor
// (mscale) on both q and k as the reference applies it to cos / sin; off: the plain sincosf (bit-identical)
__device__ __forceinline__ void rope_sc(float f, float* sn, float* cs) {
    if (g_yarn.on) {
        double s, c;
        sincos((double)f, &s, &c);
        *sn = (float)s * g_yarn.m;
        *cs = (float)c * g_yarn.m;
        return;
    }
    sincosf(f, sn, cs);
}

