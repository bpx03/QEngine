// gpt-oss kernels: MXFP4 weight format. Lines 112-197 of src/gptoss/gptoss_kernels.cuh before the split.
// Holds: fp4pair, mx_scale, mx_sbyte, fp4dot32, fp4dot32_r, swiglu, gtimer, round_bf16, tail_pf.
// A piece of kernels.cuh, included there inside namespace gptoss; not a standalone header.
// ---------------------------------------------------------------- MXFP4
// Two e2m1 codes (bits 0-3 and 16-19 of t) as fp16 bit patterns: code bits 0-2 land in the fp16 exponent / top
// mantissa bit, the sign in bit 15. The fp16 value is the e2m1 value / 2^14 (exact, the subnormal 0.5 included).
__device__ __forceinline__ float2 fp4pair(uint32_t t) {
    const uint32_t h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    return __half22float2(*(const __half2*)&h);
}
// 2^(s - 127) * 2^14 (the fp4pair factor); scale bytes in the files are 112..137 (s = 0 would give 0, not 2^-127)
__device__ __forceinline__ float mx_scale(uint8_t s) { return __int_as_float((int)s << 23) * 16384.f; }
// Expert row record (plan D2): one aligned stream per weight row instead of a code plane and a scale plane:
//   [KB * 16 B codes][ceil(KB / 2) B: 4-bit scale offsets, low nibble = even block][1 B: the row's smallest scale]
// padded to 16 B (gate_up, 90 blocks: 1,488 B; down, 30 blocks: 496 B). Worst scale range in the files: 11 <= 15.
__host__ __device__ __forceinline__ int mx_rs(int KB) { return ((KB * 16 + ((KB + 1) >> 1) + 1 + 15) >> 4) << 4; }
__device__ __forceinline__ uint32_t mx_sbyte(const uint8_t* rec, int KB, int b) {
    const uint8_t* t = rec + KB * 16;
    return (uint32_t)t[(KB + 1) >> 1] + ((t[b >> 1] >> ((b & 1) * 4)) & 15u);
}
#ifdef GPTOSS_EXP_NOSCL   // timing experiment only (wrong output): the decode expert kernels without any scale load
#define MX_SCALE_AT(rec, KB, b) mx_scale(120)
#else
#define MX_SCALE_AT(rec, KB, b) mx_scale((uint8_t)mx_sbyte(rec, KB, b))
#endif
// one MXFP4 block (16 B = 32 codes, low nibble = even element) times 32 bf16 inputs (16 B aligned)
__device__ __forceinline__ float fp4dot32(uint4 c, const bf16* xb) {
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
    const uint4* xp = (const uint4*)xb;
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {   // word j: elements 8j .. 8j+7, nibble i = element i
        const uint32_t w = cw[j];
        const float2 e04 = fp4pair(w), e15 = fp4pair(w >> 4), e26 = fp4pair(w >> 8), e37 = fp4pair(w >> 12);
        const uint4 xv = xp[j];
        d += e04.x * __uint_as_float(xv.x << 16) + e15.x * __uint_as_float(xv.x & 0xffff0000u) +
             e26.x * __uint_as_float(xv.y << 16) + e37.x * __uint_as_float(xv.y & 0xffff0000u);
        d += e04.y * __uint_as_float(xv.z << 16) + e15.y * __uint_as_float(xv.z & 0xffff0000u) +
             e26.y * __uint_as_float(xv.w << 16) + e37.y * __uint_as_float(xv.w & 0xffff0000u);
    }
    return d;
}
// fp4dot32 with the 32 inputs already in registers (the same expression, so the same sum)
__device__ __forceinline__ float fp4dot32_r(uint4 c, const uint4* xr) {
    const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t w = cw[j];
        const float2 e04 = fp4pair(w), e15 = fp4pair(w >> 4), e26 = fp4pair(w >> 8), e37 = fp4pair(w >> 12);
        const uint4 xv = xr[j];
        d += e04.x * __uint_as_float(xv.x << 16) + e15.x * __uint_as_float(xv.x & 0xffff0000u) +
             e26.x * __uint_as_float(xv.y << 16) + e37.x * __uint_as_float(xv.y & 0xffff0000u);
        d += e04.y * __uint_as_float(xv.z << 16) + e15.y * __uint_as_float(xv.z & 0xffff0000u) +
             e26.y * __uint_as_float(xv.w << 16) + e37.y * __uint_as_float(xv.w & 0xffff0000u);
    }
    return d;
}
__device__ __forceinline__ float swiglu(float gate, float up) {
    gate = fminf(gate, 7.f);
    up = fminf(fmaxf(up, -7.f), 7.f);
    return (up + 1.f) * (gate * (1.f / (1.f + expf(-1.702f * gate))));
}
// ns clock for the bounded waits of the all-reduce: a peer that never arrives ends the step with an error after
// AR_WAIT_NS instead of spinning for an hour (review L4)
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
constexpr unsigned long long AR_WAIT_NS = 20000000000ull;
// -DGPTOSS_NOWAIT (memcheck builds only, EXTRA of build.sh): no tag wait. compute-sanitizer runs one kernel at a time,
// so a kernel that waits for a peer card's words would wait until the trap; the sums are then meaningless, the
// memory accesses are the same.
#ifdef GPTOSS_NOWAIT
#define AR_PENDING(c) false
#else
#define AR_PENDING(c) (c)
#endif
__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Tail prefetch (idea of [qfn-tailpf], bit-identical): a latency-bound kernel asks for the first bytes of the next
// byte-bound kernel's weights to be brought into L2, so that kernel's first loads do not start a DRAM round trip
// after the kernel boundary. tid / nt: this thread's index and the thread count of the whole launch.
__device__ __forceinline__ void tail_pf(const void* pf, size_t pfb, unsigned tid, unsigned nt) {
    if (!pf) return;
    for (size_t o = (size_t)tid * 128; o < pfb; o += (size_t)nt * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)pf + o));
}

