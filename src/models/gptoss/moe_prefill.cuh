// gpt-oss engine: prefill expert GEMM launch (forms 3, 4, 5). Lines 250-287 of src/gptoss/gptoss.cu before the split.
// Holds: G4_FORMS, gemm4_attr, launch_gemm (host side; kernels in kernels/moe_prefill.cuh).
// A piece of engine.cu, included there inside namespace gptoss after load_index.cuh; not a standalone header.
// ---------------------------------------------------------------- prefill expert GEMM launch (forms 3 and 4)
// cls: unit class 0..3 = 64 / 32 / 16 / 8 tokens. Form 4 (default): cp.async stages; F(class, 8-token groups, weight
// blocks per tile), picked in the microbench (gptoss_kbench, round 5). The 8-token class of the short down rows
// (30 blocks) runs 5-block tiles (271 vs 296 us per 128 units).
// Round 14 (form 5 = the form-4 kernels with another unit plan): class 4 = units of 65..128 tokens (<16,3>), and the
// gate_up launches may carry the SwiGLU epilogue (ebias != nullptr: `out` is the bf16 activation buffer).
#define G4_FORMS(F) F(0, 8, 5) F(1, 4, 5) F(2, 2, 7) F(3, 1, 7) F(4, 16, 3) F(5, 1, 5)   // 5 = class 3 of the short rows
static void gemm4_attr() {   // per context: the form-4 kernels use more than the 48 KB of static shared memory
#define F(c, n, k) CU(cudaFuncSetAttribute(k_mx_gemm4<n, k, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, g4_smem(n, k, NBLK))); \
    CU(cudaFuncSetAttribute(k_mx_gemm4<n, k, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, g4_smem(n, k, NBLK)));
    G4_FORMS(F)
#undef F
}
static void launch_gemm(int form, int cls, unsigned ny, cudaStream_t st, const uint8_t* cod, int NRW, int KB, const bf16* X, int ldx,
                        const int* un, float* out, const int* cntp, const bf16* ebias = nullptr, const float* ew = nullptr) {
    if (!ny) return;
    const dim3 gr((NRW + 239) / 240, ny);
    if (form >= 4) {
        // a form-4 launch can fail on its configuration (dynamic shared memory above the attribute of this context),
        // and a failed launch would leave stale sums behind without a sign (review r5 L3): ask for this launch's error
        cudaGetLastError();
        switch (cls == 3 && KB <= 32 && !ebias ? 5 : cls) {
#define F(c, n, k) case c: \
            if (ebias) k_mx_gemm4<n, k, 1><<<gr, 480, g4_smem(n, k, KB), st>>>(cod, NRW, KB, X, ldx, un, out, NRW / 2, cntp, ebias, ew); \
            else k_mx_gemm4<n, k, 0><<<gr, 480, g4_smem(n, k, KB), st>>>(cod, NRW, KB, X, ldx, un, out, NRW, cntp); \
            break;
        G4_FORMS(F)
#undef F
        }
        CU(cudaGetLastError());
    } else switch (cls) {
        case 0: k_mx_gemm3<8><<<gr, 480, 0, st>>>(cod, NRW, KB, X, ldx, un, out, NRW, cntp); break;
        case 1: k_mx_gemm3<4><<<gr, 480, 0, st>>>(cod, NRW, KB, X, ldx, un, out, NRW, cntp); break;
        case 2: k_mx_gemm3<2><<<gr, 480, 0, st>>>(cod, NRW, KB, X, ldx, un, out, NRW, cntp); break;
        default: k_mx_gemm3<1><<<gr, 480, 0, st>>>(cod, NRW, KB, X, ldx, un, out, NRW, cntp); break;
        }
}

