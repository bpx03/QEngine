// Image rows of a multimodal prompt (Flash-Next / Qwen4, Mistral 5): device-side ids >= kImgToken select rows of the image
// embedding table (the vision encoder's output in mapped host memory, qe_img::grow in img_table.h) in place of the token
// embedding. Moved from Flash-Next's kernels/attention_rope.cuh, unchanged.
// A piece, not a standalone header: included inside the engine's namespace after its hidden size H and bf16; one g_img per
// device TU, set by the engine (cudaMemcpyToSymbol on every card).
__device__ const bf16* g_img = nullptr;
__device__ __forceinline__ const bf16* emb_row(const bf16* emb, int tok) {
    return tok >= kImgToken ? g_img + (size_t)(tok - kImgToken) * H : emb + (size_t)tok * H;
}
