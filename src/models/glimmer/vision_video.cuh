// Video in the image tower (vision.cu): a pair of frames is one entry of the batch, as an image is. Included by vision.cu.
// What a pair has of its own:
//   - a patch sees both frames: the two halves of the patch matrix one after the other (existing kernels), where an image takes their sum;
//   - behind the last norm the 2 x 2 patches of a cell are averaged (video_compression_ratio 4), then 2 x 2 cells make a row, where an image takes 2 x 2 patches: k_pool;
//   - so a row covers 56 x 56 pixels, and the 16 patches of a row lie one behind the other in the list (video_order, vision_layout.h).
// A batch holds images or pairs, never both: the bits of an image do not depend on whether a video was there.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace glv {

constexpr int FRAME_TOKENS = 256;                             // most rows of a pair (video_processor, max_video_frame_tokens)

// ---- behind the last norm: residual [16 m][1536], fp32, normed -> [m][6144] fp16, element 4 d + cell: the mean of the cell's four patches
__global__ void k_pool(const float* __restrict__ x, __half* __restrict__ y) {
    const int p = blockIdx.x;
    for (int i = threadIdx.x; i < 6144; i += blockDim.x) {
        const float* a = x + ((size_t)p * 16 + (i & 3) * 4) * 1536 + (i >> 2);
        y[(size_t)p * 6144 + i] = __float2half_rn(((a[0] + a[1536]) + (a[2 * 1536] + a[3 * 1536])) * 0.25f);
    }
}

}  // namespace glv
