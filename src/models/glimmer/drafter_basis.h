// The space the rows of the drafter lie in: SCREEN_RANK orthonormal vectors of HID values, the most frequent directions of its last rows over texts of many
// kinds. The head of the drafts is screened in it (kernels/drafter_head.cuh). Made by tools/glimmer/draft_basis.py from rows of `glimmer_run --anchors DIR --rows`;
// part of the program as text (drafter_basis.inc, base64). It belongs to one drafter checkpoint: with another one the whole head is used
#pragma once
#include <cstdint>
#include <cstring>

namespace gl {

struct DraftBasis {                                           // the head, 64 bytes; then an INT4 module as in the checkpoint: codes [rank][width / 2], scales and offsets
    char magic[8];                                            // "GLBASIS1"
    int32_t rank, width;
    uint64_t drafter;                                         // of its checkpoint (`mark_add` below)
    char rest[40];
    const char* codes() const { return reinterpret_cast<const char*>(this + 1); }
    const char* scales() const { return codes() + (size_t)rank * width / 2; }
    const char* offsets() const { return scales() + (size_t)rank * (width / 256) * 2; }
};
static_assert(sizeof(DraftBasis) == 64, "as the tool writes it");
const DraftBasis* draft_basis();

// Which checkpoint: two of its tensors (norm.weight, the scales of the last layer's down_proj) as words of 32 bits, word i times 2 i + 1
inline uint64_t mark_add(uint64_t h, uint64_t& at, const void* p, size_t bytes) {
    for (size_t i = 0; i < bytes / 4; i++, at++) { uint32_t w; memcpy(&w, static_cast<const char*>(p) + i * 4, 4); h += w * (2 * at + 1); }
    return h;
}
constexpr const char* MARK_TENSORS[2] = {"norm.weight", "layers.4.mlp.down_proj.weight_scale"};

}  // namespace gl
