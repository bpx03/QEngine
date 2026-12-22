// Sparse MQA with the KV cache split by position over the TP ranks (no copy of the cache on every card).
// Position p lives on rank (p / KB) % R at local row (p / (KB*R)) * KB + p % KB. Per attention layer and block of up
// to ARB query rows: every rank scores its own indexer keys and keeps its local top-2048 (sparse regime), one host
// exchange of [q heads | candidates] lets every rank find the exact global top-2048, every rank attends over its share
// for all heads, and a second exchange merges the partial softmaxes (max, sum, weighted V) into each rank's own heads.
#pragma once
#include "engine.h"
namespace m5 {
constexpr int KB = 256;                        // positions per ownership block
constexpr int ARB = 64;                        // query rows per exchange round
constexpr int AW1_MAX = NHQ * HD + 2 * ITOPK;
inline constexpr int aw1_of(int hq) { return hq * HD + 2 * ITOPK; }  // round-1 words per row: own q heads + candidate keys/positions
constexpr int AW2 = NHQ * (HD + 2);            // round-2 words per row: partial o, max, sum for all heads
constexpr int SUBR = 8;
constexpr int RING_GUARD = VMAX;               // newest ring slots that may hold rejected-draft rows of a later position                        // query rows per old-row staging pass
inline int kv_local_n(int L, int r, int R) {   // positions < L owned by rank r
    const int full = L / (KB * R) * KB;
    const int rem = L % (KB * R) - r * KB;
    return full + (rem < 0 ? 0 : (rem > KB ? KB : rem));
}
// ring > 0: kc/vc are VRAM rings of 'ring' local rows and hk/hv the host copies of every row; ring == 0: kc/vc hold every row
void k_kv_store(const float* qkv, int ld, int koff, int T, bf16* kc, bf16* vc, int ring, bf16* hk, bf16* hv, int pos0, const int* dpos, int rank,
                int R, cudaStream_t st);
// copy the selected rows older than the ring from host RAM into stage [SUBR][ITOPK][2][HD] (rows t0..t0+tc of the block)
void k_stage_old(const bf16* hk, const bf16* hv, int ring, const int* sel, const int* nsel, int t0, int tc, int tend, int pos0, const int* dpos,
                 int rank, int R, bf16* stage, cudaStream_t st);
void k_ikey_store(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikc, int pos0, const int* dpos, int rank, int R, float* wts,
                  cudaStream_t st);
void k_pack_q(const float* qkv, int ld, int nq, int T, float* s1, cudaStream_t st);
void k_iscore_local(const float* iq, const float* wts, const bf16* ikc, int T, int pos0, const int* dpos, int rank, int R, int lds, float* sc,
                    cudaStream_t st);
void k_topk_local(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* s1, cudaStream_t st);
void k_topk_merge(const float* g1, int T, int rank, int R, int* sel, int* nsel, cudaStream_t st);
void k_mqa_partial(const float* g1, int T, int t0, int tc, int tend, int pos0, const int* dpos, int rank, int R, int hq, const bf16* kc, const bf16* vc,
                   int ring, const bf16* stage, const int* sel, const int* nsel, int dense, float* s2, cudaStream_t st);
void k_mqa_combine(const float* g2, int T, int rank, int R, int hq, bf16* out, cudaStream_t st);
void k_xchg(const float* part, float* out, int T, int rs, int pw0, int pwl, int ro0, int rol, int rank, int R, unsigned* dseq, float* hb, unsigned* fl,
            size_t maxn, unsigned* ctr, cudaStream_t st);
void k_allgather(const float* part, float* out, int n, int rank, int R, unsigned* dseq, float* hb, unsigned* fl, size_t maxn, unsigned* ctr,
                 cudaStream_t st);
// ---- unified KV (M5_KV_UNI=1) -------------------------------------------------------------------------------------
// Host RAM holds every K/V row once (hk/hv [position][HD], shared by the ranks, written by the position's owner rank).
// Every rank keeps in VRAM, per attention layer, kb/vb = [nr ring rows | nc line-cache rows]: the ring holds the last
// nr positions (row p % nr), the direct-mapped line cache older rows that sparse attention selected (row nr + hash(p),
// tag[slot] = p); a per-call overflow area (ok/ov, no rows) takes the rows that lost their cache slot this call.
// Indexer keys: positions < irep replicated on every rank (ikr), later ones on their owner rank (iks, local row
// loc_of(p) - irep / R). L <= irep: every rank scores every key, no exchange; L > irep: every rank scores its own keys,
// one exchange of the local top-ITOPK candidates, every rank merges the same global top-ITOPK. Every rank attends for
// its own NHQ/R heads over the selected rows (no exchange of partial softmaxes).
constexpr int CW = 2 * ITOPK;  // candidate words per row: keys, then global positions
void k_ukv_store(const float* qkv, int ld, int koff, int T, bf16* kb, bf16* vb, int nr, int nc, int* tag, bf16* hk, bf16* hv, int pos0, const int* dpos,
                 int rank, int R, cudaStream_t st);
void k_ukv_ikey(const float* kw, int ldk, const bf16* knw, const bf16* knb, int T, bf16* ikr, bf16* iks, int irep, int pos0, const int* dpos,
                int rank, int R, float* wts, cudaStream_t st);
// BF16 tensor-core indexer scores: split = 0: every key p < pos0 + T (index p), split = 1: this rank's keys (index loc_of(p))
void k_iscore_mma(const float* iq, const float* wts, const bf16* ikr, const bf16* iks, int irep, int T, int pos0, const int* dpos, int rank, int R,
                  int split, int lds, float* sc, cudaStream_t st);
// local top-ITOPK candidates of each row -> c1 [T][CW] (keys, global positions); rank/R = 0/1 when every key was scored
void k_topk_cand(const float* sc, int lds, int T, int pos0, const int* dpos, int rank, int R, float* c1, cudaStream_t st);
// global top-ITOPK of the R candidate lists g1 [R][T][CW] (R = 1: c1 itself); every rank keeps every winner (positions)
void k_topk_merge_all(const float* g1, int T, int R, int* sel, int* nsel, cudaStream_t st);
// selected rows older than the ring -> line cache (or the overflow area / host RAM); src [T][ITOPK]: row of each entry
// (< nr + nc: kb/vb row, < nr + nc + no: overflow row, < 0: host row -src - 1). Two launches (claim, fill).
struct UkvCtl {
    int* tag;                   // [nc] this layer's line-cache tags (-1: empty)
    unsigned long long* claim;  // [nc] (epoch << 32 | position, or 0xffffffff for a hit) of this call
    unsigned* ftok;             // [nc] epoch of the last fill
    unsigned long long* ov_key; // [no] deduplicated open-addressing overflow table: (epoch << 32 | position)
    unsigned* ep;               // call epoch (advanced by the fill launch)
    unsigned* ovc;              // overflow rows used this call
    unsigned* done;             // block counter of the fill launch
};
void k_ukv_fill(const int* sel, const int* nsel, int tc, int tend, int pos0, const int* dpos, int nr, int nc, int lognc, int no, UkvCtl c, bf16* kb,
                bf16* vb, bf16* ok, bf16* ov, const bf16* hk, const bf16* hv, int* src, cudaStream_t st);
// this rank's hq = NHQ/R heads over the row's keys: dense (every position <= the row's, all in the ring) or the selected rows via src
void k_mqa_uni(const float* qkv, int ld, int T, int hq, const bf16* kb, const bf16* vb, int nr, int nc, const bf16* ok, const bf16* ov, const bf16* hk,
               const bf16* hv, int pos0, const int* dpos, const int* src, const int* nsel, int dense, float* part, bf16* out, cudaStream_t st);
// replicated recent cache (rank 0 of 1 for the store/indexer kernels above): this rank's hq = NHQ/R heads over every key
size_t mqa_rep_part_floats(int T, int hq);
void k_mqa_rep(const float* qkv, int ld, int T, int hq, const bf16* kc, const bf16* vc, int pos0, const int* dpos, const int* sel, const int* nsel, int dense,
               float* part, bf16* out, cudaStream_t st);
}  // namespace m5
