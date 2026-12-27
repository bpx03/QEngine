// CPU unit test for Mistral 5 online hot-expert promotion (moe_promote.h + M5_COLD_FOLLOW KeepL invalidation):
//   1. promote_rd_offset() matches Prefill::load_owner()'s exact card-rotation layout for NG = 2, 3, 4 (including uneven RTR on 3 cards).
//   2. promote_pick() selects disjoint (hot, cold) pairs with strict margin, cap, tie handling, and no-op edge cases.
//   3. Clearing M5_COLD_FOLLOW's KeepL table (memset 255) on an expert swap guarantees keep_pick() never returns a stale cached w1 slot.
// Build & run by hand:
//   g++ -std=c++20 -O2 -pthread -DM5_NG=2 -Isrc/models/mistral5 tests/mistral5_promote_unit.cpp -o promote_unit && ./promote_unit
#include "moe_promote.h"
#include "state_split.h"

#include <array>
#include <barrier>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <set>
#include <thread>
#include <type_traits>
#include <vector>

#define DI inline
typedef unsigned long long u64;
struct D3 { int x = 0; };
static thread_local D3 threadIdx;
static D3 blockDim;
static std::unique_ptr<std::barrier<>> bar;
static void __syncthreads() { bar->arrive_and_wait(); }
namespace m5 {
constexpr int NEXP = 512;
struct GemvP { const char* w; u64 estride; };
#include "kernels/moe_keep.cuh"
}

static int bad = 0, runs = 0;
static void verdict(bool ok, const char* what) { runs++, bad += !ok; printf("%-6s %s\n", ok ? "ok" : "FAILED", what); }

// Simulate Prefill::load_owner() (prefill.cuh) packing of router+latent rd slices across all NG cards,
// then verify promote_rd_offset() locates every expert row identically on every card after swaps.
static bool test_rd_replication(int ng, const int* rtr, const int* rtr0, int latr, int hidden) {
    const size_t elem = 2;  // bf16
    std::vector<uint64_t> rd_bytes(ng);
    uint64_t total_bytes = 0;
    for (int g = 0; g < ng; g++) {
        rd_bytes[g] = (uint64_t)(rtr[g] + latr) * (uint64_t)hidden * elem;
        total_bytes += rd_bytes[g];
    }
    // Reference owner slices (card g's own rd: first rtr[g] rows = expert id * 10000 + col, next latr rows = latent sentinel)
    std::vector<std::vector<uint16_t>> own(ng);
    for (int g = 0; g < ng; g++) {
        own[g].resize(rd_bytes[g] / elem);
        for (int i = 0; i < rtr[g]; i++) {
            const int e = rtr0[g] + i;
            for (int c = 0; c < hidden; c++) own[g][(size_t)i * hidden + c] = (uint16_t)((e * 37 + c) & 0xffff);
        }
        for (int i = 0; i < latr; i++) {
            for (int c = 0; c < hidden; c++) own[g][(size_t)(rtr[g] + i) * hidden + c] = (uint16_t)(0xA000u + g * 256 + i);
        }
    }
    // Replicate across all cards exactly like Prefill::load_owner(): j = 0..ng-1, g = (r + j) % ng
    std::vector<std::vector<uint16_t>> card_rd(ng, std::vector<uint16_t>(total_bytes / elem));
    for (int r = 0; r < ng; r++) {
        size_t dst = 0;
        for (int j = 0; j < ng; j++) {
            const int g = (r + j) % ng;
            std::copy(own[g].begin(), own[g].end(), card_rd[r].begin() + dst);
            dst += own[g].size();
        }
    }
    auto owner_of = [&](int e, int& local_r) {
        for (int g = 0; g < ng; g++) if (e >= rtr0[g] && e < rtr0[g] + rtr[g]) { local_r = e - rtr0[g]; return g; }
        local_r = 0;
        return 0;
    };
    // Perform cross-card and same-card swaps across all cards using promote_rd_offset()
    std::vector<std::pair<int, int>> swaps = {{0, 511}, {1, 256}, {171, 344}, {172, 500}, {127, 384}, {42, 420}};
    std::vector<int> perm(512);
    std::iota(perm.begin(), perm.end(), 0);
    for (auto [eh, ec] : swaps) {
        int rh = 0, rc = 0;
        const int gh = owner_of(eh, rh), gc = owner_of(ec, rc);
        std::vector<uint16_t> row_h(hidden), row_c(hidden);
        for (int c = 0; c < hidden; c++) {
            row_h[c] = (uint16_t)((perm[ec] * 37 + c) & 0xffff);
            row_c[c] = (uint16_t)((perm[eh] * 37 + c) & 0xffff);
        }
        std::swap(perm[eh], perm[ec]);
        for (int r = 0; r < ng; r++) {
            const uint64_t oh = promote_rd_offset(r, gh, ng, rd_bytes.data(), rh, hidden, elem);
            const uint64_t oc = promote_rd_offset(r, gc, ng, rd_bytes.data(), rc, hidden, elem);
            if (oh + (uint64_t)hidden * elem > total_bytes || oc + (uint64_t)hidden * elem > total_bytes) return false;
            std::copy(row_h.begin(), row_h.end(), card_rd[r].begin() + oh / elem);
            std::copy(row_c.begin(), row_c.end(), card_rd[r].begin() + oc / elem);
        }
    }
    // Verify EVERY card has the exact updated router row for EVERY expert 0..511, AND latent rows are untouched!
    for (int r = 0; r < ng; r++) {
        for (int e = 0; e < 512; e++) {
            int lr = 0;
            const int g = owner_of(e, lr);
            const uint64_t off = promote_rd_offset(r, g, ng, rd_bytes.data(), lr, hidden, elem);
            for (int c = 0; c < hidden; c++) {
                if (card_rd[r][off / elem + c] != (uint16_t)((perm[e] * 37 + c) & 0xffff)) return false;
            }
        }
        // Check latent rows untouched
        size_t off_el = 0;
        for (int j = 0; j < ng; j++) {
            const int g = (r + j) % ng;
            for (int i = 0; i < latr; i++) {
                for (int c = 0; c < hidden; c++) {
                    if (card_rd[r][off_el + (size_t)(rtr[g] + i) * hidden + c] != (uint16_t)(0xA000u + g * 256 + i)) return false;
                }
            }
            off_el += rd_bytes[g] / elem;
        }
    }
    return true;
}

static bool test_pick() {
    std::vector<unsigned> hits(512, 10);
    // Cold experts 400..404 are hotter than hot experts 0..4
    hits[0] = 0; hits[1] = 1; hits[2] = 5; hits[3] = 8; hits[4] = 9;
    hits[400] = 50; hits[401] = 30; hits[402] = 20; hits[403] = 10; hits[404] = 11;
    std::vector<std::pair<int, int>> pairs;
    promote_pick(hits.data(), 512, 350, 32, 2, pairs);
    // Expected: (0,400) [50 > 0+2], (1,401) [30 > 1+2], (2,402) [20 > 5+2], (3,404) [11 > 8+2], stop at (4,403) [10 <= 9+2]
    if (pairs.size() != 4) return false;
    if (pairs[0] != std::make_pair(0, 400) || pairs[1] != std::make_pair(1, 401) ||
        pairs[2] != std::make_pair(2, 402) || pairs[3] != std::make_pair(3, 404)) return false;
    // Cap test
    promote_pick(hits.data(), 512, 350, 2, 2, pairs);
    if (pairs.size() != 2 || pairs[0] != std::make_pair(0, 400) || pairs[1] != std::make_pair(1, 401)) return false;
    // All-VRAM edge case (hot_vram == 512 -> 0 pairs)
    promote_pick(hits.data(), 512, 512, 32, 2, pairs);
    if (!pairs.empty()) return false;
    // Zero cold hits -> 0 pairs
    std::vector<unsigned> z(512, 0);
    z[0] = 100;
    promote_pick(z.data(), 512, 350, 32, 0, pairs);
    if (!pairs.empty()) return false;
    return true;
}

// Verify M5_COLD_FOLLOW KeepL invalidation: after populating cached slots for cold experts,
// swapping one of those cold experts and clearing KeepL with memset(255) forces a clean miss + reload.
static bool test_keep_invalidation() {
    if constexpr (!m5::KEEP) return true;
    const int T = 32, np = 8, hot = 350;
    m5::KeepL k;
    memset(&k, 255, sizeof k);
    const m5::KeepP p{&k, nullptr, hot, np};
    std::vector<int> lt(m5::KEEPS), od(m5::KEEPS);
    blockDim.x = T;
    bar = std::make_unique<std::barrier<>>(T);

    auto run_step = [&](const std::vector<int>& req) {
        std::vector<int> out(req);
        std::vector<std::thread> th;
        for (int t = 0; t < T; t++) th.emplace_back([&, t] {
            threadIdx.x = t;
            m5::keep_pick(p, out.data(), lt.data(), od.data(), (int)out.size());
        });
        for (auto& x : th) x.join();
        return out;
    };

    // Step 1: cold expert 400 misses and gets cached into a slot (encoded as 400 | ((slot+1) << 16))
    auto r1 = run_step({10, 400, 401});
    if ((r1[1] & 0xffff) != 400 || (r1[1] >> 16) == 0) return false;
    const int cached_slot = (r1[1] >> 16) - 1;

    // Step 2: before swap, expert 400 hits the cache (encoded as 512 + cached_slot)
    auto r2 = run_step({10, 400, 401});
    if (r2[1] != 512 + cached_slot) return false;

    // Swap occurs -> promote.cuh invalidates KeepL with memset(255)
    memset(&k, 255, sizeof k);

    // Step 3: after swap + clear, expert 400 MUST NOT hit the old cached slot; it must miss and reload from host RAM
    auto r3 = run_step({10, 400, 401});
    if (r3[1] >= 512 && r3[1] < 65536) return false;  // stale cache hit!
    if ((r3[1] & 0xffff) != 400 || (r3[1] >> 16) == 0) return false;  // expected fresh miss + write-through
    return true;
}

int main() {
    {
        const int rtr2[2] = {256, 256}, rtr0_2[2] = {0, 256};
        verdict(test_rd_replication(2, rtr2, rtr0_2, 384, 32), "rd replication offsets NG=2 (all cards match after swaps)");
    }
    {
        const int rtr3[3] = {172, 172, 168}, rtr0_3[3] = {0, 172, 344};
        verdict(test_rd_replication(3, rtr3, rtr0_3, 256, 32), "rd replication offsets NG=3 (uneven RTR 172/172/168)");
    }
    {
        const int rtr4[4] = {128, 128, 128, 128}, rtr0_4[4] = {0, 128, 256, 384};
        verdict(test_rd_replication(4, rtr4, rtr0_4, 192, 32), "rd replication offsets NG=4");
    }
    verdict(test_pick(), "promote_pick disjoint selection, margin, cap, and edge cases");
    verdict(test_keep_invalidation(), "M5_COLD_FOLLOW KeepL invalidation on swap prevents stale cache hit");
    {
        // Verify tie / inv_tie bijection across arbitrary swaps: original slot id tie-breaks map back to the exact current physical slot.
        std::array<unsigned short, 512> tie{}, inv{};
        for (int e = 0; e < 512; e++) tie[e] = inv[e] = (unsigned short)e;
        const std::vector<std::pair<int, int>> sw = {{0, 511}, {5, 400}, {0, 400}, {127, 384}, {5, 511}, {323, 324}};
        for (auto [eh, ec] : sw) {
            std::swap(tie[eh], tie[ec]);
            inv[tie[eh]] = (unsigned short)eh;
            inv[tie[ec]] = (unsigned short)ec;
        }
        bool ok = true;
        for (int e = 0; e < 512; e++) ok &= (inv[tie[e]] == e && tie[inv[e]] == e);
        verdict(ok, "tie/inv_tie bijection preserved across chained swaps");
    }
    printf("%d/%d passed\n", runs - bad, runs);
    return bad != 0;
}
