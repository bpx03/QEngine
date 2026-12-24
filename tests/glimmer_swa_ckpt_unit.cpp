// CPU unit test for Glimmer SWA-2048 ring prefix checkpoints (archive.h: safe_lcp_ckpts, SwaCkptBuf, ArchiveManager).
#include "models/glimmer/archive.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace glimmer;

static SwaCkpt make_ckpt(int pos, int swa_cap, size_t shard_bytes, bool pinned = false) {
    SwaCkpt ck;
    ck.pos = pos;
    ck.swa_rows = std::min(pos, swa_cap);
    ck.total_bytes = shard_bytes;
    ck.pinned = pinned;
    ck.shards[0] = std::make_shared<SwaCkptBuf>(shard_bytes);
    return ck;
}

static std::vector<int> make_seq(int n, int base = 100) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = base + (i % 50000);
    return v;
}

int main() {
    const int swa_win = 2048;
    const int swa_cap = swa_win + kArchDflMaxBlock;  // 2064

    // 1. Live SWA ring directly usable (short sequence <= 2064 or tail rollback <= 16)
    {
        auto cached = make_seq(4743);
        auto q_append = cached;
        q_append.push_back(99999);
        LcpMatch m = safe_lcp_ckpts(cached, {}, q_append.data(), (int)q_append.size(), swa_win);
        assert(m.lcp == 4743 && m.ckpt_idx == -1);

        // Exact repeat: must compute at least 1 token -> 4742
        LcpMatch m_rep = safe_lcp_ckpts(cached, {}, cached.data(), (int)cached.size(), swa_win);
        assert(m_rep.lcp == 4742 && m_rep.ckpt_idx == -1);

        // Rollback 16 tokens -> still intact in 2064-row ring
        auto q_rb16 = cached;
        q_rb16[4727] = 777777;
        LcpMatch m_rb16 = safe_lcp_ckpts(cached, {}, q_rb16.data(), (int)q_rb16.size(), swa_win);
        assert(m_rb16.lcp == 4727 && m_rb16.ckpt_idx == -1);

        // Rollback 17 tokens WITHOUT checkpoints -> must refuse (returns 0)
        auto q_rb17 = cached;
        q_rb17[4726] = 777777;
        LcpMatch m_rb17 = safe_lcp_ckpts(cached, {}, q_rb17.data(), (int)q_rb17.size(), swa_win);
        assert(m_rb17.lcp == 0 && m_rb17.ckpt_idx == -1);
    }

    // 2. gpetrovic agent repro: 155,738-tok history, temporary note removed from previous user msg
    //    (reply was 300 tokens, note removed 40 tokens before prompt end -> match=155,398).
    {
        auto cached = make_seq(155738);
        auto next_turn = cached;
        next_turn[155398] = 888888;  // note removed here
        next_turn.resize(155900, 123);

        // Without checkpoints: 0
        assert(safe_lcp_ckpts(cached, {}, next_turn.data(), (int)next_turn.size(), swa_win).lcp == 0);

        // With system checkpoint (4500), message-start checkpoint (155200), and prompt-end checkpoint (155438)
        std::vector<SwaCkpt> cks;
        cks.push_back(make_ckpt(4500, swa_cap, 4096, /*pinned=*/true));
        cks.push_back(make_ckpt(155200, swa_cap, 4096, /*pinned=*/true));
        cks.push_back(make_ckpt(155438, swa_cap, 4096, /*pinned=*/false));  // 40 tok past match -> wrapped

        LcpMatch m = safe_lcp_ckpts(cached, cks, next_turn.data(), (int)next_turn.size(), swa_win);
        assert(m.lcp == 155200 && m.ckpt_idx == 1);

        // If divergence is within 16 tokens of prompt-end checkpoint (e.g. note was 10 tokens),
        // prompt-end checkpoint resumes at EXACT match!
        auto next_close = cached;
        next_close[155428] = 888888;
        LcpMatch mc = safe_lcp_ckpts(cached, cks, next_close.data(), (int)next_close.size(), swa_win);
        assert(mc.lcp == 155428 && mc.ckpt_idx == 2);
    }

    // 3. Hazelhof single-message edit repro: 4,349 tokens edited at 90% / 50% / 2%
    {
        auto cached = make_seq(4349);
        std::vector<SwaCkpt> cks;
        cks.push_back(make_ckpt(40, swa_cap, 1024, true));
        cks.push_back(make_ckpt(1024, swa_cap, 1024, false));
        cks.push_back(make_ckpt(2048, swa_cap, 1024, false));
        cks.push_back(make_ckpt(3072, swa_cap, 1024, false));
        cks.push_back(make_ckpt(4096, swa_cap, 1024, false));
        cks.push_back(make_ckpt(4349, swa_cap, 1024, false));

        // 90% edit (~3914) -> hits 3072
        auto q90 = cached;
        q90[3914] = 999991;
        LcpMatch m90 = safe_lcp_ckpts(cached, cks, q90.data(), (int)q90.size(), swa_win);
        assert(m90.lcp == 3072 && m90.ckpt_idx == 3);

        // 50% edit (~2175) -> hits 2048
        auto q50 = cached;
        q50[2175] = 999992;
        LcpMatch m50 = safe_lcp_ckpts(cached, cks, q50.data(), (int)q50.size(), swa_win);
        assert(m50.lcp == 2048 && m50.ckpt_idx == 2);

        // 2% edit (~120) -> hits 40 (system boundary)
        auto q02 = cached;
        q02[120] = 999993;
        LcpMatch m02 = safe_lcp_ckpts(cached, cks, q02.data(), (int)q02.size(), swa_win);
        assert(m02.lcp == 40 && m02.ckpt_idx == 0);
    }

    // 4. RAII host-RAM refcount accounting & ArchiveManager RAM checkpoint match + eviction
    {
        const size_t base_live = swa_ckpt_live_bytes().load();
        const long long base_charged = qe_hostmem::charged().load();
        {
            Config cfg;
            cfg.is_swa.assign(52, true);
            for (int i = 3; i < 52; i += 4) cfg.is_swa[i] = false;
            ArchiveManager am;
            am.init(cfg, 1, 2, true);

            ArchiveEntry e;
            e.conv_id = 1;
            e.ids = make_seq(5000);
            e.swa_rows = swa_cap;
            e.n_pages = (5000 + kArchKvPageSize - 1) / kArchKvPageSize;
            e.content_hash = hash_token_ids(e.ids.data(), e.ids.size());
            e.total_bytes = 65536;
            e.shards[0] = std::make_shared<std::vector<uint8_t>>(65536);

            SwaCkpt shared_ck = make_ckpt(4500, swa_cap, 8192, true);
            SwaCkpt per_ck = make_ckpt(4700, swa_cap, 8192, false);
            assert(swa_ckpt_live_bytes().load() == base_live + 16384);

            // Sharing via copy does NOT double-count live bytes
            e.swa_ckpts.push_back(shared_ck);
            e.swa_ckpts.push_back(per_ck);
            assert(swa_ckpt_live_bytes().load() == base_live + 16384);
            assert(am.put_ram(std::move(e)));

            // Query diverging at 4650 -> hits archived checkpoint 4500 (ckpt_idx=0)
            auto q = make_seq(5000);
            q[4650] = 777123;
            ArchiveMatch hit = am.find_best_match(q.data(), (int)q.size(), 0);
            assert(hit.kind == ArchiveMatch::RAM && hit.lcp == 4500 && hit.ckpt_idx == 0);

            // Eviction drops non-pinned checkpoint first
            assert(am.evict_one_ram_ckpt());
            ArchiveMatch hit2 = am.find_best_match(q.data(), (int)q.size(), 0);
            assert(hit2.kind == ArchiveMatch::RAM && hit2.lcp == 4500 && hit2.ckpt_idx == 0);
        }
        // All RAII buffers released cleanly back to baseline
        assert(swa_ckpt_live_bytes().load() == base_live);
        assert(qe_hostmem::charged().load() == base_charged);
    }

    printf("glimmer_swa_ckpt_unit: ALL PASSED\n");
    return 0;
}
