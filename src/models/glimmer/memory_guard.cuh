// Pages of the K/V pool that move to other places of it, and card memory that goes to other programs while the engine runs and comes back
// later ([gl15-vram]). Included by engine.cu.
// The pool is one range of addresses with memory mapped behind it in chunks (src/common/memory_vmm.h): graphs and tables keep their addresses
// when the last chunks go. The engine itself allocates next to nothing after its start, so little free memory means that another program took it.
#pragma once

namespace gl {

constexpr size_t POOL_CHUNK = 64u << 20;
constexpr double VRAM_LOW = 200e6, VRAM_AIM = 450e6;          // free bytes of a card: below the first the pool gives way until the second is free, or twice, four,
constexpr int VRAM_CALM = 5;                                  // eight times as much for a program that goes on asking. Looks in a row with enough memory before the pool grows again

// Makes pages [first, first + n) free: the used ones move to free ones elsewhere (copies inside the card). false: there are too few
bool Engine::Impl::clear(Card& c, uint32_t first, uint32_t n) {
    std::vector<uint32_t> used;
    for (uint32_t q = first; q < first + n; q++) if (c.pool.owners(q)) used.push_back(q);
    if (c.pool.free_pages() < n) return false;                // of the n pages that must be free, those that are not have to find a place outside
    if (used.empty()) return true;
    GL_CK(cudaStreamSynchronize(c.s)), GL_CK(cudaStreamSynchronize(c.copies));   // nothing reads the pages under their old numbers any more
    if (c.xs) GL_CK(cudaStreamSynchronize(c.xs));             // nor sends window tiles from them
    joined(c.s), joined(c.copies);
    std::map<uint32_t, uint32_t> to;
    for (uint32_t q : used) {
        const uint32_t r = to[q] = c.pool.take_outside(first, n);
        GL_CK(cudaMemcpyAsync(c.att.pool + r * PAGE_B, c.att.pool + q * PAGE_B, PAGE_B, cudaMemcpyDeviceToDevice, c.s));
    }
    for (const auto& m : to) c.pool.move(m.first, m.second);
    auto renumber = [&](std::vector<uint32_t>& v, uint32_t* table) {
        bool any = false;
        for (uint32_t& q : v) if (const auto i = to.find(q); i != to.end()) q = i->second, any = true;
        if (any) GL_CK(cudaMemcpy(table, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    };
    for (Slot& s : c.slots) {
        for (int k = 0; k < KV_HEADS; k++) renumber(s.pages[k], s.pt + (size_t)k * PT_N);
        renumber(s.ring, s.rt), renumber(s.dring, s.drt);
    }
    return true;
}

// The pool's memory: mapped in whole chunks (rounded down), or one block that stays: no such memory on this system, and the card without global pages.
// That one holds the window rings of all slots, exactly: rounded down, the last slot had none and every prompt given to it failed; and it never gives memory
uint32_t Engine::Impl::map_pool(Card& c, size_t bytes) {
    static const bool adapt = [] { const char* e = getenv("QE_VRAM_ADAPT"); return !(e && !strcmp(e, "0")); }();
    if (adapt && c.nkv && qe_vmm::supported(c.dev) && c.vm.reserve(c.dev, bytes, POOL_CHUNK, "K/V pool")) {
        c.vm.map_upto(pool_mapped(bytes, PAGE_B, c.vm.chunk, true), c.s, nullptr, p2p);
        if (const uint32_t pages = (uint32_t)(c.vm.mapped_bytes() / PAGE_B)) { c.att.pool = c.vm.base; return c.pages0 = pages; }
        c.vm.free_all();
    }
    c.att.pool = dev_alloc<char>(pool_mapped(bytes, PAGE_B, POOL_CHUNK, false));
    return c.pages0 = (uint32_t)(bytes / PAGE_B);
}

static double free_bytes(const Card& c) { size_t f = 0, t = 0; return !c.vm.empty() && qe_mem_info(&f, &t) == cudaSuccess ? (double)f : 1e18; }

// Graphs lie in card memory that the pool has left free: 440 MB of its 600 on one card, which leaves the guard's limit or a few MB more. So once, behind the warm-up and before
// anybody asks how large the pool is, a card with less than a chunk above that limit gives chunks until it has that (one, on one card of 24 GB), for good: else the guard takes the
// engine's own graphs for another program in one start and not in the next. all: until Card::keep is free again. A size that the user has set stays. Never below the rings of
// all slots and 32K positions. false: nothing given
bool Engine::Impl::pool_leaves(bool all) {
    bool any = false;
    for (int r = 0; r < ng; r++) {
        Card& k = cards[r];
        on(k);
        if (k.pool.free_pages() != k.pool.size() && k.nkv) throw std::runtime_error("pool_leaves: a page is in use");
        const double f = free_bytes(k), aim = all ? k.keep : VRAM_LOW + POOL_CHUNK;   // (a pool in one block never gives: free_bytes)
        if (!k.nkv || f >= aim) continue;
        if (cfg.pool_gb > 0) {
            if (!all && f < VRAM_LOW) fprintf(stderr, "[glimmer] card %d: GLIMMER_POOL_GB leaves %.2f GB free behind the graphs, less than the %.2f that the engine keeps for other programs: the pool will give some back\n", k.dev, f / 1e9, VRAM_LOW / 1e9);
            continue;
        }
        const double had = (double)k.vm.mapped_bytes(), least = ((double)cfg.slots * (WINDOW_LAYERS * KV_HEADS + (k.d.on ? D_LAYERS * k.d.nkv : 0)) + 34000. / PAGE_POS * k.nkv) * PAGE_B;
        const size_t stays = pool_stays(least, had, std::ceil((aim - f) / k.vm.chunk) * k.vm.chunk, k.vm.chunk);
        if (stays >= had) continue;
        k.pool.resize((uint32_t)(stays / PAGE_B));
        k.vm.release_above(stays), any = true;
        k.top = k.vm.mapped_bytes(), k.pages0 = (uint32_t)(k.top / PAGE_B);
        fprintf(stderr, "[glimmer] card %d: K/V pool %.2f GB with room for the graphs%s, %u pages\n", k.dev, k.top / 1e9, all ? " of steps with a vector" : "", k.pages0);
    }
    on(c);
    return any;
}

int Engine::memory_short() {
    int n = 0;
    p->give_copies(), use();
    in_turn(*p, [&](Card& c) {
        const double f = free_bytes(c);
        if (c.pool.size() == c.pages0 && f >= VRAM_LOW && f < 1e18) c.free0 = std::min(c.free0, f);
        if (!c.nkv || f >= VRAM_LOW) { if (c.press && ++c.eased >= VRAM_CALM) c.press = 0; return; }
        c.aim = VRAM_AIM * (1 << std::min(c.press++, 3)), c.calm = c.eased = 0;
        n = std::max(n, (int)((c.aim - f + POOL_CHUNK) / (PAGE_B * c.nkv)) + 1);
    });
    return n;
}
double Engine::memory_give(int spare) {
    double gave = 0;
    in_turn(*p, [&](Card& c) {
        const double f = free_bytes(c), had = (double)c.vm.mapped_bytes();
        if (!c.nkv || f >= VRAM_LOW) return;
        const double least = ((double)c.pool.size() - c.pool.free_pages() + spare * c.nkv) * PAGE_B;   // what is in use stays
        const size_t keep = pool_stays(least, had, c.aim - f, c.vm.chunk);
        const uint32_t pages = (uint32_t)(keep / PAGE_B);
        if (keep >= had || pages >= c.pool.size() || [&] { for (int i = 0; i < p->tower.n; i++) if (p->tower.rank[i] == c.rank && p->tower.pages[i] && p->tower.first[i] + p->tower.pages[i] > pages) return true; return false; }() || !p->clear(c, pages, c.pool.size() - pages)) return;
        c.pool.resize(pages);
        for (int r = 0; r < p->ng; r++) { const Card& k = p->cards[r]; GL_CK(cudaStreamSynchronize(k.s)), GL_CK(cudaStreamSynchronize(k.copies)); if (k.xs) GL_CK(cudaStreamSynchronize(k.xs)); }
        p->joined(c.s), p->joined(c.copies);
        gave += (double)c.vm.release_above(keep);
        fprintf(stderr, "[glimmer] card %d: another program took memory (%.2f GB free): the K/V pool gives %.2f GB back, %.2f GB stay\n", c.dev, f / 1e9, (had - c.vm.mapped_bytes()) / 1e9, c.vm.mapped_bytes() / 1e9);
    });
    return gave;
}
double Engine::memory_take() {
    double took = 0;
    in_turn(*p, [&](Card& c) {
        if (c.pool.size() >= c.pages0 || c.vm.empty()) return;
        const double f = free_bytes(c), had = (double)c.vm.mapped_bytes(), room = std::min(f - std::min(VRAM_AIM, std::max(VRAM_LOW + c.vm.chunk, c.free0)), commit_left() - COMMIT_LEAST);   // what was free beside the whole pool may be less than the aim. Windows: the commit left too
        if (room < c.vm.chunk) { c.calm = 0; return; }
        if (++c.calm < VRAM_CALM) return;
        size_t added = 0;
        c.vm.map_upto(std::min((size_t)had + (size_t)(room / c.vm.chunk) * c.vm.chunk, c.top ? c.top : c.vm.total), c.s, &added, p->p2p);   // up to the range's end; what fails stays as it is
        c.calm = 0;
        if (!added) return;
        c.pool.resize(std::min(c.pages0, (uint32_t)(c.vm.mapped_bytes() / PAGE_B)));
        took += (double)added;
        fprintf(stderr, "[glimmer] card %d: memory is free again: the K/V pool has %.2f GB\n", c.dev, c.vm.mapped_bytes() / 1e9);
    });
    return took;
}

}  // namespace gl
