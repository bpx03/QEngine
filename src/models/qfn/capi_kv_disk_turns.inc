// Flash-Next / Qwen4 C API: the queue at the disk cache's reader (FLASH_DISK_QUEUE, kv_disk_turns.h).
// Piece of struct FE, included in capi_kv_disk.inc; tests/kv_disk_turns_unit.cpp includes it in a struct of its own.
    // the read is done: a conversation of the archive (slot -1), found by best() like any other, or the file refused
    void dk_commit(std::unique_ptr<DkLoad> l) {
        l->th.join();
        if (l->ok && l->ms > 0 && l->bytes) dk_turns.rate += 0.3 * (l->bytes / l->ms - dk_turns.rate);
        const double ms = now_ms() - l->t0;
        DkEnt* en = nullptr;
        for (auto& x : dk_idx)
            if (x.path == l->path) en = &x;
        if (!l->ok) {
            fprintf(stderr, "[qflash] disk cache: %s refused (%s): the prompt prefills\n", l->path.c_str(),
                    l->damaged ? "checksum mismatch, file removed" : "read error");
            if (l->damaged) dk_drop(l->path);
            else if (en) en->fail_ms = now_ms();
            dk_count();
            return;
        }
        Conv d;
        d.id = next_id++;
        d.steer = l->steer;
        d.used = ++tick;
        const std::vector<int>& k = l->m.toks;
        d.toks.assign(k.begin(), l->whole ? k.end() : k.begin() + l->L);
        d.kv_n = l->whole ? l->m.kv_n : std::min(l->m.kv_n, l->L);
        size_t bytes = 0;
        for (auto& it : l->items) {
            const kvd::BlobMeta& b = l->m.blobs[it.first];
            bytes += it.second->bytes;
            if (b.kind == kvd::KV_SEG) d.segs.push_back(std::static_pointer_cast<Seg>(it.second));
            else if (b.kind == kvd::END_STATE) d.end = std::static_pointer_cast<State>(it.second);
            else d.ck.push_back(std::static_pointer_cast<State>(it.second));
        }
        d.dk_no = !l->whole;
        if (l->whole && (en || !dk_turns.readers)) {  // (with a queue not when the file was removed meanwhile, to make room: the next save writes it again)
            d.dk_path = l->path;
            d.dk_sig = dk_sig(d);
        }
        const int id = d.id;
        convs.push_back(std::move(d));
        dk_turns.over(l->path, l->L, now_ms());
        utimensat(AT_FDCWD, l->path.c_str(), nullptr, 0);  // recently used
        if (en) en->last_s = wall_s();
        fprintf(stderr, "[qflash] disk cache: conversation %d read back, %d of %zu tokens, %.2f GB in %.2f s (%s)\n", id, l->whole ? (int)k.size() : l->L,
                k.size(), bytes / 1e9, ms / 1000.0, l->path.c_str());
    }
    DkLoad* dk_loading(const std::string& path, int L) {
        for (auto& l : dk_loads)
            if (l->path == path && l->L == L) return l.get();
        return nullptr;
    }
    uint64_t dk_need(const DkPlan& pl) const {  // the bytes dk_begin reads for it
        uint64_t tot = 0;
        for (auto& b : pl.e->m.blobs)
            if (pl.whole || (b.kind == kvd::KV_SEG ? b.a < pl.L : b.kind == kvd::CK_STATE && b.a == pl.L))
                for (uint64_t x : b.size) tot += (x + 4095) / 4096 * 4096;
        return tot;
    }
    // finished reads into the archive, then the next ones in the queue begin, whoever asks
    void dk_pump() {
        dk_reap();
        for (;;) {
            uint64_t run = 0;
            for (auto& l : dk_loads) run += l->bytes;
            for (auto& a : dk_turns.q) a.begun |= dk_loading(a.path, a.L) != nullptr;  // (two prompts want the same)
            kvd::Turns::Ask* a = dk_turns.next(now_ms(), (int)dk_loads.size(), run, eff_budget());
            if (!a) return;
            a->begun = true;  // (whatever comes of it: its next ask looks again at what the files offer)
            for (auto& x : dk_idx)
                if (x.path == a->path) { dk_begin(DkPlan{&x, a->L, a->whole}, a->steer); break; }
        }
    }
    // dk_prepare with a queue. Never sleeps for a read: 1 = the server asks again, starts and steps of others go on meanwhile
    int dk_wait_turn(const int* ids, int n) {
        const double t = now_ms();
        const int tail = std::min(n, 4096);
        const long long sk = steer_key();
        kvd::Turns::Ask w;
        w.key = kvd::hash_bytes(ids + n - tail, (size_t)tail * 4) ^ ((uint64_t)n * 0x9e3779b97f4a7c15ull) ^ (uint64_t)sk;
        w.t0 = w.seen = t;
        if (auto* a = dk_turns.find(w.key)) a->seen = t;
        dk_pump();
        const auto later = [&] {
            bool busy = !pfs.empty();
            for (auto& q : sl) busy |= q.active;
            if (!busy) usleep(2000);  // (nothing runs: the server asks again at once)
            return 1;
        };
        const auto go = [&](const std::string& how) {  // this prompt's start goes on now
            if (auto* a = dk_turns.find(w.key); a && a->waited)
                fprintf(stderr, "[qflash] disk cache: a prompt of %d tokens waited %.2f s for its turn at the reader: %s\n", n, (now_ms() - a->t0) / 1000.0, how.c_str());
            dk_turns.drop(w.key);
            return 0;
        };
        if (auto* a = dk_turns.find(w.key)) {
            const DkLoad* l = a->begun ? dk_loading(a->path, a->L) : nullptr;
            if (l ? t - l->t0 < dk_load_ms && t - a->t0 < dk_turns.limit + dk_load_ms : !a->begun && t - a->t0 < dk_turns.limit) return later();
            if (l || !a->begun) return go("too long, it is read from scratch");
            w.t0 = a->t0, w.waited = a->waited;  // (its read is over: in memory now; else once more, on the same clock)
        }
        const DkPlan pl = dk_plan(ids, n);
        const int have = pl.e ? best(ids, n, false).L : 0;
        if (!pl.e || pl.L < have + ckpt_min) return go(have > 0 ? std::to_string(have) + " tokens are in memory" : "no file to read, it is read from scratch");
        if (t - w.t0 >= dk_turns.limit) return go("too long, it is read from scratch");
        w.path = pl.e->path, w.L = pl.L, w.whole = pl.whole, w.steer = sk, w.bytes = dk_need(pl);
        dk_turns.drop(w.key);
        dk_turns.q.push_back(w);
        dk_pump();
        auto* a = dk_turns.find(w.key);
        if (a->begun) return dk_loading(a->path, a->L) ? later() : go("its file cannot be read, it is read from scratch");
        uint64_t left = 0;
        for (auto& l : dk_loads) left += l->bytes - std::min<uint64_t>(l->bytes, (uint64_t)((t - l->t0 > 0 ? t - l->t0 : 0) * dk_turns.rate));
        if (!dk_turns.pays(*a, pl.L - have, left)) return go("reading it from scratch is quicker");
        a->waited = true;
        return later();
    }
