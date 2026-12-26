// Flash-Next / Qwen4 C API: slot controls, tiers, monitor. Lines 8607-9696 of flash_capi.cpp before the R5 split.
// Holds: park, grammar, force, ban, logit bias, cut, logprobs, stops / trim, debug, reset, cache / archive tiers, decode_calibrate.
// Piece of capi.cpp, included inside extern "C" after capi_step.inc.
// ---- [qfn-ttft-park] park / unpark (the 27B's [q27-park-c] design): a reply beyond the decode seats gets its first token
// from a prompt seat and is parked: its host fields and each card's per-slot rows (speculative state with the drafts,
// sampling parameters with their counter, penalty counts) go to a record, its conversation is held (archive copy never
// evicted) and the slot is released (the rows stay there as an idle conversation; a start that needs the slot writes
// them to the archive with the end state incl. the pending rows, as any idle one). qe_unpark resumes through
// start_begin's restore (the live end in place when the slot still holds it, else the archived end state into any free
// slot), drops the prefill and restores the rows: the next step starts from the same state, position, pending token
// and drafts as if it never left. Refused: grammar, token ban, images, faults, prompts in flight, mode B / hybrid pp,
// archive off; the server refuses logprobs. Handle >= 1, or -1.
int qe_can_admit(void* p, int n);
int qe_park(void* p, int slot) {
    FE* e = (FE*)p;
    if (!e->batch_api || e->ppb || e->pph || !e->budget || slot < 0 || slot >= (int)e->sl.size()) return -1;
    Slot& q = e->sl[slot];
    if (!q.active || q.paused || q.con || !q.fz.empty() || q.ban || q.fault || q.pending < 0 || !q.conv || q.hist.empty() ||
        e->prefilling(slot) || q.pending >= VOCAB || (int)q.hist.size() + MAXP + 3 > e->ctx)
        return -1;  // (at the context edge its resume would be refused for good: qfn_park_review L3)

    for (int t : q.hist)
        if (t >= kImgToken) return -1;
    for (int r = 0; r < e->ng; r++)
        if (e->W[r]->lp_slot_on(slot)) return -1;  // (logprobs capture: per-slot host buffer)
    // parked copies cannot be evicted: at most kParkFrac of the archive budget (27B review M5). Counted is what the held
    // copy pins (qfn_park_review M3): its archived blobs now (rows, end state, checkpoints) plus the rows and the end state
    // the eviction of its slot still writes. 64 agents on the 48 GB archive: half of it held ~10 parked replies of ~1 GB
    // as first counted (TTFT p50 4.4 s), 3/4 with the blobs counted holds the ~45 needed
    constexpr double kParkFrac = 0.75;
    size_t sb = 0;
    for (int r = 0; r < e->ng; r++) {
        std::vector<Worker::Piece> ps;
        e->W[r]->state_sizes_of(slot, true, ps);
        for (auto& x : ps) sb += x.n;
    }
    sb += e->dfl_room((int)q.hist.size());
    const Conv& cv = *q.conv;
    const bool end_now = q.synced && cv.end && cv.end->pos == (int)q.hist.size();
    const size_t need = e->copy_bytes(cv) + (end_now ? 0 : sb) +
                        (size_t)(std::max(0, (int)q.hist.size() - cv.kv_n) * kv_ram_tok_bytes() * 1.1);
    size_t held = 0;
    for (auto& kv : e->parked) held += kv.second.bytes;
    if (held + need > e->eff_budget() * kParkFrac) {
        if (e->log) fprintf(stderr, "[qflash] park: slot %d refused, parked copies %.2f + %.2f GB over %.0f %% of the archive\n",
                            slot, held / 1e9, need / 1e9, kParkFrac * 100);
        return -1;
    }
    e->drain();
    FE::ParkRec r;
    r.conv = q.conv->id;
    r.hist = q.hist;
    r.pending = q.pending, r.remain = q.remain, r.ck = q.ck;
    r.pen = q.pen, r.nolk = q.nolk, r.want_drafts = q.want_drafts, r.noahead = q.noahead;
    r.steer = q.conv->steer;
    r.bias = q.bias;  // [logit-bias]
    r.affinity = q.conv->affinity;
    r.bytes = need;
    r.dev.resize(e->ng);
    e->job = [&](int rr) { e->W[rr]->park_save(slot, r.pen, r.dev[rr]); };
    e->run("qe_park");
    q.conv->parked++;
    qe_release(p, slot);
    const int h = e->park_next++;
    if (e->log) fprintf(stderr, "[qflash] park: slot %d at %zu tokens (handle %d)\n", slot, r.hist.size(), h);
    e->parked[h] = std::move(r);
    e->n_park++;
    return h;
}

// resume a parked reply: its slot (>= 0, *extra = -1, or the next token when the held state did not serve and the
// pending token was prefilled), -1 when no slot / room is free now (nothing changed), -2 for an unknown handle, -3 when
// the prefilled resume faulted (the record is gone, the slot freed). The fallback prefills in one call (rare: the held
// copy is never evicted; qfn_park_review M2, stated)
// -4: a resume whose held copy did not serve is prefilled in pieces of FLASH_UNPARK_CHUNK rows (4096), one per call, so
// the other requests run between them (qfn_park_review M2); the caller calls again with the same handle until it returns
// the slot (or drops the handle: qe_park_drop frees the slot)
int qe_unpark(void* p, int h, int k, int* extra) {
    FE* e = (FE*)p;
    *extra = -1;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return -2;
    FE::ParkRec& r = it->second;
    const int L = (int)r.hist.size();
    auto finish = [&](int slot, bool exact) {  // the reply goes on in `slot`
        Slot& q = e->sl[slot];
        q.active = true;
        q.remain = r.remain >= 0 && !exact ? std::max(0, r.remain - 1) : r.remain;
        q.pen = r.pen, q.nolk = r.nolk, q.want_drafts = r.want_drafts, q.noahead = r.noahead;
        if (e->log) fprintf(stderr, "[qflash] unpark: handle %d in slot %d at %d tokens%s\n", h, slot, L, exact ? "" : " (prefilled)");
        e->parked.erase(it);
        e->n_unpark++;
        return slot;
    };
    auto prefill_rest = [&](int slot) {  // one piece; then the first token (start_finish)
        FE::Pf* pf = e->pf_of(slot);
        static const int chunk = std::max(256, env_int("FLASH_UNPARK_CHUNK", 4096));
        if (pf && pf->i < pf->n && !qe_prefill_more_slot(p, slot, chunk)) return -4;
        r.pf_slot = -1;
        *extra = qe_start_finish_slot(p, slot);
        e->n_unpark_pf++;
        if (*extra < 0) {  // a fault: the slot is freed, the caller fails this reply (review L1)
            e->parked.erase(it);
            qe_release(p, slot);
            *extra = -1;
            return -3;
        }
        return finish(slot, false);
    };
    if (r.pf_slot >= 0) return prefill_rest(r.pf_slot);  // the next piece of a resume in progress
    if (!qe_can_admit(p, L + 1)) return -1;  // (no start_begin and its side effects on every retry: 27B review M3)
    if (env_int("FLASH_TEST_UNPARK_MISS", 0)) {  // test: the held copy is lost (idle slot rows and archive copy dropped)
        for (int s2 = 0; s2 < (int)e->sl.size(); s2++) {
            Slot& y = e->sl[s2];
            if (y.active || e->pf_of(s2) || y.hist.size() < 2 || y.hist.size() > (size_t)L ||
                !std::equal(y.hist.begin(), y.hist.end(), r.hist.begin()))
                continue;
            e->drain();
            e->job = [&](int rr) { e->W[rr]->reset_slot(s2); };
            e->run("test_unpark_miss");
            y = Slot{};
        }
        if (Conv* c = e->conv_by_id(r.conv)) {
            c->parked = 0;
            e->evict_copy(c, "test: FLASH_TEST_UNPARK_MISS");
        }
        e->update_top();
        e->rebind();
    }
    std::vector<int> ids = r.hist;
    ids.push_back(r.pending);
    // the conversation's steering key, as it was parked; the caller's next selection is kept
    const int sv = e->steer_vec, sm = e->steer_mode, slo = e->steer_lo, shi = e->steer_hi;
    const float ss = e->steer_scale;
    FE::steer_unkey(r.steer, e->steer_vec, e->steer_mode, e->steer_lo, e->steer_hi, e->steer_scale);
    e->resume_mode = true;
    const int slot = qe_start_begin(p, ids.data(), L + 1, k, r.affinity, 0, nullptr, 0, nullptr, 0);
    e->resume_mode = false;
    e->steer_vec = sv, e->steer_mode = sm, e->steer_lo = slo, e->steer_hi = shi, e->steer_scale = ss;
    if (slot < 0) return -1;
    if (Conv* c = e->conv_by_id(r.conv)) c->parked = std::max(0, c->parked - 1);
    FE::Pf* pf = e->pf_of(slot);
    Slot& q = e->sl[slot];
    if (e->cs != slot) e->bind(slot);
    // the restored state's rows pending commit must be the parked ones (the end state incl. its pending rows, or the
    // slot itself); a committed state at L (a prompt-end checkpoint) after a park with pending rows is no exact resume:
    // the pending token is prefilled on it (review L5)
    std::vector<int> pm_src(e->ng);
    for (int rr = 0; rr < e->ng; rr++) pm_src[rr] = e->W[rr]->slot_prev_m(slot);
    int pm_rec;
    memcpy(&pm_rec, r.dev[0].data() + (size_t)(Worker::SPEC_ROW - 1) * 4, 4);
    const bool exact = pf && pf->i == L && q.hist.size() == (size_t)L && pm_src[0] == pm_rec;
    if (r.bias && !bias_set(e, slot, r.bias)) {  // [logit-bias] (never resumed without its bias: the caller fails the reply; before
        // park_restore: a failure here leaves the slot as start_begin restored it)
        fprintf(stderr, "[qflash] unpark: slot %d: no memory for its logit_bias table, the reply ends\n", slot);
        e->parked.erase(it);
        qe_release(p, slot);
        return -3;
    }
    // (also before a prefilled resume: its first token samples with the reply's parameters and counter, its penalty counts)
    e->job = [&](int rr) { e->W[rr]->park_restore(slot, r.pen, r.dev[rr]); };
    e->run("qe_unpark");
    if (r.nolk) e->each([&](Worker* w) { w->set_no_lookup(slot, true); }, "qe_unpark");
    if (exact) {
        for (auto pit = e->pfs.begin(); pit != e->pfs.end(); ++pit)
            if (&*pit == pf) { e->pfs.erase(pit); break; }
        q.pending = r.pending;
        q.ck = r.ck;
        q.lk_stale = true;
        q.bhist = -1;
        q.synced = false;
        e->lk_next = 0;
        e->prev_lk = false;
        return finish(slot, true);
    }
    // the held state did not serve (its archive write failed): the rest is prefilled, the pending token's row last,
    // piece by piece (-4 until the last piece)
    fprintf(stderr, "[qflash] unpark: slot %d resumed from %d of %d rows: the rest is prefilled\n", slot, pf ? pf->i : -1, L);
    q.pen = r.pen;  // (start_finish adds the first token to the restored counts)
    for (int rr = 0; rr < e->ng; rr++) e->W[rr]->set_slot_prev_m(slot, pm_src[rr]);  // (the restored state's, not the parked)
    r.pf_slot = slot;
    return prefill_rest(slot);
}

void qe_park_drop(void* p, int h) {
    FE* e = (FE*)p;
    auto it = e->parked.find(h);
    if (it == e->parked.end()) return;
    if (it->second.pf_slot >= 0) {  // a resume in progress (qe_unpark -4): its slot goes, the conversation was counted already
        const int s = it->second.pf_slot;
        e->parked.erase(it);
        qe_release(p, s);
        return;
    }
    if (Conv* c = e->conv_by_id(it->second.conv)) c->parked = std::max(0, c->parked - 1);
    e->parked.erase(it);
}

// the reply may emit at most `tokens` more tokens: no step is launched ahead past it
void qe_set_limit(void* p, int slot, int tokens) {
    FE* e = (FE*)p;
    const int s = e->batch_api ? slot : e->cs;
    Slot& q = e->sl.at(s);
    // [q4-stop-ahead] a step of this slot launched ahead under another limit (the thinking budget's cap, the answer's
    // max_tokens after </think>) is dropped when it may emit more tokens than the new limit allows: the next step runs
    // with this one (the take test no longer drops it for a stop / close risk found after the launch). (review L2) a
    // raised limit, or one the launched step stays within, keeps it. FLASH_STOP_AHEAD=0: only for a logprobs slot in the
    // batched launch (launched ahead since [q4-logprobs-batch])
    if (tokens >= 0 && tokens != q.remain && (stop_ahead() || q.lpb)) {
        int emit = -1;  // most tokens the launched step of the slot emits (-1: none launched)
        if (s == e->cs && e->inflight) emit = e->ahead_ks + 1;
        else if (e->bin) {
            const auto it = std::find(e->bin_slots.begin(), e->bin_slots.end(), s);
            if (it != e->bin_slots.end()) emit = e->bin_lims[it - e->bin_slots.begin()] + 1;
        }
        if (emit > tokens) e->drain();
    }
    q.remain = tokens;
}
void qe_set_lookahead(void* p, int on) { ((FE*)p)->lookahead = on != 0; }
// a finished answer (token ids) into the global lookup corpus of every card (FLASH_CORPUS; drafts across requests)
void qe_lookup_corpus(void* p, const int* ids, int n) {
    FE* e = (FE*)p;
    e->drain();
    e->each([&](Worker* w) { w->corpus_add(ids, n); }, "corpus");
}
void qe_set_no_ahead(void* p, int slot, int on) {
    FE* e = (FE*)p;
    e->no_ahead = on != 0;
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].noahead = on != 0;  // (mode B: rounds per slot)
}
// ---- grammar tier: structured output. qe_mask_buffer(slot): pinned [8][(vocab + 31) / 32] uint32 (bit t = token t allowed;
// row j: after the pending token and drafts 1..j, row 0 also for the prompt's last chunk); qe_spec_io(slot): pinned
// int[32]: [0] = the model's drafts for the next step, [1..] those drafts (written by start_finish / every step);
// [16] = drafts to verify next step, [17..] those tokens (written by the caller before every step). qe_constrain(slot,
// 1) after start_begin turns it on (a new start / qe_release ends it); constrained slots are never queued ahead; they step
// inside the batched launch with their mask rows ([q4-grammar-batch]; alone in mode B, with logprobs, FLASH_CON_BATCH=0).
unsigned* qe_mask_buffer(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->mh(slot); }
int* qe_spec_io(void* p, int slot) { FE* e = (FE*)p; e->sl.at(slot); return e->sio(slot); }
void qe_constrain(void* p, int slot, int on) {
    FE* e = (FE*)p;
    // mode B: the constrained slot steps alone as a batch of one through the stages, its mask rows applied by the last
    // stage's head and its planned drafts in its speculative row on every stage (ppb_con_step)
    if (slot == e->cs || e->ppb || e->bin) e->drain();  // nothing of this slot may be queued ahead (batched too: review M1)
    Slot& q = e->sl.at(slot);
    q.con = on != 0;
    if (q.con) {
        int* io = qe_spec_io(p, slot);
        io[0] = io[16] = 0;
        qe_mask_buffer(p, slot);
    }
    const unsigned* mh = q.con && slot == e->cs ? e->mh(slot) : nullptr;
    e->job = [&](int r) {
        e->W[r]->set_constrained(slot, on != 0);
        if (mh) e->W[r]->upload_mask(mh, 1);
    };
    e->run("qe_constrain");
}
int qe_constrained(void* p, int slot) { return ((FE*)p)->sl.at(slot).con ? 1 : 0; }
// ---- [forced-batch] qe_force(slot, ids, n): the slot's next n tokens are ids, whatever the model says (the thinking
// budget's forced close: a fixed token sequence). Batched steps verify them as drafts that are all accepted (their rows
// emit the forced tokens: the slot stays in the batch, its steps keep their graphs and run ahead); a single step of the
// slot is the constrained step the server would have planned with one-token masks. The sequence ends by itself after
// its last token; n = 0 drops the rest. Returns 1, or 0 when refused (mode B, no MTP, a constrained slot, FLASH_FORCE_BATCH=0):
// the caller then constrains the slot itself (qe_constrain + masks).
int qe_force(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    const bool queued = (slot == e->cs && e->inflight) ||
                        (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end());
    if (n <= 0) {
        if (!q.fz.empty() && queued) e->drain();  // (a step launched ahead holds forced rows of it)
        q.fz.clear(), q.fi = 0;
        return 1;
    }
    static const bool on = env_int("FLASH_FORCE_BATCH", 1) != 0;
    if (!on || e->ppb || e->k <= 0 || q.con || !q.active || q.pending < 0 || q.fault) return 0;
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= VOCAB) return 0;
    if (queued) {  // a step of this slot launched ahead decoded past the point the sequence starts at: dropped
        e->n_force_drop++;
        e->drain();
    }
    q.fz.assign(ids, ids + n);
    q.fi = 0;
    e->n_force++;
    // (a budget / max_tokens close: no drop, the server holds the reply's limit at the due point, so no step runs ahead
    // past it. A loop-guard close (think_budget.py CycleGuard) is not due at a known count: a step that brings the
    // cycle's last copy can have the next one launched ahead, and that step is dropped here: expected, outputs exact,
    // one wasted step; the line below reports it as information, not an error)
    if ((e->log && (e->n_force <= 2 || e->n_force % 50 == 0)) || (queued && e->n_force_drop <= 20))
        fprintf(stderr, "[qflash] forced tokens: %lld sequences (%d tokens, slot %d), %lld dropped a step launched ahead\n",
                e->n_force, n, slot, e->n_force_drop);
    return 1;
}
// ---- [tool-choice-ban] static token ban (server/qe_capi.h): ids[0, n) never chosen for slot's reply (target heads of
// its single, batched, run-ahead and prefill steps: greedy, sampled, draft acceptance); it keeps batching and drafts.
// n = 0 clears it; the next start_begin and qe_release clear it too.
void qe_ban_tokens(void* p, int slot, const int* ids, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return;
    Slot& q = e->sl[slot];
    if (n <= 0 && !q.ban) return;
    if (n > flash::Worker::BAN_W - 1) {  // (review L1: never a silent partial ban)
        fprintf(stderr, "[flash] qe_ban_tokens: %d ids, at most %d: refused\n", n, flash::Worker::BAN_W - 1);
        return;
    }
    e->drain();  // nothing queued ahead under the old setting (the first ban also drops the cached graphs)
    q.ban = n > 0;
    e->each([&](Worker* w) { w->set_ban(slot, ids, n); }, "qe_ban_tokens");
}
// ---- [logit-bias] OpenAI logit_bias (server/qe_capi.h): vals[i] added to token ids[i]'s logit for slot's whole reply, on the
// normal decode path (as the ban above); <= -100 bans. n = 0 clears it; the next start_begin and qe_release clear it too.
int qe_logit_bias(void* p, int slot, const int* ids, const float* vals, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    if (n <= 0 && !e->sl[slot].bias) return 1;
    std::shared_ptr<Worker::BiasMap> m;
    if (n > 0) {
        std::vector<std::pair<int, float>> v;
        v.reserve(n);
        for (int i = 0; i < n; i++) {
            if (ids[i] < 0 || ids[i] >= VOCAB || !std::isfinite(vals[i])) {
                fprintf(stderr, "[flash] qe_logit_bias: token %d value %g: refused\n", ids[i], vals[i]);
                return 0;
            }
            v.push_back({ids[i], vals[i] <= -100.f ? -Worker::kBiasBan : vals[i]});
        }
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        m = std::make_shared<Worker::BiasMap>();
        for (const auto& x : v) m->ids.push_back(x.first), m->vals.push_back(x.second);
    }
    e->drain();  // nothing queued ahead under the old setting (the first bias also drops the cached graphs)
    return bias_set(e, slot, m) ? 1 : 0;
}
// ---- [q4-tc-batch] qe_cut_after(slot, tok): a decode step of the slot ends its tokens at tok (tool_choice required /
// named: the model's own `</think>`, after which the call header is forced): rows the step verified past it are undone
// as qe_trim does (the slot's state then matches the cut reply) and no step is launched ahead after such a step. Forced
// tokens (qe_force) are never cut. tok < 0 turns it off; start_begin and qe_release clear it. Returns 1, or 0 when refused
// (mode B, no drafts): the caller then keeps the constrained path.
int qe_cut_after(void* p, int slot, int tok) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    Slot& q = e->sl[slot];
    if (tok < 0) { q.cut = -1; return 1; }
    static const bool on = env_int("FLASH_CUT_AFTER", 1) != 0;
    if (!on || e->ppb || e->k <= 0 || tok >= VOCAB || !q.active) return 0;
    // (a step launched ahead was launched without the cut: dropped, the next step decodes with it)
    if ((slot == e->cs && e->inflight) ||
        (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end())) e->drain();
    q.cut = tok;
    return 1;
}
// the step just applied to slot emitted cnt tokens (out); its cut token before the last one: the tokens after it are
// undone (qe_trim) and dropped from out. Returns true when the step emitted the cut token at all (no launch-ahead then:
// the caller changes the slot's decoding before its next step). Never for forced tokens (the caller skips forced steps).
static bool cut_tail(FE* e, int slot, const int* out, int& cnt) {
    Slot& q = e->sl[slot];
    if (q.cut < 0 || cnt <= 0 || q.fault) return false;
    int i = 0;
    while (i < cnt && out[i] != q.cut) i++;
    if (i >= cnt) return false;
    if (i + 1 < cnt) {
        const int drop = cnt - (i + 1);
        // the cut token's position (out[t] sits at rb_pos + 1 + t, hist.size() = rb_pos + cnt): it becomes the pending token
        const int pos = (int)q.hist.size() - drop;
        if (qe_trim(e, slot, pos)) {
            if (q.remain >= 0) q.remain += drop;
            cnt = i + 1;
            static const bool clog = env_int("FLASH_CUT_LOG", 0) != 0;  // (checks: which cuts undid rows)
            if (clog) fprintf(stderr, "[qflash] cut after token %d of slot %d: %d verified rows undone\n", q.cut, slot, drop);
        } else {
            static std::atomic<int> said{0};
            if (said++ < 5) fprintf(stderr, "[qflash] BUG: cut after token %d of slot %d refused (step not undoable)\n", q.cut, slot);
        }
    }
    return true;
}
// ---- logprobs tier: a constrained slot (qe_constrain first; ends with it) keeps the target head's raw logits of its steps
// and of its prompt end, before the mask: qe_logits_read gives row `row` of the last step (row i: the distribution emitted
// token i was chosen from; prompt end: row 0) in token order; returns the vocabulary size, 0: bad row
void qe_logits_capture(void* p, int slot, int on) {
    FE* e = (FE*)p;
    if (slot == e->cs || e->ppb || e->bin) e->drain();  // ([qfn-bdec4-ahead] review M1)
    if (slot >= 0 && slot < (int)e->sl.size()) e->sl[slot].lp = on != 0;  // ([q4-grammar-batch] such a slot steps alone)
    e->job = [&](int r) { e->W[r]->set_lp(slot, on != 0); };
    e->run("qe_logits_capture");
}
int qe_logits_read(void* p, int slot, int row, float* out) {
    FE* e = (FE*)p;
    if (row < 0 || row >= (int)Worker::MASK_ROWS) return 0;
    for (int t = 0; t < VOCAB; t++) out[t] = -INFINITY;
    for (int r = e->hw(); r < e->ng; r++) e->W[r]->lp_read(slot, row, out);
    return VOCAB;
}
// ---- [q4-logprobs-batch] qe_logits_batched(slot): a captured logprobs slot (qe_constrain + qe_logits_capture, every token
// allowed) leaves the constrained single path: it steps unconstrained in the batched launch (drafts, graphs, launch-ahead),
// and each batched step reduces its rows' raw target logits on the device (before masks / bans / the exact rescore: the
// values qe_logits_read gives) to the top 64 (value, token) per card and the log-sum-exp parts. A later qe_constrain(slot,
// 1) puts it back on the constrained path (full rows again) until the next qe_logits_batched. Returns 1, or 0 when refused
// (mode B, not captured, FLASH_LP_BATCH=0): the caller keeps the constrained path.
int qe_logits_batched(void* p, int slot) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return 0;
    static const bool on = env_int("FLASH_LP_BATCH", 1) != 0;
    Slot& q = e->sl[slot];
    if (!on || e->ppb || !q.lp || !q.con || !q.active || !e->batch_api) return 0;
    if (slot == e->cs || e->bin) e->drain();  // (nothing of it queued ahead under the constrained setting)
    q.con = false;
    q.lpb = true;
    q.lp_bstep = false;
    e->job = [&](int r) { e->W[r]->set_lp_batched(slot); };
    e->run("qe_logits_batched");
    return 1;
}
// row `row` of the slot's last step: n candidates (ids / vals, at most 64, sorted by value, descending) of the merged per-card
// top lists and *lse = log(sum over the vocabulary of exp(logit)) (fp64 over the cards' parts): logprob(t) = vals[t] - lse.
// 0: the last step was not a batched step of a qe_logits_batched slot (read the row with qe_logits_read); -1: no such row
int qe_logits_top(void* p, int slot, int row, int* ids, float* vals, double* lse) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->sl.size()) return -1;
    const Slot& q = e->sl[slot];
    if (!q.lpb || q.con) return 0;
    if (!q.lp_bstep) return -1;
    constexpr int K = Worker::LP_K, NP = Worker::LP_PARTS;
    std::vector<std::pair<float, int>> all;
    double mx = -INFINITY;
    std::vector<double> parts;
    std::vector<std::pair<float, float>> fix;  // (review L1) (screen value, exact value) of the rescored candidates
    float c[K * 2], x[K];
    double pt[NP * 2];
    for (int r = e->hw(); r < e->ng; r++) {
        if (!e->W[r]->lp_top(slot, row, c, pt, x)) return -1;
        for (int i = 0; i < K; i++) {
            const float v = c[2 * i];
            int t;
            memcpy(&t, &c[2 * i + 1], 4);
            if (!(v > -FLT_MAX && std::isfinite(v) && t >= 0 && t < VOCAB)) continue;
            if (std::isfinite(x[i])) {  // the INT4 screen rescored it: its exact value (the greedy pick's), in the sum too
                all.push_back({x[i], t});
                fix.push_back({v, x[i]});
                mx = std::max(mx, (double)x[i]);
            } else
                all.push_back({v, t});
        }
        for (int i = 0; i < NP; i++)
            if (std::isfinite(pt[2 * i])) {
                parts.push_back(pt[2 * i]);
                parts.push_back(pt[2 * i + 1]);
                mx = std::max(mx, pt[2 * i]);
            }
    }
    double sum = 0.0;
    for (size_t i = 0; i < parts.size(); i += 2) sum += parts[i + 1] * std::exp(parts[i] - mx);
    if (!fix.empty() && std::isfinite(mx)) {  // the screen values of the rescored candidates out, their exact values in
        for (const auto& f : fix) sum -= std::exp((double)f.first - mx);
        sum = std::max(sum, 0.0);
        for (const auto& f : fix) sum += std::exp((double)f.second - mx);
    }
    *lse = std::isfinite(mx) && sum > 0.0 ? mx + std::log(sum) : INFINITY;
    std::stable_sort(all.begin(), all.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
    const int n = std::min<int>(K, all.size());
    for (int i = 0; i < n; i++) ids[i] = all[i].second, vals[i] = all[i].first;
    return n;
}

// ---- stops tier: the drafts of a slot's next step (for the caller's stop check) and the undo of the last step's rows
// past a stop (the reply then ends where its stop starts, and the slot's cached state matches the trimmed reply)
void qe_watch_stops(void* p, int slot, int on) { ((FE*)p)->sl.at(slot).want_drafts = on != 0; }
int qe_drafts(void* p, int slot, int* out) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    if (e->k <= 0 || q.pending < 0) return 0;
    // [q4-stop-ahead] taken when the slot's last step finished: the drafts its next step verifies (also the step launched
    // ahead now), without a sync; the same rows the read below gives when nothing is in flight
    // (review M1: all the drafts the next step may verify, long lookup drafts included)
    if (!e->ppb && q.dr_h == (int)q.hist.size() && q.dr_p == q.pending && (int)q.dr.size() == MAXM - 1) {
        const int k = std::clamp(q.dr_n, 0, MAXM - 1);
        for (int i = 0; i < k; i++) out[i] = q.dr[i];
        return k;
    }
    if (e->ppb && q.ppb_out.empty()) {  // mode B: the last stage's row after the slot's last step (held: nothing in flight)
        std::vector<int> row;
        if (e->ppb->relay_row(slot, row)) {
            const int k = std::min(e->k, MAXM);
            for (int i = 0; i < k; i++) out[i] = row[1 + i];
            return k;
        }
    }
    int n = 0;
    const int hw = e->hw();
    e->job = [&](int r) { if (r == hw) n = e->W[hw]->next_drafts(slot, e->k, out); };
    e->run("qe_drafts");
    return n;
}
int qe_trim(void* p, int slot, int pos) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(slot);
    e->ppb_settle();  // mode B: buffered steps join hist / rb_pos before they are read (review pp L1)
    const int hn = q.hist.size();
    if (pos >= hn) return 1;  // nothing processed past pos (the last token is pending)
    if (q.rb_pos < 0 || pos < q.rb_pos || pos >= q.rb_pos + q.rb_rows) return 0;
    if (slot == e->cs && e->inflight) return 0;  // a step launched after it committed its rows
    if (e->bin && std::find(e->bin_slots.begin(), e->bin_slots.end(), slot) != e->bin_slots.end()) return 0;  // (batched, as above)
    if (e->cs != slot) e->bind(slot);
    const int r = pos - q.rb_pos;  // rows of the last step that stay (their commit is still deferred)
    q.pending = q.hist[pos];
    q.hist.resize(pos);
    q.ppb_out.clear();  // undelivered tokens of settled steps lie past pos: dropped with them
    const int h1 = pos >= 1 ? q.hist[pos - 1] : EOS, h0 = pos >= 2 ? q.hist[pos - 2] : EOS;
    std::vector<int> d(std::max(1, e->k), q.pending);
    e->job = [&](int w) {
        e->W[w]->sv_load();
        e->W[w]->spec_init(q.pending, d.data(), e->k, pos, r, h1, h0);
        e->W[w]->sv_set_live();
        e->W[w]->set_prev_m(r);
    };
    e->run("qe_trim");
    if (e->ppb) e->ppb->relay_drop(slot);
    q.rb_pos = -1;
    q.synced = false;
    q.lk_stale = true; q.ck = -1;
    q.bhist = -1;
    e->lk_next = 0;
    e->prev_lk = false;
    // (rows a pause archived past pos are not this sequence's any more: the sync of a later turn must write from pos)
    if (q.conv) kve::cut(*q.conv, pos);
    return 1;
}
// debug: the full-vocabulary logits of the last head row (after a plain-decoding start,
// k = 0: the prompt's last position) in token order (rows outside the head: -inf); returns the vocabulary size
int qe_debug_logits(void* p, float* out) {
    FE* e = (FE*)p;
    e->drain();
    for (int t = 0; t < VOCAB; t++) out[t] = -INFINITY;
    for (int r = e->hw(); r < e->ng; r++) {  // (pipeline: the last stage holds the head; PP x TP: its ranks' slices)
        const int nv = e->W[r]->vslice();
        std::vector<float> l(nv);
        std::vector<int> m(nv);
        e->W[r]->copy_logits(l.data(), 1);
        e->W[r]->copy_lmap(m.data());
        for (int i = 0; i < nv; i++)
            if (m[i] >= 0 && m[i] < VOCAB) out[m[i]] = l[i];
    }
    return VOCAB;
}
// debug: slot s (idle) leaves the GPUs: its conversation goes to the host archive as on a pool eviction
int qe_debug_evict(void* p, int s) {
    FE* e = (FE*)p;
    e->drain();
    if (s < 0 || s >= (int)e->sl.size() || e->sl[s].active || !e->pfs.empty()) return -1;
    e->evict_slot(s, true, "debug evict");
    e->update_top();
    e->rebind();
    return 0;
}
// debug: rank r's pooled indexer keys (first nb blocks per QSA layer) -> path
void qe_debug_ikb(void* p, int r, const char* path, int nb) {
    FE* e = (FE*)p;
    e->drain();
    e->W[r]->dump_ikb(path, nb);
}
// Activation capture (steering/make_vector.py): prefill ids[0, n) unsteered in a scratch slot (no prefix reuse, the
// conversations stay as they are) and write out[LAYERS][H] = the mean over the positions [r0, n) of each layer
// output's residual (mean of the 4 HC streams), the point the steering vectors act on. Eager (no graphs). Returns 0,
// or -1 (prompts in flight / no slot).
int qe_capture(void* p, const int* ids, int n, int r0, float* out) {
    FE* e = (FE*)p;
    if (e->ppb) {
        fprintf(stderr, "[qflash] capture: not supported with FLASH_PAR=pp (pipeline stages); run with FLASH_PAR=tp\n");
        return -1;
    }
    if (!e->pfs.empty() || n <= 0 || r0 < 0 || r0 >= n || n + 2 > e->ctx) return -1;
    if (int b = check_ids(ids, n, false); b >= 0) {
        fprintf(stderr, "[qflash] capture: token %d is %d, outside the vocabulary [0, %d)\n", b, ids[b], VOCAB);
        return -1;
    }
    e->drain();
    e->pick_scratch = true;  // ([dyn-slots-r1fix] review L2: a scratch run, not a conversation pick)
    const int y = acquire_slot(e, n, {});
    e->pick_scratch = false;
    if (y < 0) return -1;
    e->bind(y);
    e->job = [&](int r) { e->W[r]->reset_slot(y); e->W[r]->set_steer_slot(y, -1, 0, 0, -1, 1.f); e->W[r]->cap_begin(); };
    e->run("qe_capture");
    std::vector<int> hist;
    for (int i = 0; i < n; i += PFM) {
        const int m = std::min(PFM, n - i);
        std::vector<bf16> rows((size_t)m * H);
        for (int j = 0; j < m; j++) {
            hist.push_back(ids[i + j]);
            ngram_row(e->ht, hist, (int)hist.size() - 1, rows.data() + (size_t)j * H);
        }
        const int skip = std::max(0, std::min(m, r0 - i));
        e->job = [&](int r) { int o; e->W[r]->cap_skip(skip); e->W[r]->prefill(ids + i, i, m, rows.data(), &o, nullptr, nullptr); };
        e->run("qe_capture");
    }
    e->job = [&](int r) { e->W[r]->cap_end(r == 0 ? out : nullptr); };
    e->run("qe_capture");
    for (int k = 0; k < LAYERS * H; k++) out[k] /= (float)(n - r0);
    e->evict_slot(y, true, nullptr);  // scratch: nothing to keep
    e->update_top();
    e->rebind();
    return 0;
}

void qe_reset(void* p) {
    FE* e = (FE*)p;
    e->drain();
    e->pp_drop();
    for (auto& x : e->pfs) e->ppb_quiesce(x.slot, true);
    for (int s = 0; s < (int)e->sl.size(); s++) {
        e->job = [&](int r) { e->W[r]->reset_slot(s, true); };  // ([dyn-slots-r3fix] review L7: a lent block keeps its groups)
        e->run("qe_reset");
        e->sl[s] = Slot{};
        for (Worker* w : e->W) w->ss_release(s);  // [qfn-bdec-lend] (free again: e.g. after the decode calibration)
    }
    e->convs.clear();
    e->pins.clear();
    e->pin_used = 0;
    e->update_top();
    e->rebind();
    e->pfs.clear();
    e->parked.clear();  // ([qfn-ttft-park] their conversations are gone)
}

// ---- slots: FLASH_MAX_SEQS resident sequences share the KV pool; the server sees one (no batched steps yet)
int qe_num_slots(void* p) { FE* e = (FE*)p; return e->batch_api ? (int)e->sl.size() : 1; }
// KV pool of all slots together in positions (VRAM: max_context rounded up to a period; KV in RAM: the RAM pool,
// FLASH_KV_RAM_TOKENS as far as the host could pin it)
long long qe_pool_tokens(void* p) {
    FE* e = (FE*)p;
    // the pool that can hold conversations now: the reserved pool, or with FLASH_KV_RAM_LAZY=1 what is pinned plus
    // what the host can still pin (as refresh_np, without writing np; never below one window: one max_ctx sequence
    // stays pinned from the start)
    int v = e->W[0]->periods();
    for (int r = 0; r < e->ng; r++) v = std::min(v, e->W[r]->kv_ram_periods());
    return std::max<long long>(e->ctx, (long long)v * e->period);
}
int qe_kv_in_ram(void* p) { return ((FE*)p)->W[0]->kv_stream() ? 1 : 0; }  // FLASH_KV=ram
int qe_can_admit(void* p, int n) {
    FE* e = (FE*)p;
    e->refresh_np();
    if ((int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    for (auto& q : e->sl)
        if (q.active) { act++; used += q.paused ? e->floor_of(q) : q.cap; }
    if (!e->batch_api) return act == 0;
    // a slot that is not generating, and room next to the generating ones (idle ones can be evicted)
    // the region a start gets (ensure_region): n + reserve, at most the whole pool. Uncapped, a prompt within
    // max_prompt_tokens but within `reserve` of the pool size (2 GPUs, KV in VRAM: pool = context = 262144) never fit
    // and waited in the queue forever
    return act < (int)e->sl.size() && used + std::min(e->np, e->periods_for(n + e->reserve)) <= e->np;
}
// room for a new n-token sequence: pause decoding sequences in the pool's own order (the most recently admitted first, as
// room_or_pause; never a prompt being prefilled), only as many as needed and only when that makes it fit (paused ones count
// as out: they resume when room frees). 1: fits now. `prio` is ignored (user decision 2026-11-12; the C API keeps it)
int qe_pause_for(void* p, int n, int /*prio*/) {
    FE* e = (FE*)p;
    e->refresh_np();
    if (!e->batch_api || !e->budget || (int)e->pfs.size() >= e->max_pf || n > e->ctx) return 0;
    int act = 0, used = 0;
    std::vector<int> vs;
    for (int i = 0; i < (int)e->sl.size(); i++) {
        const Slot& q = e->sl[i];
        if (!q.active) continue;
        act++;
        if (q.paused) continue;
        used += q.cap;
        if (q.conv && q.cap && q.pending >= 0 && !e->prefilling(i)) vs.push_back(i);
    }
    if (act >= (int)e->sl.size()) return 0;  // every slot is taken: pausing frees no slot
    const int need = std::min(e->np, e->periods_for(n + e->reserve));  // as qe_can_admit / ensure_region
    if (used + need <= e->np) return 1;
    std::stable_sort(vs.begin(), vs.end(), [&](int a, int b) { return qe_pool::pauses_first(e->sl[a].admit, e->sl[b].admit); });
    size_t k = 0;
    int left = used;
    while (k < vs.size() && left + need > e->np) left -= e->sl[vs[k++]].cap;
    if (left + need > e->np) return 0;  // pausing all of them would not make it fit: pause none
    for (size_t i = 0; i < k; i++) {
        fprintf(stderr, "[qflash] pool: pausing slot %d for a %d-token start\n", vs[i], n);
        if (!e->pause_slot(vs[i])) return 0;
    }
    return 1;
}

// ---- cache tier: prompt-cache bookkeeping
int qe_probe_cached(void* p, const int* ids, int n) {
    FE* e = (FE*)p;
    FE::Src s = e->best(ids, n, false);
    if (!e->budget && s.c && !s.live) return 0;
    return s.L;
}
void qe_set_prio(void* p, int slot, int prio) {
    FE* e = (FE*)p;
    Slot& q = e->sl.at(e->batch_api ? slot : e->cs);
    if (q.conv) q.conv->prio = prio;  // (logs and qe_slot_info; no order reads it)
}
int qe_num_pinned(void* p) { return (int)((FE*)p)->pins.size(); }
int qe_last_copied(void* p) { return ((FE*)p)->last_copied; }
int qe_last_from_archive(void* p) { return ((FE*)p)->last_from_archive ? 1 : 0; }

// ---- archive tier: idle resident sequences -> host memory piece by piece (~budget bytes per GPU per call)
// NaN guard faults so far, and the slot's fault message (1, cleared on read; 0: the slot has none)
long long qe_fault_count(void* p) { return ((FE*)p)->n_fault; }
int qe_slot_fault(void* p, int slot, char* buf, int n) {
    FE* e = (FE*)p;
    if (slot < 0 || slot >= (int)e->fault_msg.size() || e->fault_msg[slot].empty()) return 0;
    if (buf && n > 0) snprintf(buf, n, "%s", e->fault_msg[slot].c_str());
    e->fault_msg[slot].clear();
    return 1;
}
// host memory pressure check (memory_host.h): the server calls it about once a second, also while idle
void qe_mem_guard(void* p) {  // (also the idle reclaim: the next request decodes with the whole expert cache, #1928)
    FE* e = (FE*)p;
    e->mem_guard();
    e->mem_pressure();
    if (e->kv_act_holding && (FE::now_ms() - e->kv_act_last_ms) >= kv_cache_idle_s() * 1000.0) e->update_top();
    e->sync_dk_busy();
    if (!e->ppb) e->reclaim_idle();
    if (!e->ppb) e->pre_archive();  // [dyn-slots-r1fix] (review M3)
    if (e->dk) e->dk_reap();
}
// [disk-eager review M2] the host-memory part of qe_mem_guard alone: no idle reclaim (idle conversations stay in VRAM until
// --persist-idle, as before), no disk index work unless --disk-eager (its finished writes: the superseded file goes)
void qe_mem_pressure(void* p) {
    FE* e = (FE*)p;
    e->mem_guard();
    e->mem_pressure();
    if (e->kv_act_holding && (FE::now_ms() - e->kv_act_last_ms) >= kv_cache_idle_s() * 1000.0) e->update_top();
    e->sync_dk_busy();
    if (e->dk && e->dk_eager) e->dk_reap();
}
int qe_archive_more(void* p, long long budget) {
    FE* e = (FE*)p;
    if (!e->budget || !e->pfs.empty()) return 1;
    e->mem_guard();
    // the host below its margin: no optional copies (they would fill the free ranges the guard is freeing; KV in RAM: the rows
    // it just dropped from a resident conversation, again and again). 2: not now (the server asks again once a second)
    e->mem_pressure();  // (the policy is stepped here too: the server archives while idle without calling qe_mem_guard; review M3)
    if (qe_hostmem::deficit() || qe_memp::holding()) return 2;  // (or host memory pressure: memory_pressure.h stage >= 1)
    for (int s = 0; s < (int)e->sl.size(); s++) {
        Slot& q = e->sl[s];
        if (!q.conv || q.synced || q.active) continue;
        if (s == e->cs) e->drain();
        const int hn = q.hist.size();
        if (q.conv->kv_n < hn) {
            // positions per call from the KV bytes per position of the busiest card (a full period)
            size_t per = 0;
            for (int r = 0; r < e->ng; r++) {
                std::vector<Worker::Piece> ps;
                e->W[r]->kv_pieces_at(0, 0, e->period, ps);
                per = std::max(per, FE::bytes_of(ps));
            }
            const long long np = std::max<long long>(1, budget / std::max<size_t>(per, 1));
            const int upto = (int)std::min<long long>(hn, ((long long)q.conv->kv_n / e->period + np) * e->period);
            if (!e->sync(s, upto, false, FE::ROOM_NONE)) continue;  // optional: it does not fit, it stays in VRAM
            if (upto < hn) return 0;
        }
        if (!e->sync(s, 1 << 30, true, FE::ROOM_NONE)) continue;
        // [disk-eager] its copy is whole now: the file goes to the writer (off this thread; the slot keeps serving)
        if (e->dk && e->dk_eager && q.synced && !q.fault && q.conv) e->dk_enqueue(*q.conv, false, true);
        return 0;
    }
    return 1;
}
// archive the idle resident sequences; with the disk cache queue their files, without waiting for the disk: a request arriving
// during an idle save starts at once. qe_disk_flush waits (shutdown)
void qe_persist(void* p) {
    while (!qe_archive_more(p, 1LL << 40)) {}
    FE* e = (FE*)p;
    e->sync_dk_busy();
    if (e->dk) e->dk_persist();
}
// until the queued files are written, at most `seconds`; 1: all done (or no disk cache), 0: the time ran out. Any thread
int qe_disk_flush(void* p, double seconds) {
    FE* e = (FE*)p;
    return !e->dk || e->dk->wait(seconds) ? 1 : 0;
}
int qe_num_archives(void* p) {
    FE* e = (FE*)p;
    int c = 0;
    for (auto& v : e->convs) c += v.end || !v.ck.empty();
    return c;
}
int qe_num_disk_archives(void* p) { return ((FE*)p)->dk_n.load(); }

// ---- monitor tier
void qe_slot_info(void* p, int i, long long* out) {
    FE* e = (FE*)p;
    Slot& q = e->batch_api ? e->sl.at(i) : e->S();
    out[0] = (long long)q.base * e->period;
    out[1] = (long long)q.cap * e->period;
    out[2] = q.hist.size();
    out[3] = q.active;
    out[4] = (long long)q.used;
    out[5] = q.conv ? q.conv->prio : 1;
    out[6] = q.paused;
}
// the known conversations, least recently used first (the order eviction and archive drops take them; /api/stats
// "conversations"): per row id, tokens, slot (-1: archive only), seconds since the last use x 1000, LRU tick, generating
// now. Returns the rows written (at most max). Engine thread
int qe_conv_list(void* p, long long* out, int max) {
    FE* e = (FE*)p;
    std::vector<const Conv*> v;
    for (const Conv& c : e->convs) v.push_back(&c);
    std::stable_sort(v.begin(), v.end(), [](const Conv* a, const Conv* b) { return a->used < b->used; });
    const double now = FE::now_ms() / 1e3;
    int n = 0;
    for (const Conv* c : v) {
        if (n >= max) break;
        long long* o = out + (size_t)n * 6;
        const bool res = c->slot >= 0 && c->slot < (int)e->sl.size();
        o[0] = c->id;
        o[1] = res ? (long long)e->sl[c->slot].hist.size() : (long long)c->toks.size();
        o[2] = res ? c->slot : -1;
        o[3] = c->t_used > 0 ? (long long)((now - c->t_used) * 1000.0) : -1;
        o[4] = (long long)c->used;
        o[5] = res && e->sl[c->slot].active ? 1 : 0;
        n++;
    }
    return n;
}
void qe_archive_info(void* p, double* out) {
    FE* e = (FE*)p;
    out[0] = qe_num_archives(p);
    out[1] = (double)e->hpool.used();
    out[2] = e->dk_n.load();
    out[3] = (double)e->dk_b.load();
    out[4] = (double)e->hpool.pinned();
    out[5] = (double)std::min(e->hpool.used(), e->hpool.pinned());
}
// [dyn-slots-r0] dynamic slots, up to n values: [0] max slots M, [1] claimed now A, [2] A peak,
// [3] grows (a lent block claimed for a new conversation), [4] reuses (an idle conversation archived for it), [5] free
// claimed slots taken, [6] refused (queued) picks, [7] idle reclaims (conversations that left VRAM for the cache), [8] dynamic
// rule on, [9] block claims (rank 0), [10] claim us sum, [11] claim us max, [12] cache groups the claims dropped (rank 0),
// [13] idle conversations archived in idle time for the next reuse (pre_archive), [14] reuse archive writes on a new
// request's path: us sum, [15] us max ([dyn-slots-r2fix] review L3). [6] counts distinct prompts refused NO_ROOM (a parked
// reply's resume is not counted); [7] counts both the KV-in-VRAM reclaims and the KV-in-RAM state-block reclaims.
// [dyn-slots-r3] [16] lazy blocks backed (rank 0), [17] their map us sum, [18] maps refused (no card could back one), [19] MB of
// expert groups moved to host for them (rank 0).
// [park-lossless] [20] fp32 end states written before another slot took the workspace (keep_wide), [21] their us sum, [22] not
// written (archive full of newer copies, host memory pressure).
// Engine thread (engine.py pool_info runs there): the plain counters are written by the engine thread, the worker ones are atomics
int qe_slot_counters(void* p, long long* out, int n) {
    FE* e = (FE*)p;
    static const bool dyn = env_int("FLASH_DYN_SLOTS", 1) != 0;
    const Worker* w = e->W.empty() ? nullptr : e->W[0];
    const long long v[] = {(long long)e->sl.size(), e->claimed_n(), std::max(e->a_peak, e->claimed_n()), e->n_dgrow, e->n_dreuse,
                           e->n_dfree, e->n_dqueue, e->n_reclaim, dyn ? 1 : 0, w ? w->ss_claim_n_.load() : 0,
                           w ? w->ss_claim_us_.load() : 0, w ? w->ss_claim_max_us_.load() : 0, w ? w->ss_claim_drop_.load() : 0, e->n_prearch,
                           e->n_dwrite_us, e->n_dwrite_max_us, w ? w->ss_map_n_.load() : 0, w ? w->ss_map_us_.load() : 0, e->n_map_refused,
                           w ? w->ss_map_moved_.load() >> 20 : 0, e->n_keep, e->n_keep_us, e->n_keep_miss};
    const int k = std::min<int>(n, (int)(sizeof v / sizeof v[0]));
    for (int i = 0; i < k; i++) out[i] = v[i];
    return k;
}
void qe_pool_counters(void* p, long long* out) {
    FE* e = (FE*)p;
    out[0] = e->n_grow;
    out[1] = e->n_move;
    out[2] = e->n_slot_evict;
    out[3] = e->n_pause;
    out[4] = e->n_resume;
    long long np2 = 0;
    for (auto& q : e->sl) np2 += q.paused;
    out[5] = np2;
}

// the host-RAM plan of this run (memory_budget.h) as JSON: MemTotal / MemAvailable at boot, reserve, each consumer's
// planned size, what was reduced and why, warnings; the bytes written (without the 0), -1: buffer too small
// cached CUDA graphs per card as JSON (graph budget FLASH_GRAPH_MB, /api/stats "graphs"): estimated MB now and at
// the peak, the budget, graphs destroyed to stay in it (the budget) / for any reason, graphs larger than the budget,
// instantiate out-of-memory events, steps run eagerly after a failed retry. Lock-free (atomic counters): safe while
// the engine runs. Returns the length, -1 if buf is too small.
int qe_graph_info(void* p, char* buf, int n) {
    FE* e = (FE*)p;
    struct C { long long est = 0, peak = 0, bud = 0, fit = 0, ev = 0, big = 0, oom = 0, eager = 0, pfe = 0, pfn = 0; };
    std::map<int, C> card;
    for (const Worker* w : e->W) {
        if (!w) continue;
        C& c = card[w->device()];
        c.est += (long long)w->gbytes_.load(std::memory_order_relaxed);
        c.peak += (long long)w->gpeak_.load(std::memory_order_relaxed);
        c.bud += (long long)w->gbudget_;
        c.fit += w->gfit_.load(std::memory_order_relaxed);
        c.ev += w->graphs_evicted_.load(std::memory_order_relaxed);
        c.big += w->gbig_.load(std::memory_order_relaxed);
        c.oom += w->graph_oom_.load(std::memory_order_relaxed);
        c.eager += w->graph_eager_.load(std::memory_order_relaxed);
        c.pfe += w->pf_eager_.load(std::memory_order_relaxed);
        c.pfn += w->pf_noroom_.load(std::memory_order_relaxed);
    }
    std::string j = "{\"cards\":[";
    char b[384];
    bool first = true;
    for (auto& [d, c] : card) {
        snprintf(b, sizeof b, "%s{\"gpu\":%d,\"est_mb\":%.1f,\"peak_mb\":%.1f,\"budget_mb\":%.1f,\"budget_evictions\":%lld,"
                 "\"evicted\":%lld,\"too_big\":%lld,\"oom\":%lld,\"eager\":%lld,\"pf_eager\":%lld,\"pf_noroom\":%lld}", first ? "" : ",",
                 d, c.est / 1048576.0, c.peak / 1048576.0, c.bud / 1048576.0, c.fit, c.ev, c.big, c.oom, c.eager, c.pfe, c.pfn);
        j += b;
        first = false;
    }
    j += "]}";
    if (!buf || n <= (int)j.size()) return -1;
    memcpy(buf, j.c_str(), j.size() + 1);
    return (int)j.size();
}

int qe_host_mem_info(void* p, char* buf, int n) {
    // the boot plan + "pressure": the runtime state (memory_pressure.h) and whether the n-gram table is pinned now
    FE* e = (FE*)p;
    std::string j = e->hb_json;
    if (j.size() >= 2 && j.back() == '}') {
        j.pop_back();
        std::lock_guard<std::mutex> l(e->press_mu);
        if (e->press_json.size() > 2) j += std::string(j.size() > 1 ? ", " : "") + "\"pressure\": " + e->press_json;
        j += "}";
    }
    if (!buf || n <= (int)j.size()) return -1;
    memcpy(buf, j.c_str(), j.size() + 1);
    return (int)j.size();
}

// the parallel mode of this run (FLASH_PAR / the boot-time pick) as JSON: mode, forced, why, probe numbers, model
// estimates; with mode B also the prompt counters. 0: mode tp, 1 pp_prefill, 2 pp
int qe_par_info(void* p, char* buf, int n) {
    FE* e = (FE*)p;
    std::string j = e->par_json;
    if (e->ppb && j.size() > 1) {
        char x[512];
        const PpEngine::BgStats b = e->ppb->bg_stats();
        snprintf(x, sizeof x, ", \"pipeline_prompts\": %lld, \"pipeline_tokens\": %lld, \"pipeline_ms\": %.0f, \"region_waits\": %lld, "
                 "\"decode_calls\": %lld, \"decode_group_steps\": %lld, \"decode_parks\": %lld, \"decode_stops\": %lld, \"decode_joins\": %lld, "
                 "\"decode_leaves\": %lld, \"decode_settles\": %lld}", e->ppb_jobs, e->ppb_tok, e->ppb_ms, e->ppb_waits, b.calls, b.steps, b.parks,
                 b.stops, b.joins, b.leaves, e->ppb_settles);
        j = j.substr(0, j.size() - 1) + x;
    }
    if (buf && n > 0) snprintf(buf, n, "%s", j.c_str());
    return e->ppb ? 2 : e->pph ? 1 : 0;
}

// QE_DECODE_COMM=auto (club-3090 #1926): the decode collectives' path is picked by timing real decode steps of this
// model on this box, P2P SM stores into the peers vs pinned host memory, for single-sequence steps (c=1) and for
// batched steps (4 sequences) separately. The co-run tax that makes peer stores slow on some boards shows only next to
// the real kernels (our 3x3090: idle all-reduce host 2.1-2.8x P2P, end to end -9 to -30 %), so neither the tax probe
// nor an idle collective benchmark decides. A dummy prompt (fixed token ids), greedy, lookup off, MTP as configured;
// the two paths give bit-identical tokens, so both time the same work. Interleaved rounds (P2P leg, host leg) x
// QE_DECODE_CAL_ROUNDS (4), the median per path; host only when faster by the margin (5 %) and in 3 of 4 rounds.
// qe_reset afterwards; when P2P wins every mode the host candidates are freed.
static void decode_calibrate(FE* e, const char* model_dir, const std::string& extra) {
    const auto t0 = std::chrono::steady_clock::now();
    const int steps = std::max(4, env_int("QE_DECODE_CAL_STEPS", 12)), warm = std::max(2, env_int("QE_DECODE_CAL_WARM", 3));
    const double margin = env_double("QE_DECODE_CAL_MARGIN", 0.05);
    // QE_DECODE_CAL_ROUNDS (4) interleaved rounds of a P2P leg and a host leg, the median per path; host only when its
    // median is faster by the margin AND it won at least 3 of 4 rounds: 27B c=1 on our box runs in phases (whole
    // runs at ~9.3 or ~12 ms/step on either path), so a single or best-of-two leg could flip the pick; a board where
    // one path is far faster wins every round
    const int rounds = std::max(1, env_int("QE_DECODE_CAL_ROUNDS", 4));
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    int hwins[2] = {0, 0};
    const int nbw = std::max(0, env_int("QE_DECODE_CAL_NB", 4));  // batched leg: 4 sequences (0: none)
    const int nb = e->batch_api && nbw >= 2 && (int)e->sl.size() >= nbw && !e->ppb ? nbw : 0;
    const std::string dkey = comm_decode_key(e->devs.data(), e->ng, e->comm.p2p, "QFN", model_dir, e->kmax, nb, steps, warm, margin, extra);
    {  // the start-up cache (comm_cache.h): the same cards, links, driver, build and model measured before
        DecodeCal dc;
        if (!e->comm.dcal_fresh && comm_decode_cache_get(dkey, dc)) {
            e->each([&](Worker* w) { w->set_dpath(dc.x[0], dc.x[1]); }, "decode path");
            if (dc.x[0] == kXferP2P && dc.x[1] == kXferP2P) {
                e->each([&](Worker* w) { w->free_dhost(); }, "decode path");
                comm_free_decode_host(e->comm);
            }
            e->comm.dxfer = dc.x[0];
            e->dc_path[0] = dc.x[0], e->dc_path[1] = dc.x[1];
            comm_decode_cache_log(dc);
            return;
        }
    }
    std::vector<int> ids(96);
    for (int i = 0; i < (int)ids.size(); i++) ids[i] = 1000 + (int)((i * 7919u + 13u) % 60000u);
    std::vector<int> out(64 * std::max(nb, 1)), cnt(std::max(nb, 1));
    const unsigned long long t0us = comm_now_us();  // (the busy check: GPU use by other processes since here)
    bool noisy = false;  // not cached: the pinning wait timed out (27B) or an extra leg failed
    CommBusyWatch bwatch(e->devs.data(), e->ng);  // (other processes' GPU use, polled after every leg: comm_cache.h)
    bwatch.start(comm_now_us());
    bool ok = true;
    // [dyn-slots-r3fix] (review L7) the lazy blocks backed before the legs: those the batched legs back are given back after them
    std::vector<unsigned long long> lazy_pre(e->ng);
    for (int r = 0; r < e->ng; r++) lazy_pre[r] = e->W[r]->ss_mapped_mask();
    // the dummy steps leave no trace in the expert cache (which groups are resident changes later outputs)
    e->each([&](Worker* w) { w->ec_freeze(true); }, "decode calibration");
    // ms per step of one leg on path x (0 single, 1 batched); < 0: the leg could not run
    auto leg = [&](int x, bool batched, int xh = -1) -> double {  // xh: attention exchanges (-1: with x)
        const unsigned long long ls = comm_now_us();
        struct Poll { CommBusyWatch& w; unsigned long long t; ~Poll() { w.poll(t); } } poll{bwatch, ls};
        e->each([&](Worker* w) { w->set_dpath(x, x, xh); }, "decode path");
        std::vector<int> slots;
        // lookup back on for every started slot on every exit (a worker-side flag qe_reset keeps; review round 2 N4:
        // a failed second start returned before the clear and left lookup off on the first slot for the run)
        struct Lk {
            FE* e;
            std::vector<int>& s;
            ~Lk() {
                for (int sl : s) qe_set_no_lookup(e, sl, 0);
                e->each([](Worker* w) { w->lk_forget_k(); }, "lookup k reset");  // [q35-lkcal]
            }
        } lk{e, slots};
        for (int i = 0; i < (batched ? nb : 1); i++) {
            std::vector<int> q = ids;
            q[0] += i;  // distinct prompts (no prefix reuse between the slots)
            if (qe_start3(e, q.data(), (int)q.size(), e->kmax, 0, 0) < 0) return -1.0;  // (returns the first token)
            const int sl = qe_last_slot(e);
            slots.push_back(sl);
            qe_set_no_lookup(e, sl, 1);
        }
        auto one = [&] {
            if (batched) qe_step_batch(e, slots.data(), (int)slots.size(), out.data(), cnt.data());
            else qe_spec_step(e, out.data());
        };
        for (int i = 0; i < warm; i++) one();
        e->drain();
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) one();
        e->drain();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / steps;
        for (int sl : slots) qe_set_no_lookup(e, sl, 0);  // (before the reset; the guard repeats it harmlessly)
        qe_reset(e);
        return ms;
    };
    double tp[2] = {-1, -1}, th[2] = {-1, -1};
    int pick[2] = {kXferP2P, kXferP2P};
    for (int b = 0; b < (nb ? 2 : 1) && ok; b++) {
        std::vector<double> vp, vh;
        for (int r = 0; r < rounds && ok; r++) {
            const double p2 = leg(kXferP2P, b), h2 = leg(kXferHost, b);
            if (p2 < 0 || h2 < 0) ok = false;
            vp.push_back(p2), vh.push_back(h2);
            hwins[b] += h2 < p2;
        }
        if (!ok) break;
        tp[b] = median(vp), th[b] = median(vh);
        pick[b] = th[b] < (1.0 - margin) * tp[b] && hwins[b] >= rounds - rounds / 4 ? kXferHost : kXferP2P;
    }
    if (!ok) pick[0] = pick[1] = kXferP2P;
    if (!nb) pick[1] = pick[0];
    // a mixed pick runs the host mode's collectives with the attention exchanges on P2P (one flag set per run): a
    // combination the legs did not time; two more rounds time it, and the mode goes back to P2P unless it still wins
    // by the margin (review round 2 N5)
    char mixed[200] = "";
    if (ok && nb && pick[0] != pick[1]) {
        const int b = pick[0] == kXferHost ? 0 : 1;
        // two interleaved pairs (P2P leg, mixed leg); the mixed pick stays only when it wins both by the margin
        // (review round 3 R6: a single fast-phase pair against an older median could keep it)
        std::vector<double> vm, vq;
        int mw = 0;
        for (int r = 0; r < 2 && ok; r++) {
            const double q2 = leg(kXferP2P, b), m2 = leg(kXferHost, b, 0);
            if (q2 < 0 || m2 < 0) ok = false;
            vq.push_back(q2), vm.push_back(m2);
            mw += m2 < (1.0 - margin) * q2;
        }
        const double mm = ok ? median(vm) : -1.0, mq = ok ? median(vq) : -1.0;
        const bool keep = ok && mw == 2;
        if (ok)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges %.2f ms/step vs P2P %.2f "
                     "(won %d/2): %s", b ? "batched" : "single sequence", mm, mq, mw, keep ? "kept" : "back to P2P");
        else  // (#22: a leg that did not run prints n/a, not -1.00 ms/step)
            snprintf(mixed, sizeof mixed, "; mixed pick: %s host memory with P2P attention exchanges n/a (a leg failed): back "
                     "to P2P", b ? "batched" : "single sequence");
        if (!keep) pick[b] = kXferP2P;
        if (!ok) pick[0] = pick[1] = kXferP2P, ok = true, noisy = true;  // (a failed extra leg: P2P, not cached)
    }
    e->drain();
    e->each([&](Worker* w) { w->ec_freeze(false); }, "decode calibration");
    // FLASH_EC_VERIFY (debug): the expert-cache slots right after the calibration (ec_freeze review 2: the frozen steps
    // must leave every live slot as it was)
    if (env_int("FLASH_EC_VERIFY", 0)) e->each([&](Worker* w) { w->ec_verify("after calibration"); }, "ec_verify");
    e->each([&](Worker* w) { w->set_dpath(pick[0], pick[1]); }, "decode path");  // (exchanges on host: both modes host)
    if (pick[0] == kXferP2P && pick[1] == kXferP2P) {  // the host candidates are not needed
        e->each([&](Worker* w) { w->free_dhost(); }, "decode path");
        comm_free_decode_host(e->comm);
    }
    e->comm.dxfer = pick[0];
    e->dc_path[0] = pick[0], e->dc_path[1] = pick[1];
    qe_reset(e);
    // ([dyn-slots-r3fix] review L7: no slot holds a conversation now; a block backed only for the legs goes back to reserved
    // address space, its moved expert groups come back through vram_tick. A leg refused for lack of VRAM made ok false or noisy:
    // never cached, below)
    bool cs_added = false;  // (the bound slot's block among them: slot 0, always backed, is bound first)
    for (int r = 0; r < e->ng && e->cs < 64; r++) cs_added |= ((e->W[r]->ss_mapped_mask() & ~lazy_pre[r]) >> e->cs) & 1ull;
    if (cs_added) e->bind(0);
    e->job = [&](int r) {
        const unsigned long long add = e->W[r]->ss_mapped_mask() & ~lazy_pre[r];
        for (int s2 = 0; s2 < 64; s2++)
            if ((add >> s2) & 1ull) e->W[r]->ss_unmap(s2);
    };
    e->run("decode calibration: lazy blocks back");
    if (ok) {
        // not cached (measured again at the next start): rounds that disagree, or another compute process on the cards
        // (review M2)
        // review round 2 (N3): only a host pick that was not unanimous is refused (the risky direction); a P2P pick
        // (host median not faster by the margin) is cached whatever the round count
        bool split = false;
        for (int b = 0; b < (nb ? 2 : 1); b++) split |= pick[b] == kXferHost && hwins[b] != rounds;
        std::string why;
        if (split || noisy || comm_cache_busy(e->devs.data(), e->ng, why, t0us, &bwatch)) {
            fprintf(stderr, "[comm] decode collectives: calibration not cached (%s)\n",
                    split ? "host pick not unanimous" : noisy ? "noisy: background pinning or a failed extra leg" : why.c_str());
        } else {
            DecodeCal dc;
            dc.x[0] = pick[0], dc.x[1] = pick[1];
            for (int b = 0; b < 2; b++) dc.tp[b] = tp[b], dc.th[b] = th[b];
            comm_decode_cache_put(dkey, dc);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto nm = [](int x) { return x == kXferHost ? "pinned host memory" : "P2P SM stores"; };
    char bl[420] = "";
    if (nb) snprintf(bl, sizeof bl, "; batched (%d sequences): %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)", nb,
                     nm(pick[1]), tp[1], th[1], hwins[1], rounds);
    if (*mixed) strncat(bl, mixed, sizeof bl - strlen(bl) - 1);
    if (ok)
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto, real decode steps, median of %d interleaved rounds of %d): single "
                        "sequence: %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)%s; calibration %.0f ms\n", rounds,
                steps, nm(pick[0]), tp[0], th[0], hwins[0], rounds, bl, ms);
    else
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto): calibration could not run a decode step, P2P SM stores "
                        "(%.0f ms)\n", ms);
}
