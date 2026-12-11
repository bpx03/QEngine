#pragma once
// [dyn-slots-r0] Dynamic conversation slots ( section 2.2): which slot a new conversation
// (or one read back from the archive) takes. Header only and pure, so tests/slot_policy_unit.cpp checks it without a GPU.
// The engine keeps M slot records (M = the user's max, FLASH_MAX_SEQS). A slot is "claimed" when its state block holds
// state (not lent to the expert cache); A = claimed slots. Growing claims a lent block (it leaves the expert cache);
// reusing archives an idle conversation and takes its already claimed slot (no cache loss); queueing refuses the start
// (the server waits, as at the max today).
//
// The order (first match wins):
//   1. a claimed slot holds no conversation                          -> take it            (free: no claim, no eviction)
//   2. A < M and a grow costs the expert cache nothing ("not short") -> grow
//   3. A < M and no idle conversation can give up its slot           -> grow               (every one is busy)
//   4. A < M and every idle one is warm (it is likely to be back soon) -> grow             (agents in a tool pause)
//   5. an idle conversation can give up its slot                     -> reuse the least recently used one (cold first
//      while A < M; at A == M the least recently used of all, warm or not, as 2.0 did)
//   6. nothing free, nothing idle                                    -> queue
// [dyn-slots-r1fix] (review H1 / L4) below the max a cold idle conversation leaves VRAM only when it survives whole: the
// archive is on, KV lives in VRAM or FLASH_DYN_KVRAM is on ([dyn-slots-r2], default; 0: KV in RAM keeps 2.0's keep-below-the-
// max), its archive write
// evicts nothing (ROOM_NONE) and the archive keeps room for one more copy of its size after it. Else (no_reuse set) the new conversation grows, as 2.0 did. Parked replies are warm (M1).
// Off (FLASH_DYN_SLOTS=0): acquire_slot runs 2.0's code (free_slot(), else the LRU idle one), not decide().
// [dyn-slots-r2fix] (dyn_slots_r2_review) the reuse checks before any write: the copy must survive (copy_fits, the incoming
// prompt's checkpoints counted) and the write still needed must fit the request-path cap (FLASH_DYN_WRITE_MB, default 256 MB
// per card); else the new conversation grows (ARCHIVE_TIGHT / WRITE_ON_PATH). Helpers below the decision, unit-tested.

#include <cstddef>
#include <vector>

namespace slotp {

enum class Pick { TAKE_FREE, GROW, REUSE, QUEUE };
enum class Why { FREE, NOT_SHORT, ALL_BUSY, WARM, COLD_IDLE, AT_MAX, NONE, OFF, ARCHIVE_OFF, KV_RAM, WRITE_REFUSED, SCRATCH, ARCHIVE_TIGHT,
                 WRITE_ON_PATH };

struct In {
    int claimed = 1;          // A: slots whose state block is claimed (holds or may hold state), with or without a conversation
    int max = 1;              // M: slot records (the user's max)
    bool claimed_free = false;  // a claimed slot holds no conversation (and generates nothing)
    bool lent_free = false;   // a lent slot exists (no conversation; claiming it is a grow). With lending off: false
    bool grow_free = false;   // a claim costs the expert cache nothing (enough cache slots even with one more block claimed)
    bool idle_any = false;    // an idle conversation (resident, not generating, not protected) can give up its slot
    bool idle_cold = false;   // ... and one of them is not warm
    // below the max the cold idle one must stay resident (it would not survive whole): ARCHIVE_OFF (it would be lost),
    // KV_RAM (KV in RAM: 2.0 kept idle conversations below the max), WRITE_REFUSED (its archive write would evict others or
    // does not fit), ARCHIVE_TIGHT (after its write the archive has no room for one more copy of its size: the next writes
    // would push it out), SCRATCH (a steering capture's scratch run). NONE: it may leave
    Why no_reuse = Why::NONE;
};

struct Out {
    Pick pick;
    Why why;
    bool reuse_cold_only;     // REUSE: pick among the cold idle conversations (else among all idle ones)
};

inline Out decide(const In& x) {
    const bool can_grow = x.claimed < x.max && x.lent_free;
    if (x.claimed_free) return {Pick::TAKE_FREE, Why::FREE, false};
    if (can_grow && x.grow_free) return {Pick::GROW, Why::NOT_SHORT, false};
    if (can_grow && !x.idle_any) return {Pick::GROW, Why::ALL_BUSY, false};
    if (can_grow && !x.idle_cold) return {Pick::GROW, Why::WARM, false};
    if (can_grow && x.no_reuse != Why::NONE) return {Pick::GROW, x.no_reuse, false};
    if (x.idle_any) {
        if (can_grow) return {Pick::REUSE, Why::COLD_IDLE, true};  // (idle_cold holds here: step 4 took the other case)
        return {Pick::REUSE, Why::AT_MAX, false};
    }
    return {Pick::QUEUE, Why::NONE, false};
}

// Warm: an idle conversation that is likely to come back soon, so taking its slot would cost an archive write now and a
// restore later. It is warm while idle for less than t_warm_s and it has either come back before (turns >= 2: an agent or a
// chat) or holds a long context (tokens >= warm_tokens: agent / tool prompts; restoring it costs more). A one-turn short
// conversation (a one-shot request, the c=1 burst of issue #86) is never warm: its slot is reused at once.
inline bool warm(double idle_s, int turns, long long tokens, double t_warm_s, long long warm_tokens) {
    if (t_warm_s <= 0 || idle_s >= t_warm_s) return false;
    return turns >= 2 || tokens >= warm_tokens;
}

// [dyn-slots-r1fix] (review L5) acquire_slot's view of one slot, and the candidates it picks from (pure, unit-tested)
struct SlotView {
    bool conv = false;        // holds a conversation
    bool active = false;      // generating / prefilling / paused (taken)
    bool claimed = true;      // its state block is claimed (FE::slot_claimed: not lent, or the bound slot)
    bool protect = false;     // the caller's source slot: never a victim
    int parked = 0;           // parked replies of its conversation (qe_park): expected back as soon as a seat frees
    double idle_s = 0;        // idle time
    int turns = 0;            // requests of its conversation (fork lineage included)
    long long tokens = 0;     // tokens resident
    unsigned long long used = 0;  // last use tick: the one eviction order (kv_evict.h goes_first, LRU)
    double back = 0;
    int res = 0;              // lent block: resident expert-cache groups in it (the grow pick)
    bool backed = true;       // [dyn-slots-r3] its block has memory (a lazy block is backed on its slot's first use)
};
struct Scan {
    int cfree = -1;           // the lowest claimed slot without a conversation
    int lfree = -1, lres = 0; // the lent slot whose block holds the fewest resident cache groups (ties: the lowest), its count;
                              // [dyn-slots-r3] backed blocks first, an unbacked lazy block only when no backed one is lent
    int v_any = -1;           // the LRU idle conversation's slot (any)
    int v_cold = -1;          // the LRU idle conversation's slot among the cold ones (not warm, not parked)
};
inline bool sv_first(const SlotView& a, const SlotView& b) {
    if (a.back != b.back) return a.back > b.back;
    return a.used < b.used;
}
inline Scan scan(const std::vector<SlotView>& v, double t_warm_s, long long warm_tokens) {
    Scan r;
    for (int i = 0; i < (int)v.size(); i++) {
        const SlotView& q = v[i];
        if (!q.conv && !q.active) {
            if (q.claimed) {
                if (r.cfree < 0) r.cfree = i;
            } else if (r.lfree < 0 || (q.backed && !v[r.lfree].backed) || (q.backed == v[r.lfree].backed && q.res < r.lres)) {
                r.lfree = i, r.lres = q.res;  // ([dyn-slots-r3] a backed lent block before an unbacked one: no map, no VRAM taken)
            }
            continue;
        }
        if (!q.conv || q.active || q.protect) continue;
        if (r.v_any < 0 || sv_first(q, v[r.v_any])) r.v_any = i;
        if (q.parked <= 0 && !warm(q.idle_s, q.turns, q.tokens, t_warm_s, warm_tokens) && (r.v_cold < 0 || sv_first(q, v[r.v_cold])))
            r.v_cold = i;
    }
    return r;
}

// Grow costs nothing: on every rank the cache keeps all its cold groups with one more block claimed. spare = cache slots
// with every lendable block lent minus the cold groups (negative: short), per = cache slots in one block, claimed = blocks
// claimed now (the bound slot included). per <= 0: nothing is lendable, a claim costs nothing.
inline bool grow_free_rank(long long spare, int per, int claimed) {
    if (per <= 0) return true;
    return spare >= (long long)(claimed + 1) * per;
}

inline const char* why_text(Why w) {
    switch (w) {
        case Why::FREE: return "a claimed slot was free";
        case Why::NOT_SHORT: return "the expert cache is not short";
        case Why::ALL_BUSY: return "every resident conversation is busy";
        case Why::WARM: return "every idle conversation is warm";
        case Why::COLD_IDLE: return "the expert cache is short: an idle conversation gives up its slot";
        case Why::AT_MAX: return "every slot is claimed";
        case Why::NONE: return "nothing free or idle";
        case Why::OFF: return "FLASH_DYN_SLOTS=0";
        case Why::ARCHIVE_OFF: return "the archive is off: the idle conversation stays in VRAM";
        case Why::KV_RAM: return "KV in RAM: the idle conversation stays resident";
        case Why::WRITE_REFUSED: return "the idle conversation's archive write was refused: it stays in VRAM";
        case Why::ARCHIVE_TIGHT: return "the archive is nearly full: the idle conversation stays in VRAM";
        case Why::SCRATCH: return "a scratch run: no idle conversation leaves for it";
        case Why::WRITE_ON_PATH: return "the idle conversation's archive write is too large for the request's path: it stays in VRAM";
    }
    return "?";
}

// ---- [dyn-slots-r2fix] (review L4) the decision edges of acquire_slot, reclaim_idle and pre_archive as pure helpers

// below the max, why a cold idle conversation may not give up its slot before any write is tried (NONE: it may):
// the archive is off (it would be lost), KV in RAM with FLASH_DYN_KVRAM=0 (2.0 kept it), a steering capture's scratch run
inline Why no_reuse_for(bool archive_on, bool kv_ram, bool kvram_on, bool scratch) {
    if (!archive_on) return Why::ARCHIVE_OFF;
    if (kv_ram && !kvram_on) return Why::KV_RAM;
    if (scratch) return Why::SCRATCH;
    return Why::NONE;
}

// (review M2 / M3) the copy survives: after writing `need` more bytes (rows not archived yet + its end state), the archive
// still has room for one more copy of its size (have + need: what it then holds) or for the incoming prompt's own writes
// (`incoming`: its checkpoints, and its rows with KV in VRAM), whichever is larger. Checked BEFORE the write, so a tight
// archive costs no write at all. aused: bytes the archive holds now; eff: its limit now
inline bool copy_fits(size_t aused, size_t have, size_t need, size_t incoming, size_t eff) {
    const size_t one_more = have + need > incoming ? have + need : incoming;
    return aused + need <= eff && one_more <= eff - aused - need;
}

// (review M1 / M2) the reuse of a cold idle conversation before its write: ARCHIVE_TIGHT when the copy would not survive,
// WRITE_ON_PATH when the write it still needs on the busiest card is above the cap (cap_bytes < 0: no cap), NONE: write it
inline Why reuse_precheck(bool fits, long long need_card, long long cap_bytes) {
    if (!fits) return Why::ARCHIVE_TIGHT;
    if (cap_bytes >= 0 && need_card > cap_bytes) return Why::WRITE_ON_PATH;
    return Why::NONE;
}

// (review M4) the request count a fork inherits: only along the conversation's own lineage, i.e. a fork past the system end
// (sys_end: the new prompt's system-end position, 0: unknown) that keeps at least half of the source's conversation part
// (its tokens past the system end): a client that edits its own history. A request that shares only the system prompt (or a
// few tokens past it) with another conversation starts at 0, so a burst of one-shots stays cold. (The review's "same
// affinity" test does not separate clients here: the server's affinity is the system prompt's hash, server/app.py.)
inline int inherit_turns(long long fork_at, long long sys_end, long long src_tokens, int src_turns) {
    if (sys_end < 0) sys_end = 0;
    const long long kept = fork_at - sys_end, part = src_tokens - sys_end;
    return kept > 0 && part > 0 && 2 * kept >= part ? src_turns : 0;
}

// (review H1 / L2 / M2) KV in RAM: may the state-block reclaim write and release this idle conversation? Only for the state-
// block rule (ss_only), one per pass, never under host-memory pressure (its write is net extra host RAM there), only when
// its copy survives (checked before the write), and only when what it still needs to write fits the request-path cap (a
// larger one is left to pre_archive's chunks: it leaves on a later pass, already synced)
inline bool ram_reclaim_may(bool ss_only, int n_ss, bool host_press, bool fits, bool synced, long long need_card, long long cap_bytes) {
    if (!ss_only || n_ss >= 1 || host_press || !fits) return false;
    return synced || cap_bytes < 0 || need_card <= cap_bytes;
}

// (review M1) pre_archive's candidates: a resident idle conversation without a whole copy (the caller marks synced / paused /
// generating ones active), not parked, and cold, or long (>= warm_tokens) and idle for at least half the warm time: a long one
// is written in chunks before it turns cold, so the reuse or reclaim at t_warm finds it synced. The least recently used one
inline int prearch_pick(const std::vector<SlotView>& v, double t_warm_s, long long warm_tokens) {
    int r = -1;
    for (int i = 0; i < (int)v.size(); i++) {
        const SlotView& q = v[i];
        if (!q.conv || q.active || q.protect || q.parked > 0) continue;
        const bool cold = !warm(q.idle_s, q.turns, q.tokens, t_warm_s, warm_tokens);
        const bool early = q.tokens >= warm_tokens && q.idle_s >= t_warm_s / 2;
        if ((cold || early) && (r < 0 || sv_first(q, v[r]))) r = i;
    }
    return r;
}

// (review M3) the states a new prompt of n tokens writes with ROOM_REQUIRED during its prefill (upper bound: from position 0):
// its system end, the periodic ones (at most ckpt_keep stay; older ones go as new ones come), prompt end - 1 (n - 1 >= end_cut),
// the prompt end, and ckpt_tail message starts
inline int incoming_states(long long n, int ckpt_every, int ckpt_keep, int end_cut, int ckpt_tail) {
    long long per = ckpt_every > 0 ? (n - 2) / ckpt_every : 0;
    if (per < 0) per = 0;
    if (per > ckpt_keep) per = ckpt_keep;
    return 1 + (int)per + (n - 1 >= end_cut ? 1 : 0) + 1 + (ckpt_tail > 0 ? ckpt_tail : 0);
}

// ---- [dyn-slots-r3fix] lazy slot memory helpers (dyn_slots_r3_review M2 / L5 / L7 / L9), pure for the unit test

// the first rank that said no (-1: all yes)
inline int first_refusal(const std::vector<char>& ok) {
    for (int r = 0; r < (int)ok.size(); r++)
        if (!ok[r]) return r;
    return -1;
}
// a lazy block backed on every one of n ranks or on none (review M2): can_all(ok) asks every rank without side effects; only
// when all say yes does map_all(ok) map (moving resident groups as needed); when a map still fails, unmap_all() undoes every
// rank (an unbacked rank's unmap does nothing). Returns -1 (backed) or the first refusing rank; *phase: 1 refused by the
// question (nothing moved anywhere), 2 refused by a map (undone), 0 backed
template <class CanAll, class MapAll, class UnmapAll>
inline int back_all_or_none(int n, CanAll can_all, MapAll map_all, UnmapAll unmap_all, int* phase) {
    std::vector<char> ok(n, 0);
    can_all(ok);
    int bad = first_refusal(ok);
    if (bad >= 0) {
        *phase = 1;
        return bad;
    }
    ok.assign(n, 0);
    map_all(ok);
    bad = first_refusal(ok);
    if (bad >= 0) {
        unmap_all();
        *phase = 2;
        return bad;
    }
    *phase = 0;
    return -1;
}
// (review L5) the slot a start takes when its lazy block could not be backed. c: the idle conversations whose blocks are backed,
// least recently used first. A whole one first (archived: leaving costs no write and loses nothing), then one that passes R2's
// reuse checks (copy_fits and the request-path write cap: reuse_precheck NONE); with the archive off, the least recently used one
// as at the max (2.0: nothing can be kept, and waiting would wait for ever); else -1: the request queues (pre_archive makes an
// idle conversation whole in idle time, and the block is tried again after FLASH_SLOT_MAP_RETRY_S)
struct FbCand {
    int slot = -1;
    bool whole = false;      // archived as it is (synced, the conversation's end, every token)
    bool precheck = false;   // reuse_precheck(copy_fits, write per card, cap) == NONE
};
inline int lazy_fallback_pick(const std::vector<FbCand>& c, bool archive_on) {
    for (const FbCand& x : c)
        if (x.whole) return x.slot;
    for (const FbCand& x : c)
        if (x.precheck) return x.slot;
    return !archive_on && !c.empty() ? c[0].slot : -1;
}
// (review L9) the lent blocks seeded at load: released (want), backed (mapped), never the bound slot; 0 when lending or seeding
// is off
inline unsigned long long seed_lent0(bool ss_on, bool seed, unsigned long long want, unsigned long long mapped, int cur_slot) {
    return ss_on && seed ? want & mapped & ~(1ull << cur_slot) : 0ull;
}
// the cache slots the load-time seed fills, in order: every plain cache slot (ss < 0) and the cache slots in live (lent0) state
// blocks; never one in the bound slot's block or in an unbacked lazy block
inline std::vector<int> seedable_slots(const std::vector<int>& ss_of, const std::vector<char>& live) {
    std::vector<int> out;
    for (int i = 0; i < (int)ss_of.size(); i++)
        if (ss_of[i] < 0 || live[i]) out.push_back(i);
    return out;
}

// ---- [dyn-slots-r4] Inkling lazy ring sets (src/inkling/ink.cu back_slot): one budget for the ring sets and the K/V pool rows

// pool rows mapped while nb ring sets are backed: the budget mapped at load (budget bytes) minus the ring sets (ringb each),
// in whole steps of pg rows (stepb bytes: pg rows of every full layer's K / V in every KV-head region), at most cap rows
inline int pool_rows_at(size_t budget, int nb, size_t ringb, size_t stepb, int pg, int cap) {
    const long long b = (long long)budget - (long long)nb * (long long)ringb;
    if (b <= 0 || stepb == 0 || pg <= 0) return 0;
    const long long r = b / (long long)stepb * pg;
    return (int)(r < cap ? r : cap);
}
// the load fit charges one ring set (lazy) when every slot's ring set at load would leave fewer rows than slots x context
// (full_rows < want), or always when forced; else every ring set at load, as 2.0
inline bool lazy_fit(long long full_rows, long long want, bool forced) { return forced || full_rows < want; }
// the pool a start may count on next to nbusy busy slots (its own included): what the pool would map with only their ring
// sets backed (the others go back), never less than the pool mapped now
inline int pool_for_busy(int pool_now, int rows_at_busy) { return rows_at_busy > pool_now ? rows_at_busy : pool_now; }

// ---- [dyn-slots-r5] 27B lazy slot state (src/engine.cpp back_slot): the KV pool's ceiling on one card with nb slots backed:
// the start's mapped pool bytes minus nb - 1 slots' state, whole pool chunks, in tokens (token_bytes per token); 0: none left
inline size_t pool_ceiling_card(size_t start_end, int nb, size_t slot_bytes, size_t chunk, size_t token_bytes) {
    const long long avail = (long long)start_end - (long long)(nb - 1) * (long long)slot_bytes;
    if (avail <= 0 || chunk == 0 || token_bytes == 0) return 0;
    return (size_t)avail / chunk * chunk / token_bytes;
}

// ---- [dyn-slots-r45fix] dyn_slots_r45_review fixes, pure for the unit test

// (H1) 27B can_admit: the pool a request may count on. pool_now: mapped now; top: its ceiling with the slots backed now
// (pool_tokens0_); ceil_next: the ceiling with only the active slots and the new one backed (idle / empty slots give their
// state back while the start evicts). VRAM taken by others (pool_now < top) stays subtracted
inline size_t admit_pool(size_t pool_now, size_t top, size_t ceil_next) {
    return ceil_next > top ? pool_now + (ceil_next - top) : pool_now;
}
// (M3) a grow is taken only when the resident rows (held: conversations + prefixes that cannot be dropped) and the new one
// (want) fit the pool's ceiling with one more slot backed; else the grow would evict a resident conversation (lost with the
// archive off) and the pick falls through to the reuse / overwrite order
inline bool grow_keeps_all(size_t held, size_t want, size_t ceil_next) { return held + want <= ceil_next; }
// (H1 / L7) 27B give_back: may slot j's state go back? Never the caller's slot (keep) or the selected one, never one that
// is not backed or cannot be unmapped (allocated at load), never one that holds or runs anything (its archive in progress
// included). Slot 0 too since the fix (lazy like the others): the warm-up graphs use fixed VMM addresses
inline bool give_back_may(bool is_keep, bool is_cur, bool backed, bool releasable, bool busy_or_holds) {
    return !is_keep && !is_cur && backed && releasable && !busy_or_holds;
}
// (M1) the slot a start that found no room selects again: its previous slot when that is still backed (a caller steps it),
// else slot 0 when backed (prev was given back while empty: nothing resumes there), else the start's own slot (backed)
inline int restore_pick(int prev, int slot, bool prev_backed, bool zero_backed) {
    if (prev < 0 || prev == slot) return slot;
    if (prev_backed) return prev;
    return zero_backed ? 0 : slot;
}
// (Inkling L5) a refused grow: lazy_fallback_pick's slot; when it says queue, the least recently used idle one only while
// nothing runs (a busy slot frees room later; with nothing running the wait would end in a refusal, so 2.0's eviction)
inline int ink_refused_pick(const std::vector<FbCand>& c, bool archive_on, bool any_busy) {
    const int k = lazy_fallback_pick(c, archive_on);
    if (k >= 0 || c.empty() || any_busy) return k;
    return c[0].slot;
}
// (Inkling L2) the lazy fit's bytes for slots 1..S-1 beyond their nring backed ring sets: their conv states (allocated for
// every slot; conv_b each), which the ring set's bytes include when it is charged
inline size_t ink_unringed_conv(int S, int nring, size_t conv_b) {
    const int k = S - 1 - nring;
    return k > 0 ? (size_t)k * conv_b : 0;
}
// (Inkling L4) the slot count 2.0's fit starts from: on one card without lazy ring sets and without INK_SLOTS, 2 (2.0's
// one-card default) unless every slot fits at load with the whole context; else the asked count
inline int ink_fit_start(int S, bool one_card, bool slots_env, bool lazy, bool all_fit) {
    return one_card && !slots_env && !lazy && !all_fit && S > 2 ? 2 : S;
}
// (Inkling L11) the VMM chunk of pool row `row` in KV-head region h (cpr chunks per head region, pg rows per chunk)
inline size_t head_chunk(int h, size_t cpr, int row, int pg) { return (size_t)h * cpr + (size_t)(row / pg); }

}  // namespace slotp
