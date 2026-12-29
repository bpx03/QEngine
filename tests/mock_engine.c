// CPU mock of the engine C API (server/qe_capi.h, TIER 0, plus TIER 1 unless -DMOCK_TIER0) for the
// server's end-to-end HTTP test (tests/test_server_mock.py). No GPU. Replies are scripted:
//   QE_MOCK_SCRIPT  file, one reply per line as comma-separated token ids (used in turn, cyclic)
//   QE_MOCK_LOG     file: every start appends "P <n> <reused> <ids...>", every set_sampling "S t p k"
// Prefix reuse is modelled like the engine's live sequence: reused = common prefix with the
// previous prompt + its generated tokens (at most n - 1).
//   gcc -O2 -shared -fPIC -o mock.so tests/mock_engine.c [-DMOCK_TIER0] [-DMOCK_GRAMMAR]
// -DMOCK_GRAMMAR adds the grammar tier (TIER 8) the forced close of <think> uses (tests/test_think_budget.py): a
// constrained step emits, per row, the one token its mask allows (else the script's), verifying the caller's drafts;
// after an emitted </think> (248069) the script goes on after its own </think> (the model moves on to its answer).
// QE_MOCK_MASK=<end token id> (tests/test_tool_choice.py) makes the constrained steps mask-aware: a forced token equal to
// the script's next one moves the script on, and a script token outside its row's mask ends the reply with that end
// token (or, if the mask does not allow it either, emits the row's lowest allowed token).
// -DMOCK_BAN (with -DMOCK_GRAMMAR) adds qe_ban_tokens ([tool-choice-ban]): an unconstrained step (and the first token)
// that reaches a banned script token emits QE_MOCK_MASK (the end token) in its place and ends there; the log gets
// "B <n>" for every call (n banned ids, 0: cleared).
// -DMOCK_BIAS adds qe_logit_bias ([logit-bias]): a banned script token (<= -100) is skipped, the script goes on with its next
// one; the log gets "J <n> <id>:<value> ..." (the first 8 entries) for every call.
// -DMOCK_VOCAB=<tokens> (248320) and -DMOCK_CLOSE=<token that ends the reasoning> (248069): another model's tokenizer.
// -DMOCK_CUT adds qe_cut_after: a step ends its tokens at the given one; the log gets "X <token>".
// -DMOCK_STEER2 adds two steering vectors, "calm" and "terse" (no default): the log gets "V <vector>" for every selection, and a
// start reuses nothing written under another one.
// -DMOCK_TOWER adds prefill in chunks (one chunk) and the vision tower's calls (TIER 9b): "I <job> <images> pixels|cache <first byte>" per
// submit, "R <job>" per release; a prompt whose image positions do not fit its job is refused. QE_MOCK_NO_TOWER: none.
// QE_MOCK_TOWER_FAIL=submit: new images get -3; =wait: a prompt with images gets -3 from qe_prefill_more; =late: only once a second
// prompt is in flight, it waits until then.
// -DMOCK_KNOWN (with MOCK_TOWER) adds qe_vision_job ("I <job> <images> known -1"): images the tower has forgotten (mock_tower_forget) are absent; a prompt whose
// reuse ends before the last of them gets -7 ("D <job>").
// -DMOCK_MULTI (with MOCK_TOWER): two slots and shared prompt batches (qe_prefill_multi), a prompt with images is not in them; one sequence
// decodes at a time. The log gets "M <prompts>" per shared batch.
// QE_MOCK_PF_FAIL=<code>:<token>:<n> (with MOCK_MULTI): a prompt that holds the token fails with the code, in a shared batch (done[i]) and alone;
// no prompt gets on before n are in flight.
// -DMOCK_STEER adds the steering calls (TIER 10) with one vector "v" ([m5-steer2]).
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef MOCK_VOCAB
#define MOCK_VOCAB 248320
#endif
#ifndef MOCK_CLOSE
#define MOCK_CLOSE 248069
#endif

typedef struct {
    int max_t, k, reused, nseq, cap;
    int* seq;
    int** replies;
    int* rlen;
    int nrep, next, cur, rpos, limit;
    FILE* log;
#ifdef MOCK_GRAMMAR
    unsigned* mask;
    int io[32];
    int con, ncon, stepc;
#endif
#ifdef MOCK_BAN
    unsigned char ban[MOCK_VOCAB];
    int nban;
#endif
#ifdef MOCK_CUT
    int cut;   // token + 1, 0: off
#endif
#ifdef MOCK_STEER2
    int vec, seq_vec;   // vector + 1 of the next start / of seq, 0: off
#endif
#ifdef MOCK_BIAS
    unsigned char skip[MOCK_VOCAB];
    int nskip;
#endif
} Mock;

static void push(Mock* m, int t) {
    if (m->nseq == m->cap) {
        m->cap = m->cap ? m->cap * 2 : 4096;
        m->seq = realloc(m->seq, sizeof(int) * m->cap);
    }
    m->seq[m->nseq++] = t;
}
#ifdef MOCK_BAN
static int banned(const Mock* m, int t) {
    return t >= 0 && t < MOCK_VOCAB && m->ban[t];
}
#endif

void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split) {
    (void)model_dir, (void)devices, (void)split;
    Mock* m = calloc(1, sizeof(Mock));
    m->max_t = max_t > 0 ? max_t : 262144;
    const char* sp = getenv("QE_MOCK_SCRIPT");
    FILE* f = sp ? fopen(sp, "r") : NULL;
    if (!f) return NULL;
    char* line = NULL;
    size_t sz = 0;
    while (getline(&line, &sz, f) > 0) {
        int n = 0, cap = 64, *r = malloc(sizeof(int) * cap);
        for (char* p = strtok(line, ",\n"); p; p = strtok(NULL, ",\n")) {
            if (n == cap) r = realloc(r, sizeof(int) * (cap *= 2));
            r[n++] = atoi(p);
        }
        if (!n) { free(r); continue; }
        m->replies = realloc(m->replies, sizeof(int*) * (m->nrep + 1));
        m->rlen = realloc(m->rlen, sizeof(int) * (m->nrep + 1));
        m->replies[m->nrep] = r;
        m->rlen[m->nrep++] = n;
    }
    free(line);
    fclose(f);
    const char* lp = getenv("QE_MOCK_LOG");
    m->log = lp ? fopen(lp, "a") : NULL;
    return m->nrep ? m : NULL;
}
void qe_destroy(void* e) { free(e); }
int qe_max_context(void* e) { return ((Mock*)e)->max_t; }
void qe_set_sampling(void* e, float t, float p, int k, float mp, unsigned long long seed) {
    Mock* m = e;
    (void)mp, (void)seed;
    if (m->log) fprintf(m->log, "S %.3f %.3f %d\n", t, p, k), fflush(m->log);
}
#ifdef MOCK_GRAMMAR
static int mask_pick(Mock* m, int row);
#endif
int qe_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    Mock* m = e;
    (void)affinity, (void)hint;
    if (n <= 0 || n > m->max_t) return -1;
    int l = 0;
    while (l < m->nseq && l < n && m->seq[l] == ids[l]) l++;
#ifdef MOCK_STEER2
    if (m->vec != m->seq_vec) l = 0;
    m->seq_vec = m->vec;
#endif
    m->reused = l < n ? l : n - 1;
    m->nseq = 0;
    for (int i = 0; i < n; i++) push(m, ids[i]);
    if (m->log) {
        fprintf(m->log, "P %d %d", n, m->reused);
        for (int i = 0; i < n; i++) fprintf(m->log, " %d", ids[i]);
        fprintf(m->log, "\n");
        fflush(m->log);
    }
    m->k = k;
    m->limit = 0;
    m->cur = m->next++ % m->nrep;
#ifdef MOCK_GRAMMAR
    m->stepc = 1;
    if (m->con && getenv("QE_MOCK_MASK") && *getenv("QE_MOCK_MASK")) {  // (constrained before the start: row 0 applies)
        m->rpos = 0;
        int t = mask_pick(m, 0);
        push(m, t);
        return t;
    }
#endif
    m->rpos = 1;
#ifdef MOCK_BAN
    if (m->nban && banned(m, m->replies[m->cur][0])) {
        const int t = atoi(getenv("QE_MOCK_MASK"));
        push(m, t);
        return t;
    }
#endif
#ifdef MOCK_BIAS
    while (m->nskip && m->rpos < m->rlen[m->cur] && m->skip[m->replies[m->cur][m->rpos - 1]]) m->rpos++;
#endif
    push(m, m->replies[m->cur][m->rpos - 1]);
    return m->replies[m->cur][m->rpos - 1];
}
#ifdef MOCK_GRAMMAR
#define MOCK_WORDS ((MOCK_VOCAB + 31) / 32)
static int one_bit(const unsigned* row) {  // the only allowed token of a mask row, else -1
    int t = -1;
    for (int w = 0; w < MOCK_WORDS; w++)
        if (row[w]) {
            if (t >= 0 || (row[w] & (row[w] - 1))) return -1;
            t = w * 32 + __builtin_ctz(row[w]);
        }
    return t;
}
static int allowed_bit(const unsigned* row, int t) { return t >= 0 && t < 32 * MOCK_WORDS && ((row[t >> 5] >> (t & 31)) & 1); }
static int mask_pick(Mock* m, int row) {  // the token a constrained row emits (see QE_MOCK_MASK above)
    const int* r = m->replies[m->cur];
    const char* mk = getenv("QE_MOCK_MASK");
    const int mask_eos = mk && *mk ? atoi(mk) : -1;
    const unsigned* mrow = m->mask + (size_t)row * MOCK_WORDS;
    int t = one_bit(mrow);
    if (t >= 0 && mask_eos >= 0 && m->rpos < m->rlen[m->cur] && r[m->rpos] == t) m->rpos++;
    if (t < 0) {
        t = m->rpos < m->rlen[m->cur] ? r[m->rpos++] : r[m->rlen[m->cur] - 1];
        if (mask_eos >= 0 && !allowed_bit(mrow, t)) {
            if (allowed_bit(mrow, mask_eos)) t = mask_eos;
            else for (t = 0; t < 32 * MOCK_WORDS && !allowed_bit(mrow, t); t++) {}
        }
    }
    return t;
}
static int con_step(Mock* m, int* out) {
    const int* r = m->replies[m->cur];
    int kv = m->io[16] < 0 ? 0 : m->io[16] > 7 ? 7 : m->io[16];
    if (m->k <= 0) kv = 0;
    if (m->limit > 0 && kv + 1 > m->limit) kv = m->limit - 1;
    int c = 0;
    for (int row = 0; row <= kv; row++) {
        int t = mask_pick(m, row);
        out[c++] = t;
        push(m, t);
        if (t == MOCK_CLOSE && !(m->rpos > 0 && r[m->rpos - 1] == t))  // forced </think>: the scripted reply continues after its own
            for (int i = m->rpos; i < m->rlen[m->cur]; i++)
                if (r[i] == MOCK_CLOSE) { m->rpos = i + 1; break; }
        if (row < kv && t != m->io[17 + row]) break;  // a draft the row did not confirm
    }
    m->io[0] = 0;
    m->ncon++;
    m->stepc = c;
    if (m->limit > 0) m->limit -= c;
    return c;
}
#endif
int qe_spec_step(void* e, int* out) {
    Mock* m = e;
    const char* step_ms = getenv("QE_MOCK_STEP_MS");  // (a reply that takes time, for tests of what waits behind it)
    if (step_ms) usleep(atoi(step_ms) * 1000);
#ifdef MOCK_GRAMMAR
    if (m->con) return con_step(m, out);
#endif
    const int* r = m->replies[m->cur];
    int want = m->k > 0 ? 3 : 1;  // multi-token steps like accepted MTP drafts
    if (m->limit > 0 && want > m->limit) want = m->limit;
    int c = 0;
    for (; c < want; c++) {
#ifdef MOCK_BIAS
        while (m->nskip && m->rpos < m->rlen[m->cur] - 1 && m->skip[r[m->rpos]]) m->rpos++;
#endif
        int t = m->rpos < m->rlen[m->cur] ? r[m->rpos++] : r[m->rlen[m->cur] - 1];
#ifdef MOCK_BAN
        if (m->nban && banned(m, t)) {  // the banned token never comes: the reply ends with the end token there
            t = atoi(getenv("QE_MOCK_MASK"));
            out[c++] = t;
            push(m, t);
            break;
        }
#endif
        out[c] = t;
        push(m, t);
#ifdef MOCK_CUT
        if (m->cut && t == m->cut - 1) { c++; break; }
#endif
    }
    if (m->limit > 0) m->limit -= c;
    return c;
}
int qe_last_reused(void* e) { return ((Mock*)e)->reused; }
static int last_slot;
int qe_last_slot(void* e) { (void)e; return last_slot; }
#ifdef MOCK_TOWER
static struct { void* e; int n, k, hint, pre, used; unsigned long long aff; int ids[1 << 16]; } pends[2];
#define pend pends[slot]
#endif
void qe_release(void* e, int slot) {
    (void)slot;
#ifdef MOCK_TOWER
    pend.pre = pend.used = 0;
#endif
#ifdef MOCK_BIAS
    ((Mock*)e)->nskip = 0;
#endif
#ifdef MOCK_BAN
#ifdef MOCK_CUT
    ((Mock*)e)->cut = 0;
#endif
    ((Mock*)e)->nban = 0;  // (the engines: qe_release and the next qe_start_begin clear it)
#endif
#ifdef MOCK_GRAMMAR
    Mock* m = e;
    m->con = 0;
    if (m->log && m->ncon) fprintf(m->log, "C %d\n", m->ncon), fflush(m->log);
    m->ncon = 0;
#else
    (void)e;
#endif
}

#ifndef MOCK_TIER0
int qe_vocab(void* e) { (void)e; return MOCK_VOCAB; }
#ifdef MOCK_MULTI
int qe_num_slots(void* e) { (void)e; return 2; }
#else
int qe_num_slots(void* e) { (void)e; return 1; }
#endif
long long qe_pool_tokens(void* e) { const char* v = getenv("QE_MOCK_POOL_NOW"); return v ? atoll(v) : ((Mock*)e)->max_t; }  // (QE_MOCK_POOL_NOW: the pool has shrunk to this)
int qe_kv_in_ram(void* e) { (void)e; const char* v = getenv("QE_MOCK_KV_RAM"); return v && *v == '1'; }
int qe_can_admit(void* e, int n) { return n <= ((Mock*)e)->max_t && !getenv("QE_MOCK_NO_ADMIT"); }  // (QE_MOCK_NO_ADMIT: a pool shrunk under VRAM pressure)
void qe_set_limit(void* e, int slot, int tokens) { (void)slot; ((Mock*)e)->limit = tokens; }
double qe_warmup(void* e, int modes) { (void)e, (void)modes; return 0.0; }
void qe_reset(void* e) { ((Mock*)e)->nseq = 0; }
#endif

#ifdef MOCK_TOWER
static unsigned long long tkeys[256][2];
static int tn, tjobs, tmax, tw[256][2], tjob[1024][256], tjobn[1024];
static pthread_mutex_t tmu = PTHREAD_MUTEX_INITIALIZER;   // (submit and release: any thread)
int qe_start_begin(void* e, const int* ids, int n, int k, unsigned long long aff, int hint, const void* img, int rows, const int* r3, int d) {
    (void)img, (void)rows, (void)r3, (void)d;
    int slot = 0;
#ifdef MOCK_MULTI
    slot = pends[0].used;
#endif
    if (n > 1 << 16) return -1;
    pend.e = e, pend.n = n, pend.k = k, pend.hint = hint, pend.aff = aff, pend.pre = pend.used = 1;
    memcpy(pend.ids, ids, sizeof(int) * n);
    return last_slot = slot;
}
static int tower_fails(const char* at) { const char* v = getenv("QE_MOCK_TOWER_FAIL"); return v && !strcmp(v, at); }
static int with_images(int slot) { for (int i = 0; i < pend.n; i++) if (pend.ids[i] >= 1 << 30) return 1; return 0; }
static char pf_why[2][64];
static long long pf_faults;
static int pf_fail(int slot, int flying, int* wait) {   // the code of a prompt that fails, 0: it gets on; *wait: not yet
    int code, tok, n;
    const char* v = getenv("QE_MOCK_PF_FAIL");
    *wait = 0;
    if (!v || sscanf(v, "%d:%d:%d", &code, &tok, &n) != 3) return 0;
    if (flying < n) { *wait = 1; return 0; }
    for (int i = 0; i < pend.n; i++)
        if (pend.ids[i] == tok) {
            pend.pre = 0, pf_faults++;
            snprintf(pf_why[slot], sizeof pf_why[slot], "the reason of slot %d", slot);
            return code;
        }
    return 0;
}
long long qe_fault_count(void* e) { (void)e; return pf_faults; }
int qe_slot_fault(void* e, int slot, char* buf, int n) {   // read once
    (void)e;
    if (slot < 0 || slot > 1 || !pf_why[slot][0]) return 0;
    snprintf(buf, n, "%s", pf_why[slot]), pf_why[slot][0] = 0;
    return 1;
}
int qe_prefill_more_slot(void* e, int slot, int budget) {
    static int two;   // a second prompt was in flight
    int wait, code = pf_fail(slot, pends[0].pre + pends[1].pre, &wait);
    (void)e, (void)budget;
    if (code) return code;
    if (wait) { usleep(1000); return 0; }
    two = tower_fails("late") && (two || (pends[0].pre && pends[1].pre));
    if (!with_images(slot)) return 1;
    if (tower_fails("wait") || two) { pend.pre = two = 0; return -3; }
    if (tower_fails("late")) { usleep(1000); return 0; }
    return 1;
}
int qe_prefill_more(void* e, int budget) { return qe_prefill_more_slot(e, last_slot, budget); }
int qe_start_finish_slot(void* e, int slot) { pend.pre = 0, last_slot = slot; return qe_start3(e, pend.ids, pend.n, pend.k, pend.aff, pend.hint); }
int qe_start_finish(void* e) { return qe_start_finish_slot(e, last_slot); }
int qe_num_prefills(void* e) { (void)e; return pends[0].pre + pends[1].pre; }
int qe_prefill_pos(void* e, int slot) { (void)e; return pend.pre ? 0 : -1; }
#ifdef MOCK_MULTI
int qe_prefill_multi(void* e, const int* slots, int n, int budget, int* done) {
    int r = 0;
    (void)budget;
    if (with_images(slots[0])) return 0;
    int fail[2], wait = 0;
    for (int i = 0; i < n; i++) fail[i] = pf_fail(slots[i], n, &wait);
    for (int i = 0; i < n; i++) done[i] = fail[i] ? fail[i] : !with_images(slots[i]), r += done[i] > 0;
    if (((Mock*)e)->log) fprintf(((Mock*)e)->log, "M %d\n", r), fflush(((Mock*)e)->log);
    return r;
}
void qe_set_concurrent(void* e, int on) { (void)e, (void)on; }
void qe_resume(void* e, int slot) { (void)e, (void)slot; }
int qe_spec_step(void* e, int* out);
void qe_step_batch(void* e, const int* slots, int n, int* out, int* cnt) { (void)slots; for (int i = 0; i < n; i++) cnt[i] = i ? 0 : qe_spec_step(e, out); }
#endif
int qe_vision_init(void* e, int max_tokens) { (void)e; tmax = max_tokens; return getenv("QE_MOCK_NO_TOWER") ? 0 : 1; }
int qe_vision_tokens(void* e, int w, int h) { (void)e; int n = ((w + 27) / 28) * ((h + 27) / 28); return n < tmax ? n : tmax; }
static int known;   // qe_vision_job
static int submit(void* e, int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key) {
    Mock* m = e;
    for (int i = 0; i < n; i++) {
        int j = 0;
        while (j < tn && (tkeys[j][0] != key[2 * i] || tkeys[j][1] != key[2 * i + 1])) j++;
        if (j == tn) {
            if (!rgb && !known) return -1;
            if (!rgb) { tjob[tjobs][i] = -1; continue; }
            if (tower_fails("submit")) return -3;
            if (w[i] < 2) return -2;
            tkeys[tn][0] = key[2 * i], tkeys[tn][1] = key[2 * i + 1], tw[tn][0] = w[i], tw[tn][1] = h[i], tn++;
        }
        tjob[tjobs][i] = j;
    }
    tjobn[tjobs] = n;
    if (m->log) fprintf(m->log, "I %d %d %s %d\n", tjobs, n, rgb ? "pixels" : known ? "known" : "cache", rgb ? (unsigned char)rgb[0][0] : -1), fflush(m->log);
    return tjobs++;
}
#ifdef MOCK_VIDEO   // "F <pairs> <first byte of each first frame>"; its images have a negative width in the table
// "W 1": a slice of time for the tower, 3 (QE_MOCK_SLICES) a hand-over until it has nothing to do; "R <go>": the weights behind the start, read after QE_MOCK_READS (30) calls with go = 1
static int twork, tread;
void mock_tower_work(int n) { pthread_mutex_lock(&tmu), twork = n, pthread_mutex_unlock(&tmu); }
int qe_vision_work(void* e) {
    Mock* m = e;
    pthread_mutex_lock(&tmu);
    const int r = twork > 0;
    if (r) { twork--; if (m->log) fprintf(m->log, "W 1\n"), fflush(m->log); }
    pthread_mutex_unlock(&tmu);
    return r;
}
int qe_vision_read(void* e, int go) {
    Mock* m = e;
    pthread_mutex_lock(&tmu);
    if (m->log) fprintf(m->log, "R %d\n", go), fflush(m->log);
    tread += go != 0;
    const int r = tread >= (getenv("QE_MOCK_READS") ? atoi(getenv("QE_MOCK_READS")) : 30);
    pthread_mutex_unlock(&tmu);
    return r;
}
int qe_video_tokens(void* e, int w, int h) { (void)e; int n = ((w + 55) / 56) * ((h + 55) / 56); return n < 256 ? n : 256; }
int qe_video_submit(void* e, int n, const char* const* rgb, int w, int h, const unsigned long long* key) {
    Mock* m = e;
    pthread_mutex_lock(&tmu);
    if (m->log) { fprintf(m->log, "F %d", n); for (int i = 0; i < n; i++) fprintf(m->log, " %d", (unsigned char)rgb[2 * i][0]); fprintf(m->log, "\n"), fflush(m->log); }
    int ws[64], hs[64];
    for (int i = 0; i < n && i < 64; i++) ws[i] = w, hs[i] = h;
    const int t0 = tn, r = submit(e, n, rgb, ws, hs, key);
    for (int j = t0; j < tn; j++) tw[j][0] = -tw[j][0];
    twork += getenv("QE_MOCK_SLICES") ? atoi(getenv("QE_MOCK_SLICES")) : 3;
    pthread_mutex_unlock(&tmu);
    return r;
}
#else
static int qe_video_tokens(void* e, int w, int h) { (void)e, (void)w, (void)h; return -1; }
#endif
static int run_of(void* e, const int* s) { return s[0] < 0 ? qe_video_tokens(e, -s[0], s[1]) : qe_vision_tokens(e, s[0], s[1]); }
int qe_vision_submit(void* e, int n, const char* const* rgb, const int* w, const int* h, const unsigned long long* key) {
    pthread_mutex_lock(&tmu);
    const int r = submit(e, n, rgb, w, h, key);
    pthread_mutex_unlock(&tmu);
    return r;
}
#ifdef MOCK_KNOWN
int qe_vision_job(void* e, int n, const unsigned long long* key) {
    pthread_mutex_lock(&tmu), known = 1;
    const int r = submit(e, n, NULL, NULL, NULL, key);
    known = 0, pthread_mutex_unlock(&tmu);
    return r;
}
void mock_tower_forget(void) { pthread_mutex_lock(&tmu); for (int j = 0; j < tn; j++) tkeys[j][0] = tkeys[j][1] = 0; pthread_mutex_unlock(&tmu); }
#endif
int qe_start_vision(void* e, const int* ids, int n, int k, unsigned long long aff, int hint, int job) {
    int r = 0;
    for (int i = 0; i < n; i++)
        if (ids[i] >= 1 << 30) {
            int j = i;
            while (j < n && ids[j] >= 1 << 30) j++;
            if (r == tjobn[job]) return -1;
            if (tjob[job][r] < 0) {   // absent: all of it has to be in the K/V
                const Mock* m = e;
                int l = 0;
                while (l < m->nseq && l < j && m->seq[l] == ids[l]) l++;
                if (l < j) { if (m->log) fprintf(m->log, "D %d\n", job), fflush(m->log); return -7; }
            } else if (j - i != run_of(e, tw[tjob[job][r]])) return -1;
            r++, i = j;
        }
    return r == tjobn[job] ? qe_start_begin(e, ids, n, k, aff, hint, 0, 0, 0, 0) : -1;
}
void qe_vision_release(void* e, int job) {
    Mock* m = e;
    if (m->log) fprintf(m->log, "R %d\n", job), fflush(m->log);
}
#endif

#ifdef MOCK_STEER2
int qe_set_steering_ex(void* e, int vec, float scale, int mode, int lo, int hi) {
    Mock* m = e;
    if (vec < -2 || vec > 1) return -1;
    m->vec = vec < 0 ? 0 : vec + 1;
    if (m->log) fprintf(m->log, "V %d %g %d %d %d\n", vec, scale, mode, lo, hi), fflush(m->log);
    return 0;
}
int qe_set_steering(void* e, int vec, float scale) { return qe_set_steering_ex(e, vec, scale, -1, -1, -1); }
const char* qe_steer_info(void* e) {
    (void)e;
    return "{\"default\": null, \"dropped\": [], \"vectors\": [{\"name\": \"calm\", \"file_layers\": [0, 51]}, "
           "{\"name\": \"terse\", \"file_layers\": [20, 30]}]}";
}
#endif

#ifdef MOCK_STEER
// one steering vector "v" (TIER 10); a scale that is not finite is refused as the engines do, and 13 for a refusal that the server cannot foresee
int qe_set_steering_ex(void* e, int vec, float scale, int mode, int lo, int hi) {
    (void)e, (void)mode, (void)lo, (void)hi;
    return vec < -2 || vec > 0 || scale != scale || scale - scale != 0.f || scale == 13.f ? -1 : 0;
}
int qe_set_steering(void* e, int vec, float scale) { return qe_set_steering_ex(e, vec, scale, -1, -1, -1); }
const char* qe_steer_info(void* e) {
    (void)e;
    return "{\"default\": null, \"dropped\": [], \"vectors\": [{\"name\": \"v\", \"mode\": \"project\", \"layers\": [0, 3], \"scale\": 1, \"file_layers\": [0, 3], "
           "\"modes\": {\"add\": {\"layers\": [0, 3], \"scale\": 1}, \"project\": {\"layers\": [0, 3], \"scale\": 1}}, \"description\": \"\", \"intended\": \"\", \"file\": \"v.gguf\"}]}";
}
#endif

#ifdef MOCK_BIAS
int qe_logit_bias(void* e, int slot, const int* ids, const float* vals, int n) {
    Mock* m = e;
    (void)slot;
    if (getenv("QE_MOCK_BIAS_REFUSE")) return 0;
    memset(m->skip, 0, sizeof(m->skip));
    m->nskip = 0;
    if (m->log) fprintf(m->log, "J %d", n);
    for (int i = 0; i < n; i++) {
        if (m->log && i < 8) fprintf(m->log, " %d:%g", ids[i], vals[i]);
        if (vals[i] <= -100.f) m->skip[ids[i]] = 1, m->nskip++;
    }
    if (m->log) fprintf(m->log, "\n"), fflush(m->log);
    return 1;
}
#endif

#ifdef MOCK_GRAMMAR
unsigned* qe_mask_buffer(void* e, int slot) {
    Mock* m = e;
    (void)slot;
    if (!m->mask) m->mask = calloc((size_t)8 * MOCK_WORDS, 4);
    return m->mask;
}
int* qe_spec_io(void* e, int slot) { (void)slot; return ((Mock*)e)->io; }
void qe_constrain(void* e, int slot, int on) {
    Mock* m = e;
    (void)slot;
    m->con = on != 0;
    if (on) m->io[0] = m->io[16] = 0;
    if (m->log) fprintf(m->log, "K %d\n", on), fflush(m->log);
}
int qe_constrained(void* e, int slot) { (void)slot; return ((Mock*)e)->con; }
#ifdef MOCK_BAN
void qe_ban_tokens(void* e, int slot, const int* ids, int n) {
    Mock* m = e;
    (void)slot;
    m->nban = 0;
    memset(m->ban, 0, sizeof(m->ban));
    for (int i = 0; i < n; i++) m->ban[ids[i]] = 1, m->nban++;
    if (m->log) fprintf(m->log, "B %d\n", n), fflush(m->log);
}
#endif
#ifdef MOCK_CUT
int qe_cut_after(void* e, int slot, int tok) {
    Mock* m = e;
    (void)slot;
    m->cut = tok < 0 ? 0 : tok + 1;
    if (m->log) fprintf(m->log, "X %d\n", tok), fflush(m->log);
    return 1;
}
#endif
// logprobs: raw logits of a row, fixed pattern around the token the row emitted (tests/test_server_mock.py check_logprobs)
void qe_logits_capture(void* e, int slot, int on) {
    Mock* m = e;
    (void)slot;
    if (m->log) fprintf(m->log, "L %d\n", on), fflush(m->log);
}
int qe_logits_read(void* e, int slot, int row, float* out) {
    Mock* m = e;
    (void)slot;
    if (row < 0 || row >= m->stepc) return 0;
    const int t = m->seq[m->nseq - m->stepc + row];
    for (int i = 0; i < MOCK_VOCAB; i++) out[i] = -50.f;
    for (int i = 0; i < 30; i++) out[(t + i) % MOCK_VOCAB] = 3.f - 0.5f * i;
    const char* lp = getenv("QE_MOCK_LP");  // nan: one NaN logit; allnan: no finite logit; norow: the read fails
    if (lp && !strcmp(lp, "norow")) return 0;
    if (lp && !strcmp(lp, "nan")) out[(t + 40) % MOCK_VOCAB] = 0.f / 0.f;
    if (lp && !strcmp(lp, "allnan")) for (int i = 0; i < MOCK_VOCAB; i++) out[i] = 0.f / 0.f;
    return MOCK_VOCAB;
}
#endif
