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
// -DMOCK_STEER adds the steering calls (TIER 10) with one vector "v" ([m5-steer2]).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    unsigned char ban[248320];
    int nban;
#endif
#ifdef MOCK_BIAS
    unsigned char skip[248320];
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
    return t >= 0 && t < 248320 && m->ban[t];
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
#define MOCK_WORDS ((248320 + 31) / 32)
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
        if (t == 248069)  // forced </think>: the scripted reply continues after its own
            for (int i = m->rpos; i < m->rlen[m->cur]; i++)
                if (r[i] == 248069) { m->rpos = i + 1; break; }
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
    }
    if (m->limit > 0) m->limit -= c;
    return c;
}
int qe_last_reused(void* e) { return ((Mock*)e)->reused; }
int qe_last_slot(void* e) { (void)e; return 0; }
void qe_release(void* e, int slot) {
    (void)slot;
#ifdef MOCK_BIAS
    ((Mock*)e)->nskip = 0;
#endif
#ifdef MOCK_BAN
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
int qe_vocab(void* e) { (void)e; return 248320; }
int qe_num_slots(void* e) { (void)e; return 1; }
long long qe_pool_tokens(void* e) { const char* v = getenv("QE_MOCK_POOL_NOW"); return v ? atoll(v) : ((Mock*)e)->max_t; }  // (QE_MOCK_POOL_NOW: the pool has shrunk to this)
int qe_kv_in_ram(void* e) { (void)e; const char* v = getenv("QE_MOCK_KV_RAM"); return v && *v == '1'; }
int qe_can_admit(void* e, int n) { return n <= ((Mock*)e)->max_t && !getenv("QE_MOCK_NO_ADMIT"); }  // (QE_MOCK_NO_ADMIT: a pool shrunk under VRAM pressure)
void qe_set_limit(void* e, int slot, int tokens) { (void)slot; ((Mock*)e)->limit = tokens; }
double qe_warmup(void* e, int modes) { (void)e, (void)modes; return 0.0; }
void qe_reset(void* e) { ((Mock*)e)->nseq = 0; }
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
    for (int i = 0; i < 248320; i++) out[i] = -50.f;
    for (int i = 0; i < 30; i++) out[(t + i) % 248320] = 3.f - 0.5f * i;
    const char* lp = getenv("QE_MOCK_LP");  // nan: one NaN logit; allnan: no finite logit; norow: the read fails
    if (lp && !strcmp(lp, "norow")) return 0;
    if (lp && !strcmp(lp, "nan")) out[(t + 40) % 248320] = 0.f / 0.f;
    if (lp && !strcmp(lp, "allnan")) for (int i = 0; i < 248320; i++) out[i] = 0.f / 0.f;
    return 248320;
}
#endif
