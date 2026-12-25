// C API of libqm5flash.so for QEngine's unified server adapter (server/m5flash_engine.py)
// and standalone ctypes callers.
//
// Concurrency contract (src/common/drv_gate.h, matching Mistral 5 Nano):
// - Every GPU / engine-state call acquires qe_drv::Step on the C API caller thread.
// - VRAM lending (m5c_vram_reserve / m5c_vram_release / m5c_vram_lend) and the vision
//   driver gate (m5c_drv_gate -> qe_drv::hold) acquire qe_drv::Reg (exclusive vs Step
//   and vs other Regs), keeping VMM pool_shrink/pool_grow and PyTorch lazy CUDA module
//   loads strictly between engine steps while allowing vision done.synchronize() to
//   overlap with engine steps.
// - Never place qe_drv::Reg inside engine.cu's pool_run() worker threads (thread_local
//   tl_step == 0 on pool workers would self-deadlock against the caller's Step).
#include "engine.h"
#include "../../common/drv_gate.h"
#include <sstream>
#include <string>

void qe_wd_slow(int) {}  // (drv_gate.h: Mistral 5 Flash has no device watchdog to hold off)

#define M5C_STEP const qe_drv::Step _m5c_step
#define M5C_REG  const qe_drv::Reg  _m5c_reg

extern "C" {

void* m5c_create(const char* model_dir, int max_ctx, int max_chunk, int threads, const char* lane_cores, int verbose) {
    m5::Config c;
    c.model_dir = model_dir;
    c.max_ctx = max_ctx;
    c.max_chunk = max_chunk;
    c.cpu_threads = threads;
    c.verbose = verbose;
    if (lane_cores && *lane_cores) {
        std::stringstream ss(lane_cores);
        std::string t;
        while (std::getline(ss, t, ',')) {
            auto d = t.find('-');
            if (d == std::string::npos) c.cpu_cores.push_back(atoi(t.c_str()));
            else for (int x = atoi(t.substr(0, d).c_str()); x <= atoi(t.substr(d + 1).c_str()); x++) c.cpu_cores.push_back(x);
        }
    }
    return m5::create(c);
}

int m5c_drv_gate(int on) {
    qe_drv::hold(on != 0);
    return 1;
}

int m5c_forward(void* h, const int* toks, int n) {
    M5C_STEP;
    return m5::forward((m5::Engine*)h, toks, n, nullptr);
}
int m5c_forward_embeds(void* h, const int* toks, int n, const int* img_pos, const uint16_t* img_emb, int n_img) {
    M5C_STEP;
    return m5::forward_embeds((m5::Engine*)h, toks, n, img_pos, img_emb, n_img, nullptr);
}
void m5c_vram_reserve(void* h, size_t bytes) {
    M5C_REG;
    m5::vram_reserve((m5::Engine*)h, bytes);
}
void m5c_vram_release(void* h) {
    M5C_REG;
    m5::vram_release((m5::Engine*)h);
}
size_t m5c_vram_lend(void* h, int dev, size_t bytes) {
    M5C_REG;
    return m5::vram_lend((m5::Engine*)h, dev, bytes);
}
const float* m5c_logits(void* h) { return m5::last_logits((m5::Engine*)h); }
const float* m5c_fetch_row_logits(void* h, int t) {
    M5C_STEP;
    return m5::fetch_row_logits((m5::Engine*)h, t);
}
const float* m5c_step_logits(void* h, int tok) {
    M5C_STEP;
    return m5::step_logits((m5::Engine*)h, tok);
}
void m5c_set_copy_logits(void* h, int on) {
    M5C_STEP;
    m5::set_copy_logits((m5::Engine*)h, on != 0);
}
void m5c_reset(void* h) {
    M5C_STEP;
    m5::reset((m5::Engine*)h);
}
int m5c_pos(void* h) { return m5::position((m5::Engine*)h); }
int m5c_max_ctx(void* h) { return m5::max_ctx((m5::Engine*)h); }
int m5c_vocab(void* h) { (void)h; return m5::VOCAB; }
int m5c_num_gpus(void* h) { return m5::num_gpus((m5::Engine*)h); }
int m5c_vram_slots(void* h) { return m5::vram_slots((m5::Engine*)h); }
int m5c_kv_cap(void* h) { return m5::kv_cap((m5::Engine*)h); }
int m5c_kv_in_ram(void* h) { return m5::kv_in_ram((m5::Engine*)h) ? 1 : 0; }
void m5c_snapshot(void* h, int slot) {
    M5C_STEP;
    m5::snapshot((m5::Engine*)h, slot);
}
int m5c_restore(void* h, int slot) {
    M5C_STEP;
    return m5::restore((m5::Engine*)h, slot) ? 1 : 0;
}

int m5c_archive_save(void* h, const int* toks, int n, int computed_toks) {
    M5C_STEP;
    return m5::archive_save((m5::Engine*)h, toks, n, computed_toks) ? 1 : 0;
}
int m5c_archive_save_snap(void* h, int slot, const int* toks, int n, int computed_toks) {
    M5C_STEP;
    return m5::archive_save_ex((m5::Engine*)h, toks, n, computed_toks, slot, true) ? 1 : 0;
}
int m5c_archive_save_ram(void* h, const int* toks, int n) {
    M5C_STEP;
    return m5::archive_save_ex((m5::Engine*)h, toks, n, 0, -1, false) ? 1 : 0;
}
int m5c_archive_restore(void* h, const int* prompt, int n) {
    M5C_STEP;
    return m5::archive_restore((m5::Engine*)h, prompt, n);
}
int m5c_archive_restore_ex(void* h, const int* prompt, int n, int allow_exact) {
    M5C_STEP;
    return m5::archive_restore_ex((m5::Engine*)h, prompt, n, allow_exact != 0);
}
int m5c_archive_reusable(void* h, const int* prompt, int n, int allow_exact) {
    return m5::archive_reusable((m5::Engine*)h, prompt, n, allow_exact != 0);
}
void m5c_archive_stats(void* h, int* ram_n, long long* ram_bytes, int* disk_n, long long* disk_bytes,
                       long long* saved, long long* loaded_ram, long long* loaded_disk, long long* evicted, int* last_src) {
    m5::archive_stats((m5::Engine*)h, ram_n, ram_bytes, disk_n, disk_bytes, saved, loaded_ram, loaded_disk, evicted, last_src);
}
void m5c_archive_pressure(void* h) {
    M5C_STEP;
    m5::archive_check_pressure((m5::Engine*)h);
}
void m5c_disk_persist(void* h) {
    M5C_STEP;
    m5::disk_persist((m5::Engine*)h);
}
int m5c_disk_flush(void* h, double seconds) {
    M5C_STEP;
    return m5::disk_flush((m5::Engine*)h, seconds) ? 1 : 0;
}
void m5c_set_abort(void* h, void* flag) { m5::set_abort_flag((m5::Engine*)h, (volatile int*)flag); }
void m5c_destroy(void* h) {
    M5C_STEP;
    m5::destroy((m5::Engine*)h);
}

int m5c_has_mtp(void* h) { return m5::has_mtp((m5::Engine*)h) ? 1 : 0; }
void m5c_set_mtp_prefill(void* h, int on) {
    M5C_STEP;
    m5::set_mtp_prefill((m5::Engine*)h, on != 0);
}
int m5c_forward_rows(void* h, const int* toks, int n, int* am) {
    M5C_STEP;
    return m5::forward_rows((m5::Engine*)h, toks, n, am);
}
void m5c_accept(void* h, int a) {
    M5C_STEP;
    m5::accept((m5::Engine*)h, a);
}
const float* m5c_row_logits(void* h, int t) { return m5::row_logits((m5::Engine*)h, t); }
int m5c_mtp_forward(void* h, const int* toks, int n, int pos0, int hrow0) {
    M5C_STEP;
    return m5::mtp_forward((m5::Engine*)h, toks, n, pos0, hrow0);
}
const float* m5c_mtp_logits(void* h) { return m5::mtp_logits((m5::Engine*)h); }
int m5c_last_rows(void* h) { return m5::last_rows((m5::Engine*)h); }
int m5c_spec_begin(void* h, float temperature, float top_p, float min_p, unsigned long long seed, int kmax, float tau) {
    M5C_STEP;
    m5::SpecCfg c;
    c.temperature = temperature;
    c.top_p = top_p;
    c.min_p = min_p;
    c.seed = seed;
    c.kmax = kmax;
    c.tau = tau;
    return m5::spec_begin((m5::Engine*)h, c);
}
int m5c_spec_begin_k(void* h, float temperature, float top_p, int top_k, float min_p, unsigned long long seed, int kmax, float tau) {
    M5C_STEP;
    m5::SpecCfg c;
    c.temperature = temperature;
    c.top_p = top_p;
    c.top_k = top_k;
    c.min_p = min_p;
    c.seed = seed;
    c.kmax = kmax;
    c.tau = tau;
    return m5::spec_begin((m5::Engine*)h, c);
}
int m5c_spec_step(void* h, int* out) {
    M5C_STEP;
    return m5::spec_step((m5::Engine*)h, out);
}
void m5c_spec_stats(void* h, long long* s) { m5::spec_stats((m5::Engine*)h, s, s + 1, s + 2); }
const char* m5c_stats(void* h) {
    static thread_local std::string s;
    s = m5::stats((m5::Engine*)h);
    return s.c_str();
}

}  // extern "C"
