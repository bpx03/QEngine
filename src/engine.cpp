#include <atomic>
#include <cuda_profiler_api.h>
#include "env.h"
#include "engine.h"
#include "drv_gate.h"
#include "kernels/watchdog.cuh"
#include "kernels/gemv.cuh"
#include "gpu_others.h"
#include "host_budget.h"

#include <sys/mman.h>
#include "snap_policy.h"
#include "disk_eager.h"
#include "pool_order.h"
#include "slot_policy.h"
#include "kernels/comm_cache.h"

#include <array>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <tuple>

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

LoadDrop g_load_drop27;  // load-time page cache of the layer tensors (model.h; set up before the load)

extern std::atomic<bool> g_qe_loaded;
static double vnow_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
size_t qe_release_load_scratch();  // model.cpp
extern std::function<bool(Worker*, size_t)> g_pool_emergency;  // model.cpp
// [q27-plain] block steps that verify drafter drafts take the graph without the IF node (QE_DF_PLAIN=0: off). Only with
// the lookup on: without it the block graph has no conditional node, so a plain copy would be the same graph (review L4)
static bool df_plain(Worker& w) {
    static const bool on = env_int("QE_DF_PLAIN", 1) != 0;
    return on && w.lk_on();
}

GpuPool::GpuPool(const std::vector<int>& devices) : devices_(devices) {
    for (size_t i = 0; i < devices.size(); i++) threads_.emplace_back([this, i] { loop(i); });
}

GpuPool::~GpuPool() {
    {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
        gen_++;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
}

void GpuPool::loop(int rank) {
    CUDA_CHECK(cudaSetDevice(devices_[rank]));
    unsigned long seen = 0;
    while (true) {
        std::function<void(int)> job;
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return gen_ != seen; });
            seen = gen_;
            if (stop_) return;
            job = job_;
        }
        job(rank);
        {
            std::lock_guard<std::mutex> l(mu_);
            busy_ &= ~(1u << rank);
            if (--pending_ == 0) done_cv_.notify_all();
        }
    }
}

void GpuPool::run(const std::function<void(int)>& job) {
    // [q27-vision-lazy] one job's launches on all cards inside the driver gate (drv_gate.h; as Flash-Next's FE::run): the
    // server's vision encoder takes the gate (qe_drv_gate) around its launches, so with --vision (CUDA module loading
    // LAZY) a kernel module loaded at its first launch never meets this job's collectives spinning on a card
    qe_drv::Step gate;
    std::unique_lock<std::mutex> l(mu_);
    job_ = job;
    pending_ = threads_.size();
    busy_ = (1u << threads_.size()) - 1;
    gen_++;
    cv_.notify_all();
    // host-side diagnostics only (no kill: a job may legitimately be long, e.g. pinning the archive);
    // stuck device waits are ended by the collective watchdog (kernels/watchdog.cuh)
    for (int k = 1; !done_cv_.wait_for(l, std::chrono::seconds(60), [&] { return pending_ == 0; }); k++) {
        fprintf(stderr, "qengine: GPU job running for %d s, still busy:", 60 * k);
        for (size_t r = 0; r < threads_.size(); r++)
            if (busy_ & (1u << r)) fprintf(stderr, " GPU%d (rank %zu)", devices_[r], r);
        fprintf(stderr, "\n");
    }
}

Engine::Engine(const std::string& model_dir, const std::vector<int>& devices, int max_t,
               const std::vector<double>& split_weights) {
    req_ctx_ = max_t;
    auto t0 = std::chrono::steady_clock::now();
    model_dir_ = model_dir;
    cfg_ = Config::load(model_dir);
    {   // YaRN RoPE scaling (opt-in; model card: rope_type yarn, factor 4, original_max_position_embeddings 262144):
        // a context above the native one turns it on with factor context / native (1M: 4, 512K: 2), at most 4M;
        // QE_YARN=<factor> sets it (also at the native context), QE_YARN=0 keeps the native RoPE (positions above
        // native_ctx are then outside the trained range). Default: native RoPE, 262,144, bit-identical
        // A config.json with rope_type yarn (as the card describes) gives the factor like QE_YARN. plan_slots lowers a
        // derived factor to the context the KV pool holds (yarn_auto_)
        const int nat = cfg_.native_ctx;
        double f = 0;
        if (max_t > nat) {
            max_t = std::min(max_t, 4 * 1024 * 1024);
            f = (double)max_t / nat;
            yarn_auto_ = true;
        }
        if (cfg_.yarn_cfg > 0 && !env_set("QE_YARN")) {
            f = cfg_.yarn_cfg;
            yarn_auto_ = false;
            printf("config.json rope_type yarn: factor %.3f, original context %d\n", f, nat);
        }
        if (env_set("QE_YARN")) {
            f = env_double("QE_YARN", 0);
            yarn_auto_ = false;
        }
        cfg_.yarn = f > 1 ? f : 0;
        if (max_t > nat && cfg_.yarn > 0 && max_t > cfg_.yarn * nat) {
            const int was = max_t;
            max_t = (int)(cfg_.yarn * nat);
            printf("qengine: context %d lowered to %d (YaRN factor %.3f x %d)\n", was, max_t, cfg_.yarn, nat);
        }
        if (max_t > nat && cfg_.yarn == 0)
            fprintf(stderr, "qengine: context %d with QE_YARN off: positions above %d are outside the trained range\n", max_t, nat);
        cfg_.max_pos = std::max(nat, max_t);
    }
    // QE_STEER / QE_STEER_DIR (src/steer.h): validated first; a refused vector throws (qe_create returns null)
    steer_ = qsteer::steer_load_env(cfg_.hidden, cfg_.layers, model_dir, &steer_def_);
    qsteer::steer_warn_rank1_only(steer_, "27B");
    if (steer_.size() > 4096) throw std::runtime_error("steering: more than 4096 vectors");
    if (!steer_.empty() && cfg_.layers > 64) throw std::runtime_error("steering: the cache key holds 6 bits per layer index");
    std::vector<double> weights = split_weights;
    if (weights.empty())
        if (const char* e = env_str("QE_SPLIT")) {  // relative per-GPU work, e.g. "1,1.04,0.98"
            std::stringstream ss(e);
            for (std::string x; std::getline(ss, x, ',');) weights.push_back(std::stod(x));
        }
    // QE_KV_SPLIT: position split of the kv heads (config.h KvSplit).
    // Unset / "auto" (default): GPU0's share of kv1 and GPU2's share of kv2 are chosen in plan_slots
    // from the free memory of the cards after the weights (every card's pool fills); "x,y": those
    // shares (0 < x, y < 1); "0": the old layout (kv1 / kv2 duplicated on two cards).
    // QE_KV_PERIOD: positions per ownership period (default 1024). Needs P2P between the cards
    // and 3 GPUs with 4 kv heads (else the old layout).
    {
        const char* e = env_str("QE_KV_SPLIT");
        if (env_set("QE_KV_PERIOD")) kvs_.period = std::max(64, env_int("QE_KV_PERIOD", kvs_.period) / 32 * 32);
        const bool can = devices.size() == 3 && cfg_.n_kv == 4;
        if (!e || !strcmp(e, "auto")) {
            kvs_auto_ = can;
            if (can) kvs_.a01 = kvs_.a12 = kvs_.to_a(0.4);  // placeholder until plan_slots
            else if (e) fprintf(stderr, "QE_KV_SPLIT: needs 3 GPUs and 4 kv heads, old layout\n");
        } else if (atof(e) > 0) {
            double x = 0, y = 0;
            if (sscanf(e, "%lf,%lf", &x, &y) < 2) y = x;
            if (can) {
                kvs_.a01 = kvs_.to_a(x);
                kvs_.a12 = kvs_.to_a(y);
            } else {
                fprintf(stderr, "QE_KV_SPLIT: needs 3 GPUs and 4 kv heads, old layout\n");
            }
        }
    }
    {   // the stats exchange lives in the batched fp8 attention path (one flag per launch): bf16
        // KV or a bf16 MTP cache (QE_KV_FP8=0 / QE_MTP_FP8=0) go through attention() per sequence
        const bool kv8 = env_int("QE_KV_FP8", 1) != 0;
        const bool mtp8 = kv8 && (env_int("QE_MTP_FP8", 1) != 0);
        if ((kvs_.on() || kvs_auto_) && !(kv8 && mtp8)) {
            fprintf(stderr, "QE_KV_SPLIT: needs fp8 KV and MTP caches (QE_KV_FP8=1, QE_MTP_FP8=1), old layout\n");
            kvs_ = KvSplit{kvs_.period, 0, 0};
            kvs_auto_ = false;
        }
    }
    plan_ = make_plan(cfg_, devices.size(), weights, kvs_);
    print_plan(cfg_, plan_);
    st_.open(model_dir + "/model.safetensors");
    // QE_MTP_FILE: another MTP head (e.g. a fine-tuned one), same tensor names
    const std::string mtp_file = env_str("QE_MTP_FILE") ? env_str("QE_MTP_FILE") : model_dir + "/model_mtp.safetensors";
    if (FILE* f = fopen(mtp_file.c_str(), "rb")) {
        fclose(f);
        mtp_st_.reset(new SafeTensors);
        mtp_st_->open(mtp_file);
    }
    CUDA_CHECK(cudaMallocHost(&emit_host_, 2 * 64 * 4));
    {  // GEMM tuning table: one per model (weights: path, sizes and times of the files)
        std::ostringstream fp;
        char rp[PATH_MAX];
        fp << (realpath(model_dir_.c_str(), rp) ? rp : model_dir_.c_str());
        for (const std::string& f : {model_dir_ + "/model.safetensors", mtp_file}) {
            struct stat stt;
            if (stat(f.c_str(), &stt) == 0) fp << "|" << f.substr(f.rfind('/') + 1) << ":" << stt.st_size << ":" << stt.st_mtime;
        }
        gemm_tune_set_model(fp.str());
    }
    if (env_set("QE_MTP_ADAPT")) adapt_ = env_int("QE_MTP_ADAPT", adapt_);
    if (const char* e = env_str("QE_SPEC_COST")) sscanf(e, "%lf,%lf", &cost0_, &cost1_);
    // checkpoint spacing of a prompt's prefill (state saved every QE_CKPT tokens, multiple of 256)
    if (env_set("QE_CKPT")) ckpt_every_ = std::max(256, env_int("QE_CKPT", ckpt_every_) / 256 * 256);
    // prompt-end state one token before the end when at least QE_END_CUT tokens are prefilled
    // (an identical prompt then reuses n-1 instead of falling back to a checkpoint); 0 = off
    if (env_set("QE_END_CUT")) end_cut_ = std::max(0, env_int("QE_END_CUT", end_cut_));
    // tail checkpoints: in the last QE_TAIL_CKPT tokens of a prompt, a checkpoint at chunk
    // boundaries at least kChunk apart (no extra passes): requests sharing everything but the
    // tail (RAG: one document, other chunks / questions) resume close to where they diverge
    if (env_set("QE_TAIL_CKPT")) tail_ckpt_ = std::max(0, env_int("QE_TAIL_CKPT", tail_ckpt_));
    // a prefill keeps at most QE_CKPT_KEEP of its periodic / tail checkpoints (older ones are
    // overwritten): a 200K prompt no longer flushes every other conversation's checkpoints
    if (env_set("QE_CKPT_KEEP")) ckpt_keep_ = std::max(1, env_int("QE_CKPT_KEEP", ckpt_keep_));

    // Embedding table in pinned host memory, read by every GPU over PCIe (one row per token).
    const TensorInfo& emb = st_.get("model.language_model.embed_tokens.weight");
    {  // out of host memory right after a crash (the previous process's memory is freed while its core is written):
        // retried for up to QE_PIN_WAIT_S (60) seconds, with the largest processes in the log
        static const int wait_s = env_int("QE_PIN_WAIT_S", 60);
        cudaError_t e = cudaHostAlloc(&embed_, emb.nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
        for (int i = 0; e == cudaErrorMemoryAllocation && i < wait_s; i++) {
            cudaGetLastError();
            if (i == 0)
                fprintf(stderr, "qengine: pinning the embeddings (%.2f GB): out of host memory (MemAvailable %.1f GB); "
                                "retrying for up to %d s; largest processes: %s\n", emb.nbytes / 1e9,
                        qe_hostmem::available(true) / 1e9, wait_s, qe_hostmem::top_rss().c_str());
            sleep(1);
            e = cudaHostAlloc(&embed_, emb.nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
        }
        CUDA_CHECK(e);
    }
#ifdef _WIN32
    {   // [win] the zero-copy paths (embeddings, the no-P2P all-reduce words in comm.cu, the drafter's buffers) pass
        // cudaHostAlloc'ed (Mapped | Portable) host pointers to kernels: valid only while each card maps them at the same
        // address. Registered memory does not under WDDM (CanUseHostPointerForRegisteredMem 0); checked once here.
        int cur = 0;
        CUDA_CHECK(cudaGetDevice(&cur));
        for (int d : devices) {
            CUDA_CHECK(cudaSetDevice(d));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, embed_, 0));
            CHECK(dp == embed_, "cudaHostAlloc'ed memory is not identity-mapped on device %d (host %p, device %p): "
                                "the zero-copy paths cannot run", d, embed_, dp);
        }
        CUDA_CHECK(cudaSetDevice(cur));
        printf("[win] cudaHostAlloc (mapped, portable) identity-mapped on %zu card(s): ok\n", devices.size()), fflush(stdout);
    }
#endif
    memcpy(embed_, emb.data, emb.nbytes);
    emb_bytes_ = emb.nbytes;

    comm_ = comm_create(devices.size(), kChunk * cfg_.hidden, cfg_.hidden);
    devs_ = devices;
    if (comm_enable_p2p(comm_, devices.data()))
        printf("P2P: peer access between all %zu GPUs (the paths: [comm] prefill transfers, [comm] decode collectives)\n", devices.size());
    // startup probe + prefill transfer path (QE_COMM=auto|p2p|ce|host): the copy-engine prefill all-reduce stays the
    // default; p2p = SM-store all-reduce; host (or auto when host staging is markedly faster than both peer paths,
    // e.g. GPUs on different NUMA nodes behind slow links): no peer access, every collective through host memory
    comm_.dcal_want = true;  // decode collectives: timed on real decode steps after the start-up (decode_calibrate)
    if (comm_select_path(comm_, devices.data(), "QE_COMM", false) == kXferHost && comm_.p2p) {
        comm_free_p2p(comm_, devices.data());
        printf("QE_COMM: collectives through pinned host memory (no peer access)\n");
    }
    if (kvs_.on() && !comm_.p2p) {  // the stats exchange needs peer access: fall back to the old layout
        fprintf(stderr, "QE_KV_SPLIT: no P2P between the GPUs, old KV layout\n");
        kvs_ = KvSplit{};
        kvs_auto_ = false;
        plan_ = make_plan(cfg_, devices.size(), weights, kvs_);
    }
    for (size_t r = 0; r < devices.size(); r++)
        workers_.emplace_back(new Worker(cfg_, plan_, r, devices[r], comm_));
    // MTP drafts only over the most frequent tokens (tools/draft_vocab.py ranking), split
    // across GPUs; QE_DRAFT_VOCAB=0 uses the full vocabulary; QE_TOKEN_RANK_FILE: the ranking file
    // (default <model_dir>/token_rank.bin; the server sets it to its cached download)
    {
        // [q27-acc-head] 98,304 (was 65,536): the DFlash2 block drafter reaches the full vocabulary's acceptance
        // (1 card Swift: sb3 3.080 -> 3.209 tok/step, 30-prompt mix 3.834 -> 3.909) for +0.04 ms per step.
        // [q27-vocab-mtp] (review q27_1card3 M2) the MTP draft head keeps the 65,536 most frequent (QE_MTP_VOCAB): with
        // 98,304 batched decode lost 1.4 % at c=8 (1 card, 537.0 -> 529.5 tok/s). Rows are kept in frequency order
        // (dealt round-robin to the cards), so the MTP head is the first rows of the same matrix: no second copy
        int nd = env_int("QE_DRAFT_VOCAB", 98304);
        int nm = env_int("QE_MTP_VOCAB", 65536);
        const std::string rank_file = env_str("QE_TOKEN_RANK_FILE") ? env_str("QE_TOKEN_RANK_FILE")
                                                                    : model_dir + "/token_rank.bin";
        FILE* f = fopen(rank_file.c_str(), "rb");
        if (f && nd > 0 && mtp_st_) {
            nd = std::min(nd, cfg_.vocab) / (16 * (int)devices.size()) * 16 * devices.size();
            std::vector<int> rank(nd);
            CHECK(fread(rank.data(), 4, nd, f) == (size_t)nd, "token_rank.bin");
            const int ng = devices.size();
            nm = nm <= 0 ? nd : std::min(nm, nd) / (16 * ng) * 16 * ng;
            for (int r = 0; r < ng; r++) {
                auto& ids = workers_[r]->draft_ids;
                ids.clear();
                for (int i = r; i < nd; i += ng) ids.push_back(rank[i]);  // frequency order: a prefix = the most frequent
                workers_[r]->draft_mtp_n = nm / ng;
            }
            printf("draft vocabulary: %d most frequent tokens (DFlash2 head), MTP drafts the first %d\n", nd, nm);
        }
        if (f) fclose(f);
    }
    pool_.reset(new GpuPool(devices));
    if (env_str("QE_LSA")) {  // LSA refusals before anything is allocated: one behaviour (off, the reason on stdout)
        std::string why;
        if (!comm_.p2p) why = "it needs peer access (P2P) between the GPUs";
        else if (devices.size() > 4) why = "it supports up to 4 GPUs";
        else if (cfg_.n_kv != 4 || cfg_.head_dim != 256) why = "it needs the Qwen3.8-27B attention shape";
        else if ([&] {  // each kv group's q heads counted on one card (each card rounds its group sums to bf16, as the
                        // reference): QE_KV_SPLIT=0 on 3 cards (q 8/8/8) or uneven QE_SPLIT weights split a group
                const int qpk = cfg_.n_q / cfg_.n_kv;
                std::vector<int> gcard(cfg_.n_kv, -1);
                for (size_t r = 0; r < plan_.size(); r++)
                    for (int j = 0; j < plan_[r].q_heads.size(); j++) {
                        const int h = plan_[r].q_heads.b + j;
                        bool own = true;  // (a q head on several cards is counted on the lowest rank)
                        for (size_t o = 0; o < r; o++)
                            if (h >= plan_[o].q_heads.b && h < plan_[o].q_heads.e) own = false;
                        if (!own) continue;
                        int& c = gcard[h / qpk];
                        if (c >= 0 && c != (int)r) return true;
                        c = (int)r;
                    }
                return false;
            }())
            why = "a kv group's q heads are split across cards in this plan (QE_KV_SPLIT=0 on 3 GPUs, uneven QE_SPLIT)";
        else
            try {  // the map, here (a malformed file is a refusal, never a throw on a worker thread)
                SafeTensors mp;
                mp.open(env_str("QE_LSA"));
                for (int i = 0; i < cfg_.layers; i++)
                    if (cfg_.is_full[i])
                        for (const char* w : {".W_Q_idx", ".W_K_idx"}) {
                            const TensorInfo& t = mp.get(std::to_string(i) + w);
                            if (t.dtype != "F32" || t.nbytes != (size_t)kLsaIn * kLsaDim * 4)
                                throw std::runtime_error("tensor " + std::to_string(i) + w + " is not fp32 [768, 64]");
                        }
            } catch (const std::exception& e) {
                why = std::string("map ") + env_str("QE_LSA") + ": " + e.what();
            }
        if (!why.empty())
            for (auto& w : workers_) w->lsa_refuse(why);
    }
    {  // load-time page cache (QE_LOAD_DROP: 1 on, 0 off, unset / auto: auto): a layer's file pages go once every card has
        // read its slice, so the files do not fill the page cache next to the pins. Auto: only when the host could not keep
        // the files cached next to what the engine pins (the archive and pinned prefixes as set, else their defaults of
        // 32 + 8 GiB, + 8 GiB for its buffers): on a large host the files stay cached as before (a restart reads them
        // from memory)
        const double GiB = (double)(1ull << 30), files = (double)st_.mapped_bytes(), avail = (double)qe_hostmem::available(true);
        const double pins = (std::max(0.0, env_double("QE_KV_ARCHIVE_GB", 32.0)) + std::max(0.0, env_double("QE_PREFIX_GB", 8.0)) + 8.0) * GiB;
        const double need = files + pins + (double)qe_hostmem::margin();
        const char* v = env_str("QE_LOAD_DROP");
        const bool forced = v && strcmp(v, "auto") != 0;
        const bool on = forced ? env_int("QE_LOAD_DROP", 0) != 0 : avail < need;
        g_load_drop27.begin((int)workers_.size(), on);
        if (forced)
            printf("load: model file pages %s (QE_LOAD_DROP=%s)\n", on ? "dropped layer by layer" : "kept in the page cache", v);
        else
            printf("load: model file pages %s (auto: MemAvailable %.1f GB %s %.1f GB of files + pinned archive and prefixes + "
                   "margin; QE_LOAD_DROP=0/1 sets it)\n", on ? "dropped layer by layer" : "kept in the page cache", avail / 1e9,
                   on ? "<" : ">=", need / 1e9);
        fflush(stdout);
    }
    {  // [q27-head4r] the verify head's bf16 rows (mapped pinned host memory, each card its vocabulary shard): every card or
        // none (review M5: a split would mix exact and INT8 values across the shards), and only when MemAvailable holds them
        // with the other pins in flight + 2 GB (review L5); else the INT8 head on every card, one line
        const int R = std::min(env_int("QE_HEAD4R", 16), kH4MaxR);
        if (R > 0) {
            size_t tot = 0;
            for (auto& w : workers_) tot += w->h4_pin_bytes();
            const char* why = nullptr;
            if (!qe_hostmem::pin_fits(qe_hostmem::available(true), tot, qe_hostmem::pin_untouched().load()))
                why = "MemAvailable does not hold";
            else
                for (auto& w : workers_)
                    if (!w->h4_pin()) {
                        why = "no pinned host memory for";
                        break;
                    }
            if (why) {
                for (auto& w : workers_) w->h4_unpin();
                printf("verify head: INT8 head on every card (%s the %.2f GB of bf16 rows the INT4 screen + exact rescore needs)\n",
                       why, tot / 1e9);
                fflush(stdout);
            }
            for (auto& w : workers_) w->h4_set(why ? 0 : R);
        }
    }
    pool_->run([&](int r) { workers_[r]->load(st_, mtp_st_.get(), embed_); });
    if (g_load_drop27.on()) printf("load: page cache of each layer dropped once loaded (%.1f GB of file ranges)\n", g_load_drop27.dropped() / 1e9), fflush(stdout);
    g_load_drop27.begin(0, false);
    // the load's staging buffers (their room goes to the slots / the pool); QE_VRAM_ADAPT=0: kept, as before (review L3)
    vram_adapt_ = env_int("QE_VRAM_ADAPT", 1) != 0;
    scratch_freed_.assign(workers_.size(), 0);
    if (vram_adapt_) pool_->run([&](int r) { scratch_freed_[r] = qe_release_load_scratch(); });
    dfl_init(model_dir, max_t);  // DFlash2 drafter: after the load scratch went (its memory check sees what the pool would get)
    // the stats exchange of a position-split head: each card writes into its peer's rows / flags
    for (size_t r = 0; r < workers_.size(); r++)
        for (int j = 0; j < plan_[r].kv_heads.size(); j++)
            if (plan_[r].kv_x[j] == 3) {
                const Worker& peer = *workers_[plan_[r].kv_peer[j]];
                workers_[r]->set_xchg_peer(j, peer.xchg_buf(), peer.xchg_flags());
                workers_[r]->set_xchg_peerH(j, peer.xchg_bufH(), peer.xchg_flagsH());  // (null without host candidates)
            }
    plan_slots(max_t);
    // snapshot store (pinned host, ~151 MB per entry on the 27B, all cards together): 4 per sequence slot, at least 32;
    // up to 8 per slot while they take at most 8 % of the host's RAM. A prefill takes about 5 states (periodic, tail,
    // divergence, end); with 32 entries 8 agent conversations dropped each other's last usable state before their next
    // turn and re-prefilled from the system prompt; with 4 per slot 16 conversations on 16 slots
    // still did (c16 light: 64 entries evicted on almost every save, 2.5-21.8K rows recomputed per 45 s window,
    // system-prompt fallbacks; 8 per slot: 0, [q27-snap-size])
    {
        size_t eb = 0;
        for (auto& w : workers_) eb += w->snapshot_bytes();
        const int ns = (int)seqs_.size();
        double ram = (double)qe_hostmem::total();  // (a cgroup limit is the host for this process, review try 5 M2)
        const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
        if (cg.limit > 0) ram = std::min(ram, cg.limit);
        const int by_ram = eb ? (int)std::min<size_t>(8 * ns, (size_t)(0.08 * ram) / eb) : 8 * ns;
        max_snaps_ = std::max(kSnapBase, std::max(4 * ns, by_ram));
        // pinned at start-up: the first kSnapBase and the rest up to the 8 % bound (review try 5 M1); past it (the 4 per slot
        // floor on a small host) only as the store fills, as before
        snap_eager_n_ = std::max(kSnapBase, std::min(max_snaps_, by_ram));
    }
    if (env_set("QE_SNAPSHOTS")) max_snaps_ = std::max(1, env_int("QE_SNAPSHOTS", max_snaps_));
    snap_eager_n_ = std::min(snap_eager_n_.load(), max_snaps_);
    // checkpoints keep max_snaps_/2 entries of their own (snap_policy.h)
    snap_reserve0_ = max_snaps_ / 2;
    if (env_set("QE_SNAP_CKPT_RESERVE")) snap_reserve0_ = std::max(0, std::min(max_snaps_, env_int("QE_SNAP_CKPT_RESERVE", snap_reserve0_)));
    if (workers_[0]->lsa_on()) {  // LSA: who counts which q heads / kv positions in the index partials
        const int qpk = cfg_.n_q / cfg_.n_kv;
        int qcount = 0;
        std::vector<int> kwhole(cfg_.n_kv, 0), ksplit(cfg_.n_kv, 0);
        for (size_t r = 0; r < workers_.size(); r++) {
            LsaRoles R;
            const CardPlan& p = plan_[r];
            for (int j = 0; j < p.q_heads.size(); j++) {
                const int h = p.q_heads.b + j;
                size_t own = r;
                for (size_t o = 0; o < r; o++)
                    if (h >= plan_[o].q_heads.b && h < plan_[o].q_heads.e) own = std::min(own, o);
                if (own == r) R.qmask |= 1u << j, qcount++;
                R.qg[j] = h / qpk;
            }
            for (int j = 0; j < p.kv_heads.size(); j++) {
                const int g = p.kv_heads.b + j;
                R.kg[j] = g;
                if (!pm_full(p.kv_pm[j])) {
                    R.kcount[j] = 1;  // a position-split head: this card's share
                    ksplit[g]++;
                    continue;
                }
                bool lower = false;  // a whole head: the lowest-rank card holding it
                for (size_t o = 0; o < r; o++)
                    for (int jj = 0; jj < plan_[o].kv_heads.size(); jj++)
                        if (plan_[o].kv_heads.b + jj == g && pm_full(plan_[o].kv_pm[jj])) lower = true;
                R.kcount[j] = !lower;
                kwhole[g] += !lower;
            }
            CHECK(p.q_heads.size() <= 32 && p.kv_heads.size() <= kMaxLocalKv, "LSA roles: local heads");
            workers_[r]->lsa_set_roles(R);
            for (size_t g = 0; g < workers_.size(); g++)
                if (g != r) workers_[r]->lsa_set_peer(g, workers_[g]->lsa_rx(), workers_[g]->lsa_rf());
        }
        // every q head counted once; every kv head either whole on one card or split (counted where owned), never both
        CHECK(qcount == cfg_.n_q, "LSA roles: %d of %d q heads counted", qcount, cfg_.n_q);
        for (int g = 0; g < cfg_.n_kv; g++)
            CHECK((kwhole[g] == 1 && ksplit[g] == 0) || (kwhole[g] == 0 && ksplit[g] >= 2),
                  "LSA roles: kv head %d counted %d whole / %d split", g, kwhole[g], ksplit[g]);
    }
    if (!steer_.empty()) {  // activation steering vectors (validated above), on every GPU
        const int nv = steer_.size();
        std::vector<int> lo(nv), hi(nv);
        std::vector<float> w;
        for (int v = 0; v < nv; v++) {
            lo[v] = steer_[v].flo;
            hi[v] = steer_[v].fhi;
            w.insert(w.end(), steer_[v].w.begin(), steer_[v].w.end());
            printf("%s\n", steer_[v].log_line().c_str());
        }
        pool_->run([&](int r) { workers_[r]->set_steer(nv, lo.data(), hi.data(), w.data()); });
        steer_json_ = qsteer::steer_info_json(steer_, steer_def_);
        for (auto& x : steer_) std::vector<float>().swap(x.w);
        printf("steering: %d vector(s), default %s\n", nv, steer_def_ >= 0 ? steer_[steer_def_].name.c_str() : "off");
    } else {
        steer_json_ = qsteer::steer_info_json(steer_, steer_def_);  // no vector: still lists the dropped ones
    }
    set_steering(-2, 1.f, -1, -1, -1);
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    for (auto& ev : emit_ev_) CUDA_CHECK(cudaEventCreate(&ev));
    for (auto& ev : tstart_) CUDA_CHECK(cudaEventCreate(&ev));
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (auto& w : workers_)
        printf("GPU%d: weights %.2f GB, cache+act %.2f GB\n", w->device, w->weight_bytes / 1e9,
               w->cache_bytes / 1e9);
    printf("loaded in %.1fs\n", secs);
    // Pinning snapshot buffers costs ~20 ms per GPU each: done in the background at startup
    // instead of on the request path.
    std::vector<size_t> sizes;
    for (auto& w : workers_) sizes.push_back(w->snapshot_bytes());
    {  // host-RAM plan (host_budget.h): the archive and the pinned prefixes get what the host has left after the server,
        // the embeddings and the snapshot buffers, up to their defaults (32 + 8 GiB); QE_KV_ARCHIVE_GB / QE_PREFIX_GB win
        namespace hb = qe_hostbudget;
        hb::In in;  // (plan_wait updates in.avail)
        in.cards = (int)workers_.size();
        in.total = (double)qe_hostmem::total();
        in.avail = (double)qe_hostmem::available(true);
        {
            const qe_hostmem::CgroupMem cg = qe_hostmem::cgroup_mem();
            in.cg_limit = cg.limit;
            in.cg_anon = cg.anon;
        }
        in.margin_now = (double)qe_hostmem::margin();
        if (env_double("QE_HOST_RESERVE_GB", -1.0) >= 0) in.reserve = env_double("QE_HOST_RESERVE_GB", -1.0) * 1e9;
        in.base = std::max(0.0, env_double("QE_HOST_BASE_GB", 6.0)) * 1e9;
        double snap = 0;
        for (size_t sz : sizes) snap += (double)sz;
        // snapshot entries pinned at start: the first kSnapBase (background, no room check) and the rest up to snap_eager_n_
        // (the 8 % bound, room-checked; [q27-snap-size]), counted here; past them pinned only as the store fills and only
        // while MemAvailable - margin holds two more (alloc_thread_, take_snapshot; a failed pin keeps the store at its
        // size), and unused pre-pinned ones go back under the margin (mem_guard; entries in use stay)
        in.fixed = (double)emb_bytes_ + snap * snap_eager_n_;  // ([q27-snap-size] the entries pinned at start-up)
        for (auto& w : workers_) in.fixed += (double)w->h4_host_bytes_;  // [q27-head4r] bf16 head rows (pinned)
        const double GiB = (double)(1ull << 30);
        in.arch_def = 32 * GiB;
        in.pref_def = 8 * GiB;
        if (env_set("QE_KV_ARCHIVE_GB")) in.arch_user = std::max(0.0, env_double("QE_KV_ARCHIVE_GB", 32.0)) * GiB;
        if (env_set("QE_PREFIX_GB")) in.pref_user = std::max(0.0, env_double("QE_PREFIX_GB", 8.0)) * GiB;
        in.arch_env = "QE_KV_ARCHIVE_GB";
        in.pref_env = "QE_PREFIX_GB";
        in.prefix_needs_archive = false;  // (27B: the pinned prefixes have their own budget)
#ifdef _WIN32
        {  // [win-pin-cap] WDDM: what the cards may map of host memory, together about the adapters' non-local budget (DXGI);
           // every portable buffer is mapped into each card, so per card 85 % of the smallest budget / cards
           // (QE_WIN_PIN_CAP_GB: per card, 0 = no cap). As flash_capi.cpp (90 % there); 85 % here because the plan does
           // not see all of the 27B's mapped memory (comm staging rows, snapshot entries pinned later as the store
           // fills): 3 cards at 90 % measured 66.7 GB mapped per card at start (200 GB, the ceiling's low edge).
           // The archive + prefixes get what is left
            double bmin = 0;
            for (auto& w : workers_) {
                cudaDeviceProp pr;
                if (cudaGetDeviceProperties(&pr, w->device) != cudaSuccess) { cudaGetLastError(); continue; }
                const double b = qe_win_gpu_sysmem_budget(pr.luid);
                if (b > 0 && (bmin == 0 || b < bmin)) bmin = b;
            }
            const double user = env_set("QE_WIN_PIN_CAP_GB") ? std::max(0.0, env_double("QE_WIN_PIN_CAP_GB", 0.0)) * 1e9 : -1;
            in.pin_cap = user >= 0 ? user : 0.85 * bmin / std::max(1, in.cards);
            printf("[win] WDDM: host memory the cards may map: %.1f GB per card (%s; non-local budget %.1f GB, %d cards)\n",
                   in.pin_cap / 1e9, user >= 0 ? "QE_WIN_PIN_CAP_GB" : "85 % of the budget / cards", bmin / 1e9, in.cards);
        }
#endif
        double waited = 0;
        static std::vector<int> hb_devs;  // (busy(): a previous server alive on our cards, review N-L2)
        hb_devs = devs_;
        const hb::Out o = hb::plan_wait(in, [] { return (double)qe_hostmem::available(true); }, env_double("QE_RAM_WAIT_S", 20.0), &waited,
                                        [] { return qe_gpu_others::big_holder(hb_devs.data(), (int)hb_devs.size()); });
        if (waited > 0)
            printf("host RAM plan: MemAvailable was short at start; waited %.0f s for it (QE_RAM_WAIT_S), now %.1f GB\n", waited,
                   in.avail / 1e9);
        for (auto& w : o.warn) printf("host RAM plan: warning: %s\n", w.c_str());
        printf("%s\n", hb::line(in, o).c_str());
        fflush(stdout);
        host_json_ = hb::json(in, o);
        // the env expressions of 1.3.3 while the plan keeps the default or the set value (bit-identical budgets)
        const double ka = in.arch_user >= 0 ? in.arch_user : in.arch_def, kp = in.pref_user >= 0 ? in.pref_user : in.pref_def;
        archive_budget_ = o.archive == ka ? (size_t)((env_double("QE_KV_ARCHIVE_GB", 32.0)) * (1ull << 30)) : (size_t)o.archive;
        prefix_budget_ = o.prefix == kp ? (size_t)((env_double("QE_PREFIX_GB", 8.0)) * (1ull << 30)) : (size_t)o.prefix;
    }
    if (env_set("QE_ARCHIVE_MIN")) archive_min_ = env_int("QE_ARCHIVE_MIN", archive_min_);
    arch_subs_ = std::max(1, std::min<int>(kMaxSubs, env_int("QE_ARCH_SUBS", arch_subs_)));
    if (env_set("QE_SHARE_PREFIX")) share_prefix_ = env_int("QE_SHARE_PREFIX", share_prefix_) != 0;
    pool_log_ = env_int("QE_POOL_LOG", 0);
    disk_init();
    if (env_int("QE_ARCHIVE_PINNED", 1))
        hpool_.start(archive_budget_ + prefix_budget_,
                     (size_t)((env_double("QE_ARCHIVE_SLAB_GB", 4.0)) * (1ull << 30)));
    alloc_thread_ = std::thread([this, sizes] {
        // errors (e.g. the process exiting while pinning) just end the background allocation
        struct Done { std::atomic<bool>& f; ~Done() { f = true; } } done{snap_done_};  // (archive_wait: every way out)
        size_t tot = 0;
        for (size_t sz : sizes) tot += sz;
        for (int i = 0; i < max_snaps_ && !stop_alloc_; i++) {
            // past the base: only as the store fills (8 ahead of the entries in use; a workload that never needs them
            // pins none, and none is pinned next to the first replies: c=1 -15 % for seconds after start with 64 at
            // once) and only with host room (review M1)
            snap_busy_ = false;  // (a held calibration does not wait for this)
            {  // entries the engine thread made itself (no pre-pinned buffer left under load) count too (review L2)
                std::lock_guard<std::mutex> lk(snap_mu_);
                if (snap_n_.load() + (int)free_bufs_.size() > i) continue;
            }
            // (at start-up the whole store, then 8 ahead of the entries in use: [q27-snap-size]; inline pins on the engine
            // thread under load cost ~35 ms each, 128 of them a few seconds of the first minute)
            // (eager: entries below snap_eager_n_ while archive_wait runs, with a 2-slab cushion for the archive pinner)
            const bool eager = snap_eager_ && i < snap_eager_n_;
            if (i >= kSnapBase && !eager) snap_done_ = true;  // (archive_wait: nothing more to wait for)
            while (i >= kSnapBase && i - snap_n_.load() >= 8 && !stop_alloc_ && !(snap_eager_ && i < snap_eager_n_)) usleep(50000);
            while (i >= kSnapBase && qe_memp::holding() && !stop_alloc_) usleep(200000);  // (host memory pressure: no growth)
            if (stop_alloc_) break;
            if (i >= kSnapBase && snap_eager_ && i < snap_eager_n_ && qe_hostmem::headroom(true) < 2 * tot + ((size_t)8 << 30)) {
                snap_eager_n_ = i;  // (short at start-up: the rest as the store fills, review try 5 L1; not the end of pinning)
                i--;
                continue;
            }
            if (i >= kSnapBase && qe_hostmem::headroom(true) < 2 * tot) break;
            for (;;) {  // (decode calibration, as HostPool: announce, then check)
                snap_busy_ = true;
                if (!snap_pause_ || stop_alloc_) break;
                snap_busy_ = false;
                usleep(20000);
            }
            std::vector<void*> b;
            {
                // [q27-reg] the pinning under the driver gate (drv_gate.h, issue #32), only in an idle gap of the engine
                // (20 ms without a job); under sustained decode the store grows on the engine thread between jobs
                // (snap_save); a decode calibration (snap_pause_) ends the wait, the entry is pinned after it
                qe_drv::Reg g(&snap_pause_, 20, INT_MAX);
                // (a pause, a pressure hold or a short host seen only now: not this time, reviews L1 / M1)
                // (the cached MemAvailable: no /proc read while the gate is held)
                if (!g.ok() || snap_pause_ || stop_alloc_ || (i >= kSnapBase && (qe_memp::holding() || qe_hostmem::headroom() < 2 * tot))) {
                    snap_busy_ = false;
                    i--;  // (the same entry again)
                    continue;
                }
                {  // the engine thread may have made the entry itself during the wait (review L2, follow-up L-c)
                    std::lock_guard<std::mutex> lk(snap_mu_);
                    if (snap_n_.load() + (int)free_bufs_.size() > i) {
                        snap_busy_ = false;
                        continue;
                    }
                }
                for (size_t sz : sizes) {
                    void* p;
                    if (cudaHostAlloc(&p, sz, cudaHostAllocPortable) != cudaSuccess) {
                        cudaGetLastError();
                        for (void* q : b) cudaFreeHost(q);
                        snap_busy_ = false;
                        return;
                    }
                    b.push_back(p);
                }
            }
            std::lock_guard<std::mutex> lk(snap_mu_);
            free_bufs_.push_back(std::move(b));
        }
        snap_busy_ = false;
    });
    {   // a little VRAM kept for graphs (Worker::reserve_graphs); taken from what stays free after the load, the pool keeps its size
        const size_t mb = (size_t)std::max(0, env_int("QE_GRAPH_RESERVE_MB", 128));
        if (mb) pool_->run([&](int r) { workers_[r]->reserve_graphs(mb << 20); });
    }
    g_qe_loaded = true;  // (Worker::dalloc: an out-of-memory after this is not a load-time stop)
}

Engine::~Engine() {
    if (disk_thread_.joinable()) {  // pending writes are finished first
        {
            std::lock_guard<std::mutex> l(disk_mu_);
            disk_stop_ = true;
        }
        disk_cv_.notify_all();
        disk_thread_.join();
    }
    stop_alloc_ = true;
    snap_pause_ = true;  // (also the snapshot pinner's driver-gate cancel)
    if (alloc_thread_.joinable()) alloc_thread_.join();
    snap_host_wait();  // [q27-snapasync] (no copy into a buffer freed below)
    for (auto& b : free_bufs_)
        for (void* p : b) cudaFreeHost(p);
    pool_.reset();
    workers_.clear();
    for (auto& s : snaps_)
        for (void* p : s.bufs) cudaFreeHost(p);
    if (embed_) cudaFreeHost(embed_);
    if (comm_.p2p) comm_free_p2p(comm_, devs_.data());
    for (void* p : {(void*)comm_.data, (void*)comm_.flags, (void*)comm_.ll})
        if (p) cudaFreeHost(p);
    if (batch_host_) cudaFreeHost(batch_host_);
    if (img_table_) cudaFreeHost(img_table_);
    if (emit_host_) cudaFreeHost(emit_host_);
    dfl_free_host();  // (after the workers: their graphs read the mapped codebooks)
}

// Main slot: as much context as fits up to main_cap (the model maximum by default); the rest
// of the free memory becomes subagent slots. QE_SLOTS="262144,65536,..." overrides.
// KV pool: every GPU allocates the same number of tokens once; sequence slots (logical, up to
// kMaxBatch decoding together) get regions of it on demand (ensure_cap), so one long
// conversation can use most of the memory and many short ones share it.
// default sequence slots: 16 (user 11-19: the 32-slot pool cost two long conversations on 2 cards; park beyond the seats
// serves many agents); QE_MAX_SEQS=32 is the opt-in for many agents with short context
static int default_slots(size_t) { return 16; }

void Engine::plan_slots(int main_cap) {
    int nslots = env_int("QE_MAX_SEQS", default_slots(workers_.size()));
    size_t cap_tokens = env_ll("QE_POOL_TOKENS", SIZE_MAX);
    if (const char* e = env_str("QE_SLOTS")) {  // legacy: "a,b,c" = 3 slots sharing a+b+c tokens
        std::stringstream ss(e);
        size_t sum = 0;
        nslots = 0;
        for (std::string x; std::getline(ss, x, ',');) sum += std::stoll(x), nslots++;
        cap_tokens = sum;
    }
    CHECK(nslots >= 1 && nslots <= kMaxSegs, "slots %d (max %d)", nslots, kMaxSegs);
    // the slots' recurrent state (~110 / 164 MB per slot and card on 3 / 2 cards) before the pool: on a small card the
    // count is lowered to what leaves a 32K-token pool and a 0.5 GB reserve (a smaller card starts with fewer
    // concurrent conversations instead of stopping); measured on the first slot
    // [q27-snapasync] the staged conv rings of the snapshot copy (n_lin x 16 x channels bf16 per card): before the slot
    // measurement (review L5), only when the copy runs asynchronously
    if (env_int("QE_SNAP_ASYNC", 1) != 0) pool_->run([&](int r) { workers_[r]->snap_init(); });
    std::vector<size_t> c0(workers_.size()), f0(workers_.size());
    for (size_t r = 0; r < workers_.size(); r++) c0[r] = workers_[r]->cache_bytes, f0[r] = workers_[r]->free_bytes();
    // [dyn-slots-r5] lazy slot state: slots 1..n-1 cost nothing at load (no slot-count fit); their state comes from the pool's
    // top on first use. Needs the VMM pool (QE_VRAM_ADAPT); QE_SLOT_LAZY=0 / QE_DYN_SLOTS=0 (or FLASH_DYN_SLOTS=0): 2.0
    // [dyn-slots-r45fix] (review H1) slot 0 is a lazy range too, mapped now: give_back may return it when it is empty and not
    // selected (a conversation in another slot then reaches the one-slot context)
    lazy_slots_ = lazy_slots_want(nslots);
    pool_->run([&](int r) {
        workers_[r]->add_slot(lazy_slots_);
        if (lazy_slots_) CHECK(workers_[r]->slot_map(0), "slot 0's state: out of memory");  // (as 2.0's allocation at load)
    });
    seqs_.push_back(Seq{});
    size_t slot_each = 0;
    int fit_n = nslots;
    {
        for (size_t r = 0; r < workers_.size(); r++) {
            // (the device's cost: the free memory a slot takes, allocation rounding of its small buffers included)
            const size_t fr = workers_[r]->free_bytes();
            const size_t per = std::max<size_t>({1, workers_[r]->cache_bytes - c0[r], f0[r] > fr ? f0[r] - fr : 0});
            // (the 4-bit cache: the slot count the fp8 cache would get, so its smaller rows become context, not slots)
            const size_t keep = (size_t)0.5e9 + (size_t)(32768 + 4096) *
                                (workers_[r]->kv4() ? std::max(workers_[r]->fp8_token_bytes(),
                                                               workers_[r]->slot_token_bytes() + workers_[r]->kv4_stage_bytes_per_key())
                                                    : workers_[r]->slot_token_bytes());
            fit_n = std::min<long long>(fit_n, 1 + (long long)((fr > keep ? fr - keep : 0) / per));
            slot_each = std::max(slot_each, per);
            if (env_int("QE_SLOT_FIT_LOG", 0))
                printf("slot fit GPU%d: %.2f GB free after one slot, %.2f GB kept (reserve + 32K pool at %zu B/token), %.0f MB per slot -> %d\n",
                       workers_[r]->device, fr / 1e9, keep / 1e9, workers_[r]->slot_token_bytes(), per / 1048576.0, fit_n);
        }
        if (fit_n < nslots && vram_adapt_ && !lazy_slots_) {
            printf("sequence slots: %d -> %d to fit the cards' memory (%.0f MB of state per slot and card; QE_MAX_SEQS sets it)\n",
                   nslots, std::max(1, fit_n), slot_each / 1048576.0);
            nslots = std::max(1, fit_n);
        }
    }
    for (int i = 1; i < nslots; i++) {
        pool_->run([&](int r) { workers_[r]->add_slot(lazy_slots_); });
        seqs_.push_back(Seq{});
    }
    if (lazy_slots_) {  // (a card without a reserve allocated them: every slot backed now, as 2.0)
        bool all = true;
        for (auto& w : workers_) all = all && w->slot_lazy_bytes() > 0;
        if (!all) {
            // [dyn-slots-r45fix] (review L8a) as 2.0's fit: the slots that fit (fit_n) and map; the first refusal ends the count
            int n = 1;
            for (int i = 1; i < std::min(nslots, std::max(1, fit_n)); i++, n++) {
                std::vector<char> ok(workers_.size(), 0);
                pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(i); });
                if (std::find(ok.begin(), ok.end(), 0) != ok.end()) {
                    pool_->run([&](int r) { workers_[r]->slot_unmap(i); });
                    break;
                }
            }
            if (n < nslots) {
                printf("sequence slots: %d -> %d to fit the cards' memory (a card has no VMM reserve for the slot state; QE_MAX_SEQS "
                       "sets it)\n", nslots, n);
                nslots = n;
                seqs_.resize(nslots);
            }
            lazy_slots_ = false;
        } else
            printf("dynamic slots: %d slots, slot 0's state allocated, the others (%.0f MB per card each) backed from the KV pool's "
                   "top on first use (QE_SLOT_LAZY=0: all at load)\n", nslots, workers_[0]->slot_lazy_bytes() / 1048576.0);
    }
    // VRAM left outside the KV pool, per card in worker order: "1.5" for every card or a list
    // "1.5,3,1.5" (more room on the card driving the desktop); a short list repeats its last value
    std::vector<size_t> reserve(workers_.size(), (size_t)1.5e9);
    if (const char* e = env_str("QE_RESERVE_GB")) {
        std::stringstream ss(e);
        size_t r = 0;
        double last = 1.5;
        for (std::string x; std::getline(ss, x, ',') && r < reserve.size();) reserve[r++] = (size_t)((last = atof(x.c_str())) * 1e9);
        for (; r < reserve.size(); r++) reserve[r] = (size_t)(last * 1e9);
    }
    // pool tokens every card fits with its free memory past the reserve: the cards hold the same
    // token offsets, so the smallest (free_r - reserve_r) / bytes per token_r
    auto pool_fit = [&]() {
        size_t fit = SIZE_MAX;
        for (size_t r = 0; r < workers_.size(); r++) {
            const size_t fr = workers_[r]->free_bytes(), res = reserve[r];
            fit = std::min(fit, (fr > res ? fr - res : 0) / workers_[r]->slot_token_bytes());
        }
        return fit;
    };
    size_t fit_fresh = 0, fit_used = 0;
    if (kvs_auto_) {
        // shares from the free memory after the weights: with x = GPU0's share of kv1 and y =
        // GPU2's of kv2 the cards hold 1 + x, 2 - x - y, 1 + y heads per token; every card's pool
        // fills when f_r / (heads_r) are equal: per = (f0 + f1 + f2) / 4 head-tokens; x = f0 / per - 1
        std::vector<double> f(workers_.size());
        for (size_t r = 0; r < workers_.size(); r++) {  // (without the released load scratch: the shares master picks)
            const size_t fr = workers_[r]->free_bytes() - std::min(workers_[r]->free_bytes(), scratch_freed_[r]), res = reserve[r];
            f[r] = fr > res ? (double)(fr - res) : 0.0;
        }
        const double per = (f[0] + f[1] + f[2]) / 4;
        const double x = std::min(0.55, std::max(0.25, f[0] / per - 1)), y = std::min(0.55, std::max(0.25, f[2] / per - 1));
        // the shares move in steps of 32 / period: of the neighbours of the exact shares (within the
        // same [0.25, 0.55] bounds) take the pair whose pool is the largest (the cards' bytes per token)
        const int alo = kvs_.to_a(0.55), ahi = kvs_.to_a(0.25);
        auto try_split = [&](int a, int b) {
            kvs_.a01 = a;
            kvs_.a12 = b;
            kv_split_maps(plan_, kvs_);
            pool_->run([&](int r) { workers_[r]->set_plan(plan_[r]); });
            size_t fit = SIZE_MAX;  // (pool_fit without the released load scratch, as above)
            for (size_t r = 0; r < workers_.size(); r++) {
                const size_t fr = workers_[r]->free_bytes() - std::min(workers_[r]->free_bytes(), scratch_freed_[r]), res = reserve[r];
                fit = std::min(fit, (fr > res ? fr - res : 0) / workers_[r]->slot_token_bytes());
            }
            return fit;
        };
        int best_a = kvs_.to_a(x), best_b = kvs_.to_a(y);
        const int a0 = best_a, b0 = best_b;
        for (int da = -64; da <= 64; da += 32)
            for (int db = -64; db <= 64; db += 32) {
                const int a = a0 + da, b = b0 + db;
                if (a < alo || a > ahi || b < alo || b > ahi) continue;
                const size_t t = try_split(a, b);
                if (t > fit_fresh) fit_fresh = t, best_a = a, best_b = b;
            }
        kvs_.a01 = best_a;
        kvs_.a12 = best_b;
        fit_used = fit_fresh;
        // reproducible across restarts: the free memory moves with the desktop on GPU1, so the
        // shares chosen once are kept (QE_KV_SPLIT_FILE, default $QE_DISK_CACHE or
        // ~/.cache/qengine: kv_split_<model>_<gpus>.txt) while their pool stays within 1 % of the
        // fresh choice's; a larger loss (other reserves, other weights, other cards) picks and stores anew
        const char* home = env_str("HOME");
        std::string dir = env_str("QE_DISK_CACHE") && *env_str("QE_DISK_CACHE") ? env_str("QE_DISK_CACHE")
                          : home ? std::string(home) + "/.cache/qengine" : std::string();
        std::string file = env_str("QE_KV_SPLIT_FILE") ? env_str("QE_KV_SPLIT_FILE") : "";
        if (file.empty() && !dir.empty()) {
            std::string base = model_dir_;
            while (!base.empty() && base.back() == '/') base.pop_back();
            base = base.substr(base.find_last_of('/') + 1);
            file = dir + "/kv_split_" + base + "_g" + std::to_string(workers_.size()) + ".txt";
        }
        bool stored = false;
        if (!file.empty()) {
            int p = 0, a = 0, b = 0;
            if (FILE* fh = fopen(file.c_str(), "r")) {
                if (fscanf(fh, "%d %d %d", &p, &a, &b) == 3 && p == kvs_.period && a % 32 == 0 && b % 32 == 0 &&
                    a >= alo && b >= alo && a <= ahi && b <= ahi) {
                    const size_t t = try_split(a, b);
                    if ((double)t >= 0.99 * (double)fit_fresh) stored = true, best_a = a, best_b = b, fit_used = t;
                }
                fclose(fh);
            }
            kvs_.a01 = best_a;
            kvs_.a12 = best_b;
            if (!stored) {
                if (!dir.empty()) mkdir(dir.c_str(), 0755);
                if (FILE* fh = fopen(file.c_str(), "w")) {
                    fprintf(fh, "%d %d %d\n", kvs_.period, kvs_.a01, kvs_.a12);
                    fclose(fh);
                }
            }
        }
        kv_split_maps(plan_, kvs_);
        pool_->run([&](int r) { workers_[r]->set_plan(plan_[r]); });
        printf("KV split: GPU0 holds %.3f of kv1, GPU2 %.3f of kv2 (free past the reserve %.2f / %.2f / %.2f GB, "
               "pool %zu tokens, fresh choice %zu)%s\n",
               1.0 - (double)kvs_.a01 / kvs_.period, 1.0 - (double)kvs_.a12 / kvs_.period, f[0] / 1e9, f[1] / 1e9, f[2] / 1e9,
               fit_used, fit_fresh, stored ? " [shares kept from the previous run]" : "");
    }
    // every card holds the same token offsets; its bytes per token follow its share of the kv
    // heads (kv-pos-split), so the pool is the smallest (free / bytes per token)
    // lookup drafts on the GPU (QE_LOOKUP=1): the current sequence's history on every card (1 MB), before the pool
    lk_on_ = has_mtp() && (env_int("QE_LOOKUP", 1));  // QE_LOOKUP=0: off
    // a small card: the default reserve (1.5 GB per card outside the pool) is lowered, down to 0.5 GB, until the pool
    // holds a 32K context (the runtime buffers then grow into less room; VRAM pressure: vram_tick). QE_RESERVE_GB set or
    // QE_VRAM_ADAPT=0: kept as given. Before the YaRN reach, which sizes with the reserve too (review L6)
    for (auto& w : workers_) slack_ = std::max(slack_, w->region_slack());
    // 4-bit cache (QE_KV_BITS=4): the prefill's fp8 staging takes ~sb bytes per key of the context one conversation
    // reaches, beside the pool's tb per token: per card P tb + C sb <= F with C = min(want, P - slack - 2048). kv4_fit(want)
    // = that C (the served context with the staging counted); every context decision below uses it (review M2)
    const bool kv4 = workers_[0]->kv4();
    auto kv4_fit = [&](size_t want) {
        size_t c = want;
        for (size_t r = 0; r < workers_.size(); r++) {
            const size_t fr = workers_[r]->free_bytes(), res = reserve[r];
            const double F = fr > res ? (double)(fr - res) : 0.0, tb = (double)workers_[r]->slot_token_bytes(),
                         sb = (double)workers_[r]->kv4_stage_bytes_per_key() + 1.0;
            if ((double)want * sb + (double)(want + slack_ + 2048) * tb <= F) continue;
            const double pt = (F + (double)(slack_ + 2048) * sb) / (tb + sb);  // P with C = P - slack - 2048
            c = std::min(c, pt > (double)(slack_ + 4096) ? (size_t)(pt - slack_ - 2048) : (size_t)2048);
        }
        return c;
    };
    auto small_pool = [&]() { return kv4 ? kv4_fit(32768) < 32768 : pool_fit() < 32768 + slack_; };
    if (vram_adapt_ && !env_set("QE_RESERVE_GB") && small_pool()) {
        for (double gb : {1.0, 0.5}) {
            for (auto& r : reserve) r = std::min(r, (size_t)(gb * 1e9));
            if (!small_pool()) break;
        }
        printf("KV pool: the cards' memory past the 1.5 GB reserve held fewer than 32K tokens: reserve lowered to %.1f GB per card "
               "(QE_RESERVE_GB sets it)\n", reserve[0] / 1e9);
    }
    if (cfg_.max_pos > cfg_.native_ctx) {
        // a context above the native one (YaRN): what one conversation can reach in the pool, with the buffers sized
        // by the context (K-scale scratch, lookup histories) counted per position. A smaller reach lowers the context
        // and, when the factor was derived from it, the factor (static YaRN rescales every position: no larger than
        // needed); then the buffers are sized for the reach
        // (the bytes per position follow the LSA mode of the context: a smaller reach can switch D-LSA to block, which
        // needs more per position, so the reach is checked again for the lowered context)
        auto reach_of = [&](int ctx) {
            size_t reach = SIZE_MAX, slack = 0;
            for (size_t r = 0; r < workers_.size(); r++) {
                const size_t fx = reserve[r] + workers_[r]->ctx_fixed_bytes(ctx), fr = workers_[r]->free_bytes();
                const size_t per = workers_[r]->slot_token_bytes() + workers_[r]->ctx_bytes_per_pos(ctx) +
                                   (lk_on_ ? 4 * (nslots + 1) : 0);
                reach = std::min(reach, (fr > fx ? fr - fx : 0) / per);
                slack = std::max(slack, workers_[r]->region_slack());
            }
            reach = std::min(reach, cap_tokens);
            // (4-bit cache: kv4_fit keeps 2048 tokens past the slack, re-review N3)
            const size_t mg = slack + (kv4 ? 2048 : 0);
            return reach > mg + 1024 ? (reach - mg) / 1024 * 1024 : 0;
        };
        size_t reach = reach_of(cfg_.max_pos);
        if (reach < (size_t)cfg_.max_pos && reach > (size_t)cfg_.native_ctx) reach = std::min(reach, reach_of((int)reach));
        if (reach < (size_t)cfg_.max_pos) {
            const int ctx = std::max(cfg_.native_ctx, (int)reach);
            const double f = ctx > cfg_.native_ctx ? (double)ctx / cfg_.native_ctx : 0;
            printf("qengine: context %d does not fit the KV pool (one conversation reaches %zu tokens): context %d%s",
                   cfg_.max_pos, reach, ctx, yarn_auto_ ? "" : "\n");
            if (yarn_auto_) printf(", YaRN factor %.3f -> %.3f\n", cfg_.yarn, f);
            cfg_.max_pos = ctx;
            main_cap = std::min(main_cap, ctx);
            if (yarn_auto_ && f != cfg_.yarn) {
                cfg_.yarn = f;
                pool_->run([&](int r) { workers_[r]->set_rope(); });
            }
        }
        if (cfg_.max_pos > cfg_.native_ctx) pool_->run([&](int r) { workers_[r]->size_ctx(cfg_.max_pos); });
        else workers_[0]->lsa_unsized(reach);  // (LSA's buffers never sized: off, said once)
    }
    if (lk_on_) {
        const int mmin = env_int("QE_LK_MIN", 24);  // shorter matches: MTP drafts as well (k up to 7)
        const int lmax = env_set("QE_LK_LMAX") ? std::max(1, std::min(kMaxLookupK, env_int("QE_LK_LMAX", kMaxLookupK))) : kMaxLookupK;
        pool_->run([&](int r) { workers_[r]->lk_init(cfg_.max_pos + 64, mmin, lmax); });
        lkb_on_ = workers_[0]->lkb_on();
        lkb_rows_ = env_int("QE_LKB_ROWS", lkb_rows_);  // rows a batched step may grow to
        lkb_hold_ = env_int("QE_LKB_HOLD", lkb_hold_);  // steps without a find before MTP again
        lkb_min_ = env_int("QE_LKB_MIN", lkb_min_);     // fewest lookup drafts worth a step
        lkb_len_.assign(nslots, -1);
        lkb_miss_.assign(nslots, 0);
        lkb_dirty_.assign(nslots, 0);
        lkb_mode_.assign(nslots, 0);
        lkb_ema_.assign(nslots, 6.f);
        lkb_cool_.assign(nslots, 0);
    }
    if (dfl_on_ && dfl_req_ > 0) {  // auto (review M5): the drafter only if the requested context still fits after every term
        const size_t f = std::min(pool_fit(), cap_tokens) / 1024 * 1024;
        int ctx = (int)std::min<size_t>(std::min<size_t>(main_cap, cfg_.max_pos), f > slack_ ? f - slack_ : 0);
        if (kv4) {  // with the staging and the pool cap as the staging sizes them (re-review N3)
            ctx = (int)std::min<size_t>((size_t)ctx, kv4_fit((size_t)ctx));
            ctx = (int)std::min<size_t>((size_t)ctx, cap_tokens > slack_ + 2048 ? cap_tokens - slack_ - 2048 : 2048);
        }
        if (ctx < dfl_req_) {
            pool_->run([&](int r) { workers_[r]->dfl_unload(); });
            dfl_free_host();
            dfl_on_ = false;
            printf("DFlash2 drafter unloaded (QE_DRAFTER=auto): with it the context would be %d tokens, below the requested %d: "
                   "MTP drafts (QE_DRAFTER=dflash2 keeps it)\n", ctx, dfl_req_);
            fflush(stdout);
        }
    }
    // 4-bit cache (QE_KV_BITS=4): the prefill's fp8 staging of the keys is sized to the context one conversation can
    // reach: per card the pool P and the staging C keys share what is free, P tb + C sb <= F, C = min(want, P - slack)
    int kv4_cap = 0;
    if (kv4) {
        // (QE_POOL_TOKENS / QE_SLOTS cap the pool: no staging past what it can hold, review L8)
        const size_t want = std::min<size_t>((size_t)std::min<int>(main_cap, cfg_.max_pos),
                                             cap_tokens > slack_ + 2048 ? cap_tokens - slack_ - 2048 : 2048);
        const size_t c = kv4_fit(want);
        kv4_cap = (int)((c + 1023) / 1024 * 1024 + 1024);  // (a prefill chunk never reaches past the served context)
        pool_->run([&](int r) { workers_[r]->kv4_stage_alloc(kv4_cap); });
        printf("KV cache 4 bits: prefill staging for %d keys (%.0f MB per card)\n", kv4_cap,
               (double)workers_[0]->kv4_stage_bytes_per_key() * kv4_cap / 1048576.0);
    }
    const size_t fit = pool_fit();
    reserve_min_ = *std::min_element(reserve.begin(), reserve.end());
    pool_tokens_ = std::min(fit, cap_tokens) / 1024 * 1024;
    // If the model can load, the user may run it (user decision 2026-11-05): a small pool is a warning. The stop is only
    // where nothing can run: the workers' run-ahead slack plus one prefill chunk
    {
        size_t fmin = SIZE_MAX;
        for (auto& w : workers_) fmin = std::min(fmin, w->free_bytes());
        const size_t hard = slack_ + kChunk;
        if (pool_tokens_ < hard) {  // a clear stop, no abort
            fprintf(stderr, "qengine: not enough GPU memory for a KV cache: %.2f GB free on the smallest card after the weights and %d "
                    "sequence slots, %.1f GB of it kept as reserve; the pool would hold %zu tokens (at least %zu needed). Use fewer slots "
                    "(QE_MAX_SEQS, about %.0f MB of state each per card), more cards, or cards with more memory\n", fmin / 1e9, nslots,
                    reserve[0] / 1e9, pool_tokens_, hard, slot_each / 1048576.0);
            fflush(stderr);
            fflush(stdout);
            _exit(3);
        }
        if (pool_tokens_ < 8192 + slack_)
            fprintf(stderr, "qengine: WARNING: little GPU memory for a KV cache: the context is about %zu tokens (%.2f GB free on the "
                    "smallest card, %d sequence slots); fewer slots (QE_MAX_SEQS) or more cards leave room for more\n",
                    pool_tokens_ - slack_, fmin / 1e9, nslots);
    }
    max_ctx_ = (int)std::min<size_t>(std::min<size_t>(main_cap, cfg_.max_pos), pool_tokens_ - slack_);
    if (kv4_cap > 0) max_ctx_ = std::min(max_ctx_, kv4_cap - 1024);
    if (dfl_on_ && dfl_req_ > 0 && max_ctx_ < dfl_req_)  // auto's estimate missed (review M5): say so, with the way back
        printf("qengine: WARNING: with the DFlash2 drafter the context is %d tokens, below the requested %d: QE_DRAFTER=mtp "
               "serves the requested context\n", max_ctx_, dfl_req_);
    pool_->run([&](int r) { workers_[r]->alloc_pool(pool_tokens_); });
    pool_tokens0_ = pool_tokens_;
    if (lazy_slots_) {  // [dyn-slots-r5] the budget: the pool as mapped now (with one slot backed)
        pool_start_tokens_ = pool_tokens_;
        pool_start_end_.assign(workers_.size(), 0);
        bool vmm = true;
        for (size_t r = 0; r < workers_.size(); r++) {
            pool_start_end_[r] = workers_[r]->pool_vr_.mapped_bytes();
            vmm = vmm && workers_[r]->pool_vmm();
        }
        if (!vmm) {
            // [dyn-slots-r45fix] (review L8b) no grow can shrink a plain pool: lazy off; the slots that still map while every card
            // keeps its reserve are backed now, the count is cut there (the server sees the real count, as 2.0's fit)
            lazy_slots_ = false;
            int n = 1;
            for (; n < nslots; n++) {
                bool room = true;
                for (size_t r = 0; r < workers_.size(); r++)
                    room = room && workers_[r]->free_bytes() >= workers_[r]->slot_lazy_bytes() + reserve[r];
                std::vector<char> ok(workers_.size(), 0);
                if (room) pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(n); });
                if (!room || std::find(ok.begin(), ok.end(), 0) != ok.end()) {
                    pool_->run([&](int r) { workers_[r]->slot_unmap(n); });
                    break;
                }
            }
            printf("dynamic slots off: the KV pool is one plain allocation (no VMM chunks to give back): %d of %d sequence slots backed "
                   "from the memory left\n", n, nslots);
            if (n < nslots) seqs_.resize(nslots = n);
        } else
            printf("dynamic slots: KV pool %zu tokens with 1 slot backed, %zu with all %d\n", pool_tokens_, ceiling_for(nslots), nslots);
    }
    if (vram_adapt_) {
        // out of memory on a worker thread (a GEMM workspace, a buffer, a graph) while the engine thread waits for the step:
        // the cached graphs of that card first, then the KV pool's chunks past every region (VRAM taken by others)
        g_pool_emergency = [this](Worker* w, size_t need) {
            for (size_t r = 0; r < workers_.size(); r++)
                if (workers_[r].get() == w) return emergency_release((int)r, need) > 0;
            return false;
        };
        pool_->run([&](int r) {
            gemm_set_oom_hook([](void* c) -> int {
                Worker* w = static_cast<Worker*>(c);
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(w->stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) { (void)cudaGetLastError(); return -1; }
                if (w->drop_graphs_count() > 0) return 1;
                return g_pool_emergency && g_pool_emergency(w, (size_t)256 << 20) ? 1 : 0;  // (0: nothing freed, stop retrying)
            }, workers_[r].get());
        });
    }
    use_slot(0);
    // the first conversation lands in slot 0: a region now keeps the warm-up graphs valid
    CHECK(ensure_cap(0, std::min<int>(65536, max_ctx_)), "KV pool");
    printf("KV pool: %zu tokens shared by %d sequence slots (max context %d)%s\n", pool_tokens_, nslots, max_ctx_,
           kvs_.on() ? " (kv heads split by position)" : "");
    if (kvs_.on())
        for (auto& w : workers_)
            printf("GPU%d: %zu B per pool token, regions take +%zu tokens\n", w->device, w->slot_token_bytes(),
                   w->region_slack());
}

int Engine::round_cap(int need) const {  // headroom so that a growing conversation moves rarely
    static const size_t head = env_ll("QE_POOL_HEADROOM", 4096);  // 16384 left 32 regions larger than a 2-GPU pool
    static const double frac = env_double("QE_POOL_GROW_FRAC", 0.25);
    const size_t want = ((size_t)need + head + (size_t)(need * frac) + 255) / 256 * 256;
    return (int)std::max<size_t>(need, std::min<size_t>(want, max_ctx_));
}

// The least a region grows to when the pool is tight: need plus a floor of headroom (QE_POOL_MIN_HEAD,
// default 2048, or need / 16 for long contexts). Growing by exactly need re-places the region on
// the next step again: every place() rewrites all its rows (the layout depends on the capacity, in
// chunks no longer than the growth) and drops its CUDA graphs (an agent session fell from 150 to 10 tok/s at 75K).
int Engine::min_cap(int need) const {
    static const size_t head = env_ll("QE_POOL_MIN_HEAD", 2048);
    const size_t want = ((size_t)need + std::max<size_t>(head, (size_t)need / 16) + 255) / 256 * 256;
    return (int)std::max<size_t>(need, std::min<size_t>(want, max_ctx_));
}

size_t Engine::free_after(int s) const {
    const Seq& q = seqs_[s];
    size_t nxt = pool_tokens_;
    for (size_t j = 0; j < seqs_.size(); j++)
        if ((int)j != s && seqs_[j].max_t > 0 && seqs_[j].off >= q.off) nxt = std::min(nxt, seqs_[j].off);
    for (auto& p : pres_)
        if (p.off >= q.off) nxt = std::min(nxt, p.off);
    return nxt - (q.off + units_of(q));
}

// occupied [begin, end) intervals of the pool: conversation regions and prefix regions
void Engine::used_intervals(std::vector<std::pair<size_t, size_t>>& out) const {
    out.clear();
    for (auto& x : seqs_)
        if (x.max_t > 0) out.push_back({x.off, x.off + units_of(x)});
    for (auto& p : pres_) out.push_back({p.off, p.off + units(p.n)});
    std::sort(out.begin(), out.end());
}

// KV rows of slot s that hold data: [0, pos), or for the prompt being prefilled also the rows
// written so far ([0, i) of its prefill state; pos and seq are only set when it finishes).
int Engine::held_rows(int s) const {
    const PrefillState* p = pf_of(s);
    return p ? std::max(seqs_[s].pos, p->i) : seqs_[s].pos;
}

// Moves / resizes slot s's region to (off, cap) keeping its rows, on every GPU.
void Engine::place(int s, size_t off, int cap) {
    Seq& q = seqs_[s];
    static const bool log = env_int("QE_POOL_LOG", 0);
    if (log)
        printf("pool: slot %d [%zu +%d) -> [%zu +%d), %d rows%s\n", s, q.off, q.max_t, off, cap, held_rows(s),
               q.active ? " (active)" : ""), fflush(stdout);
    // the region holds the own rows [split, cap): cap is the logical capacity
    const int rows_old = rows_of(q), rows_new = cap > 0 ? cap - q.split : 0;
    CHECK(rows_new >= 0, "place: capacity %d below the shared prefix %d", cap, q.split);
    if (q.max_t > 0 && cap > q.max_t) n_grow_++;
    else if (q.max_t > 0 && q.off != off) n_move_++;
    if (q.max_t > 0 && (q.off != off || q.max_t != cap)) {
        const int rows = std::min(std::min(rows_old, rows_new), std::max(0, held_rows(s) - q.split) + 2 * kMaxSpecK + 4);
        pool_->run([&](int r) { workers_[r]->move_region(q.off, rows_old, off, rows_new, q.split, rows); });
    }
    q.off = off;
    q.max_t = cap;
    pool_->run([&](int r) {
        workers_[r]->set_region(s, off, rows_new);
        workers_[r]->clear_graphs(s);
    });
}

// Regions packed from offset 0, address order kept: every move goes down behind the regions
// already packed, so no region's rows are overwritten before they move.
void Engine::compact() {
    std::vector<int> order;
    for (size_t j = 0; j < seqs_.size(); j++)
        if (seqs_[j].max_t > 0) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return seqs_[a].off < seqs_[b].off; });
    std::vector<std::pair<size_t, size_t>> fixed;  // prefix regions stay where they are
    for (auto& p : pres_) fixed.push_back({p.off, p.off + units(p.n)});
    std::sort(fixed.begin(), fixed.end());
    size_t cur = 0;
    for (int j : order) {
        const size_t rows = units_of(seqs_[j]);
        for (auto& f : fixed)
            if (cur < f.second && cur + rows > f.first) cur = f.second;
        if (seqs_[j].off != cur) place(j, cur, seqs_[j].max_t);
        cur += rows;
    }
}

// First gap that holds `want` tokens without overlapping any region, slot s's own included (its
// rows move there): s is placed in it.
bool Engine::place_in_gap(int s, int want) {
    std::vector<std::pair<size_t, size_t>> used;
    used_intervals(used);
    used.push_back({pool_tokens_, pool_tokens_});
    const size_t rows = units(want - seqs_[s].split);
    size_t cur = 0;
    for (auto& u : used) {
        if (u.first >= cur + rows) {
            place(s, cur, want);
            return true;
        }
        cur = std::max(cur, u.second);
    }
    return false;
}

bool Engine::try_grow(int s, int want) {
    Seq& q = seqs_[s];
    // pool units the region grows by: its own rows cost rows + slack (kv-pos-split), so a region
    // that holds no own rows yet (max_t == split: everything read from the prefix) needs the slack too
    const size_t grow = units(want - q.split) - units_of(q);
    if (q.max_t > 0 && free_after(s) >= grow) {  // room right behind it
        place(s, q.off, want);
        return true;
    }
    if (place_in_gap(s, want)) return true;
    compact();
    if (q.max_t > 0 && free_after(s) >= grow) {
        place(s, q.off, want);
        return true;
    }
    if (place_in_gap(s, want)) return true;
    // s holds rows and the free room is split around regions above it (e.g. a prompt resuming
    // from an idle slot's snapshot low in the pool with an active sequence above it, or that
    // sequence growing below the prompt's region): after compact() the room below s is gone;
    // move the regions above s up to the pool end, the room gathers right behind s
    if (q.max_t <= 0) return false;
    std::vector<std::pair<size_t, size_t>> used;
    used_intervals(used);
    size_t total = grow;
    for (auto& u : used) total += u.second - u.first;
    if (total > pool_tokens_) return false;
    pack_up_above(s);
    if (free_after(s) >= grow) {
        place(s, q.off, want);
        return true;
    }
    return false;
}

// Regions above slot s move up as far as they go (from the top, address order kept: each move
// goes up into room already vacated, so no rows are overwritten before they move); prefix
// regions stay where they are.
void Engine::pack_up_above(int s) {
    const size_t off_s = seqs_[s].off;
    std::vector<int> order;
    for (size_t j = 0; j < seqs_.size(); j++)
        if ((int)j != s && seqs_[j].max_t > 0 && seqs_[j].off > off_s) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return seqs_[a].off > seqs_[b].off; });
    std::vector<std::pair<size_t, size_t>> fixed;
    for (auto& p : pres_) fixed.push_back({p.off, p.off + units(p.n)});
    size_t lim = pool_tokens_;
    for (int j : order) {
        const size_t rows = units_of(seqs_[j]);
        size_t end = lim;
        for (bool moved = true; moved;) {
            moved = false;
            for (auto& f : fixed)
                if (end > f.first && end < f.second + rows) {
                    end = f.first;
                    moved = true;
                }
        }
        if (end >= rows && end - rows > seqs_[j].off) place(j, end - rows, seqs_[j].max_t);
        lim = seqs_[j].off;
    }
}

// Slot s gets room for `need` positions: grows in place, else moves to a free gap (compacting the
// pool first if needed); else inactive conversations give back their unused room, active ones
// their headroom, and the least recently used inactive ones are archived (host memory / disk) and
// dropped from the GPU. Never evicts `protect` slots. false: the pool cannot hold it.
bool Engine::ensure_cap(int s, int need, const std::vector<int>& protect, Room mode) {
    if (need > max_ctx_) return false;
    if (seqs_[s].max_t >= need) return true;
    finish();
    const int want = round_cap(need), floor = min_cap(need);
    if (try_grow(s, want)) return true;
    // inactive slots: trim to their contents
    for (size_t j = 0; j < seqs_.size(); j++) {
        Seq& x = seqs_[j];
        const int keep = x.pos ? std::min(x.max_t, (x.pos + 2 * kMaxSpecK + 4 + 1023) / 1024 * 1024) : 0;
        if ((int)j != s && !x.active && x.max_t > keep) place(j, x.off, keep);
    }
    if (try_grow(s, want) || try_grow(s, floor)) return true;
    // active slots: trim their headroom down to the floor (min_cap: below it they would grow again
    // within a few steps); the prompt being prefilled keeps room for all of it
    auto trim_active = [&](bool tight) {
        for (size_t j = 0; j < seqs_.size(); j++) {
            Seq& x = seqs_[j];
            if ((int)j == s || !x.active || pf_of(j)) continue;
            const int end = x.pos + 2 * kMaxSpecK + 4;
            const int keep = std::min(x.max_t, tight ? (end + 255) / 256 * 256 : min_cap(end));
            if (keep > x.pos && x.max_t > keep) place(j, x.off, keep);
        }
    };
    if (mode != FREE) trim_active(false);
    // shared prefix regions nobody reads go first (cheap: they come back from their host copy;
    // evicting a conversation detaches it, so they are retried after every eviction); then
    // inactive conversations, least recently used first, every conversation alike (user decision
    // 2026-11-12; the evicted context goes to the archive). They go before s grows by
    // less than the floor: a region squeezed to exactly need is re-placed on every step.
    while (true) {
        if (try_grow(s, want) || try_grow(s, floor)) return true;
        if (drop_lru_prefix()) continue;
        if (give_back(s)) continue;  // [dyn-slots-r5] empty slots' state back to the pool first
        if (!evict_one(s, protect)) break;
    }
    // nothing left to evict: the active slots give back their floor too, and s takes the most
    // headroom that fits (halving from the floor down to exactly need). Decode steps pause a
    // conversation instead (room_or_pause): this is for a sequence alone in the pool.
    if (mode != SQUEEZE) return false;
    trim_active(true);
    for (int h = floor - need; h >= 256; h /= 2)
        if (try_grow(s, std::min(max_ctx_, (need + h + 255) / 256 * 256))) return true;
    if (try_grow(s, need)) return true;
    // (rate-limited: a caller that keeps stepping a sequence without room asks again every call)
    static long n_full = 0;
    const long k = ++n_full;
    if (k <= 10 || k % 1000 == 0)
        fprintf(stderr, "KV pool full: %d tokens needed for slot %d (pool %zu)%s\n", need, s, pool_tokens_,
                k == 10 ? " (further messages every 1000th)" : "");
    return false;
}

// Archive and drop the least recently used idle conversation (see ensure_cap); false: none left.
bool Engine::evict_one(int keep_slot, const std::vector<int>& protect) {
    int v = -1;
    for (size_t j = 0; j < seqs_.size(); j++) {
        const Seq& x = seqs_[j];
        if ((int)j == keep_slot || x.active || x.max_t == 0) continue;
        if (std::find(protect.begin(), protect.end(), (int)j) != protect.end()) continue;
        if (v < 0 || x.used < seqs_[v].used) v = j;
    }
    if (v < 0) return false;
    const int keep_cur = cur_;
    use_slot(v);
    archive_slot(v);  // host memory / disk: a later request resumes it from there
    n_evict_++;
    if (workers_[0]->lsa_on() && workers_[0]->lsa_owner() == v) {  // LSA: the index waits for this conversation
        lsa_toks_ = seqs_[v].seq;
        lsa_sk_ = seqs_[v].sk;
        for (auto& w : workers_) w->lsa_detach();
    }
    seqs_[v].pos = 0;
    seqs_[v].seq.clear();
    use_slot(keep_cur);
    detach(v);
    place(v, seqs_[v].off, 0);
    return true;
}

// ---------------------------------------------------------------- preemption (pause / resume)
// Two or more conversations decoding in a pool too small for all of them: instead of squeezing
// regions step by step (a re-place per step) or ending one with its end token, one is paused:
// its KV and delta-net state go to a held archive in host memory, its region is freed and its
// steps return no tokens (the caller's stream stalls). It resumes where it stopped (same rows,
// same state, no prefill) once its region fits again without trimming a running sequence.
bool Engine::room_or_pause(int s, int need) {
    if (ensure_cap(s, need, {}, FLOOR)) return true;
    while (true) {
        // contenders: decoding sequences (prompts being prefilled were admitted with their room)
        int v = -1, others = 0;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& x = seqs_[j];
            if (!x.active || x.paused || x.max_t <= 0 || pf_of(j)) continue;
            if ((int)j != s) others++;
            if (v < 0 || qe_pool::pauses_first(x.admit, seqs_[v].admit)) v = j;  // the most recently admitted, no prio order
        }
        if (others == 0 || v < 0 || !pause_slot(v)) break;  // alone (or not archivable): squeeze
        if (v == s) return false;
        if (ensure_cap(s, need, {}, FLOOR)) return true;
    }
    return ensure_cap(s, need);
}

bool Engine::pause_slot(int v) {
    finish();
    Seq& q = seqs_[v];
    if (q.paused || !q.active || q.pos <= q.split) return false;
    const int keep_cur = cur_;
    use_slot(v);
    archive_slot(v, true);
    KvArchive* arch = nullptr;
    for (auto& a : archives_)
        if (a.ram && a.sk == q.sk && a.n == q.pos && a.split == q.split &&
            std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin()))
            arch = &a;
    if (keep_cur >= 0 && keep_cur != v) use_slot(keep_cur);
    if (!arch) {
        if (pool_log_) printf("pool: slot %d (%d tokens) cannot be paused: no archive room\n", v, q.pos), fflush(stdout);
        return false;
    }
    arch->hold++;
    if (pool_log_)
        printf("pool: slot %d paused at %d tokens (prio %d), region [%zu +%d) freed\n", v, q.pos, q.prio, q.off, q.max_t),
            fflush(stdout);
    // the rows are gone: nothing may copy them (q.seq / q.pos describe the region's contents).
    // The slot's device tokens, drafts and lookup history live outside the pool and stay: it
    // resumes with the same step it would have taken (greedy replies equal an undisturbed run)
    paused_[v] = Paused{arch, q.pos, std::move(q.seq), (long long)(n_release_ + n_room_), ++tick_};  // (MSVC: no narrowing in {})
    q.seq.clear();
    q.pos = 0;
    place(v, q.off, 0);
    q.paused = true;
    q.rb_epoch = -1;
    n_pause_++;
    return true;
}

bool Engine::unpause_slot(int v) {
    Seq& q = seqs_[v];
    auto it = paused_.find(v);
    if (!q.paused || it == paused_.end()) return true;
    Paused& p = it->second;
    p.seen = n_release_ + n_room_;
    const int need = std::min(p.pos + 2 * (kMaxSpecK + 1) + 1, max_ctx_);
    // hysteresis: only when the room left keeps every running sequence's floor (min_cap) too, so
    // that none of them has to pause a conversation again right away. Idle conversations and
    // unread prefixes count as room (ensure_cap archives / drops them).
    {
        size_t held = 0, deficit = 0;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& x = seqs_[j];
            if (!x.active || x.max_t <= 0) continue;
            held += units_of(x);
            if (!x.paused && !pf_of(j)) {
                const size_t fl = units(min_cap(std::min(x.pos + 2 * kMaxSpecK + 4, max_ctx_)) - x.split);
                if (fl > units_of(x)) deficit += fl - units_of(x);
            }
        }
        for (auto& pr : pres_)
            if (pr.refs > 0) held += units(pr.n);
        // a pool shrunk under VRAM pressure grows back first, as far as memory is free (review N-H1)
        if (held + deficit + units(min_cap(need) - q.split) > pool_tokens_ && pool_tokens_ < pool_tokens0_)
            pool_regrow_now(held + deficit + units(min_cap(need) - q.split));
        // (a pool shrunk under VRAM pressure keeps it paused: a VRAM wait, the reply's deadline applies, review R5-M2)
        // (a VRAM wait only when the shrink is what keeps it out: it would fit the pool at its start size; replies
        // worth more holding the room is a preemption wait without a deadline, review R6-L1)
        const size_t want = held + deficit + units(min_cap(need) - q.split);
        if (want > pool_tokens_) return q.vwait = pool_tokens_ < pool_tokens0_ && want <= pool_tokens0_, false;
    }
    if (!ensure_cap(v, need, {}, FREE)) return q.vwait = pool_tokens_ < pool_tokens0_, false;  // (room held by the shrink)
    finish();
    const int keep_cur = cur_;
    use_slot(v);
    KvArchive* a = p.arch;
    pool_->run([&](int r) {
        void* b = a->ram->at(r).get();
        workers_[r]->lsa_set_keep(a->n);  // the same conversation back into its own slot: its LSA index stays valid
        workers_[r]->archive_xfer(v, q.split, a->n, a->n, &b, kArchiveChunk, false, true);
        workers_[r]->lsa_set_keep(0);
    });
    if (keep_cur >= 0 && keep_cur != v) use_slot(keep_cur);
    a->hold--;
    a->used = ++tick_;
    a->last_s = mono_s();
    q.pos = p.pos;
    q.seq = std::move(p.seq);
    paused_.erase(it);
    q.paused = false;
    q.vwait = false;
    q.rb_epoch = -1;
    n_unpause_++;
    if (pool_log_) printf("pool: slot %d resumed at %d tokens in [%zu +%d)\n", v, q.pos, q.off, q.max_t), fflush(stdout);
    return true;
}

// ---------------------------------------------------------------- park / unpark ([q27-park-c])
// A request beyond the decode seats gets its first token from a prefill seat and is parked: the pause path's copy (KV rows
// and the recurrent state at pos to a held archive), its slot's sampling / penalty state and host fields to a record, and
// the slot released. unpark restores all of it into any free slot through start_begin's restore (its own slot without a
// copy while that still holds the rows) and skips the prefill: the next step starts from the same state, position and
// pending token as an unparked one (drafts start empty; they never change the tokens).
int Engine::park(int slot) {
    if (slot < 0 || slot >= (int)seqs_.size()) return -1;
    Seq& q = seqs_[slot];
    if (!q.active || q.paused || q.full || pf_of(slot) || q.constrained || q.banned || q.sk >= 0 || q.pos <= q.split ||
        workers_[0]->lsa_on())
        return -1;
    // (an attached conversation resumes only through its prefix's pinned host copy: held with it, review M2)
    const KvArchive* pre = nullptr;
    if (q.split > 0) {
        KvArchive probe;
        probe.split = q.split;
        probe.sk = q.sk;
        probe.toks.assign(q.seq.begin(), q.seq.begin() + q.split);
        if (!(pre = prefix_host(probe))) return -1;
    }
    // parked archives cannot be freed under host-memory pressure (held): at most half of the archive budget (review M5)
    {
        size_t held = 0, need = 0;
        for (auto& kv : parked_) held += kv.second.arch->total;
        for (auto& w : workers_) need += w->archive_bytes(q.split, q.pos);
        if (held + need > ram_budget() / 2) return -1;
    }
    finish();
    const int keep_cur = cur_;
    use_slot(slot);
    arch_nosubs_ = true;
    archive_slot(slot, true);
    arch_nosubs_ = false;
    KvArchive* arch = nullptr;
    for (auto& a : archives_)
        if (a.ram && a.sk == q.sk && a.n == q.pos && a.split == q.split &&
            std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin()))
            arch = &a;
    if (!arch) {
        if (keep_cur >= 0 && keep_cur != slot) use_slot(keep_cur);
        if (pool_log_) printf("pool: slot %d (%d tokens) cannot be parked: no archive room\n", slot, q.pos), fflush(stdout);
        return -1;
    }
    arch->hold++;
    if (pre) pre->hold++;
    ParkRec r;
    r.arch = arch;
    r.pre = pre;
    r.seq.assign(q.seq.begin(), q.seq.begin() + q.pos);
    r.pos = q.pos, r.pending = q.pending, r.last_tok = q.last_tok, r.plen = q.plen, r.hint = q.hint;
    r.end = q.end, r.rlim = q.rlim, r.prio = q.prio, r.affinity = q.affinity;
    r.pen = q.pen, r.no_lookup = q.no_lookup, r.want_drafts = q.want_drafts, r.no_ahead = q.no_ahead;
    r.dev.resize(workers_.size());
    const bool spec_ok = !q.stale && q.k_avail >= 0 && q.k_avail <= kMaxSpecK;
    if (spec_ok) r.k_avail = q.k_avail, r.k_blk = q.k_blk, r.spec.resize(workers_.size());
    pool_->run([&](int w) {
        r.dev[w].resize(workers_[w]->slot_small_bytes());
        workers_[w]->slot_small_save(slot, r.dev[w].data());
        if (spec_ok) {
            r.spec[w].resize(r.k_avail + 1);
            workers_[w]->spec_save(slot, r.spec[w].data(), r.k_avail + 1);
        }
    });
    if (keep_cur >= 0 && keep_cur != slot) use_slot(keep_cur);
    release(slot);  // (its rows stay as an idle conversation: a resume into this slot copies nothing)
    const int h = park_next_++;
    parked_[h] = std::move(r);
    n_park_++;
    if (pool_log_) printf("pool: slot %d parked at %d tokens (handle %d)\n", slot, parked_[h].pos, h), fflush(stdout);
    return h;
}

// -4: a resume whose held state did not serve is prefilled in pieces of QE_UNPARK_CHUNK rows (4096), one per call, so the
// other requests run between them (as Flash-Next, qfn_park_review M2); the caller calls again with the same handle
int Engine::unpark(int h, int k, int* extra) {
    *extra = -1;
    auto it = parked_.find(h);
    if (it == parked_.end()) return -2;
    ParkRec& r = it->second;
    auto done = [&](int slot, bool exact) {  // the reply goes on in `slot`
        Seq& q = seqs_[slot];
        q.end = r.end, q.rlim = r.rlim;
        r.arch->hold--;
        if (r.pre) r.pre->hold--;
        r.arch->used = ++tick_;
        r.arch->last_s = mono_s();
        if (pool_log_) printf("pool: handle %d resumed in slot %d at %d tokens%s\n", h, slot, r.pos, exact ? "" : " (prefilled)"),
            fflush(stdout);
        parked_.erase(it);
        n_unpark_++;
        return slot;
    };
    auto prefill_rest = [&](int slot) {  // one piece; then the first token
        static const int chunk = std::max(256, env_int("QE_UNPARK_CHUNK", 4096));
        if (!prefill_more_slot(slot, chunk)) return -4;
        r.pf_slot = -1;
        *extra = start_finish_slot(slot);
        return done(slot, false);
    };
    if (r.pf_slot >= 0) return prefill_rest(r.pf_slot);  // the next piece of a resume in progress
    if ((int)pfs_.size() >= kMaxPrefills) return -1;
    if (std::all_of(seqs_.begin(), seqs_.end(), [](const Seq& q) { return q.active; })) return -1;  // (no slot free now)
    // no room next to the running ones (and the paused ones, which resume first): no start_begin and its side effects
    // (undone step ahead, archiving, evictions) on every retry (review M3)
    if (!can_admit(it->second.pos + 2 * (kMaxSpecK + 1) + 1)) return -1;
    std::vector<int> ids = r.seq;
    ids.push_back(r.pending);
    // (unsteered, as it was parked: park refuses steered conversations; the caller's next selection is kept)
    const int sv = steer_vec_, sm = steer_mode_, sl = steer_lo_, sh = steer_hi_;
    const float ss = steer_scale_;
    set_steering(-1, 1.f, -1, -1, -1);
    resume_mode_ = true;
    static const bool test_miss = env_int("QE_TEST_UNPARK_MISS", 0) != 0;  // test: the held state does not serve
    no_reuse_ = test_miss;
    const int slot = start_begin(ids.data(), (int)ids.size(), k, r.affinity, r.hint, nullptr, 0, nullptr, 0);
    no_reuse_ = false;
    resume_mode_ = false;
    steer_vec_ = sv, steer_mode_ = sm, steer_lo_ = sl, steer_hi_ = sh, steer_scale_ = ss;
    if (slot < 0) return -1;
    PrefillState* pf = pf_of(slot);
    Seq& q = seqs_[slot];
    pool_->run([&](int w) { workers_[w]->slot_small_restore(slot, r.dev[w].data()); });
    q.plen = r.plen, q.hint = r.hint, q.prio = r.prio;
    q.pen = r.pen, q.no_lookup = r.no_lookup, q.want_drafts = r.want_drafts, q.no_ahead = r.no_ahead;
    const bool exact = pf && pf->i == r.pos;
    if (exact) {
        pfs_.erase(pfs_.begin() + (pf - pfs_.data()));
        q.pos = r.pos;
        q.seq = r.seq;
        q.last_tok = r.last_tok;
        q.pending = r.pending;
        if (r.k_avail >= 0 && r.spec.size() == workers_.size() && r.spec[0].size() == (size_t)r.k_avail + 1 &&
            r.spec[0][0] == r.pending) {
            // exact: the pending token, its drafts and the position as parked (review M1), no resync
            pool_->run([&](int w) { workers_[w]->spec_restore(slot, r.pos, r.spec[w].data(), r.k_avail + 1); });
            q.k_avail = r.k_avail, q.k_blk = r.k_blk;
            q.stale = false;
        } else {
            q.k_avail = 0, q.k_blk = false;
            q.stale = true;  // the next step writes the pending token and position to the cards (resync)
        }
        if (slot < (int)dcopy_.size()) dcopy_[slot] = 0.f;
        lk_slot_ = -1;
        lkb_inval(slot);
        last_reused_ = r.pos;
    } else {
        // the held state did not serve (never expected: the archive is held): the pending token's row is prefilled
        fprintf(stderr, "[qengine] unpark: slot %d resumed from %d of %d rows: the rest is prefilled\n", slot,
                pf ? pf->i : -1, r.pos);
        r.pf_slot = slot;
        return prefill_rest(slot);
    }
    return done(slot, true);
}

void Engine::park_drop(int h) {
    auto it = parked_.find(h);
    if (it == parked_.end()) return;
    const int s = it->second.pf_slot;  // a resume in progress (unpark -4): its slot goes too
    it->second.arch->hold--;
    if (it->second.pre) it->second.pre->hold--;
    parked_.erase(it);
    if (s >= 0) release(s);
}

// ---------------------------------------------------------------- shared prefix regions
int Engine::find_prefix(const int* ids, int n, long long sk) const {
    for (size_t i = 0; i < pres_.size(); i++)
        if (pres_[i].sk == sk && pres_[i].n <= n && std::equal(pres_[i].toks.begin(), pres_[i].toks.end(), ids)) return i;
    return -1;
}

bool Engine::drop_lru_prefix() {
    int v = -1;
    for (size_t i = 0; i < pres_.size(); i++)
        if (pres_[i].refs == 0 && (v < 0 || pres_[i].used < pres_[v].used)) v = i;
    if (v < 0) return false;
    if (pool_log_) printf("pool: prefix %d tokens at %zu dropped\n", pres_[v].n, pres_[v].off), fflush(stdout);
    pres_.erase(pres_.begin() + v);
    for (auto& q : seqs_)
        if (q.pre > v) q.pre--;
    return true;
}

// Offset of a free gap of n rows for a prefix region, taken from the top of the pool (so the
// conversations, packed from the bottom, never have to move it): compaction, unreferenced
// prefixes and idle conversations give way in that order. SIZE_MAX: no room.
size_t Engine::prefix_room(int n, const std::vector<int>& protect) {
    finish();  // regions may move (compaction): no step queued ahead may be in flight
    auto top_gap = [&]() -> size_t {
        std::vector<std::pair<size_t, size_t>> used;
        used_intervals(used);
        const size_t need = units(n);
        size_t cur = pool_tokens_;
        for (auto it = used.rbegin(); it != used.rend(); ++it) {
            if (cur >= it->second && cur - it->second >= need) return cur - need;
            cur = std::min(cur, it->first);
        }
        return cur >= need ? cur - need : ~(size_t)0;
    };
    size_t off = top_gap();
    if (off != ~(size_t)0) return off;
    compact();
    if ((off = top_gap()) != ~(size_t)0) return off;
    while (drop_lru_prefix())
        if ((off = top_gap()) != ~(size_t)0) return off;
    while (evict_one(-1, protect)) {
        compact();
        if ((off = top_gap()) != ~(size_t)0) return off;
    }
    return ~(size_t)0;
}

// A pool region with the KV rows of a pinned prefix (from its host copy): index in pres_, -1
// if the pool has no room.
int Engine::materialize_prefix(const KvArchive& a, const std::vector<int>& protect) {
    const int have = find_prefix(a.toks.data(), a.n, a.sk);
    if (have >= 0 && pres_[have].n == a.n) return have;
    const size_t off = prefix_room(a.n, protect);
    if (off == ~(size_t)0) return -1;
    GpuPrefix p;
    p.toks = a.toks;
    p.n = a.n;
    p.sk = a.sk;
    p.off = off;
    p.used = ++tick_;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->region_xfer(off, a.n, 0, 0, a.n, a.n, &b, kArchiveChunk, false, false);
    });
    if (pool_log_) printf("pool: prefix %d tokens materialized at %zu\n", a.n, off), fflush(stdout);
    pres_.push_back(std::move(p));
    return pres_.size() - 1;
}

void Engine::attach(int slot, int pre) {
    Seq& q = seqs_[slot];
    if (q.pre == pre) return;
    detach(slot);
    GpuPrefix& p = pres_.at(pre);
    q.pre = pre;
    q.split = p.n;
    if (q.max_t > 0) q.max_t += p.n;  // the own region keeps its rows: they are keys from split on
    p.refs++;
    p.used = ++tick_;
    pool_->run([&](int r) {
        workers_[r]->set_prefix(slot, p.off, p.n);
        workers_[r]->clear_graphs(slot);
    });
}

void Engine::detach(int slot) {
    Seq& q = seqs_[slot];
    if (q.pre < 0) return;
    pres_.at(q.pre).refs--;
    if (q.max_t > 0) q.max_t -= q.split;
    q.pre = -1;
    q.split = 0;
    pool_->run([&](int r) {
        workers_[r]->set_prefix(slot, 0, 0);
        workers_[r]->clear_graphs(slot);
    });
}

// Keys [lo, hi) of slot src into slot dst (each side's own region or shared prefix; keys the
// destination reads from its prefix are not written).
void Engine::copy_rows(int dst, int src, int lo, int hi) {
    const Seq &d = seqs_[dst], &s = seqs_[src];
    lo = std::max(lo, d.split);
    if (hi <= lo) return;
    std::vector<int> cuts = {lo, hi};
    if (s.split > lo && s.split < hi) cuts.push_back(s.split);
    std::sort(cuts.begin(), cuts.end());
    for (size_t i = 0; i + 1 < cuts.size(); i++) {
        const int a = cuts[i], b = cuts[i + 1];
        const bool from_pre = b <= s.split;
        const size_t src_off = from_pre ? pres_.at(s.pre).off : s.off;
        const int src_cap = from_pre ? pres_.at(s.pre).n : rows_of(s), src_split = from_pre ? 0 : s.split;
        pool_->run([&](int r) {
            workers_[r]->copy_keys(src_off, src_cap, src_split, d.off, rows_of(d), d.split, a, b);
        });
    }
}

void Engine::slot_info(int i, long long* out) const {
    const Seq& q = seqs_.at(i);
    const auto p = paused_.find(i);
    out[0] = q.off; out[1] = q.max_t; out[2] = p != paused_.end() ? p->second.pos : q.pos; out[3] = q.active;
    out[4] = q.used; out[5] = q.prio; out[6] = q.vwait ? 2 : q.paused;  // (2: paused / waiting under VRAM pressure)
}

int Engine::num_pinned() const {
    int c = 0;
    for (auto& a : archives_) c += a.pinned;
    return c;
}

void Engine::archive_info(double* out) const {
    out[0] = out[1] = out[2] = out[3] = 0;
    out[4] = hpool_.pinned_bytes();
    out[5] = hpool_.used_bytes();
    for (auto& a : archives_) {
        if (a.ram) out[0] += 1, out[1] += a.total;
        if (!a.path.empty()) out[2] += 1, out[3] += a.file_bytes();
    }
}

// headroom counted per sequence at admission (its growth before it has to move); QE_ADMIT_HEADROOM overrides
static size_t admit_headroom() {
    static const size_t ah = env_ll("QE_ADMIT_HEADROOM", 8192);  // 16384 admitted only 22 of 32 sequences on 2 GPUs
    return ah;
}

// headroom of a running sequence: admit_headroom(), but no more than its reply can still grow (the first set_limit after
// its start, Seq::rlim: the request's max_tokens, never a later temporary step cap) plus a margin of 1024 tokens; room_or_pause covers growth past it. With 32 slots on 2 cards the 8,192
// rows per sequence capped the seats that fill ( part B). QE_ADMIT_BY_LIMIT=0: always admit_headroom
static size_t seq_headroom(size_t ah, int pos, int end) {
    static const bool by_limit = env_int("QE_ADMIT_BY_LIMIT", 1) != 0;
    if (!by_limit || end <= 0) return ah;
    const size_t left = end > pos ? (size_t)(end - pos) : 0;
    return std::min(ah, left + 1024);
}

bool Engine::pause_for(int n, int /*prio: ignored, user decision 2026-11-12*/) {
    const size_t ah = admit_headroom();
    if (n > max_ctx_) return false;
    bool slot = false;
    size_t used = 0;
    struct V { int j; size_t u; };
    std::vector<V> vs;
    for (size_t i = 0; i < seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!q.active) slot = true;
        else if (pf_of(i)) used += units_of(q);
        else if (!q.paused) {
            const size_t u = units(std::min<size_t>((size_t)q.pos - q.split + seq_headroom(ah, q.pos, q.rlim), max_ctx_));
            used += u;
            if (q.max_t > 0 && q.pos > q.split) vs.push_back({(int)i, u});
        }
    }
    for (auto& p : pres_) used += units(p.n);
    const size_t need = units(std::min<size_t>((size_t)n + ah, max_ctx_));
    if (!slot) return false;  // every slot is taken: pausing frees no slot
    if (used + need <= pool_tokens_) return true;
    // the pool's own preemption order (room_or_pause): the most recently admitted first, every conversation alike
    std::stable_sort(vs.begin(), vs.end(), [&](const V& a, const V& b) { return qe_pool::pauses_first(seqs_[a.j].admit, seqs_[b.j].admit); });
    size_t k = 0, left = used;
    while (k < vs.size() && left + need > pool_tokens_) left -= vs[k++].u;
    if (left + need > pool_tokens_) return false;  // pausing all of them would not make it fit: pause none
    for (size_t i = 0; i < k; i++) {
        if (pool_log_)
            printf("pool: pausing slot %d for a %d-token start\n", vs[i].j, n),
                fflush(stdout);
        if (!pause_slot(vs[i].j)) return false;
    }
    return true;
}

bool Engine::can_admit(int n) {
    const size_t ah = admit_headroom();
    bool slot = false;
    size_t used = 0;
    for (size_t i = 0; i < seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!q.active) slot = true;
        else if (pf_of(i)) used += units_of(q);  // its region already holds the whole prompt
        else if (q.paused) used += units(std::min<size_t>((size_t)paused_.at(i).pos - q.split +
                                                          seq_headroom(ah, paused_.at(i).pos, q.rlim), max_ctx_));  // resumes first
        else used += units(std::min<size_t>((size_t)q.pos - q.split + seq_headroom(ah, q.pos, q.rlim), max_ctx_));
    }
    for (auto& p : pres_) used += units(p.n);
    const size_t need = used + units(std::min<size_t>((size_t)n + ah, max_ctx_));
    if (slot && n <= max_ctx_ && need > pool_tokens_) give_back(-1);  // [dyn-slots-r5] (lazy: empty slots' state back first)
    if (slot && n <= max_ctx_ && need > pool_tokens_ && pool_tokens_ < pool_tokens0_)
        pool_regrow_now(need);  // (a pool shrunk under VRAM pressure: back first, as far as the memory is free again)
    // [dyn-slots-r45fix] (review H1) lazy: idle conversations are evictable (left out of used), and so is their slot state: the
    // start evicts them and give_back returns their state, so the pool can reach the ceiling with only the active slots and
    // the new one backed (VRAM taken by others stays subtracted: admit_pool)
    size_t room = pool_tokens_;
    if (lazy_slots_ && slot && n <= max_ctx_ && need > room) {
        int na = 0;
        for (size_t i = 0; i < seqs_.size(); i++) na += seqs_[i].active || pf_of(i) || (int)i == bg_.slot;
        room = slotp::admit_pool(pool_tokens_, pool_tokens0_, ceiling_for(na + 1));
    }
    return slot && n <= max_ctx_ && need <= room;
}

unsigned* Engine::mask_buffer(int slot) {
    CHECK(slot >= 0 && slot < (int)seqs_.size(), "mask_buffer slot %d", slot);
    if (mask_host_.size() < seqs_.size()) mask_host_.resize(seqs_.size(), nullptr);
    if (!mask_host_[slot]) {
        const size_t bytes = ((size_t)cfg_.vocab + 31) / 32 * 4 * (kMaxSpecK + 1);
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&mask_host_[slot], bytes));
        memset(mask_host_[slot], 0xff, bytes);
    }
    return mask_host_[slot];
}

int* Engine::spec_io(int slot) {
    CHECK(slot >= 0 && slot < (int)seqs_.size(), "spec_io slot %d", slot);
    if (spec_io_.size() < seqs_.size()) spec_io_.resize(seqs_.size(), nullptr);
    if (!spec_io_[slot]) {
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&spec_io_[slot], 32 * 4));
        memset(spec_io_[slot], 0, 32 * 4);
    }
    return spec_io_[slot];
}

int Engine::con_kv(int slot, int cap) {
    const int* io = spec_io(slot);
    return std::max(0, std::min({io[16], cap, kMaxSpecK}));
}

void Engine::push_mask(int slot) {
    const unsigned* h = mask_buffer(slot);
    pool_->run([&](int r) { workers_[r]->upload_mask(slot, h); });
}

void Engine::constrain(int slot, bool on) {
    Seq& q = seqs_.at(slot);
    if (on && !q.constrained) finish_for(slot);  // nothing of this slot may be queued ahead
    if (!on && q.constrained) {  // back to free decoding mid-reply (forced close of <think>): the lookup histories
        if (slot == cur_) lk_slot_ = -1;  // missed the constrained steps' tokens: rebuilt at the next step
        lkb_inval(slot);
    }
    q.constrained = on;
    if (on) {
        int* io = spec_io(slot);
        io[0] = io[16] = 0;
        push_mask(slot);
    }
    pool_->run([&](int r) { workers_[r]->set_constrained(slot, on); });
}

void Engine::ban(int slot, const int* ids, int n) {
    Seq& q = seqs_.at(slot);
    std::vector<unsigned> m;
    bool any = false;
    if (n > 0) {
        m.assign(((size_t)cfg_.vocab + 31) / 32, 0xFFFFFFFFu);
        for (int i = 0; i < n; i++)
            if (ids[i] >= 0 && ids[i] < cfg_.vocab) {
                m[ids[i] >> 5] &= ~(1u << (ids[i] & 31));
                any = true;
            }
    }
    if (!any && !q.banned) return;
    finish_for(slot);  // nothing of this slot queued ahead under the old setting
    q.banned = any;
    const unsigned* h = any ? m.data() : nullptr;
    pool_->run([&](int r) { workers_[r]->set_ban(slot, h); });
}

void Engine::logits_capture(int slot, bool on) {
    pool_->run([&](int r) { workers_[r]->set_lp(slot, on); });
}

bool Engine::logits_read(int slot, int row, float* out) {
    if (row < 0 || row > kMaxSpecK) return false;
    for (auto& w : workers_) w->lp_read(slot, row, out);
    return true;
}

void Engine::use_slot(int i) {
    if (lazy_slots_ && !workers_[0]->slot_backed(i)) {  // [dyn-slots-r5] never expected: every path picks a backed slot
        fprintf(stderr, "[qengine] BUG: slot %d selected without its state: backing it now\n", i);
        if (!back_slot(i, "selected without its state")) {
            // [dyn-slots-r45fix] (review M1) degrade, never abort: the selected slot (always backed) stays selected. The callers
            // that reach this restore an earlier selection of a slot that was empty when its state went back (nothing runs
            // there); every slot that holds or runs a conversation is backed
            CHECK(cur_ >= 0, "slot %d selected without its state, no memory to back it", i);  // (only before the first select)
            fprintf(stderr, "[qengine] slot %d has no state and no memory to back it: slot %d stays selected\n", i, cur_);
            return;
        }
    }
    if (mkv_slot_ >= 0 && i != mkv_slot_) mkv_catch_up();  // [q27-mtpkv-defer] (while its slot is still bound)
    lk_slot_ = -1;  // the device lookup history is the current sequence's
    cur_ = i;
    pool_->run([&](int r) { workers_[r]->select_slot(i); });
}

double Engine::warmup(int modes) {
    const auto t0 = std::chrono::steady_clock::now();
    finish();
    pool_->run([&](int r) { workers_[r]->tune_gemm(); });  // prefill GEMM configurations
    if (!has_mtp()) return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int keep = cur_;
    for (int sl = 0; sl < 1; sl++) {  // the first slot (where the first conversation lands)
        use_slot(sl);
        for (int smp = 0; smp < 2; smp++) {
            if (!(modes & (1 << smp))) continue;
            for (auto& w : workers_) w->set_sampling(samp_, smp != 0);
            pool_->run([&](int r) {
                for (int kv = 0; kv <= kMaxSpecK; kv++)
                    for (int kd = 1; kd <= kMaxSpecK; kd++) workers_[r]->run_spec(kv, kd, false);
                if (dfl_on_ && drafter_ != 0)  // DFlash2 block steps (7 drafts; after a resync 0), with and without the IF node
                    for (int pl = 0; pl < (df_plain(*workers_[r]) ? 2 : 1); pl++)  // (no plain graphs when unused: review L4)
                        for (int kv : {kDflDrafts, 0}) workers_[r]->run_spec(kv, kDflDrafts, false, false, true, false, pl != 0);
            });
        }
        for (auto& w : workers_) w->set_sampling(samp_, false);
    }
    use_slot(keep);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::reset_slot() {
    finish_for(cur_);
    if (bg_.slot == cur_) {  // its content goes: the half-made archive with it
        archive_used_ -= bg_.a.total;
        bg_ = BgArchive{};
    }
    detach(cur_);
    Seq& q = seqs_[cur_];
    q.pos = 0;
    q.seq.clear();
    pool_->run([&](int r) { workers_[r]->reset(); });
}

void Engine::reset() {  // forget every cached prefix (slots and snapshots)
    if (bg_.slot >= 0) archive_used_ -= bg_.a.total;
    bg_ = BgArchive{};
    reset_slot();
    for (size_t i = 0; i < seqs_.size(); i++) {
        detach(i);
        seqs_[i].pos = 0;
        seqs_[i].seq.clear();
        seqs_[i].paused = false;  // (its archive goes below)
    }
    paused_.clear();
    parked_.clear();  // (their archives go below; the server fails parked requests before a reset)
    pres_.clear();
    snap_host_wait();  // [q27-snapasync]
    std::lock_guard<std::mutex> lk(snap_mu_);
    for (auto& sn : snaps_) free_bufs_.push_back(std::move(sn.bufs));
    snaps_.clear();
    snap_n_ = 0;
    archives_.clear();  // disk files stay (forgotten until the next start)
    archive_used_ = disk_used_ = prefix_used_ = 0;
}

static int lcp_of(const std::vector<int>& a, const int* ids, int n) {
    int i = 0, e = std::min((int)a.size(), n);
    while (i < e && a[i] == ids[i]) i++;
    return i;
}
// the same for tokens computed with steering key ak by a request of key k: another key matches nothing
static int lcpk(const std::vector<int>& a, long long ak, long long k, const int* ids, int n) {
    return ak == k ? lcp_of(a, ids, n) : 0;
}

// ---------------------------------------------------------------- context archive
namespace {
uint64_t fnv64(const int* p, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        uint32_t v = (uint32_t)p[i];
        for (int b = 0; b < 4; b++) { h ^= (v >> (8 * b)) & 0xff; h *= 1099511628211ull; }
    }
    return h;
}
// 0003: the header holds a payload checksum per GPU section part (open_findings DK-L6); 0002 files (no checksums) still load
constexpr char kArchMagic[8] = {'Q', 'K', 'V', 'A', '0', '0', '0', '3'};
constexpr char kArchMagicV2[8] = {'Q', 'K', 'V', 'A', '0', '0', '0', '2'};
// 64-bit payload checksum (4 independent multiply-rotate lanes over 8-byte words, then the tail): catches a file of the right
// size with wrong contents (a write cut by power loss), not an adversary
// streaming form of arch_hash for read-and-hash in pieces (review L4): update() takes multiples of 32 bytes, the last piece
// of a region goes to final(); the result equals arch_hash over the whole region
struct ArchHash {
    uint64_t h[4] = {0x9E3779B185EBCA87ull + 0xC2B2AE3D27D4EB4Full, 0xC2B2AE3D27D4EB4Full, 0, 0 - 0x9E3779B185EBCA87ull};
    size_t n = 0;
    void update(const char* p, size_t len) {  // len % 32 == 0
        constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
        auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        for (size_t i = 0; i + 32 <= len; i += 32)
            for (int k = 0; k < 4; k++) {
                uint64_t w;
                memcpy(&w, p + i + 8 * k, 8);
                h[k] = rot(h[k] + w * P2, 31) * P1;
            }
        n += len;
    }
    uint64_t final(const char* p, size_t len) {
        constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
        auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        const size_t full = len / 32 * 32;
        update(p, full);
        n += len - full;
        uint64_t t = (uint64_t)n;
        for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
        for (size_t i = full; i < len; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
        t ^= t >> 29;
        t *= P2;
        return t ^ (t >> 32);
    }
};
uint64_t arch_hash(const void* data, size_t n) {
    constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    uint64_t h[4] = {P1 + P2, P2, 0, 0 - P1};
    const char* p = (const char*)data;
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; k++) {
            uint64_t w;
            memcpy(&w, p + i + 8 * k, 8);
            h[k] = rot(h[k] + w * P2, 31) * P1;
        }
    uint64_t t = (uint64_t)n;
    for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
    for (; i < n; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
    t ^= t >> 29;
    t *= P2;
    return t ^ (t >> 32);
}
template <typename T>
void put(std::vector<char>& b, const T& v) {
    const char* p = (const char*)&v;
    b.insert(b.end(), p, p + sizeof(T));
}
// (review L5) checksum of what indexes an archive: its length, checkpoint positions and token ids
uint64_t arch_hdr_hash(int32_t n, const std::vector<int>& subs, const int* toks) {
    std::vector<char> b;
    put(b, n);
    for (int p : subs) put(b, (int32_t)p);
    b.insert(b.end(), (const char*)toks, (const char*)toks + (size_t)n * 4);
    return arch_hash(b.data(), b.size());
}
bool read_all(int fd, void* dst, size_t n, size_t off) {
    char* d = (char*)dst;
    while (n) {
        const ssize_t r = pread(fd, d, std::min(n, (size_t)1 << 30), off);
        if (r <= 0) return false;
        d += r; off += r; n -= r;
    }
    return true;
}
}  // namespace

Engine::HostPool::~HostPool() {
    stop_ = true;
    wake_ = true;  // (the pinner stops waiting for an idle gap)
    if (th_.joinable()) th_.join();
    for (auto& sl : slabs_) {
        cudaHostUnregister(sl.base);
        ::free(sl.base);
    }
}

// Slabs are malloc'ed, pre-faulted on the CPU and then page-locked with cudaHostRegister
// (portable): ~15 GB/s and no stall of the GPUs, whereas cudaHostAlloc (2.3 GB/s) blocks every
// CUDA call of the other threads for the duration (a 4 GB slab: 0.6-2.4 s).
bool Engine::HostPool::pause(bool on) {  // true: no slab in flight (or released)
    pause_ = on;
    if (!on) return true;
    wake_ = true;  // (a pinner waiting for an idle gap gives up its wait)
    // the slab in flight (a 4 GB memset + register: 0.6-2.4 s), at most QE_DECODE_CAL_PAUSE_MS (3000)
    const int n = std::max(0, env_int("QE_DECODE_CAL_PAUSE_MS", 3000)) / 10;
    for (int i = 0; i < n && busy_; i++) usleep(10000);
    if (busy_) fprintf(stderr, "[comm] decode calibration: archive pinning still busy after %d ms (timings may be noisy)\n", n * 10);
    return !busy_;
}
void Engine::archive_wait() {
    struct Lazy { std::atomic<bool>& f; ~Lazy() { f = false; } } lazy{snap_eager_};  // (after it: the store grows as it fills)
    auto settled = [&] { return (!hpool_.started() || hpool_.settled()) && (snap_done_ || qe_memp::holding()); };
    if (settled()) return;
    const double max_s = std::max(0.0, env_double("QE_ARCHIVE_WAIT_S", 30.0));
    const auto t0 = std::chrono::steady_clock::now();
    double s = 0;
    while (!settled() && (s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) < max_s)
        usleep(10000);
    if (max_s <= 0) return;  // (QE_ARCHIVE_WAIT_S=0: no wait, no line, review L2)
    int ns;
    {
        std::lock_guard<std::mutex> lk(snap_mu_);
        ns = snap_n_.load() + (int)free_bufs_.size();
    }
    printf("archive pool: start-up waited %.1f s for the pinning (%.1f GB pinned, %d of %d snapshot entries%s)\n", s,
           hpool_.pinned_locked() / 1e9, ns, max_snaps_,
           settled() ? "" : ", QE_ARCHIVE_WAIT_S reached: the rest is pinned while the engine is idle"), fflush(stdout);
}
void Engine::HostPool::start(size_t budget, size_t slab) {
    if (!budget || !slab) return;
    th_ = std::thread([this, budget, slab] {
        const auto t0 = std::chrono::steady_clock::now();
        size_t total = 0;
        bool held = false;
        int slow_n = 0;  // slow registrations in a row (the back-off below)
        size_t cur = slab;  // the slab size; 1 GB after a slow registration (one registration holds the jobs back less, review M2)
        struct Busy { std::atomic<bool>& f; ~Busy() { f = false; } } busy{busy_};
        struct Settled { std::atomic<bool>& f; ~Settled() { f = true; } } settled{settled_};  // (every way out)
        while (!stop_ && total < budget) {
            // (decode calibration) announce the slab, then check the pause (seq_cst: pause() sees busy_ or this sees
            // pause_), so no slab starts unseen
            for (;;) {
                busy_ = true;
                if (!pause_ || stop_) break;
                busy_ = false;
                usleep(20000);
            }
            const size_t sz = std::min(cur, budget - total);
            // never below the host's margin (host_mem.h): wait while it lacks two slabs (the archive's own
            // pressure release gives slabs back; re-pinning needs the extra slab, no ping-pong)
            // (host memory pressure, host_pressure.h stage >= 1: no growth either)
            if (qe_memp::holding() || qe_hostmem::headroom(true) < sz + slab) {
                if (!held)
                    printf("archive pool: pinning held at %.1f GB (MemAvailable %.1f GB, margin %.1f GB%s)\n", total / 1e9,
                           qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9,
                           qe_memp::holding() ? ", host memory pressure" : ""), fflush(stdout);
                held = true;
                busy_ = false;  // (waiting for room, no pinning: a pause need not wait for it)
                settled_ = true;  // (archive_wait: the start-up does not wait for room)
                for (int i = 0; i < 20 && !stop_; i++) usleep(100000);
                std::lock_guard<std::mutex> l(mu_);
                total = pinned_;  // slabs released meanwhile
                continue;
            }
            if (held) printf("archive pool: pinning resumed at %.1f GB\n", total / 1e9), fflush(stdout);
            held = false;
            void* p = nullptr;
            if (posix_memalign(&p, 1 << 21, sz) != 0 || !p) {
                fprintf(stderr, "archive pool: out of host memory at %.1f GB\n", total / 1e9);
                return;
            }
            // 2 MB pages (THP is madvise-only on this host): 4 KB pages made the registration ~11M pages for
            // 43 GB and slowed every decode step by ~1.5 ms at n = 1; QE_ARCHIVE_THP=0: 4 KB
            static const bool thp = env_int("QE_ARCHIVE_THP", 1);
            if (thp) madvise(p, sz, MADV_HUGEPAGE);
            memset(p, 0, sz);  // fault the pages in without the driver
            if (stop_) { ::free(p); return; }
            // [q27-reg] one registration per slab under the driver gate (drv_gate.h, issue #32; as Flash-Next's pinner):
            // only in an idle gap of the engine (20 ms without a job), never next to a job's launches on the cards (a
            // registration slowed by host memory pressure holds the driver lock a rank's launch needs while the other
            // cards spin in a collective); under sustained decode the pool waits and new archives use pageable memory
            // (slower copies, same result); a job that starts meanwhile waits for the one registration. A decode
            // calibration (pause_) ends the wait; the slab stays faulted in and its turn comes after the pause.
            // (No QeWdSlow: a background registration, minutes long at boot, would keep the device watchdog from catching
            // a real hang; reviews Flash-Next M6 / 27B L5; the gate's own late mark covers a stalled one)
            cudaError_t rr = cudaErrorUnknown;
            double reg_ms = 0;
            bool done = false;
            for (;;) {
                wake_ = false;  // (before the checks: a later pause / pressure / release wakes the wait below)
                if (stop_) break;
                // the host-room check again (the wait may be long: a pressure hold or a deficit that started meanwhile
                // frees the slab instead of registering it, review M1)
                if (qe_memp::holding() || qe_hostmem::headroom(true) < slab) break;
                if (!pause_) {
                    qe_drv::Reg g(&wake_, 20, INT_MAX);
                    // (a pause / pressure / short host seen only now: not this time either, review L1, follow-up L-a; the
                    // cached MemAvailable: no /proc read while the gate is held)
                    if (g.ok() && !pause_ && !wake_ && !qe_memp::holding() && qe_hostmem::headroom() >= slab) {
                        const auto tr = std::chrono::steady_clock::now();
                        rr = cudaHostRegister(p, sz, cudaHostRegisterPortable);
                        reg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
                        done = true;
                    }
                }
                if (done) break;
                for (;;) {  // (paused: announce again, as above)
                    busy_ = true;
                    if (!pause_ || stop_) break;
                    busy_ = false;
                    usleep(20000);
                }
            }
            if (!done) {
                ::free(p);
                if (stop_) return;
                // (the held path at the top of the loop logs and waits)
                continue;
            }
            if (rr != cudaSuccess) {
                cudaGetLastError();
                ::free(p);
                fprintf(stderr, "archive pool: pinning stopped at %.1f GB\n", total / 1e9);
                return;
            }
            {
                std::lock_guard<std::mutex> l(mu_);
                slabs_.push_back(Slab{(char*)p, sz, {{0, sz}}});
                pinned_ += sz;
                qe_hostmem::charged() += sz;
                total = pinned_;
            }
            // a slow registration (host memory pressure: issue #32 field data 6-16 s per GB instead of ~0.1 s): the next
            // one would hold the jobs back as long, so pinning pauses 30 s, doubling to 8 min (as Flash-Next's pinner;
            // the limit: 1 s per GB of slab, at least 1 s), only on a host that is short of memory ([q4-pinpause],
            // host_pressure.h slow_pin_is_pressure): on a host with room a slow one is contention, pinning goes on
            const bool slow = reg_ms > std::max(1000.0, sz / 1e6);
            if (slow && !qe_memp::slow_pin_is_pressure()) {
                printf("archive pool: a slab registration took %.1f s (MemAvailable %.1f GB, no host memory pressure): pinning "
                       "goes on\n", reg_ms / 1e3, qe_hostmem::available() / 1e9), fflush(stdout);
                slow_n = 0;
                cur = slab;
            } else if (slow) {
                const int pause_s = 30 << std::min(slow_n++, 4);
                cur = std::min(slab, (size_t)1 << 30);
                printf("archive pool: a slab registration took %.1f s (host memory pressure; MemAvailable %.1f GB): pinning "
                       "paused for %d s at %.1f GB (then %.1f GB slabs), new archive copies use pageable memory meanwhile\n",
                       reg_ms / 1e3, qe_hostmem::available() / 1e9, pause_s, total / 1e9, cur / 1e9), fflush(stdout);
                busy_ = false;  // (no slab in flight: a calibration need not wait for the pause)
                settled_ = true;  // (archive_wait: the start-up does not wait for the back-off)
                for (int i = 0; i < pause_s * 10 && !stop_; i++) usleep(100000);
            } else {
                slow_n = 0;
                cur = slab;  // (a fast registration again: full slabs, so long archives fit again; follow-up L-b)
            }
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("archive pool: %.1f GB pinned in %.1f s\n", total / 1e9, secs);
        {  // 2 MB pages actually backing the slabs (4 KB pages cost ~1.5 ms per decode step, see above)
            size_t huge = 0;
            if (FILE* f = fopen("/proc/self/smaps", "r")) {
                char line[512];
                bool in = false;
                while (fgets(line, sizeof line, f)) {
                    unsigned long lo, hi;
                    if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' ')) {
                        in = false;
                        std::lock_guard<std::mutex> l(mu_);
                        for (auto& sl : slabs_)
                            if ((char*)lo < sl.base + sl.size && (char*)hi > sl.base) in = true;
                        continue;
                    }
                    size_t kb;
                    if (in && sscanf(line, "AnonHugePages: %zu kB", &kb) == 1) huge += kb << 10;
                }
                fclose(f);
            }
            printf("archive THP: %.1f GB of %.1f GB on 2 MB pages%s\n", huge / 1e9, total / 1e9,
                   huge < total * 9 / 10 ? " (WARNING: < 90 %, decode steps may be slower)" : "");
        }
        fflush(stdout);
    });
}

char* Engine::HostPool::alloc(size_t bytes, bool& pinned) {
    bytes = (bytes + 4095) / 4096 * 4096;
    {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& sl : slabs_)
            for (auto it = sl.free.begin(); it != sl.free.end(); ++it)
                if (it->second >= bytes) {  // first fit
                    char* p = sl.base + it->first;
                    const size_t off = it->first, len = it->second;
                    sl.free.erase(it);
                    if (len > bytes) sl.free[off + bytes] = len - bytes;
                    used_ += bytes;
                    pinned = true;
                    return p;
                }
    }
    pinned = false;
    qe_hostmem::charged() += bytes;
    return new char[bytes];
}

size_t Engine::HostPool::release(size_t want) {
    wake_ = true;  // (host memory short: a pinner waiting for an idle gap checks the room again, review M1)
    auto whole = [](const Slab& sl) { return sl.free.size() == 1 && sl.free.begin()->first == 0 && sl.free.begin()->second == sl.size; };
    {  // nothing to give back: no gate (a slow pinner registration would hold the pressure response for nothing, review L3)
        std::lock_guard<std::mutex> l(mu_);
        if (!want || std::none_of(slabs_.begin(), slabs_.end(), whole)) return 0;
    }
    qe_drv::Reg g;  // [q27-reg] the unregisters under the driver gate (before mu_: the gate, then the pool lock, everywhere)
    std::lock_guard<std::mutex> l(mu_);
    size_t got = 0;
    for (size_t i = slabs_.size(); i-- > 0 && got < want;) {
        Slab& sl = slabs_[i];
        if (!whole(sl)) continue;
        cudaHostUnregister(sl.base);
        cudaGetLastError();
        ::free(sl.base);
        got += sl.size;
        pinned_ -= sl.size;
        qe_hostmem::charged() -= sl.size;
        slabs_.erase(slabs_.begin() + i);
    }
    return got;
}

void Engine::HostPool::free(char* p, size_t bytes, bool pinned) {
    if (!p) return;
    if (!pinned) {
        delete[] p;
        qe_hostmem::charged() -= (bytes + 4095) / 4096 * 4096;
        return;
    }
    bytes = (bytes + 4095) / 4096 * 4096;
    std::lock_guard<std::mutex> l(mu_);
    for (auto& sl : slabs_) {
        if (p < sl.base || p >= sl.base + sl.size) continue;
        size_t off = p - sl.base, len = bytes;
        auto nx = sl.free.lower_bound(off);
        if (nx != sl.free.end() && nx->first == off + len) {  // merge with the next free range
            len += nx->second;
            sl.free.erase(nx);
        }
        if (!sl.free.empty()) {
            auto pv = sl.free.lower_bound(off);
            if (pv != sl.free.begin()) {
                --pv;
                if (pv->first + pv->second == off) {  // merge with the previous one
                    off = pv->first;
                    len += pv->second;
                    sl.free.erase(pv);
                }
            }
        }
        sl.free[off] = len;
        used_ -= bytes;
        return;
    }
    CHECK(false, "archive pool: foreign pointer");
}

int Engine::num_disk_archives() const {
    int c = 0;
    for (auto& a : archives_) c += !a.path.empty();
    return c;
}

// Remove an archive entirely (memory and file).
void Engine::drop_archive(std::list<KvArchive>::iterator it) {
    if (it->pinned) {
        prefix_gone(*it);
        prefix_used_ -= it->total;
    } else if (it->ram) archive_used_ -= it->total;
    disk_forget(*it);
    archives_.erase(it);
}

// A copy of the archive exists: in memory, or a file written or being written (a failed write is not one)
bool Engine::arch_present(const KvArchive& a) {
    if (a.ram) return true;
    if (a.path.empty() || !a.disk) return false;
    std::lock_guard<std::mutex> l(a.disk->mu);
    return !(a.disk->done && !a.disk->ok);
}
// Its file is written (readable now without waiting for the writer)
bool Engine::arch_file_ready(const KvArchive& a) {
    if (a.path.empty() || !a.disk) return false;
    std::lock_guard<std::mutex> l(a.disk->mu);
    return a.disk->done && a.disk->ok;
}

// Delete the archive's file (or cancel its pending write); the memory copy stays.
void Engine::disk_forget(KvArchive& a) {
    if (a.path.empty()) return;
    bool queued = false;
    {   // (disk_review2 M1) a write not started yet leaves the queue (its memory copy goes now); the files it superseded go
        // with the archive that covers this one (covered_files_), not with the next write of another conversation
        std::lock_guard<std::mutex> lq(disk_mu_);
        queued = qe_disk::take_queued(disk_q_, [&](const DiskJob& j) { return j.st == a.disk; }, covered_files_);
    }
    {
        std::lock_guard<std::mutex> l(a.disk->mu);
        if (queued) {  // never written: a failed write for whoever waits on it
            a.disk->cancel = true;
            a.disk->done = true;
            a.disk->ok = false;
        } else if (a.disk->done) {
            unlink(a.path.c_str());
        } else {
            a.disk->cancel = true;
        }
    }
    if (queued) {
        a.disk->cv.notify_all();
        disk_cv_.notify_all();  // (disk_wait_idle)
    }
    disk_used_ -= a.file_bytes();
    a.path.clear();
    a.disk.reset();
    a.fsizes.clear();  // (the memory copy stays: its own layout)
    a.fsubs.clear();
    a.ftotal = 0;
}

// [gh47] The memory copy goes, the file stays the copy. A split archive's file is flat (file_plan): the entry takes the
// file's layout, so a restore reads all its rows from the file and no longer needs the pinned prefix.
void Engine::arch_drop_ram(KvArchive& a) {
    a.ram.reset();
    archive_used_ -= a.total;
    if (a.fsizes.empty()) return;
    a.split = 0;
    a.sizes = std::move(a.fsizes);
    a.subs = std::move(a.fsubs);
    a.total = a.ftotal;
    a.fsizes.clear();
    a.fsubs.clear();
    a.ftotal = 0;
}

// [gh47] A pinned prefix goes (its LRU in QE_PREFIX_GB, a drop): the split archives attached to it cannot be restored
// from memory any more (prefix_host), but a file of theirs holds all rows: they keep only the file.
void Engine::prefix_gone(const KvArchive& p) {
    for (auto& a : archives_) {
        if (&a == &p || a.split != p.n || a.sk != p.sk || !a.ram || a.hold || a.fsizes.empty() || a.path.empty() || !a.disk ||
            !std::equal(p.toks.begin(), p.toks.end(), a.toks.begin()))
            continue;
        {   // (review gh47-L1) a failed write is no copy: the entry keeps its memory (arch_present is true with ram set)
            std::lock_guard<std::mutex> l(a.disk->mu);
            if (a.disk->done && !a.disk->ok) continue;
        }
        arch_drop_ram(a);
    }
}

size_t Engine::ram_budget() {
    size_t cap = std::min(archive_budget_, archive_used_ + hpool_.pinned_free() + qe_hostmem::headroom());
    if (qe_memp::holding() && press_cap_ != SIZE_MAX) cap = std::min(cap, press_cap_);  // (pressure: no growth)
    if (cap < archive_budget_) {
        if (cap_log_.due(cap / 1e9))
            printf("archive: host memory low, budget capped at %.1f of %.1f GB (%.1f GB used, MemAvailable %.1f GB, "
                   "margin %.1f GB)\n", cap / 1e9, archive_budget_ / 1e9, archive_used_ / 1e9,
                   qe_hostmem::available() / 1e9, qe_hostmem::margin() / 1e9), fflush(stdout);
    } else if (cap_log_.last_gb >= 0) {
        printf("archive: host memory ok again, budget %.1f GB\n", archive_budget_ / 1e9), fflush(stdout);
        cap_log_.reset();
    }
    return cap;
}

// memory pressure from outside (another process grew): below the margin, free pinned slabs go back to the host
// first, then archives in ram_make_room's order
void Engine::mem_guard(bool vram) {
    if (vram) vram_tick();  // (also when idle: the server calls this every second; a shrunk pool grows back without requests, H1)
    mem_pressure();
    if (!qe_hostmem::deficit()) return;
    {  // pre-pinned snapshot buffers not in use go back first (taken again on demand while the host has room, review M2)
        std::vector<std::vector<void*>> fb;
        {  // (only as many as cover the deficit: up to ~19 GB of them since [q27-snap-size], review try 5 L2)
            size_t tot = 0;
            for (auto& w : workers_) tot += w->snapshot_bytes();
            const size_t d = qe_hostmem::deficit(true);
            std::lock_guard<std::mutex> lk(snap_mu_);
            for (size_t got = 0; !free_bufs_.empty() && got < std::max<size_t>(d, 1); got += tot) {
                fb.push_back(std::move(free_bufs_.back()));
                free_bufs_.pop_back();
            }
        }
        for (auto& b : fb)
            for (void* p : b) cudaFreeHost(p);
        if (!fb.empty()) printf("snapshots: host memory below the margin: %zu unused snapshot buffers freed\n", fb.size()), fflush(stdout);
    }
    if (!archive_budget_) return;
    const size_t d = qe_hostmem::deficit(true);
    if (!d) return;
    const size_t u0 = archive_used_, p0 = hpool_.pinned_bytes();
    size_t got = hpool_.release(d);
    if (got < d) {
        ram_make_room(0, 2, u0 > d - got ? u0 - (d - got) : 0);
        got += hpool_.release(d - got);
    }
    // (while holding, what the guard evicted is not written again: the cap goes down by it, not by normal turnover; F2)
    if (press_held_ && press_cap_ != SIZE_MAX) press_cap_ -= std::min(press_cap_, u0 > archive_used_ ? u0 - archive_used_ : (size_t)0);
    static double last_log = -1e18;  // a persistent deficit (nothing left to give) is logged once a minute
    const double tnow = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (got == 0 && archive_used_ == u0 && tnow - last_log < 60) return;
    last_log = tnow;
    printf("archive: host memory below the margin by %.1f GB (MemAvailable %.1f GB, margin %.1f GB): archive %.1f -> "
           "%.1f GB used, %.1f -> %.1f GB pinned\n", d / 1e9, qe_hostmem::available(true) / 1e9, qe_hostmem::margin() / 1e9,
           u0 / 1e9, archive_used_ / 1e9, p0 / 1e9, hpool_.pinned_bytes() / 1e9), fflush(stdout);
}

// one action of stage s (host_pressure.h): GAVE, WAIT (nothing back yet, something left), EMPTY (nothing left)
qe_memp::Policy::Result Engine::press_act(int s, size_t step, std::string& what) {
    using PR = qe_memp::Policy::Result;
    char b[256];
    switch (s) {
    case qe_memp::HOLD:
        if (press_held_) return PR::EMPTY;
        press_held_ = true;
        press_cap_ = archive_used_;
        hpool_.wake();  // (a pinner waiting for an idle gap checks the hold before it registers, review M1)
        snprintf(b, sizeof b, "archive held at %.1f GB, pinning stopped", press_cap_ / 1e9);
        what = b;
        return PR::GAVE;
    case qe_memp::RELEASE: {
        size_t nb = 0;
        {  // pre-pinned snapshot buffers not in use first (not taken again while holding)
            std::vector<std::vector<void*>> fb;
            {
                std::lock_guard<std::mutex> lk(snap_mu_);
                fb.swap(free_bufs_);
            }
            for (auto& v : fb)
                for (void* p : v) cudaFreeHost(p), nb++;
        }
        const size_t p0 = hpool_.pinned_bytes(), got = hpool_.release((size_t)-1);
        if (!got && !nb) return PR::EMPTY;
        snprintf(b, sizeof b, "%.1f GB of free archive slabs returned (pinned %.1f -> %.1f GB), %zu unused snapshot buffers freed",
                 got / 1e9, p0 / 1e9, hpool_.pinned_bytes() / 1e9, nb);
        what = b;
        return PR::GAVE;
    }
    case qe_memp::SHRINK: {
        // archives go 1 GB at a time until `step` came back to the host (whole slabs released, pageable archives freed:
        // charged() falls) or step + one slab was evicted without it (no compaction here: a slab goes back only when every
        // archive in it went; evicting on would lose the archive for nothing; review M1)
        const size_t u0 = archive_used_, c0 = (size_t)qe_hostmem::charged().load();
        static const size_t slab = (size_t)(env_double("QE_ARCHIVE_SLAB_GB", 4.0) * (1ull << 30));
        size_t got = 0;
        while (archive_used_ > 0 && got < step && u0 - archive_used_ < step + slab) {
            const size_t u = archive_used_;
            ram_make_room(0, 2, u > ((size_t)1 << 30) ? u - ((size_t)1 << 30) : 0);
            hpool_.release((size_t)-1);
            const size_t c = (size_t)qe_hostmem::charged().load();
            got = c0 > c ? c0 - c : 0;
            if (archive_used_ == u) break;  // (nothing evictable)
        }
        press_cap_ = std::min(press_cap_, archive_used_);
        if (!got) {
            if (archive_used_ < u0 && !press_wait_logged_) {
                printf("host memory pressure: stage 3: %.1f GB of archives evicted, no slab returned yet\n", (u0 - archive_used_) / 1e9);
                fflush(stdout);
                press_wait_logged_ = true;
            }
            return archive_used_ > 0 && archive_used_ < u0 ? PR::WAIT : PR::EMPTY;
        }
        snprintf(b, sizeof b, "archive %.1f -> %.1f GB used, %.1f GB returned to the host", u0 / 1e9, archive_used_ / 1e9, got / 1e9);
        what = b;
        return PR::GAVE;
    }
    }
    return PR::EMPTY;
}

// runtime host-memory pressure (host_pressure.h): the staged response, stepped by the server's ~1/s check and archive_more
void Engine::mem_pressure() {
    const double now = qe_memp::now_s();
    if (now - press_last_ < 0.5) return;
    press_last_ = now;
    if (!mp_.config().on) {
        std::lock_guard<std::mutex> l(press_mu_);
        press_json_ = "{\"on\": false}";
        return;
    }
    qe_memp::Monitor::get().start();
    const qe_memp::Reading r = qe_memp::Monitor::get().last();
    const qe_memp::Policy::Event ev = mp_.step(r, now);
    if (ev.to < ev.from) {
        printf("host memory pressure: calm for %.0f s, stage %d -> %d (%s)%s; %s\n", mp_.config().recover_s * mp_.recover_mult(),
               ev.from, ev.to, qe_memp::stage_name(ev.to), ev.to == 0 ? ": growth resumes" : "", qe_memp::describe(r).c_str());
        fflush(stdout);
        if (ev.to == 0) { press_held_ = false; press_cap_ = SIZE_MAX; press_wait_logged_ = false; }
    }
    const size_t step = ev.f.deficit_only ? std::min((size_t)mp_.config().step, (size_t)ev.f.deficit + ((size_t)1 << 30))
                                          : (size_t)mp_.config().step;
    for (int guard = 0; mp_.act_due() && guard < 8; guard++) {
        const int s = mp_.stage();
        if (s > qe_memp::NONE) qe_memp::g_stage().store(std::max(qe_memp::g_stage().load(), s));
        std::string what;
        const qe_memp::Policy::Result res = press_act(s, step, what);
        const bool was_exh = mp_.exhausted();
        mp_.acted(now, res);
        if (res == qe_memp::Policy::GAVE)
            printf("host memory pressure: stage %d (%s): %s; %s\n", s, qe_memp::stage_name(s), what.c_str(), qe_memp::describe(r).c_str());
        else if (mp_.exhausted() && !was_exh)
            printf("host memory pressure: stage %d, nothing left to give back (%s)\n", s, qe_memp::describe(r).c_str());
        fflush(stdout);
    }
    qe_memp::g_stage().store(mp_.stage());
    std::lock_guard<std::mutex> l(press_mu_);
    press_json_ = qe_memp::json(mp_, r);
}

qe_arch::Rank Engine::arch_rank(const KvArchive& a) const { return {a.last_s, a.used}; }

// Whether a write of `need` bytes fits once everything it may evict is gone. older_than (an optional write): it may evict
// only what goes before the writer in the order.
bool Engine::ram_fits(size_t need, const qe_arch::Rank* older_than) {
    const size_t can = qe_arch::can_free(archives_, [&](const KvArchive& a) { return arch_rank(a); }, older_than);
    return archive_used_ - can + need <= ram_budget();
}

// Free host memory for `need` more bytes of an archive, in the one order (archive_order.h): least recently used
// conversation first, every conversation alike. Pinned prefixes are not
// part of the budget. false: no room (the caller skips archiving). An archive that is also on disk only loses its memory copy.
bool Engine::ram_make_room(size_t need, int prio, size_t limit) {
    if (limit == (size_t)-1) limit = ram_budget();
    while (archive_used_ + need > limit) {
        auto rank = [&](const KvArchive& a) { return arch_rank(a); };
        auto lru = qe_arch::victim(archives_, rank);
        if (lru == archives_.end()) return false;
        if (pool_log_)
            printf("archive: drop %d tokens prio %d (%.2f GB) for %.2f GB of prio %d (used %.2f of %.2f GB)\n", lru->n,
                   lru->prio, lru->total / 1e9, need / 1e9, prio, archive_used_ / 1e9, limit / 1e9), fflush(stdout);
        bool on_disk = !lru->path.empty();
        if (on_disk) {
            std::lock_guard<std::mutex> l(lru->disk->mu);
            on_disk = !(lru->disk->done && !lru->disk->ok);  // a failed write is not a copy
        }
        if (on_disk) {
            arch_drop_ram(*lru);
        } else {
            drop_archive(lru);
        }
    }
    return true;
}

void Engine::disk_make_room(size_t need) {
    while (disk_used_ + disk_covered_ + need > disk_budget_) {  // (superseded files not yet deleted count: rereview L2)
        auto lru = archives_.end();
        for (auto it = archives_.begin(); it != archives_.end(); ++it)
            if (!it->path.empty() && !it->hold && (lru == archives_.end() || it->used < lru->used)) lru = it;
        if (lru == archives_.end()) return;
        if (lru->ram) disk_forget(*lru);
        else drop_archive(lru);
    }
}

// Drop the archives that an archive of toks[0, n) covers. born_after: spare shorter ones created later than this tick
// (a background archive took its checkpoints at bg_prepare, so it does not hold theirs).
// keep_files (#14 rereview N1 corner): the covering archive gets no file of its own (attached to a shared prefix, or
// steered): a covered archive with a finished file stays as a disk-only entry instead of losing its file.
void Engine::drop_covered(long long sk, const int* toks, int n, unsigned long long born_after, bool keep_files) {
    for (auto it = archives_.begin(); it != archives_.end();) {
        auto nx = std::next(it);
        if (it->sk == sk && it->n <= n && !it->pinned && !it->hold && std::equal(it->toks.begin(), it->toks.begin() + it->n, toks) &&
            !(it->born > born_after && it->n < n)) {
            // its file (qe_disk::cover, disk_eager.h): kept as a disk-only entry when the covering archive gets no file, carried
            // (deleted once the covering archive's file is written: drop_carried / disk_flush_covered), or dropped
            if (!it->path.empty() && it->disk) {
                bool running = false;
                if (disk_eager_) {
                    std::lock_guard<std::mutex> l(disk_mu_);
                    running = disk_cur_path_ == it->path;
                }
                qe_disk::Cover c;
                {
                    std::lock_guard<std::mutex> l(it->disk->mu);
                    c = qe_disk::cover(true, keep_files, it->disk->done, it->disk->ok, it->disk->cancel, running, disk_eager_);
                }
                if (c == qe_disk::Cover::KEEP) {  // its memory copy goes (as ram_make_room does), the file (or its write) stays
                    if (it->ram) arch_drop_ram(*it);
                    it = nx;
                    continue;
                }
                if (c == qe_disk::Cover::CARRY) {
                    const size_t fb = it->file_bytes();
                    covered_files_.push_back({it->path, fb});
                    disk_used_ -= fb;
                    disk_covered_ += fb;  // (rereview M1 / L2: still on the drive until deleted)
                    it->path.clear();
                    it->fsizes.clear();
                }
            }
            if (it->path.empty()) it->disk.reset();
            drop_archive(it);
        }
        it = nx;
    }
}

// The checkpoint states an archive of the first n positions of q keeps, newest first, at most kMaxSubs, and past the cap
// the longest at or below the system-prompt end (q.hint), so a new conversation of that kind still reuses it. They stay
// readable through ArchSub::hold after the archives they came from are gone.
std::vector<Engine::ArchSub> Engine::archive_subs(const Seq& q, int n) {
    const int ng = workers_.size();
    snap_host_wait();  // [q27-snapasync] the snapshot buffers are read on the host (stage_subs / the archive copies)
    // checkpoint states inside [0, n): live snapshots, and those of the archives this one
    // supersedes (e.g. the system-prompt state of a conversation restored after a restart)
    std::vector<ArchSub> subs;
    auto have = [&](int p) {
        for (auto& x : subs) if (x.pos == p) return true;
        return false;
    };
    for (auto& sn : snaps_)
        if (sn.sk == q.sk && sn.pos >= 512 && sn.pos < n && !have(sn.pos) &&
            std::equal(sn.toks.begin(), sn.toks.begin() + sn.pos, q.seq.begin())) {
            ArchSub x{sn.pos, {}, nullptr, false};
            for (int r = 0; r < ng; r++) x.src.push_back((const char*)sn.bufs[r]);
            subs.push_back(std::move(x));
        }
    std::vector<std::list<KvArchive>::iterator> superseded;
    for (auto it = archives_.begin(); it != archives_.end(); ++it)
        if (it->sk == q.sk && it->n <= n && !it->pinned && !it->hold &&
            std::equal(it->toks.begin(), it->toks.begin() + it->n, q.seq.begin()))
            superseded.push_back(it);
    auto add_sub = [&](std::list<KvArchive>::iterator it, size_t si) {  // false: its file cannot be read
        ArchSub x{it->subs[si], {}, it->ram, (bool)it->ram};
        if (!x.hold) {  // on disk only: read just this state
            bool ok = false;
            {
                std::unique_lock<std::mutex> l(it->disk->mu);
                it->disk->cv.wait(l, [&] { return it->disk->done; });
                ok = it->disk->ok;
            }
            const int fd = ok ? open(it->path.c_str(), O_RDONLY) : -1;
            if (fd < 0) return false;
            x.hold = std::make_shared<Bufs>(&hpool_);
            size_t o = it->data_off;
            bool bad = false;  // a checksum mismatch (not a read error)
            for (int r = 0; r < ng && ok; r++) {
                const size_t sb = workers_[r]->snapshot_bytes();
                x.hold->add(sb);
                ok = read_all(fd, x.hold->back().get(), sb,
                              o + workers_[r]->archive_bytes(0, it->n) + si * sb);
                const std::vector<uint64_t>& hs = it->disk->hash;  // (DK-L6; empty: a 0002 file)
                const size_t ns = it->subs.size();
                if (ok && hs.size() == it->sizes.size() * (1 + ns))
                    bad = !(ok = arch_hash(x.hold->back().get(), sb) == hs[r * (1 + ns) + 1 + si]);
                o += it->sizes[r];
            }
            close(fd);
            if (bad) {  // (review L2) the file is no copy any more: as a failed write (arch_present / drop paths skip it)
                {
                    std::lock_guard<std::mutex> l(it->disk->mu);
                    it->disk->ok = false;
                }
                unlink(it->path.c_str());
            }
            if (!ok) {
                fprintf(stderr, "disk cache: state unreadable or checksum mismatch: %s\n", it->path.c_str());
                return false;
            }
            for (int r = 0; r < ng; r++) x.src.push_back(x.hold->at(r).get());
        } else {
            for (int r = 0; r < ng; r++)
                x.src.push_back(it->ram->at(r).get() + workers_[r]->archive_bytes(it->split, it->n) +
                                si * workers_[r]->snapshot_bytes());
        }
        subs.push_back(std::move(x));
        return true;
    };
    for (auto it : superseded)
        for (size_t si = 0; si < it->subs.size(); si++)
            if (!have(it->subs[si]) && !add_sub(it, si)) break;
    // [q27-park-arch] and their end states (first in each GPU's buffer): a parked reply's archive ends at its prompt end,
    // the state the conversation's next turn resumes from when its client replaces the reply; without it that state went
    // with the covered archive once the snapshot store had dropped its copy (64 sessions: ~1 in 3 turns at 8-10K)
    for (auto it : superseded)
        if (it->ram && it->n < n && it->n >= 512 && !have(it->n)) {
            ArchSub x{it->n, {}, it->ram, true};
            for (int r = 0; r < ng; r++) x.src.push_back(it->ram->at(r).get());
            subs.push_back(std::move(x));
        }
    // the system-prompt state may only be in an archive this one does not cover (the conversation that was restored from
    // it, a branch of its own) or in the pinned prefix: it is a prefix of this conversation all the same. Only for what can
    // reach a file (split 0; an attached conversation resumes from the prefix itself). RAM before a file at one position.
    if (!q.split) {
        int sys_pos = 0;
        for (auto& x : subs)
            if (x.pos <= q.hint) sys_pos = std::max(sys_pos, x.pos);
        struct Cand { int pos; bool ram; std::list<KvArchive>::iterator it; int si; };
        std::vector<Cand> cands;
        auto usable = [&](std::list<KvArchive>::iterator it, int p) {
            return p > sys_pos && p <= q.hint && p < n && std::equal(it->toks.begin(), it->toks.begin() + p, q.seq.begin());
        };
        for (auto it = archives_.begin(); it != archives_.end(); ++it) {
            if (it->sk != q.sk) continue;
            if (!it->ram && !arch_file_ready(*it)) continue;  // (rereview L3: no wait on another conversation's write)
            if (it->pinned && it->ram && usable(it, it->n)) cands.push_back({it->n, true, it, -1});
            for (size_t si = 0; si < it->subs.size(); si++)
                if (usable(it, it->subs[si])) cands.push_back({it->subs[si], (bool)it->ram, it, (int)si});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.pos != b.pos ? a.pos > b.pos : a.ram > b.ram; });
        for (auto& c : cands) {
            if (c.si < 0) {  // a pinned prefix: its state comes first in its buffer
                ArchSub x{c.pos, {}, c.it->ram, false};
                for (int r = 0; r < ng; r++) x.src.push_back(c.it->ram->at(r).get());
                subs.push_back(std::move(x));
                break;
            }
            if (add_sub(c.it, c.si)) break;
        }
    }
    std::sort(subs.begin(), subs.end(), [](const ArchSub& a, const ArchSub& b) { return a.pos > b.pos; });
    // [q27-park-arch] an archive attached to a shared prefix restores only from that prefix's pinned host copy (it is
    // skipped without one), which holds the state at its end: a state at or below the split is a duplicate of it
    if (q.split > 0)
        subs.erase(std::remove_if(subs.begin(), subs.end(), [&](const ArchSub& x) { return x.pos <= q.split; }), subs.end());
    // the newest arch_subs_ (the prompt end of the last turn first); past the cap the system-prompt state (split 0) stays
    // too (in place of the last one at kMaxSubs, the file format's limit)
    if ((int)subs.size() > arch_subs_) {
        auto sys = q.split == 0 ? std::find_if(subs.begin(), subs.end(), [&](const ArchSub& x) { return x.pos <= q.hint; })
                                : subs.end();
        const bool keep_sys = sys != subs.end() && sys - subs.begin() >= arch_subs_;
        const int at = arch_subs_ < kMaxSubs ? arch_subs_ : kMaxSubs - 1;
        if (keep_sys && sys - subs.begin() > at) subs[at] = std::move(*sys);  // (at its place already: no self-move)
        subs.resize(keep_sys ? at + 1 : arch_subs_);
    }
    return subs;
}

// The archive budget is short, so making room may take an archive these states are in: copy them out, so that its memory
// really goes before the new archive is allocated.
void Engine::stage_subs(std::vector<ArchSub>& subs) {
    const int ng = workers_.size();
    for (auto& x : subs) {
        if (!x.whole) continue;
        auto own = std::make_shared<Bufs>(&hpool_);
        for (int r = 0; r < ng; r++) {
            const size_t sb = workers_[r]->snapshot_bytes();
            own->add(sb);
            memcpy(own->back().get(), x.src[r], sb);
            x.src[r] = own->back().get();
        }
        x.hold = std::move(own);
        x.whole = false;
    }
}

// Save the selected slot's context (KV of [0, pos) and the delta-net state at pos, plus the
// states of up to kMaxSubs checkpoints inside it) before the slot is overwritten.
void Engine::archive_slot(int slot, bool force) {
    Seq& q = seqs_[slot];
    const int n = q.pos;
    if (bg_.slot == slot && bg_.n == n) {  // partly archived in the background: finish it
        bg_finish(true);
        return;
    }
    if (bg_.slot == slot) {  // content changed since: start over
        archive_used_ -= bg_.a.total;
        bg_ = BgArchive{};
    }
    // force (pause_slot): any length, and only an archive ending exactly at pos holds its state
    if ((n < archive_min_ && !force) || archive_budget_ == 0 || (force && n <= q.split)) return;
    for (auto& a : archives_)  // (rereview L4: an archive without memory whose write failed holds nothing)
        if (a.sk == q.sk && (force ? a.n == n && a.split == q.split && a.ram : a.n >= n && arch_present(a)) &&
            std::equal(q.seq.begin(), q.seq.begin() + n, a.toks.begin())) {
            a.used = ++tick_;  // already archived
            a.last_s = std::max(a.last_s, q.last_s);
            return;
        }
    const int ng = workers_.size();
    std::vector<ArchSub> subs = arch_nosubs_ ? std::vector<ArchSub>{} : archive_subs(q, n);  // (park: the end state only)
    KvArchive a;
    a.sk = q.sk;
    a.split = q.split;  // rows [0, split) stay with the shared prefix (named by the tokens)
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(a.split, n) + subs.size() * workers_[r]->snapshot_bytes());
        a.total += a.sizes.back();
    }
    if (archive_used_ + a.total > ram_budget()) stage_subs(subs);
    if (a.total > archive_budget_ || !ram_fits(a.total) || !ram_make_room(a.total, q.prio)) {
        if (pool_log_) printf("archive: no room for %d tokens prio %d (%.2f GB)\n", n, q.prio, a.total / 1e9), fflush(stdout);
        return;
    }
    if (pool_log_)
    {
        std::string at;
        for (auto& x : subs) at += " " + std::to_string(x.pos);
        printf("archive: slot %d %d tokens prio %d, %zu checkpoints (at%s), %.2f GB (used %.2f of %.2f GB)\n", slot, n, q.prio,
               subs.size(), at.c_str(), a.total / 1e9, (archive_used_ + a.total) / 1e9, archive_budget_ / 1e9), fflush(stdout);
    }
    a.prio = q.prio;
    a.last_s = q.last_s;
    a.plen = q.plen;
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    for (auto& x : subs) a.subs.push_back(x.pos);
    for (int r = 0; r < ng; r++)
        for (size_t si = 0; si < subs.size(); si++)
            memcpy(a.ram->at(r).get() + workers_[r]->archive_bytes(a.split, n) + si * workers_[r]->snapshot_bytes(),
                   subs[si].src[r], workers_[r]->snapshot_bytes());
    subs.clear();
    a.toks.assign(q.seq.begin(), q.seq.begin() + n);
    a.n = n;
    FilePlan fp;
    // this archive covers them (found again: ram_make_room may have dropped some of them)
    // (disk_review2 H1) the eager queue full: this archive gets no file now, so the covered ones keep theirs
    drop_covered(q.sk, q.seq.data(), n, ~0ull, !disk_dir_.empty() && (!file_plan(a, fp) || eager_full()));
    a.born = a.used = ++tick_;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->archive_xfer(slot, a.split, n, n, &b, kArchiveChunk, true, true);
    });
    archive_used_ += a.total;
    archives_.push_back(std::move(a));
    // (steered conversations stay in host memory: the disk cache has no steering key; one attached to a shared prefix is
    // written flat, gh47)
    if (!disk_dir_.empty()) disk_enqueue(archives_.back());
    disk_flush_covered();
}

// Prepare the archive of an idle slot for incremental copying (pieces copied by archive_more).
bool Engine::bg_prepare(int slot) {
    Seq& q = seqs_[slot];
    const int n = q.pos;
    const int ng = workers_.size();
    BgArchive b;
    b.slot = slot;
    b.n = n;
    // optional (the conversation stays in its slot): evicts only what goes before it, so never a newer conversation. The
    // rows alone must fit before any state is gathered or copied (review M2: a refusal costs nothing)
    const qe_arch::Rank me{q.last_s, tick_ + 1};
    {
        size_t rows = 0;
        for (int r = 0; r < ng; r++) rows += workers_[r]->archive_bytes(q.split, n);
        if (rows > archive_budget_ || !ram_fits(rows, &me)) return false;
    }
    // the checkpoints of what bg_finish will drop, too (as in archive_slot)
    std::vector<ArchSub> subs = archive_subs(q, n);
    b.born = tick_;
    KvArchive& a = b.a;
    a.sk = q.sk;
    a.split = q.split;
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(a.split, n) + subs.size() * workers_[r]->snapshot_bytes());
        a.total += a.sizes.back();
    }
    if (a.total > archive_budget_ || !ram_fits(a.total, &me)) return false;  // (with the states: still nothing copied)
    if (archive_used_ + a.total > ram_budget()) stage_subs(subs);
    if (!ram_make_room(a.total, q.prio)) return false;
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    for (auto& x : subs) a.subs.push_back(x.pos);
    for (int r = 0; r < ng; r++)
        for (size_t si = 0; si < subs.size(); si++)
            memcpy(a.ram->at(r).get() + workers_[r]->archive_bytes(a.split, n) + si * workers_[r]->snapshot_bytes(),
                   subs[si].src[r], workers_[r]->snapshot_bytes());
    a.toks.assign(q.seq.begin(), q.seq.begin() + n);
    a.n = n;
    a.prio = q.prio;
    a.plen = q.plen;
    b.piece.assign(ng, 0);
    archive_used_ += a.total;  // reserved now (ram_make_room made room for it)
    bg_ = std::move(b);
    return true;
}

// Copy the remaining pieces (all of them, or about `budget` bytes per GPU) of the background
// archive; registers it when complete.
void Engine::bg_finish(bool all) {
    if (bg_.slot < 0) return;
    const size_t budget = ~(size_t)0;
    (void)all;
    const int keep = cur_;
    if (cur_ != bg_.slot) use_slot(bg_.slot);
    finish_for(bg_.slot);
    KvArchive& a = bg_.a;
    pool_->run([&](int r) {
        if (bg_.piece[r] < 0) return;
        void* b = a.ram->at(r).get();
        bg_.piece[r] = workers_[r]->archive_xfer(bg_.slot, a.split, a.n, a.n, &b, kArchiveChunk, true, true,
                                                 bg_.piece[r], budget);
    });
    if (keep != cur_) use_slot(keep);
    if (std::all_of(bg_.piece.begin(), bg_.piece.end(), [](int p) { return p < 0; })) {
        // archives this one covers go (as in archive_slot), but not one made since bg_prepare
        FilePlan fp;
        drop_covered(a.sk, a.toks.data(), a.n, bg_.born, !disk_dir_.empty() && (!file_plan(a, fp) || eager_full()));
        a.born = a.used = ++tick_;
        a.last_s = seqs_[bg_.slot].last_s;
        if (pool_log_)
            printf("archive: slot %d %d tokens prio %d in the background, %zu checkpoints, %.2f GB (used %.2f of %.2f GB)\n",
                   bg_.slot, a.n, a.prio, a.subs.size(), a.total / 1e9, archive_used_ / 1e9, archive_budget_ / 1e9), fflush(stdout);
        archives_.push_back(std::move(a));
        if (!disk_dir_.empty()) disk_enqueue(archives_.back());
        disk_flush_covered();
        bg_ = BgArchive{};
    }
}

bool Engine::archive_more(size_t budget) {
    mem_pressure();  // (the server archives while idle without calling mem_guard: the policy is stepped here too)
    // host memory pressure: no new optional copy (one already prepared goes on: its memory is taken); the C API says
    // "not now" (2) so the server asks again after the pressure (qe_archive_more)
    if (qe_memp::holding() && bg_.slot < 0) return true;
    static const size_t min_bytes = 1 << 20;
    if (budget < min_bytes) budget = min_bytes;
    if (bg_.slot < 0) {
        // the longest idle conversation (its eviction would block a request the longest; no prio
        // order, user decision 2026-11-12), skipping what is archived already; when its write is
        // refused (it may evict only what is older than itself), the next one (review M2)
        std::vector<int> cands;
        for (size_t j = 0; j < seqs_.size(); j++) {
            const Seq& q = seqs_[j];
            if (q.active || q.pos < archive_min_ || pf_of(j)) continue;
            bool have = false;
            for (auto& a : archives_)
                if (a.sk == q.sk && a.n >= q.pos && arch_present(a) &&
                    std::equal(q.seq.begin(), q.seq.begin() + q.pos, a.toks.begin())) { have = true; break; }
            if (have) continue;
            cands.push_back((int)j);
        }
        if (qe_pool::longest_accepted(cands, [&](int j) { return seqs_[j].pos; }, [&](int j) { return bg_prepare(j); }) < 0)
            return true;
    }
    const int slot = bg_.slot;
    const int keep = cur_;
    if (cur_ != slot) use_slot(slot);
    finish_for(slot);
    KvArchive& a = bg_.a;
    pool_->run([&](int r) {
        if (bg_.piece[r] < 0) return;
        void* b = a.ram->at(r).get();
        bg_.piece[r] = workers_[r]->archive_xfer(slot, a.split, a.n, a.n, &b, kArchiveChunk, true, true,
                                                 bg_.piece[r], budget);
    });
    if (keep != cur_) use_slot(keep);
    if (std::all_of(bg_.piece.begin(), bg_.piece.end(), [](int p) { return p < 0; })) bg_finish(true);
    return false;
}

// Pin the state of the selected slot at pos (a prefix shared by conversations of one kind: the
// end of the system prompt and tools) as a host copy outside the archive LRU. Within
// QE_PREFIX_GB: the least recently used pinned prefix gives way (no prio order, user decision 2026-11-12).
void Engine::pin_prefix(int slot, int pos, unsigned long long affinity) {
    Seq& q = seqs_[slot];
    if (pos < 256 || prefix_budget_ == 0 || q.split > 0) return;  // attached: its prefix exists
    const PrefillState* p = pf_of(slot);
    const int* ids = p ? p->ids.data() : q.seq.data();
    for (auto& a : archives_)
        if (a.pinned && a.sk == q.sk && a.n == pos && std::equal(ids, ids + pos, a.toks.begin())) {
            a.used = ++tick_;
            a.affinity = affinity;
            return;
        }
    const int ng = workers_.size();
    KvArchive a;
    for (int r = 0; r < ng; r++) {
        a.sizes.push_back(workers_[r]->archive_bytes(0, pos));
        a.total += a.sizes.back();
    }
    if (a.total > prefix_budget_) return;
    while (prefix_used_ + a.total > prefix_budget_) {
        auto v = archives_.end();
        for (auto it = archives_.begin(); it != archives_.end(); ++it)
            if (it->pinned && !it->hold && (v == archives_.end() || it->used < v->used))
                v = it;
        if (v == archives_.end()) return;
        prefix_gone(*v);
        prefix_used_ -= v->total;
        archives_.erase(v);
    }
    a.ram = std::make_shared<Bufs>(&hpool_);
    for (size_t sz : a.sizes) a.ram->add(sz);
    a.toks.assign(ids, ids + pos);
    a.n = pos;
    a.used = ++tick_;
    a.prio = q.prio;
    a.pinned = true;
    a.affinity = affinity;
    a.sk = q.sk;
    pool_->run([&](int r) {
        void* b = a.ram->at(r).get();
        workers_[r]->archive_xfer(slot, 0, pos, pos, &b, kArchiveChunk, true, true);
    });
    prefix_used_ += a.total;
    if (pool_log_)
        printf("archive: pinned prefix %d tokens of slot %d (%.2f GB, pinned %.2f of %.2f GB)\n", pos, slot, a.total / 1e9,
               prefix_used_ / 1e9, prefix_budget_ / 1e9), fflush(stdout);
    archives_.push_back(std::move(a));
    // the shared region: a copy of the rows on the GPU (other slots attach to it instead of
    // copying the prefix into their own regions)
    if (share_prefix_ && find_prefix(ids, pos, q.sk) < 0) {
        std::vector<int> protect = {slot};
        const size_t off = prefix_room(pos, protect);
        if (off == ~(size_t)0) return;
        GpuPrefix p;
        p.toks.assign(ids, ids + pos);
        p.n = pos;
        p.sk = q.sk;
        p.off = off;
        p.used = ++tick_;
        pool_->run([&](int r) { workers_[r]->copy_keys(q.off, rows_of(q), 0, off, pos, 0, 0, pos); });
        if (pool_log_) printf("pool: prefix %d tokens shared at %zu\n", pos, off), fflush(stdout);
        pres_.push_back(std::move(p));
    }
}

// the pinned archive holding the rows [0, split) an archive refers to (nullptr: none, so the
// archive cannot be restored)
const Engine::KvArchive* Engine::prefix_host(const KvArchive& a) const {
    if (!a.split) return &a;
    for (auto& x : archives_)
        if (x.pinned && x.ram && x.sk == a.sk && x.n == a.split && std::equal(x.toks.begin(), x.toks.end(), a.toks.begin())) return &x;
    return nullptr;
}

int Engine::archive_coverage(const int* ids, int n) const {
    int best = 0;
    const long long sk = steer_key();
    for (auto& a : archives_) {
        if (a.sk != sk || (!a.ram && a.path.empty())) continue;
        if (a.split && !prefix_host(a)) continue;
        const int l = lcp_of(a.toks, ids, n);
        if (a.n < n && l >= a.n) best = std::max(best, a.n);
        else
            for (int s : a.subs)
                if (s <= l && s < n) best = std::max(best, s);
    }
    return best;
}

// The position start() would resume this prompt from (see start_begin): the live state of a
// slot it extends, else the longest snapshot whose KV some slot holds, else an archive.
int Engine::probe_cached(const int* ids, int n) const {
    int best = 0;
    const long long sk = steer_key();  // (the selection set before this request's start, when the caller set it)
    for (auto& q : seqs_)
        if (q.sk == sk && q.pos > 0 && q.pos < n && !q.active && lcp_of(q.seq, ids, n) == q.pos) best = std::max(best, q.pos);
    if (best) return best;
    for (auto& s : snaps_) {
        if (s.sk != sk || s.pos >= n || s.pos <= best || lcp_of(s.toks, ids, n) < s.pos) continue;
        bool held = false;
        for (auto& q : seqs_)
            if (q.pos >= s.pos && lcpk(q.seq, q.sk, sk, ids, n) >= s.pos) { held = true; break; }
        if (!held)
            for (auto& a : archives_)
                if (a.n >= s.pos && lcpk(a.toks, a.sk, sk, ids, n) >= s.pos) { held = true; break; }
        if (held) best = s.pos;
    }
    return std::max(best, archive_coverage(ids, n));
}

// Write an archive to the disk cache in the background.
// No new file took them over (not written to disk, or too big): the covered files go now.
void Engine::disk_flush_covered() {
    for (auto& [p, sz] : covered_files_) {
        unlink(p.c_str());
        disk_covered_ -= sz;
    }
    covered_files_.clear();
}

// [gh47] The file of an archive: an unsplit one as it is in memory; one attached to a shared prefix (split > 0) flat, as
// the unsplit archive of the same conversation would be (rows [0, split) from the pinned prefix's host copy, so the file
// alone restores it after a restart), with the state at the split (the system-prompt end, the pinned copy's state) as one
// more checkpoint within kMaxSubs, so a new conversation of that kind resumes from any of these files too. Same format.
bool Engine::file_plan(const KvArchive& a, FilePlan& p) const {
    if (a.sk >= 0) return false;  // (steered: the disk cache has no steering key)
    if (a.split > 0 && a.n <= a.split) return false;  // (review gh47-L2: no own rows; archive_flat needs split < n)
    p = FilePlan{};
    p.keep = (int)a.subs.size();
    p.subs = a.subs;
    if (a.split > 0) {
        if (!(p.pre = prefix_host(a)) || !p.pre->ram) return false;  // (its rows are gone: no restore either)
        if (std::find(a.subs.begin(), a.subs.end(), a.split) == a.subs.end()) {  // (archive_subs drops those <= split)
            p.keep = std::min(p.keep, kMaxSubs - 1);  // (the oldest own one gives way: the file format's limit)
            p.subs.resize(p.keep);
            p.subs.push_back(a.split);
        }
    }
    for (size_t r = 0; r < workers_.size(); r++) {
        p.sizes.push_back(a.split > 0 ? workers_[r]->archive_bytes(0, a.n) + p.subs.size() * workers_[r]->snapshot_bytes()
                                      : a.sizes[r]);
        p.total += p.sizes.back();
    }
    return p.total <= disk_budget_;
}

bool Engine::eager_full() {
    if (!disk_eager_ || persisting_) return false;
    size_t live = 0;
    std::lock_guard<std::mutex> l(disk_mu_);
    for (auto& q : disk_q_) {
        std::lock_guard<std::mutex> l2(q.st->mu);
        live += !q.st->cancel;
    }
    return qe_disk::full(live, eager_cap_);
}

void Engine::disk_enqueue(KvArchive& a) {
    FilePlan fp;
    if (!file_plan(a, fp)) return;
    if (eager_full()) {  // [disk-eager review M3] the queue cap (persist() writes the skipped ones)
        a.disk_skip = true;
        if (pool_log_) printf("disk cache: eager queue full (%zu), %d tokens not written until the persist\n", eager_cap_, a.n), fflush(stdout);
        return;
    }
    a.disk_skip = false;
    disk_make_room(fp.total);  // (files only: never the pinned prefix fp.pre)
    char name[64];
    snprintf(name, sizeof name, "/%016llx_%d.qkv", (unsigned long long)fnv64(a.toks.data(), a.n), a.n);
    a.path = disk_dir_ + name;
    a.disk = std::make_shared<DiskState>();
    disk_used_ += fp.total;
    DiskJob j;
    j.ram = a.ram;
    j.sizes = fp.sizes;
    j.path = a.path;
    if (fp.pre) {  // the file's sections as pieces of the two copies (the writer holds both: the prefix may go meanwhile)
        j.pre = fp.pre->ram;
        for (size_t r = 0; r < workers_.size(); r++) {
            std::vector<Worker::FlatPiece> v;
            workers_[r]->archive_flat(a.split, a.n, v);
            const size_t sb = workers_[r]->snapshot_bytes(), own = workers_[r]->archive_bytes(a.split, a.n);
            for (int si = 0; si < fp.keep; si++) v.push_back({false, own + si * sb, sb});
            if ((int)fp.subs.size() > fp.keep) v.push_back({true, 0, sb});  // the pinned copy's state (at split)
            j.flat.push_back(std::move(v));
        }
        a.fsizes = fp.sizes;
        a.fsubs = fp.subs;
        a.ftotal = fp.total;
    }
    j.st = a.disk;
    j.covered = std::move(covered_files_);
    covered_files_.clear();
    std::vector<char>& h = j.header;
    h.insert(h.end(), kArchMagic, kArchMagic + 8);
    put(h, (uint32_t)fingerprint_.size());
    h.insert(h.end(), fingerprint_.begin(), fingerprint_.end());
    put(h, (int32_t)a.n);
    put(h, (uint32_t)fp.subs.size());
    for (int p : fp.subs) put(h, (int32_t)p);
    put(h, (uint32_t)fp.sizes.size());
    for (size_t sz : fp.sizes) put(h, (uint64_t)sz);
    // checksums (filled by the writer): per GPU section, the KV rows, then each delta-net state (a state is read alone)
    const uint32_t nh = (uint32_t)(fp.sizes.size() * (1 + fp.subs.size()));
    put(h, nh);
    j.hash_off = h.size();
    h.resize(h.size() + (size_t)nh * 8, 0);
    j.ns = (int)fp.subs.size();
    for (auto& w : workers_) j.snb.push_back(w->snapshot_bytes());
    put(h, arch_hdr_hash(a.n, fp.subs, a.toks.data()));  // (review L5) the token ids / positions are checked at the index too
    const char* t = (const char*)a.toks.data();
    h.insert(h.end(), t, t + (size_t)a.n * 4);
    a.data_off = h.size();
    {
        std::lock_guard<std::mutex> l(disk_mu_);
        disk_q_.push_back(std::move(j));
    }
    disk_cv_.notify_all();
}

void Engine::disk_writer() {
    std::vector<std::pair<std::string, size_t>> covered;  // superseded files (bytes): deleted once a newer archive's file exists
    std::vector<char> stage;  // [gh47] staging of flat sections (allocated at the first one)
    while (true) {
        DiskJob j;
        {
            std::unique_lock<std::mutex> l(disk_mu_);
            disk_cv_.wait(l, [&] { return disk_stop_ || !disk_q_.empty(); });
            if (disk_q_.empty()) return;  // stopping with nothing left to write
            j = std::move(disk_q_.front());
            disk_q_.pop_front();
            disk_busy_++;
            disk_cur_path_ = j.path;
        }
        // (open_findings DK-CANCEL) a cancel (disk_forget: the archive was superseded or dropped) is seen between pieces
        // of kDiskPiece bytes, so a superseded file stops early and frees its memory and the queue
        auto cancelled = [&] { std::lock_guard<std::mutex> l(j.st->mu); return j.st->cancel; };
        constexpr size_t kDiskPiece = (size_t)64 << 20;
        covered.insert(covered.end(), j.covered.begin(), j.covered.end());
        auto drop_carried = [&] {  // the superseded files go (never the path just written: the same tokens and length)
            for (auto& [p, sz] : covered) {
                if (p != j.path) unlink(p.c_str());
                disk_covered_ -= sz;
            }
            covered.clear();
        };
        bool ok = false;
        const std::string tmp = j.path + ".tmp";
        std::vector<uint64_t> hs;
        bool stop = cancelled();
        for (size_t r = 0; r < j.sizes.size() && !stop && !j.pre; r++) {  // (open_findings DK-L6) payload checksums
            const char* p = j.ram->at(r).get();
            const size_t sb = j.snb[r], kv = j.sizes[r] - (size_t)j.ns * sb;
            if ((stop = cancelled())) break;
            hs.push_back(arch_hash(p, kv));
            for (int si = 0; si < j.ns; si++) hs.push_back(arch_hash(p + kv + si * sb, sb));
        }
        if (!stop && hs.size() * 8 + j.hash_off <= j.header.size())
            memcpy(j.header.data() + j.hash_off, hs.data(), hs.size() * 8);
        else
            stop = true;
        // [gh47] a split archive's file: each GPU section assembled from the two copies (archive_flat pieces) through a
        // staging buffer of kDiskPiece bytes (a multiple of 32, the checksum's block), each region (the KV rows, then each
        // state) hashed as it goes out; hs: the checksums in the header's order
        auto write_flat = [&](FILE* f) {
            if (stage.size() != kDiskPiece) stage.resize(kDiskPiece);
            hs.clear();
            for (size_t r = 0; r < j.sizes.size(); r++) {
                const size_t sb = j.snb[r];
                size_t fill = 0, done = 0, end = j.sizes[r] - (size_t)j.ns * sb;
                ArchHash hz;
                for (const Worker::FlatPiece& pc : j.flat[r]) {
                    const char* src = (pc.pre ? j.pre : j.ram)->at(r).get() + pc.off;
                    for (size_t o = 0; o < pc.len;) {
                        const size_t c = std::min(pc.len - o, stage.size() - fill);
                        memcpy(stage.data() + fill, src + o, c);
                        fill += c, o += c, done += c;
                        if (done == end) {  // a region ends: its checksum, the next region from a fresh hash
                            hs.push_back(hz.final(stage.data(), fill));
                            hz = ArchHash{};
                            end += sb;
                        } else if (fill == stage.size()) {
                            hz.update(stage.data(), fill);
                        } else {
                            continue;
                        }
                        if (cancelled() || fwrite(stage.data(), 1, fill, f) != fill) return false;
                        fill = 0;
                    }
                }
                if (done != j.sizes[r] || fill) return false;
            }
            return hs.size() == j.sizes.size() * (1 + (size_t)j.ns);
        };
        // one write: .tmp, synced, renamed under the state lock (a cancel after the rename leaves the archive's path to
        // disk_forget); last: the archive's state is final here
        auto attempt = [&](bool last) {
            bool w = false;
            if (FILE* f = stop ? nullptr : fopen(tmp.c_str(), "wb")) {
                w = fwrite(j.header.data(), 1, j.header.size(), f) == j.header.size();
                if (j.pre) {  // [gh47] flat: hashed as written, the checksums into the header after
                    w = w && write_flat(f) && hs.size() * 8 + j.hash_off <= j.header.size() &&
                        fseek(f, (long)j.hash_off, SEEK_SET) == 0 && fwrite(hs.data(), 8, hs.size(), f) == hs.size();
                } else {
                for (size_t r = 0; w && r < j.sizes.size(); r++)
                    for (size_t o = 0; w && o < j.sizes[r]; o += kDiskPiece) {
                        const size_t len = std::min(kDiskPiece, j.sizes[r] - o);
                        w = !cancelled() && fwrite(j.ram->at(r).get() + o, 1, len, f) == len;
                    }
                }
                // (DK-L6) on the drive before the rename: a power loss leaves the old file or a .tmp, never a short new file
                w = w && fflush(f) == 0 && fdatasync(fileno(f)) == 0;
                w = (fclose(f) == 0) && w;
            }
            std::lock_guard<std::mutex> l(j.st->mu);
            if (w && !j.st->cancel) w = rename(tmp.c_str(), j.path.c_str()) == 0;
            else w = false;
            if (w) {  // (review L9) the rename on the drive before drop_carried unlinks the superseded file
                const int dfd = open(disk_dir_.c_str(), O_RDONLY | O_DIRECTORY);
                if (dfd >= 0) {
                    fsync(dfd);
                    close(dfd);
                }
            }
            if (!w) unlink(tmp.c_str());
            if (w || last || j.st->cancel) {
                j.st->ok = w;
                if (w) j.st->hash = hs;
                j.st->done = true;
                if (!w && !j.st->cancel) fprintf(stderr, "disk cache: write failed: %s\n", j.path.c_str());
            }
            return w;
        };
        ok = attempt(covered.empty());
        // (fix_14_15_disk_rereview M1 / L1) a failed write (full drive, I/O error) drops the superseded files it carries, as
        // before the #14 change, which frees their space, and retries once
        if (!ok && !j.st->done) {
            drop_carried();
            ok = attempt(true);
        }
        j.ram.reset();
        j.pre.reset();
        if (ok) drop_carried();  // (a cancelled write passes them on; files left at exit are found at the next start)
        j.st->cv.notify_all();
        {
            std::lock_guard<std::mutex> l(disk_mu_);
            disk_busy_--;
            disk_cur_path_.clear();
        }
        disk_cv_.notify_all();
    }
}

void Engine::disk_wait_idle() {
    std::unique_lock<std::mutex> l(disk_mu_);
    disk_cv_.wait(l, [&] { return disk_q_.empty() && disk_busy_ == 0; });
}

// Bring a disk-only archive back into host memory. false: unreadable (the entry is dropped by
// the caller).
bool Engine::archive_load(KvArchive& a) {
    if (a.ram) return true;
    if (a.path.empty()) return false;
    {
        std::unique_lock<std::mutex> l(a.disk->mu);
        a.disk->cv.wait(l, [&] { return a.disk->done; });
        if (!a.disk->ok) return false;
    }
    const int fd = open(a.path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    auto bufs = std::make_shared<Bufs>(&hpool_);
    std::vector<size_t> off(a.sizes.size());
    for (size_t r = 0, o = a.data_off; r < a.sizes.size(); o += a.sizes[r], r++) {
        bufs->add(a.sizes[r]);
        off[r] = o;
    }
    std::atomic<bool> ok{true};
    const std::vector<uint64_t>& hs = a.disk->hash;  // (written before done; empty: a 0002 file)
    const size_t ns = a.subs.size();
    pool_->run([&](int r) {  // one reader per GPU section (parallel requests to the drive); each piece hashed as it arrives
        char* p = bufs->at(r).get();
        const bool chk = hs.size() == a.sizes.size() * (1 + ns);  // (empty: a 0002 file)
        const size_t sb = workers_[r]->snapshot_bytes(), kv = a.sizes[r] - ns * sb;
        constexpr size_t kPiece = (size_t)64 << 20;  // (a multiple of 32: the hash's block)
        for (size_t q = 0; q <= ns && ok; q++) {  // region q: the KV rows, then each delta-net state
            const size_t b0 = q == 0 ? 0 : kv + (q - 1) * sb, len = q == 0 ? kv : sb;
            ArchHash hz;
            for (size_t o = 0; o < len || len == 0; o += kPiece) {
                const size_t l = std::min(kPiece, len - o);
                if (l && !read_all(fd, p + b0 + o, l, off[r] + b0 + o)) { ok = false; break; }
                if (o + l >= len) {
                    if (chk && hz.final(p + b0 + o, l) != hs[r * (1 + ns) + q]) ok = false;
                    break;
                }
                if (chk) hz.update(p + b0 + o, l);
            }
        }
    });
    close(fd);
    if (!ok) {
        fprintf(stderr, "disk cache: unreadable or checksum mismatch, dropped: %s\n", a.path.c_str());
        return false;
    }
    utimensat(AT_FDCWD, a.path.c_str(), nullptr, 0);  // recently used (LRU across restarts)
    ram_make_room(a.total, a.prio);
    a.ram = bufs;
    archive_used_ += a.total;
    return true;
}

// Disk cache setup: identity of the model / split (archives of another configuration are
// ignored), index of the existing files (LRU order by modification time), writer thread.
void Engine::disk_init() {
    const char* d = env_str("QE_DISK_CACHE");
    if (!d || !*d) return;
    disk_dir_ = d;
    disk_budget_ = (size_t)((env_double("QE_DISK_CACHE_GB", 200.0)) *
                            (1ull << 30));
    mkdir(disk_dir_.c_str(), 0755);
    std::ostringstream fp;
    char rp[PATH_MAX];
    // v3: archives written before the KV-pool compaction fix (23781c9) may hold overwritten rows
    fp << "v3|" << (realpath(model_dir_.c_str(), rp) ? rp : model_dir_.c_str());
    if (env_str("QE_MTP_FILE")) fp << "|mtp:" << env_str("QE_MTP_FILE");
    if (env_str("QE_KV_SCALES")) fp << "|kvs:" << env_str("QE_KV_SCALES");  // FP8 KV scales from a side file
    for (const char* f : {"/model.safetensors", "/model_mtp.safetensors"}) {
        struct stat stt;
        if (stat((model_dir_ + f).c_str(), &stt) == 0) fp << "|" << stt.st_size << ":" << stt.st_mtime;
    }
    fp << "|g" << workers_.size() << "|" << (env_str("QE_SPLIT") ? env_str("QE_SPLIT") : "");
    if (kvs_.on()) fp << "|kvsplit" << kvs_.period << "," << kvs_.a01 << "," << kvs_.a12;
    // the 4-bit format's version: bump it on any change of the rotation signs, the levels / clip set or the nibble order
    // (the archive sizes below only tell the row bytes; review L3)
    if (workers_[0]->kv4()) fp << "|kv4v1";
    {   // RoPE scaling: keys rotated with YaRN (and the states computed under it) never meet native RoPE or another factor
        // (native: no token, so the archives written before keep matching)
        float t[33];
        rope_table_host(cfg_.yarn, cfg_.rope_theta, cfg_.rot_dim, cfg_.native_ctx, t);
        if (cfg_.yarn > 0) {
            char b[96];
            snprintf(b, sizeof b, "|yarn%.17g,%d,%.9g", cfg_.yarn, cfg_.native_ctx, (double)t[32]);
            fp << b;
        }
    }
    for (auto& w : workers_) fp << "|" << w->archive_bytes(0, 1) << "," << w->archive_bytes(0, 2) << "," << w->snapshot_bytes();
    fingerprint_ = fp.str();
    disk_eager_ = env_int("QE_DISK_EAGER", 0) != 0;
    eager_cap_ = (size_t)std::max(1, env_int("QE_DISK_EAGER_Q", 8));
    if (disk_eager_) printf("disk cache: eager (--disk-eager): every conversation is written once archived after a reply\n");

    struct Found { KvArchive a; time_t mt; };
    std::vector<Found> found;
    if (DIR* dir = opendir(disk_dir_.c_str())) {
        while (dirent* e = readdir(dir)) {
            const std::string nm = e->d_name, path = disk_dir_ + "/" + nm;
            if (nm.size() > 4 && nm.compare(nm.size() - 4, 4, ".tmp") == 0) { unlink(path.c_str()); continue; }
            if (nm.size() < 5 || nm.compare(nm.size() - 4, 4, ".qkv") != 0) continue;
            FILE* f = fopen(path.c_str(), "rb");
            if (!f) continue;
            KvArchive a;
            bool ok = false;
            do {
                char mg[8];
                uint32_t fl, ns, ngs;
                int32_t n;
                if (fread(mg, 1, 8, f) != 8) break;
                const bool v3 = memcmp(mg, kArchMagic, 8) == 0;
                if (!v3 && memcmp(mg, kArchMagicV2, 8) != 0) break;
                if (fread(&fl, 4, 1, f) != 1 || fl > 65536) break;
                std::string fps(fl, '\0');
                if (fread(&fps[0], 1, fl, f) != fl || fps != fingerprint_) break;
                if (fread(&n, 4, 1, f) != 1 || n <= 0) break;
                if (fread(&ns, 4, 1, f) != 1 || ns > kMaxSubs) break;
                a.subs.resize(ns);
                if (ns && fread(a.subs.data(), 4, ns, f) != ns) break;
                if (fread(&ngs, 4, 1, f) != 1 || ngs != workers_.size()) break;
                bool sz_ok = true;
                for (uint32_t r = 0; r < ngs; r++) {
                    uint64_t sz;
                    if (fread(&sz, 8, 1, f) != 1) { sz_ok = false; break; }
                    sz_ok &= sz == workers_[r]->archive_bytes(0, n) + ns * workers_[r]->snapshot_bytes();
                    a.sizes.push_back(sz);
                    a.total += sz;
                }
                if (!sz_ok) break;
                std::vector<uint64_t> hs;
                uint64_t hh = 0;
                if (v3) {
                    uint32_t nh;
                    if (fread(&nh, 4, 1, f) != 1 || nh != ngs * (1 + ns)) break;
                    hs.resize(nh);
                    if (fread(hs.data(), 8, nh, f) != nh) break;
                    if (fread(&hh, 8, 1, f) != 1) break;
                }
                a.toks.resize(n);
                if (fread(a.toks.data(), 4, n, f) != (size_t)n) break;
                if (v3 && arch_hdr_hash(n, a.subs, a.toks.data()) != hh) {  // (review L5) a flipped token id: not this prompt
                    fprintf(stderr, "disk cache: header checksum mismatch, skipped: %s\n", path.c_str());
                    break;
                }
                a.n = n;
                a.data_off = ftell(f);
                struct stat stt;
                if (stat(path.c_str(), &stt) != 0 || (size_t)stt.st_size != a.data_off + a.total) break;
                a.path = path;
                a.disk = std::make_shared<DiskState>();
                a.disk->done = a.disk->ok = true;
                a.disk->hash = std::move(hs);
                found.push_back({std::move(a), stt.st_mtime});
                ok = true;
            } while (false);
            fclose(f);
            (void)ok;
        }
        closedir(dir);
    }
    std::sort(found.begin(), found.end(), [](const Found& x, const Found& y) { return x.mt < y.mt; });
    for (auto& fa : found) {
        fa.a.used = ++tick_;
        disk_used_ += fa.a.total;
        archives_.push_back(std::move(fa.a));
    }
    disk_make_room(0);
    printf("disk cache %s: %zu archives, %.1f GB (budget %.0f GB)\n", disk_dir_.c_str(),
           archives_.size(), disk_used_ / 1e9, disk_budget_ / 1e9);
    disk_thread_ = std::thread([this] { disk_writer(); });
}

// Archive every live slot (e.g. before the server exits) and wait until the files are written.
void Engine::persist() {
    finish();
    persisting_ = true;  // [disk-eager] no eager queue cap while persisting
    const int keep = cur_;
    for (int sl = 0; sl < (int)seqs_.size(); sl++)
        if (seqs_[sl].pos >= archive_min_ && !pf_of(sl)) {  // (not a prompt in flight, e.g. a resume prefilled in pieces)
            use_slot(sl);
            archive_slot(sl);
        }
    use_slot(keep);
    if (!disk_dir_.empty()) {
        for (auto& a : archives_)  // [disk-eager] what the eager queue cap skipped
            if (a.disk_skip && a.ram && a.path.empty()) disk_enqueue(a);
        persisting_ = false;
        disk_wait_idle();
    }
    persisting_ = false;
}

void Engine::step(const int* ids, int m, bool want_logits) {
    if (mkv_slot_ == cur_) mkv_catch_up();  // [q27-mtpkv-defer] (review L2: qe_decode / qe_prefill advance pos)
    Seq& q = seqs_[cur_];
    if (q.pos + m > q.max_t) CHECK(ensure_cap(cur_, std::min(q.pos + m + 1, max_ctx_)), "KV pool full");
    CHECK(q.pos + m <= q.max_t, "context full");
    const int pos = q.pos;
    const unsigned* mh = q.constrained ? mask_buffer(cur_) : nullptr;
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        if (mh) w.upload_mask(cur_, mh);
        CUDA_CHECK(cudaMemcpyAsync(w.tokens_, ids, m * 4, cudaMemcpyHostToDevice, w.stream));
        CUDA_CHECK(cudaMemcpyAsync(w.pos_, &pos, 4, cudaMemcpyHostToDevice, w.stream));
        w.set_pf_p0(pos);
        w.lsa_step(cur_, pos);  // (no stale LSA bit from another slot's request)
        if (m <= kMaxGemvTokens) w.run(m, want_logits);
        else w.forward(m, want_logits);
        CUDA_CHECK(cudaStreamSynchronize(w.stream));
    });
    q.pos += m;
    last_rows_ = m <= kMaxGemvTokens ? m : 1;
}

int Engine::prefill(const int* ids, int n) {
    pool_->run([&](int r) { workers_[r]->set_in_pf(true); });  // (the exchange: the device set, as prefill_chunk)
    for (int i = 0; i < n; i += kChunk) {
        const int m = std::min(kChunk, n - i);
        step(ids + i, m, i + m == n);
    }
    pool_->run([&](int r) { workers_[r]->set_in_pf(false); });
    const int m = (n - 1) % kChunk + 1;
    int tok;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaMemcpy(&tok, workers_[0]->out_tok_ + m - 1, 4, cudaMemcpyDeviceToHost));
    return tok;
}

int Engine::decode(int tok) {
    step(&tok, 1, true);
    int out;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaMemcpy(&out, workers_[0]->out_tok_, 4, cudaMemcpyDeviceToHost));
    return out;
}

// ---------------------------------------------------------------- activation steering
long long Engine::steer_key() const {
    if (steer_vec_ < 0) return -1;
    uint32_t b;
    memcpy(&b, &steer_scale_, 4);
    return ((((((long long)steer_vec_ * 2 + steer_mode_) * 64 + steer_lo_) * 64 + steer_hi_)) << 32) | b;
}

void Engine::steer_unkey(long long k, int& vec, int& mode, int& lo, int& hi, float& scale) {
    if (k < 0) { vec = -1; mode = 0; lo = 0; hi = -1; scale = 0.f; return; }
    const uint32_t b = (uint32_t)(k & 0xffffffffu);
    memcpy(&scale, &b, 4);
    long long h = k >> 32;
    hi = (int)(h % 64); h /= 64;
    lo = (int)(h % 64); h /= 64;
    mode = (int)(h % 2);
    vec = (int)(h / 2);
}

int Engine::set_steering(int vec, float scale, int mode, int lo, int hi) {
    if (vec == -2) { vec = steer_def_; scale = 1.f; mode = -1; lo = hi = -1; }
    if (vec < -1 || vec >= (int)steer_.size() || !std::isfinite(scale)) return -1;
    if (vec < 0) {
        steer_vec_ = -1; steer_mode_ = 0; steer_lo_ = 0; steer_hi_ = -1; steer_scale_ = 1.f;
        return 0;
    }
    if (!qsteer::steer_resolve(steer_[vec], mode, lo, hi).empty()) return -1;
    steer_vec_ = vec;
    steer_mode_ = mode;
    steer_lo_ = lo;
    steer_hi_ = hi;
    steer_scale_ = scale;
    return 0;
}

void Engine::steer_slot(int slot) {
    if (steer_.empty() || !workers_[0]->steer_loaded()) return;
    int v, md, lo, hi;
    float sc;
    steer_unkey(seqs_.at(slot).sk, v, md, lo, hi, sc);
    pool_->run([&](int r) { workers_[r]->set_steer_slot(slot, v, md, lo, hi, sc); });  // no-op when unchanged
}

int Engine::capture(const int* ids, int n, int r0, float* out) {
    if (!pfs_.empty() || n <= 0 || r0 < 0 || r0 >= n || n + 2 > max_ctx_) return -1;
    finish();
    const int sv = steer_vec_, sm = steer_mode_, sl = steer_lo_, sh = steer_hi_;
    const float ss = steer_scale_;
    set_steering(-1, 1.f, -1, -1, -1);  // unsteered: the point the vectors will act on
    no_reuse_ = true;
    const int slot = start_begin(ids, n, has_mtp() ? 1 : 0, 0, 0, nullptr, 0, nullptr, 0);
    no_reuse_ = false;
    steer_vec_ = sv, steer_mode_ = sm, steer_lo_ = sl, steer_hi_ = sh, steer_scale_ = ss;
    if (slot < 0) return -1;
    pool_->run([&](int r) { workers_[r]->cap_begin(r0); });
    while (!prefill_more_slot(slot, INT_MAX)) {
    }
    start_finish_slot(slot);
    pool_->run([&](int r) { workers_[r]->cap_end(r == 0 ? out : nullptr); });
    release(slot);
    const size_t L = (size_t)cfg_.layers * cfg_.hidden;
    for (size_t k = 0; k < L; k++) out[k] /= (float)(n - r0);
    return 0;
}

void Engine::set_sampling(float temperature, float top_p, int top_k, float min_p,
                          unsigned long long seed) {
    const bool on = temperature > 0.f;
    SampleParams p{on ? temperature : 1.f, top_p > 0.f && top_p <= 1.f ? top_p : 1.f,
                   top_k > 0 && top_k <= kTopK ? top_k : kTopK, min_p, seed, 0};
    // applied to whichever slot the next start() picks (and to the current one now)
    samp_ = p;
    samp_on_ = on;
    for (auto& w : workers_) w->set_sampling(p, on);
    seqs_[cur_].pen = false;
}

void Engine::set_penalty(float presence, float frequency, const int* seed, int n) {
    pool_->run([&](int r) { workers_[r]->set_penalty(presence, frequency, seed, n); });
    seqs_[cur_].pen = presence != 0.f || frequency != 0.f;
}

void Engine::set_no_lookup(int slot, bool off) {
    if (slot >= 0 && slot < (int)seqs_.size()) seqs_[slot].no_lookup = off;
}

void Engine::take_snapshot(const int* ids, int pos, int kind, int replace) {
    const long long sk = seqs_[cur_].sk;  // the state's steering key: the slot's conversation's
    for (auto& s : snaps_)
        if (s.slot == cur_ && s.sk == sk && s.pos == pos && std::equal(s.toks.begin(), s.toks.end(), ids)) {
            s.used = ++tick_;
            s.kind = std::max(s.kind, kind);
            return;
        }
    Snapshot* s = nullptr;
    // a long prompt's rolling checkpoints: overwrite its own oldest one (position `replace`)
    if (replace > 0)
        for (auto& x : snaps_)
            if (x.slot == cur_ && x.sk == sk && x.pos == replace && x.kind == 0 && std::equal(x.toks.begin(), x.toks.end(), ids)) {
                s = &x;
                break;
            }
    if (s) {
    } else if ((int)snaps_.size() < max_snaps_) {
        std::vector<void*> b;
        {
            std::lock_guard<std::mutex> lk(snap_mu_);
            if (!free_bufs_.empty()) {
                b = std::move(free_bufs_.back());
                free_bufs_.pop_back();
            }
        }
        if (b.empty()) {
            // past the first kSnapBase entries only while the host has room for it (the host-RAM plan does not shrink the
            // store); a failed pin keeps the store at its size instead of ending the process (review H1 / M1)
            size_t tot = 0;
            for (auto& w : workers_) tot += w->snapshot_bytes();
            const bool held = (int)snaps_.size() >= kSnapBase && qe_memp::holding();  // (pressure: no growth now, later again)
            bool ok = (int)snaps_.size() < kSnapBase || (!held && qe_hostmem::headroom() >= 2 * tot);
            for (size_t r = 0; ok && r < workers_.size(); r++) {
                void* p;
                if (cudaHostAlloc(&p, workers_[r]->snapshot_bytes(), cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                } else {
                    b.push_back(p);
                }
            }
            if (!ok && held) {
                b.clear();  // (an entry is reused below; the store's size limit is kept for after the pressure, review F3)
            } else if (!ok) {
                for (void* p : b) cudaFreeHost(p);
                b.clear();
                if (max_snaps_ > (int)snaps_.size())
                    printf("snapshots: host memory short, the store stays at %zu of %d entries\n", snaps_.size(), max_snaps_), fflush(stdout);
                max_snaps_ = (int)snaps_.size();
                // (checkpoints keep at most half of the store that is left: prompt-end states still get entries)
                snap_reserve0_ = std::min(snap_reserve0_, max_snaps_ / 2);
            }
        }
        if (!b.empty()) {
            snaps_.emplace_back();
            s = &snaps_.back();
            s->bufs = std::move(b);
            snap_n_ = (int)snaps_.size();
        }
    }
    if (!s) {  // evict: LRU of the kind at or over its quota (snap_policy.h)
        if (snaps_.empty()) return;  // (a store held at 0 by a failed pin: no state saved)
        s = &snaps_[snap_victim(snaps_, kind, snap_reserve0_, [&](const Snapshot& x) {
            const bool ok = x.slot >= 0 && x.slot < (int)seqs_.size();
            const int end = ok ? std::max(seqs_[x.slot].pos, x.slot == cur_ && pf_of(cur_) ? pf_of(cur_)->n : 0) : 0;
            return (int)(ok && x.pos >= 32768 && x.pos + 8192 >= end);
        })];
    }
    s->slot = cur_;
    s->pos = pos;
    s->kind = kind;
    s->sk = sk;
    s->toks.assign(ids, ids + pos);
    s->used = ++tick_;
    // [q27-snapasync] the copy runs beside the next step of this slot (QE_SNAP_ASYNC=0: synchronous, as before)
    static const bool async = env_int("QE_SNAP_ASYNC", 1) != 0;
    pool_->run([&](int r) {
        if (async) workers_[r]->snapshot_save_async(s->bufs[r]);
        else workers_[r]->snapshot_save(s->bufs[r]);
    });
}

// [q27-snap-demote] a new prompt-end state of a slot: the slot's older prompt-end states that are prefixes of this prompt
// past its system part (the conversation's earlier turns: the old prompt end a replaced reply resumed from, the live end
// and the prompt end before it of a turn that extended its reply) have served and go first when the prompt-end quota is
// full, instead of aging with the live ones. Refreshed / aging, a conversation held two or three recent prompt-end
// states, so 16 conversations on 16 slots filled the 32-entry quota and a turn queued behind ~30 others lost its own
// state (re-prefilled 0.2-7K rows). Kept: PrefillState::keep_from (start_begin); an
// unpark's prefill demotes nothing. Only the eviction order changes.
// QE_SNAP_DEMOTE=0: off
void Engine::demote_spent(const PrefillState& pf, int pos) {
    static const bool on = env_int("QE_SNAP_DEMOTE", 1) != 0;
    if (!on || pf.resume) return;
    const Seq& q = seqs_[pf.slot];
    for (auto& x : snaps_)
        if (x.slot == pf.slot && x.kind == 1 && x.sk == q.sk && x.pos < pos && x.pos > q.hint && x.pos != pf.keep_from &&
            (size_t)x.pos <= pf.ids.size() && std::equal(x.toks.begin(), x.toks.end(), pf.ids.begin()))
            x.used = 0;
}

void Engine::snap_host_wait() {
    for (auto& w : workers_) w->snap_host_wait();
}

// Slot choice: (1) a slot whose live state the prompt extends, (2) the slot with the longest
// reusable snapshot, unless that would overwrite a different conversation's much longer cache,
// (3) the slot that last served the same conversation key, (4) an empty slot (largest first),
// else the slot with the least cached context (prefixes held by other slots are copied over). Slots must have room for the prompt plus a reasonable answer.
int Engine::pick_slot(const int* ids, int n, int k, unsigned long long affinity) {
    // any idle slot fits: regions grow on demand (the pool decides what is evicted). [dyn-slots-r5] lazy: a backed slot only
    // (an unbacked one is taken only by dyn_pick's grow)
    auto fits = [&](const Seq& q, int) {
        return !q.active && n + k + 1 <= max_ctx_ && (!lazy_slots_ || workers_[0]->slot_backed((int)(&q - seqs_.data())));
    };
    pick_own_ = true;  // (steps 1-3: the conversation's own slot)
    const long long sk = steer_key();  // cached states of another steering key are not reusable
    int best = -1;
    for (int i = 0; i < (int)seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (q.sk == sk && q.pos > 0 && q.pos < n && fits(q, 0) && lcp_of(q.seq, ids, n) == q.pos &&
            (best < 0 || q.pos > seqs_[best].pos))
            best = i;
    }
    if (best >= 0) return best;
    int best_r = 0;
    for (int i = 0; i < (int)seqs_.size(); i++) {
        const Seq& q = seqs_[i];
        if (!fits(q, 0)) continue;
        const bool same = (affinity && q.affinity == affinity) || q.affinity == 0;
        const int kv_ok = lcpk(q.seq, q.sk, sk, ids, n);
        for (auto& sn : snaps_)
            if (sn.slot == i && sn.sk == sk && sn.pos <= kv_ok && sn.pos < n && sn.pos > best_r &&
                sn.pos >= 256 && (same || 2 * sn.pos >= q.pos) && lcp_of(sn.toks, ids, n) >= sn.pos) {
                best_r = sn.pos;
                best = i;
            }
    }
    if (best >= 0) return best;
    if (lazy_slots_) {  // [dyn-slots-r5] its key's last slot as below, else the dynamic-slot rule, else the overwrite order below
        if (affinity)
            for (int i = 0; i < (int)seqs_.size(); i++)
                if (seqs_[i].affinity == affinity && fits(seqs_[i], 0) && (best < 0 || seqs_[i].used > seqs_[best].used)) best = i;
        if (best >= 0) return best;
        pick_own_ = false;
        const int d = dyn_pick(n, k);
        if (d >= 0) return d;
    }
    pick_own_ = false;
    for (int extra : {4096, 0}) {
        if (affinity)
            for (int i = 0; i < (int)seqs_.size(); i++)
                if (seqs_[i].affinity == affinity && fits(seqs_[i], extra) &&
                    (best < 0 || seqs_[i].used > seqs_[best].used))
                    best = i;
        if (best >= 0) return best;
        for (int i = 0; i < (int)seqs_.size(); i++)
            if (seqs_[i].used == 0 && fits(seqs_[i], extra) &&
                (best < 0 || seqs_[i].max_t > seqs_[best].max_t))
                best = i;
        if (best >= 0) return best;
        // overwrite the slot whose cached context is cheapest to lose (fewest tokens; ties: least
        // recently used; no prio order, user decision 2026-11-12), so e.g. a waiting agent's long
        // context survives short parallel ones
        for (int i = 0; i < (int)seqs_.size(); i++) {
            const Seq &q = seqs_[i];
            if (!fits(q, extra)) continue;
            const Seq* b = best < 0 ? nullptr : &seqs_[best];
            if (!b || qe_pool::overwrite_first(q.pos, q.used, b->pos, b->used))
                best = i;
        }
        if (best >= 0) return best;
    }
    if (lazy_slots_) return -1;  // [dyn-slots-r5] every backed slot runs and no slot could be backed: the request waits
    CHECK(false, "prompt of %d tokens does not fit any slot", n);
    return 0;
}

void Engine::observe(int kv, int a) {
    if (adapt_ == 2 && kv > 0) {  // all drafts accepted -> longer, early rejection -> shorter
        if (a == kv) k_heur_ = std::min(k_heur_ + 1, k_);
        else if (a + 2 <= kv) k_heur_ = std::max(k_heur_ - 1, 2);
        return;
    }
    // depth i is tried only if drafts 1..i-1 were accepted; only tried depths decay, so the
    // estimates of depths not explored lately stay at their last value instead of the prior
    for (int i = 1; i <= kv; i++) {
        acc_num_[i] *= 0.95;
        acc_den_[i] *= 0.95;
        if (i <= a) {
            acc_num_[i] += 1;
            acc_den_[i] += 1;
        } else {
            acc_den_[i] += 1;
            break;
        }
    }
}

void Engine::observe_time(int buf) {
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, tstart_[buf], emit_ev_[buf]) != cudaSuccess || ms <= 0.f) {
        cudaGetLastError();
        return;
    }
    const double x = buf_kv_[buf], y = ms, d = 0.97;
    // a step whose graph was being captured includes host time: skip it (and other outliers)
    if (buf_captured_[buf]) return;
    double c0 = cost0_, c1 = cost1_;
    if (rs_[0] > 8) {
        const double mx = rs_[1] / rs_[0], my = rs_[3] / rs_[0], var = rs_[2] / rs_[0] - mx * mx;
        if (var > 0.25) c1 = std::min(3.0, std::max(0.2, (rs_[4] / rs_[0] - mx * my) / var));
        c0 = std::max(1.0, my - c1 * mx);
    }
    if (y > 2.0 * (c0 + c1 * x) + 2.0) return;
    for (auto& v : rs_) v *= d;
    rs_[0] += 1; rs_[1] += x; rs_[2] += x * x; rs_[3] += y; rs_[4] += x * y;
}

int Engine::next_k() {
    if (!adapt_ || k_ <= 1) return k_;
    if (adapt_ == 2) return std::min(std::max(k_heur_, 1), k_);
    static const bool measured = env_int("QE_COST_MEASURED", 1);
    double c0 = cost0_, c1 = cost1_;
    if (measured && rs_[0] > 8) {
        const double mx = rs_[1] / rs_[0], my = rs_[3] / rs_[0];
        const double var = rs_[2] / rs_[0] - mx * mx;
        if (var > 0.25) c1 = std::min(3.0, std::max(0.2, (rs_[4] / rs_[0] - mx * my) / var));
        c0 = std::max(1.0, my - c1 * mx);
    }
    double best = 0, prod = 1, e = 1;
    int bk = 1;
    for (int k = 1; k <= k_; k++) {
        // prior: optimistic, slowly decaying with depth, so unexplored depths get tried
        const double prior = 0.9 * pow(0.97, k - 1), w0 = 3.0;
        prod *= (acc_num_[k] + w0 * prior) / (acc_den_[k] + w0);
        e += prod;
        const double score = e / (c0 + c1 * k);
        if (score > best) {
            best = score;
            bk = k;
        }
    }
    return bk;
}

int Engine::start(const int* ids, int n, int k, unsigned long long affinity, int hint) {
    return start_mm(ids, n, k, affinity, hint, nullptr, 0, nullptr, 0);
}

int Engine::start_mm(const int* ids, int n, int k, unsigned long long affinity, int hint,
                     const bf16* img, int img_rows, const int* rope3, int delta) {
    if (start_begin(ids, n, k, affinity, hint, img, img_rows, rope3, delta) < 0) return -1;
    while (!prefill_more(INT_MAX)) {
    }
    return start_finish();
}

// [kb-q27-imgtab] the first gap of img_rows rows of the image table the prefills in flight leave
size_t Engine::img_range(int img_rows, size_t* keep) const {
    std::vector<std::pair<size_t, size_t>> used;
    for (auto& o : pfs_)
        if (o.img_n > 0) used.push_back({(size_t)o.img_base, (size_t)o.img_base + o.img_n});
    std::sort(used.begin(), used.end());
    size_t base = 0;
    for (auto& [a, b] : used) {
        if (base + img_rows <= a) break;
        base = std::max(base, b);
    }
    *keep = 0;  // rows of the table in use by the others
    for (auto& u : used) *keep = std::max(*keep, u.second);
    return base;
}

bool Engine::grow_img_table(size_t cap, size_t keep) {
    bf16* t = nullptr;
    const cudaError_t err = cudaHostAlloc(&t, cap * cfg_.hidden * 2, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        cudaGetLastError();  // (reset the last-error state of the failed call)
        fprintf(stderr, "[qengine] image table: pinning %.1f MB failed: %s\n", cap * cfg_.hidden * 2 / 1e6,
                cudaGetErrorString(err));
        return false;
    }
    if (img_table_ && keep) memcpy(t, img_table_, keep * cfg_.hidden * 2);
    bf16* old = img_table_;
    img_table_ = t;
    img_cap_ = cap;
    pool_->run([&](int r) {
        CUDA_CHECK(cudaSetDevice(workers_[r]->device));
        set_image_table(img_table_);
        set_image_table_spec(img_table_);
    });
    // (after the switch, and once nothing queued on the cards can still read the old table: chunks of the other
    // prefill read the copy; only when the table grows)
    if (old) {
        pool_->run([&](int r) {
            CUDA_CHECK(cudaSetDevice(workers_[r]->device));
            CUDA_CHECK(cudaDeviceSynchronize());
        });
        CUDA_CHECK(cudaFreeHost(old));
    }
    return true;
}

// Prompt prefill in three parts so that a server can run decode steps of other sequences
// between its chunks: start_begin (slot, prompt cache, chunk plan), prefill_more (next chunks),
// start_finish (first token). Returns the slot, -1 if the pool cannot hold the prompt.
int Engine::start_begin(const int* ids, int n, int k, unsigned long long affinity, int hint,
                        const bf16* img, int img_rows, const int* rope3, int delta) {
    // a batched step queued ahead for the running sequences stays: it finishes before this
    // prompt's chunks on the same streams and the next step_batch returns its tokens
    finish_single();
    CHECK((int)pfs_.size() < kMaxPrefills, "start_begin: %zu prefills already in progress", pfs_.size());
    {
        int cnt = 0;
        for (int i = 0; i < n; i++) cnt += ids[i] >= kImgToken;
        CHECK(cnt == img_rows && (!cnt || (img && rope3)), "image rows %d, embeddings %d", cnt,
              img_rows);
    }
    CHECK(k >= 0 && k <= kMaxSpecK, "k=%d (max %d)", k, kMaxSpecK);
    CHECK(n >= 1, "empty prompt");
    if (img_rows > 0) {  // [kb-q27-imgtab] (q27-engine-small review L2): a failed pin fails this start, not the process
        size_t keep = 0;
        const size_t need = img_range(img_rows, &keep) + img_rows;
        if (need > img_cap_ && !grow_img_table(std::max<size_t>(need, 2 * img_cap_), keep) &&
            !grow_img_table(need, keep)) {
            fprintf(stderr, "[qengine] image prompt refused: no pinned host memory for its %d image rows (%.1f MB)\n",
                    img_rows, need * cfg_.hidden * 2 / 1e6);
            return -1;
        }
    }
    if (!has_mtp()) k = 0;
    k_ = k;
    last_copied_ = 0;
    last_from_archive_ = false;
    std::vector<char> was_active(seqs_.size());  // (restored when the start fails for room: review comm F3)
    for (size_t i = 0; i < seqs_.size(); i++) was_active[i] = seqs_[i].active;
    if (!concurrent_)
        for (auto& q : seqs_) q.active = false;
    const int kstart = next_k();  // drafts produced at the end of the prompt
    // QE_TIMING=1: one line per start with the time of each phase (slot choice, archiving the
    // slot's previous context, pool room, cache search, restore copy)
    static const bool timing = env_int("QE_TIMING", 0);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = now();
    const long long sk = steer_key();  // this request's steering (set_steering): its cached states only
    const int slot = pick_slot(ids, n, k, affinity);
    if (slot < 0) {  // [dyn-slots-r5] (lazy slots: none free and none could be backed) the server retries
        if (!concurrent_)
            for (size_t i = 0; i < seqs_.size(); i++) seqs_[i].active = was_active[i];
        return -1;
    }
    if (pf_of(slot)) {  // never expected (release drops an abandoned prompt): its stale prompt must not serve this one
        fprintf(stderr, "[qengine] BUG: slot %d still had a prompt in flight at a new start: dropped\n", slot);
        pfs_.erase(pfs_.begin() + (pf_of(slot) - pfs_.data()));
        seqs_[slot].seq.clear();
        seqs_[slot].pos = 0;
    }
    finish_for(slot);
    const int prev_cur = cur_;
    if (slot != cur_) use_slot(slot);
    const auto t1 = now();
    const int victim = seqs_[slot].pos;
    const int old_plen = seqs_[slot].plen;  // (the slot's last prompt: demote_spent keeps a repeat's resume state)
    {
        // the prompt leaves the slot's content: archive it first. Not when it leaves only inside the reply of the slot's
        // own last prompt (the next turn of the conversation whose client sent another assistant text, or dropped the
        // reasoning): the rows up to there stay in the slot and the prompt-end state is a snapshot, so the copy (the whole
        // conversation, ~45 ms per turn at 5K rows on 2 cards) would only keep the old reply's rows.
        // QE_ARCH_REPLY=0: archive in that case too, as before
        static const bool skip_reply = env_int("QE_ARCH_REPLY", 1) != 0;
        const Seq& v = seqs_[slot];
        const int l = lcpk(v.seq, v.sk, sk, ids, n);
        // (same steering key; review M1: an identical prompt of another conversation that took this slot loses at most
        // that conversation's reply rows, which its next turn recomputes from the shared prompt-end state)
        const bool own = v.sk == sk;
        if (l < v.pos && !(skip_reply && own && v.plen > 1 && l >= v.plen - 1 && v.pos > v.plen)) archive_slot(slot);
    }
    const auto t2 = now();
    for (auto& w : workers_) w->set_sampling(samp_, samp_on_);
    Seq& q = seqs_[slot];
    q.pen = q.no_lookup = false;  // per reply (set_penalty / set_no_lookup after this start)
    if (q.sk != sk) {  // another key: the old content is archived (above) and not reused
        if (workers_[0]->lsa_on() && workers_[0]->lsa_owner() == slot) {  // LSA: the index waits for its key's tokens
            lsa_toks_ = q.seq;
            lsa_sk_ = q.sk;
            for (auto& w : workers_) w->lsa_detach();
        }
        q.pos = 0;
        q.seq.clear();
        q.sk = sk;
    }
    steer_slot(slot);  // the slot's device steering = its conversation's key (stream-ordered, no graph change)
    const unsigned long long prev_aff = q.affinity;
    q.hint = hint;
    q.plen = n;
    q.turns = pick_own_ && victim > 0 ? std::max(1, q.turns) + 1 : 1;  // [dyn-slots-r5] (its own slot again: it came back)
    q.used = ++tick_;
    q.last_s = mono_s();
    q.affinity = affinity;
    q.active = true;
    q.admit = ++tick_;
    q.stale = false;
    q.end = 0;
    q.rlim = 0;
    q.want_drafts = q.no_ahead = false;
    q.drafts.clear();
    q.rb_epoch = -1;
    epoch_++;

    // Prompt cache: the slot's KV caches hold q.seq at positions [0, q.pos). Resume from the
    // live state if the prompt extends it, else from the longest snapshot of this slot still
    // consistent with both the prompt and the KV contents; at least one prompt token is always
    // recomputed for logits.
    const int kv_ok = no_reuse_ ? 0 : lcp_of(q.seq, ids, n);
    int from = 0;
    // slots holding a prefix of the prompt keep their rows while room is made (unless a pinned
    // prefix / archive in host memory covers about as much of it)
    std::vector<int> protect;
    {
        const int covered = archive_coverage(ids, n);
        for (size_t y = 0; y < seqs_.size(); y++)
            if ((int)y != slot && lcpk(seqs_[y].seq, seqs_[y].sk, sk, ids, n) >= std::max(256, covered + 4096)) protect.push_back(y);
    }
    const int need = std::min(n + 2 * kMaxSpecK + 4, max_ctx_);
    pool_->run([&](int r) { workers_[r]->set_rope_delta(delta); });
    // ---- the source of the prompt's cached part (decided before the room is made: the slot's
    // layout - attached to a shared prefix or not - depends on it)
    enum { LIVE, SNAP, OTHER, ATTACH, ARCH, NONE } mode = NONE;
    Snapshot* best = nullptr;
    // cost: 0 this slot / a shared prefix (no copy), 1 other slot, 2 archive in memory, 3 disk
    int best_src = -1, best_pos = 0, best_cost = 0, best_sub = -1, pre = -1;
    KvArchive* best_arch = nullptr;
    const KvArchive* host_pre = nullptr;  // pinned host copy of the archive's prefix rows
    // the archives restored from stay until the copy is done: materialize_prefix / ensure_cap
    // may evict other slots, whose archiving makes room by dropping (or superseding) archives
    struct Hold {
        const KvArchive* a[2] = {nullptr, nullptr};
        void add(const KvArchive* x) { x->hold++; (a[0] ? a[1] : a[0]) = x; }
        ~Hold() { for (auto x : a) if (x) x->hold--; }
    } held;
    const char* src = "live";
    const auto t3 = now();
    if (kv_ok == q.pos && q.pos > 0 && q.pos < n) {
        from = q.pos;
        mode = LIVE;
        // The state at the live end (prompt + reply) before this turn extends it: a fork of the
        // conversation (Claude Code's subagent-progress summary: the same history plus a short
        // question, arriving right after the reply) or the conversation's own next turn when
        // the fork took this slot first resumes from here instead of recomputing the reply.
        if (!resume_mode_) take_snapshot(ids, from, 1);  // kept like a prompt end (the conversation's next turn)
    } else if (!no_reuse_) {
        // Longest snapshot (of any slot) of a prefix of the prompt whose KV entries some slot
        // still holds: this slot itself (no copy), or another one (KV prefix copied over, e.g.
        // parallel subagents sharing the system prompt and tools); else an archive.
        auto consider = [&](int pos, int cost, Snapshot* sn, int src, KvArchive* ar, int sub = -1) {
            if (pos <= 0 || pos >= n) return;
            if (pos < best_pos || (pos == best_pos && cost >= best_cost && (best || best_arch))) return;
            best_pos = pos; best_cost = cost; best = sn; best_src = src; best_arch = ar; best_sub = sub;
        };
        auto arch_cost = [&](const KvArchive& a) { return a.pinned && share_prefix_ ? 0 : a.ram ? 2 : 3; };
        for (auto& sn : snaps_) {
            if (sn.sk != sk || sn.pos >= n || lcp_of(sn.toks, ids, n) < sn.pos) continue;
            // this slot's rows (unless they end inside its shared prefix: see the ARCH case)
            if (sn.pos <= kv_ok && sn.pos >= q.split) { consider(sn.pos, 0, &sn, slot, nullptr); continue; }
            int y0 = -1;
            for (int y = 0; y < (int)seqs_.size() && y0 < 0; y++)
                if (y != slot && seqs_[y].sk == sk && seqs_[y].pos >= sn.pos && lcp_of(seqs_[y].seq, ids, n) >= sn.pos) y0 = y;
            if (y0 >= 0) { consider(sn.pos, 1, &sn, y0, nullptr); continue; }
            for (auto& a : archives_)
                if (a.sk == sk && a.n >= sn.pos && (!a.split || prefix_host(a)) && lcp_of(a.toks, ids, n) >= sn.pos)
                    consider(sn.pos, a.ram ? 2 : 3, &sn, -1, &a);
        }
        for (auto& a : archives_) {  // the archive's own state at its end, or a checkpoint in it
            if (a.sk != sk || (a.split && !prefix_host(a))) continue;
            const int l = lcp_of(a.toks, ids, n), c = arch_cost(a);
            if (a.n < n && l >= a.n) consider(a.n, c, nullptr, -1, &a);
            else
                for (size_t si = 0; si < a.subs.size(); si++)
                    if (a.subs[si] <= l) consider(a.subs[si], c, nullptr, -1, &a, si);
        }
        if (best_arch && !archive_load(*best_arch)) {  // unreadable file: forget it, recompute
            for (auto it = archives_.begin(); it != archives_.end(); ++it)
                if (&*it == best_arch) { drop_archive(it); break; }
            best = nullptr;
            best_arch = nullptr;
        }
        if (best_arch) {
            from = best_pos;
            best_arch->used = ++tick_;
            // [q27-park-arch] the next turn of the archived conversation that replaced its last reply (a client that sends
            // another assistant text, or drops the reasoning): past this start the slot holds everything of the archive but
            // that reply's rows, and the slot's own archive later carries the prompt-end state. The old one goes first
            // when room is needed instead of being refreshed: with more conversations than the budget holds, refreshing
            // it pushed out the archive of a conversation that comes back next (64 sessions on 32 slots: 1.4K old
            // tokens recomputed per turn). Only the eviction order changes. QE_ARCH_DEMOTE=0: refresh as before
            static const bool demote = env_int("QE_ARCH_DEMOTE", 1) != 0;
            const int al = lcp_of(best_arch->toks, ids, n);
            if (demote && !best_arch->pinned && best_arch->plen > 1 && best_arch->n > best_arch->plen &&
                al >= best_arch->plen - 1 && al < best_arch->n)
                best_arch->last_s = 0;
            else if (2 * best_pos >= best_arch->n) best_arch->last_s = mono_s();  // (not a short shared prefix of another conversation)
            held.add(best_arch);
            if (best_arch->pinned && share_prefix_ && !best && best_sub < 0) {
                // the whole prefix: attach to its shared region (materialized if needed)
                pre = materialize_prefix(*best_arch, protect);
                mode = pre >= 0 ? ATTACH : ARCH;
            } else {
                mode = ARCH;
                if (best_arch->split) {
                    host_pre = prefix_host(*best_arch);
                    held.add(host_pre);
                    // attach only if the prompt resumes at or past the prefix end: a slot
                    // attached to a prefix longer than its restored part would read the prefix's
                    // rows past `from` and write keys below split at negative own rows; else
                    // the prefix rows [0, from) are copied into the own region (below)
                    pre = share_prefix_ && from >= host_pre->n ? materialize_prefix(*host_pre, protect) : -1;
                }
            }
        } else if (best) {
            from = best_pos;
            mode = best_src == slot ? SNAP : OTHER;
        }
    }
    // ---- the slot's layout for the new content. Its old tokens are forgotten now (they were
    // archived above): until the prefill ends, q.seq / q.pos describe only the rows restored
    // below, so no other request copies rows that are being overwritten.
    // a background archive of this slot still copying its old rows: complete it before they
    // are rewritten (archive_slot above only runs when the prompt does not extend the slot,
    // e.g. not for a retry of the identical prompt, whose restore may change the layout)
    if (mode != LIVE && bg_.slot == slot) bg_finish(true);
    // LSA: the index belongs to a conversation (its tokens and steering key), not to a slot. The owner's slot getting
    // other content detaches it (the tokens kept); a request of the same key that repeats at least half of the
    // detached tokens and one complete block (the conversation coming back, in any slot) takes it again, valid up to
    // the common prefix. lsa_keep: how far the index stays valid for this request
    // Decided here, while q.seq still holds the slot's tokens; applied after the layout step and the room check (a
    // shared prefix attached or dropped by the layout would wipe an attached index; a prompt without room keeps the
    // index waiting with its tokens and counts untouched). The owner's own index waits too in between (host only).
    int lsa_keep = 0, lsa_re = -1;  // lsa_re: the reattach's keep (-1: none)
    bool lsa_own = false;           // the owner's slot itself (a new turn): no "returning conversation" line
    if (workers_[0]->lsa_on()) {
        if (workers_[0]->lsa_owner() == slot) {  // the owner's slot: its index waits with the slot's tokens and key
            lsa_toks_ = q.seq;
            lsa_sk_ = q.sk;
            for (auto& w : workers_) w->lsa_detach();
            lsa_own = true;
        }
        if (!workers_[0]->lsa_detached()) lsa_toks_.clear();  // (a bind dropped the waiting index: nothing to match)
        if (workers_[0]->lsa_owner() < 0 && !lsa_toks_.empty()) {
            const int k = lcpk(lsa_toks_, lsa_sk_, sk, ids, n);
            if (2 * (size_t)k >= lsa_toks_.size() && k >= kLsaBlk) lsa_re = k;
        }
    }
    if (mode == SNAP) {
        q.pos = from;
        q.seq.resize(from);
    } else if (mode != LIVE) {
        q.pos = 0;
        q.seq.clear();
    }
    if (mode == OTHER) {
        detach(slot);
        const Seq& y = seqs_[best_src];
        if (y.pre >= 0 && y.split <= from) attach(slot, y.pre);
    } else if (mode == ATTACH || mode == ARCH) {
        detach(slot);
        if (pre >= 0) attach(slot, pre);
    } else if (mode == NONE) {
        detach(slot);
    }
    const auto t4 = now();
    // ---- room for the prompt and the first steps. Protected slots (copy sources of a shared
    // prefix) may be all there is to evict: then evict them too (the prefix comes back from the
    // archive) rather than refusing a prompt can_admit accepted
    // the slot whose rows are copied (OTHER) is protected too; if it still has to go (the second
    // attempt), the prompt is recomputed instead of copying rows of a region that was dropped
    if (mode == OTHER && std::find(protect.begin(), protect.end(), best_src) == protect.end()) protect.push_back(best_src);
    bool room = ensure_cap(slot, need, protect) || ensure_cap(slot, need, {});
    if (room && mode == OTHER && seqs_[best_src].pos < from) {
        if (pool_log_) printf("pool: copy source slot %d evicted: slot %d recomputes from 0\n", best_src, slot), fflush(stdout);
        detach(slot);
        mode = NONE;
        best = nullptr;
        from = 0;
        room = ensure_cap(slot, need, {});
    }
    if (!room) {
        // the pool cannot hold it next to the running sequences: leave the engine as it was
        // (a caller stepping its single running sequence relies on the current slot). The old
        // content of this slot is in the archive (if it was worth it); its rows are dropped.
        if (mode != LIVE && mode != SNAP) {
            detach(slot);
            q.pos = 0;
            q.seq.clear();
        }
        q.active = false;
        q.affinity = prev_aff;
        if (!concurrent_)  // the running sequences go on (non-concurrent callers step their single sequence)
            for (size_t i = 0; i < seqs_.size(); i++)
                if ((int)i != slot) seqs_[i].active = was_active[i];
        // [dyn-slots-r45fix] (review M1) ensure_cap's give_back may have returned prev_cur's state (it was empty): then slot 0
        // when backed, else this start's slot stays selected (restore_pick); never a slot without its state
        const int back = slotp::restore_pick(prev_cur, slot, !lazy_slots_ || workers_[0]->slot_backed(prev_cur),
                                             !lazy_slots_ || workers_[0]->slot_backed(0));
        if (back != slot) {
            use_slot(back);
            if (back == prev_cur) resync(seqs_[prev_cur], prev_cur);
        }
        return -1;
    }
    // LSA: the decided reattach, now that the layout is final (not onto a shared prefix: LSA runs dense there, and the
    // index keeps waiting for a slot of its own); the keep covers every restore / copy below (reset after them)
    if (lsa_re >= 0 && q.split == 0) {
        pool_->run([&](int r) { workers_[r]->lsa_reattach(slot, lsa_re, !lsa_own); });  // each card's counts (R4-M1)
        lsa_toks_.clear();
        lsa_keep = lsa_re;
    }
    if (workers_[0]->lsa_on())
        for (auto& w : workers_) w->lsa_set_keep(lsa_keep);
    // ---- bring the cached part in
    if (mode == SNAP || mode == OTHER) {
        best->used = ++tick_;
        if (mode == OTHER) copy_rows(slot, best_src, 0, from);
        pool_->run([&](int r) { workers_[r]->snapshot_restore(best->bufs[r]); });
        src = mode == OTHER ? "other slot" : "snapshot";
    } else if (mode == ATTACH) {
        best_arch->used = ++tick_;
        KvArchive* a = best_arch;
        pool_->run([&](int r) { workers_[r]->snapshot_restore(a->ram->at(r).get()); });  // its delta-net state
        src = "attached";
    } else if (mode == ARCH) {
        best_arch->used = ++tick_;
        if (best) best->used = ++tick_;
        KvArchive* a = best_arch;
        const bool dn_end = best == nullptr && best_sub < 0;
        const int own0 = a->split;  // first key in the archive's own rows
        pool_->run([&](int r) {
            char* base = a->ram->at(r).get();
            void* b = base;
            if (host_pre && q.split == 0) {  // no shared region: the prefix rows into the own region
                void* hb = host_pre->ram->at(r).get();
                workers_[r]->region_xfer(q.off, rows_of(q), 0, 0, host_pre->n, std::min(from, host_pre->n), &hb,
                                         kArchiveChunk, false, false);
            }
            workers_[r]->region_xfer(q.off, rows_of(q), q.split, own0, a->n, std::max(own0, from), &b,
                                     kArchiveChunk, false, dn_end);
            if (best_sub >= 0)
                workers_[r]->snapshot_restore(base + workers_[r]->archive_bytes(own0, a->n) +
                                              best_sub * workers_[r]->snapshot_bytes());
        });
        if (best) pool_->run([&](int r) { workers_[r]->snapshot_restore(best->bufs[r]); });
        src = best_arch->pinned ? "pinned" : "archive";
    } else if (mode == NONE) {
        reset_slot();
        src = "none";
    }
    if (workers_[0]->lsa_on())
        for (auto& w : workers_) w->lsa_set_keep(0);
    if (mode == OTHER || mode == ATTACH || mode == ARCH) {  // rows [0, from) now hold the prompt's prefix
        q.pos = from;
        q.seq.assign(ids, ids + from);
    }
    // [gh47] a resume from an archive at exactly the system-prompt end (after a restart: every file of that kind keeps
    // the state there) pins it again, as a prefill through the hint would; the next conversations of that kind attach
    if (mode == ARCH && hint > 0 && from == hint && hint < n && !best_arch->pinned) pin_prefix(slot, from, affinity);
    last_copied_ = (mode == OTHER || mode == ATTACH || mode == ARCH) ? from : 0;
    last_from_archive_ = mode == ATTACH || mode == ARCH;
    const auto t5 = now();
    last_reused_ = from;
    if (timing)
        printf("timing: start slot %d n %d from %d (%s): pick %.1f ms, archive previous %d tok %.1f ms, "
               "search + layout %.1f ms, pool room + restore %.1f ms\n", slot, n, from, src, ms(t0, t1), victim,
               ms(t1, t2), ms(t3, t4), ms(t4, t5)), fflush(stdout);
    // Checkpoints besides every 8K tokens and the prompt end: the caller's hint (end of the
    // system prompt) and the point where this prompt leaves the longest known prefix (another
    // conversation diverging at the same place, e.g. a per-project path, can resume there).
    std::vector<int> marks;
    // the hint state (end of the system part) is pinned (pin_prefix) and, with sharing on, its
    // rows become the shared region of that kind of agent
    const int pin = hint;
    PrefillState pf;
    // [q27-snap-demote2] kept by demote_spent: the LIVE resume point (a fork and the conversation's own next turn both
    // resume there) and the state a repeat of the slot's last prompt (regenerate, retry, best-of: n <= its length)
    // resumed from, which the next repeat needs again (q27_rel150_review M1); an unpark demotes nothing (review L1)
    pf.keep_from = mode == LIVE || (mode == SNAP && n <= old_plen) ? from : -1;
    pf.resume = resume_mode_;
    if (pin > from && pin < n) {
        marks.push_back(pin);
        pf.pin = pin;
    }
    // the prompt-end state is saved at n - 1 (the last token prefilled in a pass of its own): a
    // state at n cannot serve the identical prompt again (at least one token is recomputed for
    // the logits), so a repeat used to fall back to the last checkpoint. Only for long prefills:
    // the extra one-token pass costs about one decode step.
    pf.tail_from = tail_ckpt_ > 0 ? n - tail_ckpt_ : n;
    pf.last_ck = from;
    if (end_cut_ > 0 && n - from >= end_cut_ && n - 1 > from && !img_rows) {
        marks.push_back(n - 1);
        pf.end_snap = n - 1;
    }
    {
        int div = 0;
        for (auto& q2 : seqs_) div = std::max(div, lcpk(q2.seq, q2.sk, sk, ids, n));
        for (auto& sn : snaps_) div = std::max(div, lcpk(sn.toks, sn.sk, sk, ids, n));
        if (div > from + 512 && div < n) marks.push_back(div);
    }
    std::sort(marks.begin(), marks.end());
    // image rows: the device-side ids index the image table (rows [from, n) filled from img). Each prefill in flight
    // has its own range (kMaxPrefills: two image prompts may prefill at once): the first gap of the table that the
    // others' ranges leave, which a grown table keeps (their rows copied before the old table is freed)
    std::vector<int> dev_ids;
    size_t img_base = 0;
    if (img_rows > 0) {
        size_t keep = 0;  // rows of the table in use by the others
        img_base = img_range(img_rows, &keep);
        // (grown at the top of start_begin, before anything moved: a failed pin failed the start there)
        CHECK(img_base + img_rows <= img_cap_, "image table: %zu rows past its %zu (grown at the top)", img_base + img_rows,
              img_cap_);
        (void)keep;
        dev_ids.assign(ids, ids + n);
        for (int i = 0, j = 0; i < n; i++)
            if (ids[i] >= kImgToken) {
                if (i >= from)
                    memcpy(img_table_ + (img_base + j) * cfg_.hidden, img + (size_t)j * cfg_.hidden, (size_t)cfg_.hidden * 2);
                dev_ids[i] = kImgToken + (int)img_base + j++;
            }
    }
    pf.slot = slot;
    pf.n = n;
    pf.i = from;
    pf.kstart = kstart;
    pf.dfl = kstart > 0 && use_block(slot) && !resume_mode_;
    if (pf.dfl) dfl_bind(slot, mode == LIVE || mode == SNAP, from);  // (ring selected with the first chunk)
    else if (dfl_on_) dfl_gap(slot, mode == LIVE || mode == SNAP ? from : 0);  // no block steps: its ring rows go stale (review M1)
    pf.affinity = affinity;
    pf.reused = last_reused_;
    pf.copied = last_copied_;
    pf.from_archive = last_from_archive_;
    pf.ids.assign(ids, ids + n);
    pf.dev_ids = std::move(dev_ids);
    pf.img_base = (int)img_base;
    pf.img_n = img_rows;
    if (img_rows) pf.rope3.assign(rope3, rope3 + 3 * (size_t)n);
    pf.marks = std::move(marks);
    pfs_.push_back(std::move(pf));
    if (seqs_[slot].constrained) constrain(slot, false);  // a new request: unconstrained unless set again
    if (seqs_[slot].banned) ban(slot, nullptr, 0);        // (and without a token ban)
    return slot;
}

// Prefills up to `budget` more prompt tokens (whole chunks: <= kChunk, cut at the marks and at
// every 8192 tokens, where snapshots are taken). true once the prompt is done.
bool Engine::prefill_more(int budget) {
    return prefill_more_slot(pfs_.empty() ? -1 : pfs_.back().slot, budget);
}

bool Engine::prefill_more_slot(int slot, int budget) {
    vram_tick();
    PrefillState* pp = pf_of(slot);
    if (!pp || pp->i >= pp->n) return true;
    epoch_++;  // the chunks overwrite the step buffers (trim)
    PrefillState& pf = *pp;
    finish_for(pf.slot);  // a single step queued ahead (a batched one of other sequences stays)
    if (cur_ != pf.slot) use_slot(pf.slot);
    const int* pids = pf.dev_ids.empty() ? pf.ids.data() : pf.dev_ids.data();
    const int* r3 = pf.rope3.empty() ? nullptr : pf.rope3.data();
    int done = 0;
    while (pf.i < pf.n && done < budget) {
        const int i = pf.i, n = pf.n;
        int m = std::min(std::min(kChunk, n - i), std::max(budget - done, 1));
        m = std::min(m, (i / ckpt_every_ + 1) * ckpt_every_ - i);
        for (int mk : pf.marks)
            if (mk > i && mk < i + m) m = mk - i;
        // a chunk just past a multiple of 256 rows costs a whole extra block of the prefill
        // GEMMs (1036 tokens: 309 ms; 1024 + 12 in a small pass of their own: 275 ms)
        static const int tail = env_int("QE_PREFILL_TAIL", 32);
        if (m > 256 && m % 256 > 0 && m % 256 <= tail) m -= m % 256;
        pf.last_m = m;
        static const int prof_at = env_int("QE_PROF_AT", -1);  // debug: nsys --capture-range=cudaProfilerApi on one chunk
        const bool prof = prof_at >= i && prof_at < i + m;
        if (prof) CUDA_CHECK(cudaProfilerStart());
        const bool dfl = pf.dfl && !seqs_[pf.slot].constrained;  // (a grammar set after start_begin: MTP drafts)
        const int dsel = dfl ? dring_of_[pf.slot] : -1, dinv = dsel >= 0 ? drings_[dsel].pinv : -1;
        if (dsel >= 0) drings_[dsel].pinv = -1, drings_[dsel].used = ++tick_;  // (a prompt in flight keeps its ring: review L8)
        pool_->run([&](int r) {
            Worker& w = *workers_[r];
            w.dfl_pf_ = dfl && dsel >= 0;
            if (w.dfl_pf_) {
                w.dfl_ring_select(dsel);
                if (dinv >= 0) w.dfl_ring_inval(dinv);
            }
            w.prefill_chunk(pids, i, m, n, pf.kstart, r3);
            w.dfl_pf_ = false;
        });
        if (prof) CUDA_CHECK(cudaProfilerStop());
        pf.i += m;
        done += m;
        const bool mark = std::find(pf.marks.begin(), pf.marks.end(), pf.i) != pf.marks.end();
        if (pf.i < n && (mark || pf.i % ckpt_every_ == 0 || (pf.i >= pf.tail_from && pf.i - pf.last_ck >= kChunk))) {
            if (mark) {
                take_snapshot(pf.ids.data(), pf.i, pf.i == pf.end_snap ? 1 : 0);
                if (pf.i == pf.end_snap) demote_spent(pf, pf.i);
            } else {  // periodic / tail: rolling, at most ckpt_keep_ per prefill
                int rep = 0;
                if ((int)pf.rolling.size() >= ckpt_keep_) {
                    rep = pf.rolling.front();
                    pf.rolling.erase(pf.rolling.begin());
                }
                take_snapshot(pf.ids.data(), pf.i, 0, rep);
                pf.rolling.push_back(pf.i);
            }
            pf.last_ck = pf.i;
        }
        if (pf.i == pf.pin) pin_prefix(pf.slot, pf.i, pf.affinity);
    }
    return pf.i >= pf.n;
}

int Engine::start_finish() {
    CHECK(!pfs_.empty(), "start_finish: no prefill in progress");
    return start_finish_slot(pfs_.back().slot);
}

int Engine::start_finish_slot(int slot) {
    PrefillState* pp = pf_of(slot);
    CHECK(pp && pp->i >= pp->n, "start_finish before the prompt is done");
    PrefillState& pf = *pp;
    if (cur_ != pf.slot) use_slot(pf.slot);
    Seq& q = seqs_[pf.slot];
    const int n = pf.n, last_m = pf.last_m;
    last_rows_ = last_m <= kMaxGemvTokens ? last_m : 1;
    q.pos = n;
    q.seq = pf.ids;
    int tok;
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    // (read before the snapshot: [q27-snapasync] its device-to-host copy queues on the copy engine ahead of later reads)
    CUDA_CHECK(cudaMemcpy(&tok, workers_[0]->out_tok_ + last_m - 1, 4, cudaMemcpyDeviceToHost));
    if (!pf.end_snap) take_snapshot(pf.ids.data(), n, 1);  // else saved at n - 1 (start_begin)
    if (!pf.end_snap) demote_spent(pf, n);
    q.last_tok = q.pending = tok;
    if (q.pen) pool_->run([&](int r) { workers_[r]->pen_host(&tok, 1, n); });  // the first token sits at n
    if (pf.slot < (int)dcopy_.size()) dcopy_[pf.slot] = 0.f;
    q.k_avail = pf.dfl && !q.constrained && dring_of_[pf.slot] >= 0 ? kDflDrafts : pf.kstart;
    q.k_blk = false;  // ([q27-bdfl] set only by a block-drafting batched launch)
    if (pf.dfl && q.constrained) dfl_gap(pf.slot, n);
    lk_slot_ = -1;
    lkb_inval(pf.slot);
    if (q.constrained) {  // the drafts made at the prompt end, for the caller to check
        int* io = spec_io(pf.slot);
        io[16] = 0;
        io[0] = has_mtp() ? pf.kstart : 0;
        if (io[0] > 0)
            CUDA_CHECK(cudaMemcpy(io + 1, workers_[0]->spec_.tokens + 1, io[0] * 4, cudaMemcpyDeviceToHost));
    }
    last_reused_ = pf.reused;
    last_copied_ = pf.copied;
    last_from_archive_ = pf.from_archive;
    pfs_.erase(pfs_.begin() + (pp - pfs_.data()));
    return tok;
}

void Engine::launch_step(int buf, int base, int lk) {
    // a grammar-constrained sequence verifies the caller's drafts (spec_io) with per-row masks;
    // the drafts the step makes go back to the caller. lk > 0: a lookup step verifying lk device lookup drafts.
    const bool con = seqs_[cur_].constrained;
    const bool want_blk = !con && use_block(cur_);
    const bool blk = want_blk && !(lk == 0 && dfl_copy(cur_));  // DFlash2 block step: 7 drafts from the block drafter
    const int kv0 = con ? con_kv(cur_, k_) : lk > 0 ? lk : seqs_[cur_].k_avail, kd = blk ? kDflDrafts : next_k();
    // an MTP step of a slot with a drafter ring still writes the ring (no gap in the window of its next block steps)
    const bool ring = !blk && dfl_on_ && cur_ < (int)dring_of_.size() && dring_of_[cur_] >= 0;
    int dsel = -1, dinv = -1;
    if (blk || ring) {
        dfl_bind(cur_, true, INT_MAX);
        dsel = dring_of_[cur_], dinv = drings_[dsel].pinv;
        drings_[dsel].pinv = -1;
    } else if (dfl_on_) {
        dfl_gap(cur_, seqs_[cur_].pos);
    }
    buf_blk_[buf] = blk;
    // [q27-mtpkv-defer] a step that is not a block step (MTP drafts read the slot's MTP cache): every deferred row first;
    // a block step whose ring holds >= kMkvFlush rows of finished steps fills those first (exact: committed rows)
    bool mkv_flush = false;
    const bool mkv = std::all_of(workers_.begin(), workers_.end(), [](const auto& w) { return w->mkv_on(); });
    if (!blk || !mkv) {
        if (mkv_slot_ == cur_) {
            if (inflight_) mkv_sync_ahead_++;  // (review q27_mtpkv_defer L6: a host sync behind the in-flight step; QE_AHEAD_LOG)
            mkv_catch_up();
        }
        buf_mkv_[buf] = false;
    } else {
        if (mkv_slot_ >= 0 && mkv_slot_ != cur_) mkv_catch_up();
        mkv_flush = mkv_n_ >= Worker::kMkvFlush;
        if (mkv_flush) mkv_n_ -= Worker::kMkvFlush;
        mkv_slot_ = cur_;
        buf_mkv_[buf] = true;
    }
    int kv = clamp_kv(seqs_[cur_], kv0, base);
    const bool look = lk > 0 && kv > 0;
    if (lk > 0 && !look) kv = 0;
    buf_lk_[buf] = look;
    buf_kv_[buf] = kv;
    buf_clamped_[buf] = kv < kv0;
    buf_kd_[buf] = kd;
    epoch_++;
    seqs_[cur_].launches++;
    const bool wd = seqs_[cur_].want_drafts && kd > 0;
    seqs_[cur_].k_avail = kd;
    seqs_[cur_].k_blk = false;
    if (workers_[0]->lsa_on())  // LSA: the graph's mode bit from host state (the catch-up runs in the step's job)
        for (auto& w : workers_) w->lsa_mode(cur_, seqs_[cur_].pos);
    const unsigned* mh = con ? mask_buffer(cur_) : nullptr;
    int* io = con ? spec_io(cur_) : nullptr;
    if (io) io[0] = kd;
    // decode attention row split (bit-identical): one sequence while its keys (with the launch-ahead slack)
    // stay in the ~38-split region
    const bool rs = seqs_[cur_].pos + 2 * (kMaxSpecK + 1) + 8 <= dec38_max();
    for (auto& wp : workers_) wp->attn_rs_ = rs;
    // [q27-sib] no tree steps while the host reads the drafts (stop sequences: Seq::drafts / stop_risk; review L1)
    // and below QE_DF_SIB_MAXPOS keys (the leaf pass redoes a decode-attention split, which grows with the context)
    static const int sib_maxpos = env_int("QE_DF_SIB_MAXPOS", 1 << 30);
    for (auto& wp : workers_) wp->sib_ok_ = !seqs_[cur_].want_drafts && seqs_[cur_].pos < sib_maxpos;
    // [q27-plain] block steps that verify the drafter's drafts (not lookup drafts) take the graph without the conditional
    // node: a graph with an IF node makes cudaGraphLaunch wait for the previous step graph on the host, and these are the
    // steps queued ahead. The drafter then always runs (its drafts are overridden when the step's lookup scan found some).
    // Lookup steps keep the IF node (they are not queued ahead; the drafter is skipped while text is copied). QE_DF_PLAIN=0: off
    const bool plain = blk && !look && df_plain(*workers_[0]);
    buf_captured_[buf] = !workers_[0]->has_spec_graph(kv, kd, look, blk, ring, plain);
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        if (io) {
            w.upload_mask(cur_, mh, kv + 1);
            w.upload_drafts(cur_, io + 17, kv);
        }
        if (r == 0) CUDA_CHECK(cudaEventRecord(tstart_[buf], w.stream));
        w.lsa_step(cur_, seqs_[cur_].pos);  // LSA: blocks before the committed position (eager, before the graph)
        if (dsel >= 0) {
            w.dfl_ring_select(dsel);
            if (dinv >= 0) w.dfl_ring_inval(dinv);
        }
        if (mkv_flush) w.mkv_fill(Worker::kMkvFlush, w.stream);  // (review M1: eager, before the step's graph; no graph variant)
        w.run_spec(kv, kd, true, look, blk, ring, plain);
        if (r == 0) {
            CUDA_CHECK(cudaMemcpyAsync(emit_host_ + buf * 64, w.spec_.emit, (w.lk_on() ? 32 : kv + 2) * 4,
                                       cudaMemcpyDeviceToHost, w.stream));
            if (wd)  // the next step's drafts (stop sequences: Seq::drafts)
                CUDA_CHECK(cudaMemcpyAsync(emit_host_ + buf * 64 + 32, w.spec_.tokens + 1, kd * 4,
                                           cudaMemcpyDeviceToHost, w.stream));
            if (io && kd > 0)
                CUDA_CHECK(cudaMemcpyAsync(io + 1, w.spec_.tokens + 1, kd * 4, cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaEventRecord(emit_ev_[buf], w.stream));
        }
    });
}

void Engine::finish_single() {
    if (inflight_) {
        pool_->run([&](int r) { workers_[r]->undo_spec(); });
        inflight_ = false;
        seqs_[cur_].stale = true;
        lk_slot_ = -1;  // the undone step appended its tokens to the device history
    }
    mkv_catch_up();
}

void Engine::mkv_catch_up() {
    if (mkv_slot_ < 0) return;
    CHECK(mkv_slot_ == cur_, "mkv rows of slot %d, current slot %d", mkv_slot_, cur_);
    pool_->run([&](int r) { workers_[r]->mkv_catch_up(); });
    mkv_slot_ = -1;
    mkv_n_ = 0;
    buf_mkv_[0] = buf_mkv_[1] = false;
}

void Engine::finish_batch() {  // undo the batched step queued ahead
    if (!binflight_) return;
    std::vector<int> live;
    for (int sl : bslots_)
        if (batch_live(sl)) live.push_back(sl);
    pool_->run([&](int r) {
        for (int sl : live) workers_[r]->undo_slot(sl);
    });
    for (int sl : live) {
        seqs_[sl].stale = true;
        if (lkb_on_) lkb_dirty_[sl] = 1;  // the undone step appended its tokens to the slot's history
    }
    binflight_ = false;
    bdrop_.clear();
}

void Engine::finish() {
    finish_single();
    finish_batch();
}

bool Engine::batch_live(int slot) const {
    return binflight_ && std::find(bslots_.begin(), bslots_.end(), slot) != bslots_.end() &&
           std::find(bdrop_.begin(), bdrop_.end(), slot) == bdrop_.end();
}

void Engine::finish_for(int slot) {
    finish_single();
    if (batch_live(slot)) finish_batch();
}

void Engine::resync(Seq& q, int slot) {
    if (!q.stale || q.paused) return;
    pool_->run([&](int r) { workers_[r]->spec_resync(slot, q.pos, q.pending); });
    q.k_avail = 0, q.k_blk = false;
    q.stale = false;
    if (slot == cur_) lk_slot_ = -1;
}

void Engine::release(int slot) {
    if (slot == cur_) finish_single();
    if (batch_live(slot)) {  // undo the queued batched step for this sequence only
        pool_->run([&](int r) { workers_[r]->undo_slot(slot); });
        seqs_[slot].stale = true;
        bdrop_.push_back(slot);
    }
    lkb_inval(slot);
    if (seqs_.at(slot).active) n_release_++, seqs_[slot].last_s = mono_s();  // room may have freed: paused slots try to resume
    if (seqs_[slot].paused) {  // released while paused: its archive stays (the next turn resumes from it)
        auto it = paused_.find(slot);
        it->second.arch->hold--;
        paused_.erase(it);
        seqs_[slot].paused = false;
        detach(slot);
    }
    // a prompt abandoned in flight (its request failed or was cancelled before start_finish): drop it, else the next
    // request on this slot would be prefilled / answered from it. A failed one: its rows past
    // the restored prefix and its recurrent state are partial, the slot keeps no reusable content. [srv-disconnect] one
    // whose client left (prefill_cancel): the scheduler releases it between two chunks, so the slot's rows and state are
    // those of the prompt's first p.i tokens (the restored part + the chunks done): that is its live end now, and a
    // retry of the prompt resumes there (an edited one from the snapshot at the old live end, taken by start_begin).
    // Before, a cancel of a turn that extended the conversation in place lost the whole conversation
    for (size_t i = 0; i < pfs_.size();)
        if (pfs_[i].slot == slot) {
            PrefillState& p = pfs_[i];
            Seq& q = seqs_[slot];
            if (!p.keep) {
                q.seq.clear();
                q.pos = 0;
            } else {
                if (p.i > q.pos && p.i <= p.n) {
                    q.seq.assign(p.ids.begin(), p.ids.begin() + p.i);
                    q.pos = p.i;
                }
                q.plen = q.pos;  // (no reply rows past it; review2 L3)
            }
            pfs_.erase(pfs_.begin() + i);
        } else {
            i++;
        }
    seqs_.at(slot).active = false;
    seqs_[slot].full = false;
    seqs_[slot].vwait = false;  // (review R4-L3: an idle slot / the next request does not report a VRAM wait)
    seqs_[slot].vtry = 0;
    seqs_[slot].end = 0;
    seqs_[slot].rlim = 0;
    seqs_[slot].want_drafts = seqs_[slot].no_ahead = false;
    seqs_[slot].drafts.clear();
    if (seqs_[slot].constrained) constrain(slot, false);
    if (seqs_[slot].banned) ban(slot, nullptr, 0);
}

void Engine::prefill_cancel(int slot) {
    if (PrefillState* p = pf_of(slot)) p->keep = true;
}

bool Engine::trim(int slot, int pos) {
    Seq& q = seqs_.at(slot);
    if (pos >= q.pos) return true;  // the slot holds no token past pos (the last one is pending)
    if (slot == mkv_slot_ && !(slot == cur_ && inflight_)) mkv_catch_up();  // [q27-mtpkv-defer] (rows past pos: unread)
    // the rows of a single-sequence step are in buffers every launch overwrites; a batched step's
    // stash is the slot's own (only its own next step changes it)
    const bool valid = q.rb_batched ? q.rb_epoch >= 0 && q.rb_launch == q.launches : q.rb_epoch == epoch_;
    if (!valid || pos < q.rb_pos || pos >= q.rb_pos + q.rb_rows || (q.active && batch_live(slot)))
        return false;
    // batched steps and deferred single steps stash their rows; with QE_DN_DEFER=0 a batched
    // step's rows are gone (its replay buffers are shared)
    const bool stash = q.rb_batched || dn_defer1_on();
    if (q.rb_batched && !dn_defer_on()) return false;
    if (slot == cur_ && inflight_) return false;  // (a step queued ahead: rb_epoch says so too)
    const int r = pos - q.rb_pos;
    pool_->run([&](int w) { workers_[w]->trim_slot(slot, r, stash); });
    q.pending = q.seq[pos];
    q.seq.resize(pos);
    q.pos = pos;
    q.stale = true;
    if (slot == cur_) lk_slot_ = -1;
    lkb_inval(slot);
    q.k_avail = 0, q.k_blk = false;
    q.rb_epoch = -1;
    return true;
}

void Engine::resume(int slot) {
    if (slot != cur_) {
        finish();
        use_slot(slot);
    }
    resync(seqs_[slot], slot);
}

static constexpr int kMaxBatch = kMaxSegs;  // sequences per batched step

void Engine::launch_batch(int buf, bool ahead) {
    lk_slot_ = -1;  // batched steps do not keep the lookup history
    const int n = bslots_.size();
    int kvs[kMaxBatch];
    // grammar-constrained sequences: (index, masks, spec_io) - the caller's drafts and masks
    std::vector<std::tuple<int, const unsigned*, int*>> con;
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[bslots_[i]];
        const int kv0 = q.constrained ? con_kv(bslots_[i], bcap_) : std::min(q.k_avail, bcap_);
        // a step queued ahead runs after the one in flight: the slot's position then is at most
        // q.pos + that step's drafts + 1 (step_batch keeps a slot out unless a token fits)
        int base = q.pos;
        if (ahead) {
            const auto& f = bstep_[buf ^ 1];
            const auto it = std::find(f.begin(), f.end(), bslots_[i]);
            if (it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
        }
        // (the room left after a lookup step in flight: its rows may exceed the drafts step_batch made room for)
        kvs[i] = bkvs_[buf][i] = std::min(clamp_kv(q, kv0, base), std::max(0, q.max_t - base - 1));
        bclamp_[buf][i] = kvs[i] < kv0;
        if (q.constrained) con.emplace_back(i, mask_buffer(bslots_[i]), spec_io(bslots_[i]));
    }
    // lookup drafts (QE_LKB): slots in lookup mode verify the drafts their history found at the end of their last
    // step (on the cards: no host round trip, the step queued ahead keeps its lookahead) within a row budget
    int lkr[kMaxBatch] = {}, kav[kMaxBatch] = {};
    bool any_lkr = false;
    if (lkb_on_) {
        // histories of the slots not in the step in flight: the host's tokens are exact, upload what the cards lack
        // the tail goes through a pinned per-slot buffer: a pageable copy may block the host thread behind the
        // step in flight (no blocking host calls in a unit whose cards run collectives)
        std::vector<std::pair<int, int>> sync;  // (slot, tail tokens), from = lkb_len_ before
        std::vector<int> from;
        for (int i = 0; i < n; i++) {
            const int s = bslots_[i];
            const auto& f = bstep_[buf ^ 1];
            if (ahead && std::find(f.begin(), f.end(), s) != f.end()) continue;  // in flight: its history follows
            Seq& q = seqs_[s];
            const int hn = (int)q.seq.size() + 1;
            int fr = lkb_len_[s];
            if (fr < 0 || fr > hn) fr = 0;
            if (fr == hn && !lkb_dirty_[s] && lkb_len_[s] >= 0) {
                static const bool chk = env_int("QE_LKB_CHECK", 0);
                if (chk) {  // debug: the cards' history of a slot that needs no upload equals the host's tokens
                    Worker& w0 = *workers_[0];
                    CUDA_CHECK(cudaSetDevice(w0.device));
                    CUDA_CHECK(cudaStreamSynchronize(w0.stream));
                    const LookupDev& d = w0.slot_lk(s);
                    int dn = 0;
                    CUDA_CHECK(cudaMemcpy(&dn, d.hn, 4, cudaMemcpyDeviceToHost));
                    std::vector<int> h(std::max(dn, 1));
                    if (dn > 0) CUDA_CHECK(cudaMemcpy(h.data(), d.hd, (size_t)dn * 4, cudaMemcpyDeviceToHost));
                    bool ok = dn == hn && h[hn - 1] == q.pending;
                    for (int j = 0; ok && j + 1 < hn; j++) ok = h[j] == lk_tok(q.seq[j]);
                    CHECK(ok, "QE_LKB_CHECK: slot %d device history %d tokens != host %d", s, dn, hn);
                }
                continue;
            }
            if ((int)lkb_pin_.size() <= s) lkb_pin_.resize(seqs_.size(), nullptr);
            if (!lkb_pin_[s]) CUDA_CHECK(cudaHostAlloc((void**)&lkb_pin_[s], (size_t)(cfg_.max_pos + 64) * 4, cudaHostAllocPortable));
            int nt = 0;
            for (int j = fr; j < hn && j < cfg_.max_pos + 64; j++) lkb_pin_[s][nt++] = j + 1 < hn ? lk_tok(q.seq[j]) : q.pending;
            sync.emplace_back(s, nt);
            from.push_back(fr);
            lkb_len_[s] = hn;
            lkb_dirty_[s] = 0;
        }
        if (!sync.empty())
            pool_->run([&](int r) {
                for (size_t j = 0; j < sync.size(); j++)
                    workers_[r]->lkb_sync(sync[j].first, lkb_pin_[sync[j].first], from[j], from[j] + sync[j].second);
            });
        // row budget: the step may grow to lkb_rows_ rows (never past kMaxBatchRows / kMaxSegs segments)
        int rows = 0, nlk = 0, base_lk = 0;
        for (int i = 0; i < n; i++) rows += kvs[i] + 1;
        bool cand[kMaxBatch] = {};
        for (int i = 0; i < n; i++) {
            const Seq& q = seqs_[bslots_[i]];
            if (!lkb_mode_[bslots_[i]] || q.constrained || q.want_drafts || q.no_lookup) continue;
            cand[i] = true;
            nlk++;
            base_lk += kvs[i] + 1;
        }
        // grammar-constrained slots with more planned drafts than the step's cap (forced tokens, the server's lookup
        // drafts: the model's own drafts never exceed the cap) take them from the same budget first
        {
            const int target = std::min(kMaxBatchRows, std::max(rows, lkb_rows_));
            int spare = target - rows;
            for (int i = 0; i < n && spare > 0; i++) {
                Seq& q = seqs_[bslots_[i]];
                if (!q.constrained) continue;
                int base = q.pos;
                {
                    const auto& f = bstep_[buf ^ 1];
                    const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                    if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                }
                const int want = std::min(clamp_kv(q, con_kv(bslots_[i], kMaxSpecK), base),
                                          std::max(0, q.max_t - base - 1));
                if (want <= kvs[i]) continue;
                const int add = std::min(want - kvs[i], spare);
                kvs[i] = bkvs_[buf][i] = kvs[i] + add;
                spare -= add;
                rows += add;
            }
        }
        if (nlk > 0) {
            // greedy by the slots' recent lookup acceptance: each lookup slot replaces its kv drafts by Li, the extra
            // rows come from the budget (target - rows); slots that do not fit keep their MTP drafts
            const int target = std::min(kMaxBatchRows, std::max(rows, lkb_rows_));
            int spare = target - rows;
            static const float lkb_mul = env_double("QE_LKB_MUL", 1.5f);
            static const bool lkq = env_int("QE_LKB_Q", 1);
            std::vector<int> order;
            for (int i = 0; i < n; i++)
                if (cand[i]) order.push_back(i);
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
                return lkb_ema_[bslots_[x]] > lkb_ema_[bslots_[y]];
            });
            int segs = n;
            for (int i : order) {
                Seq& q = seqs_[bslots_[i]];
                int base = q.pos;
                {
                    const auto& f = bstep_[buf ^ 1];
                    const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                    if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                }
                int Li = clamp_kv(q, std::min(kMaxLookupK, q.max_t - base - (kMaxSpecK + 1) - 2), base);
                // rows as the slot's recent lookup steps accepted (EMA x 1.5 + 2: room for a longer run)
                if (lkb_mul > 0) Li = std::min(Li, (int)(lkb_ema_[bslots_[i]] * lkb_mul + 2.f));
                Li = std::min(Li, kvs[i] + spare);
                if (Li + 1 > kMaxGemvTokens && segs + 1 > kMaxSegs) Li = kMaxGemvTokens - 1;
                // few distinct shapes (every new combination of rows is a graph capture + instantiation, ~20 ms):
                // 4, 7 (8 rows: one attention segment) or 12 drafts (QE_LKB_Q=0: any count)
                if (lkq) Li = Li >= 12 ? 12 : Li >= 7 ? 7 : Li >= 4 ? 4 : 0;
                if (Li < lkb_min_ || Li <= kvs[i]) continue;
                if (Li + 1 > kMaxGemvTokens) segs++;
                spare -= Li - kvs[i];
                lkr[i] = Li;
                kav[i] = q.k_avail;
                kvs[i] = bkvs_[buf][i] = Li;
                bclamp_[buf][i] = false;
                any_lkr = true;
            }
        }
    }
    for (int i = 0; i < n; i++) blkr_[buf][i] = lkr[i];
    bstep_[buf] = bslots_;
    epoch_++;
    for (int s : bslots_) seqs_[s].launches++;
    // [q27-bdfl] sequences that draft their next step with the DFlash2 block: unconstrained, a ring of their own (never one
    // another sequence of this step holds); the ring's stale rows dropped eagerly before the step
    std::vector<int> dring(n, -1), dinv(n, -1);
    bool any_blk = false;
    if (dfl_on_ && drafter_ != 0 && n <= df_batch_) {
        if ((int)dring_of_.size() < (int)seqs_.size()) dring_of_.resize(seqs_.size(), -1);
        std::vector<char> held(drings_.size(), 0);
        for (int s : bslots_)
            if (dring_of_[s] >= 0) held[dring_of_[s]] = 1;
        for (int i = 0; i < n; i++) {
            const int s = bslots_[i];
            if (!use_block(s)) continue;
            if (dring_of_[s] < 0) {  // a ring no sequence of this step holds, no prompt in flight: free first, else least recently used
                int fr = -1;
                for (int r = 0; r < (int)drings_.size(); r++) {
                    const int o = drings_[r].owner;
                    if (held[r] || (o >= 0 && pf_of(o))) continue;
                    if (fr < 0 || ((o < 0) != (drings_[fr].owner < 0) ? o < 0 : drings_[r].used < drings_[fr].used)) fr = r;
                }
                if (fr < 0) continue;  // (more block sequences than rings: this one drafts with MTP)
                if (drings_[fr].owner >= 0) dring_of_[drings_[fr].owner] = -1, drings_[fr].owner = -1;
            }
            dfl_bind(s, true, INT_MAX);  // (a ring without owner now exists: it takes a free one, never one held here)
            const int r = dring_of_[s];
            held[r] = 1;
            dring[i] = r;
            dinv[i] = drings_[r].pinv;
            drings_[r].pinv = -1;
            any_blk = true;
        }
    }
    // MTP drafts (when every sequence drafts with the block: only the MTP pass that keeps their MTP caches current)
    const bool all_blk = any_blk && std::count(dring.begin(), dring.end(), -1) == 0;
    const int kd = all_blk ? std::min(1, bcap_) : std::min(next_k(), bcap_);
    bkd_[buf] = kd;
    if (dfl_on_ && df_batch_ > 0)  // (review M1 / L1) a ring of a sequence that drafts with MTP here falls behind from its base
        for (int i = 0; i < n; i++)
            if (dring[i] < 0) {
                int base = seqs_[bslots_[i]].pos;
                const auto& f = bstep_[buf ^ 1];
                const auto it = std::find(f.begin(), f.end(), bslots_[i]);
                if (ahead && it != f.end()) base += bkvs_[buf ^ 1][it - f.begin()] + 1;
                dfl_gap(bslots_[i], base);
            }
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[bslots_[i]];
        bblk_[buf][i] = q.k_blk;  // the drafts this step verifies (made by the slot's last step)
        bkdn_[buf][i] = dring[i] >= 0 ? kDflDrafts : kd;
        q.k_avail = bkdn_[buf][i];
        q.k_blk = dring[i] >= 0;
    }
    for (auto& c : con) std::get<2>(c)[0] = kd;
    const std::vector<int> kv(kvs, kvs + n), lkv(lkr, lkr + n), kavv(kav, kav + n);
    pool_->run([&](int r) {
        Worker& w = *workers_[r];
        for (auto& [i, mh, io] : con) {
            w.upload_mask(bslots_[i], mh, kvs[i] + 1);
            w.upload_drafts(bslots_[i], io + 17, kvs[i]);
        }
        for (int i = 0; i < n; i++)  // [q27-bdfl] (eager, before the step's graph, as launch_step)
            if (dring[i] >= 0 && dinv[i] >= 0) {
                w.dfl_ring_select(dring[i]);
                w.dfl_ring_inval(dinv[i]);
            }
        w.run_spec_batch(bslots_, kv, kd, any_lkr ? &lkv : nullptr, any_lkr ? &kavv : nullptr, any_blk ? &dring : nullptr);
        if (r == 0) {
            for (int i = 0; i < n; i++)
                CUDA_CHECK(cudaMemcpyAsync(batch_host_ + (buf * kMaxBatch + i) * 64,
                                           w.slot_spec(bslots_[i]).emit, (lkb_on_ ? 32 : kvs[i] + 2) * 4,
                                           cudaMemcpyDeviceToHost, w.stream));
            for (int i = 0; i < n; i++)
                if (bkdn_[buf][i] > 0 && seqs_[bslots_[i]].want_drafts && !seqs_[bslots_[i]].constrained)
                    CUDA_CHECK(cudaMemcpyAsync(batch_host_ + (buf * kMaxBatch + i) * 64 + 32,
                                               w.slot_spec(bslots_[i]).tokens + 1, bkdn_[buf][i] * 4,
                                               cudaMemcpyDeviceToHost, w.stream));
            for (auto& [i, mh, io] : con)
                if (kd > 0)
                    CUDA_CHECK(cudaMemcpyAsync(io + 1, w.slot_spec(bslots_[i]).tokens + 1, kd * 4,
                                               cudaMemcpyDeviceToHost, w.stream));
            CUDA_CHECK(cudaEventRecord(bev_[buf], w.stream));
        }
    });
}

void Engine::step_batch(const int* slots, int n, int* out, int* cnt) {
    vram_tick();
    CHECK(n >= 1 && n <= kMaxBatch && k_ > 0, "step_batch n=%d k=%d", n, k_);
    finish_single();  // the single-sequence step queued ahead, if any
    // batched steps draft with MTP (QE_DF_BATCH: up to that many sequences with the block drafter, launch_batch): the
    // rings of MTP-drafting slots fall behind from here
    // (rows only: launch_batch decides per launched set; review L5: no growth when no sequence can block, e.g. all constrained)
    const bool bdf = dfl_on_ && drafter_ != 0 && n <= df_batch_ && std::any_of(slots, slots + n, [&](int s) { return use_block(s); });
    if (dfl_on_ && df_batch_ == 0)  // (with QE_DF_BATCH, launch_batch records the gaps of the sequences it launches with MTP)
        for (int i = 0; i < n; i++) dfl_gap(slots[i], seqs_[slots[i]].pos);
    if (!batch_host_) {
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        CUDA_CHECK(cudaMallocHost(&batch_host_, 2 * kMaxBatch * 64 * 4));
        for (auto& e : bev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    // rows per batched step (up to 8 sequences): 24 = 2 MTP drafts each at 8 sequences, +14% tok/s
    // over 16 rows (1 draft) at ctx 0 and +15% at 19K, +28-32% at 6 sequences; 32 rows (3 drafts at
    // 8) costs 0.7 ms per extra row and loses at ctx 0
    static const int rows = env_int("QE_BATCH_ROWS", 24);
    const std::vector<int> sl(slots, slots + n);
    // drafts per sequence. More than 8 sequences: as many rows per sequence as at 8 (rows / 8, at
    // least 2 = one draft each) while they fit in kMaxBatchRows: 2 drafts up to 10 sequences with 24
    // rows (9 x 19K: 27 rows 990 tok/s vs 878 with 18), 1 draft up to 16, none beyond
    // QE_BATCH_MAXROWS caps the rows of a step (32 = the policy before the wide GEMV: no drafts beyond 16
    // sequences); 33..64 rows run the wide kernel (gemv_w4hx)
    static const int maxrows = std::max(8, std::min(kMaxBatchRows, env_int("QE_BATCH_MAXROWS", 64)));
    // beyond 10 sequences one draft each (2 rows): 2 drafts at 16 sequences (48 rows) measured -13 %, one draft
    // at 24 / 32 sequences (48 / 64 rows) +13 / +24 % over none
    int brows = std::min(maxrows, n <= 8 ? rows : n * (n <= 10 ? std::max(2, rows / 8) : 2));
    // [q27-bdfl] block-drafting steps verify the whole block per sequence (8 rows) up to QE_DF_BROWS rows (GEMV path)
    static const int df_brows = env_int("QE_DF_BROWS", 32);
    if (bdf) brows = std::max(brows, std::min(n * (kDflDrafts + 1), std::min(df_brows, maxrows)));
    const int cap = std::max(0, std::min(kMaxSpecK, brows / n - 1));
    // index of each sequence in the step queued ahead (-1: not in it). The set changed: the queued
    // step stays if every sequence still in it is in the new set (released ones were undone alone
    // in release(), new ones get their first tokens from the next step); else it is undone.
    std::vector<int> from(n, -1);
    if (binflight_) {
        bool keep = true;
        for (size_t j = 0; j < bslots_.size() && keep; j++) {
            if (!batch_live(bslots_[j])) continue;
            const auto it = std::find(sl.begin(), sl.end(), bslots_[j]);
            if (it == sl.end()) keep = false;
            else from[it - sl.begin()] = j;
        }
        for (int i = 0; i < n && keep; i++) {
            const Seq& q = seqs_.at(sl[i]);
            if (from[i] < 0 && !q.full && !q.paused && q.pos + 2 * (cap + 1) + 1 > q.max_t) keep = false;  // needs to grow
            if (q.paused && paused_.at(sl[i]).seen != n_release_ + n_room_) keep = false;  // room may have freed: try to resume
        }
        if (!keep) {
            finish_batch();
            std::fill(from.begin(), from.end(), -1);
        } else {
            std::vector<int> live;  // the new set without the sequences that have no room (or are paused)
            for (int i = 0; i < n; i++)
                if (!seqs_[sl[i]].full && !seqs_[sl[i]].paused) live.push_back(sl[i]);
            if (live != bslots_) {
                bslots_ = live;
                bdrop_.clear();
                bcap_ = cap;
                for (int i = 0; i < n; i++)
                    if (from[i] < 0 && !seqs_[sl[i]].full && !seqs_[sl[i]].paused) {
                        Seq& q = seqs_[sl[i]];
                        CHECK(q.active, "slot %d not active", sl[i]);
                        resync(q, sl[i]);
                    }
            }
        }
    }
    // sequences without room (Seq::full, set here once and cleared by release): their end token on
    // this and every later call that still passes them, never in a launched step
    std::vector<char> full(n, 0);
    if (!binflight_) {
        std::vector<int> run;
        // paused sequences resume first (in admission order) when room may have freed: a slot was
        // released since they last tried, or every other one of the set is paused / ended
        bool lone = true;
        for (int i = 0; i < n; i++) lone &= seqs_[sl[i]].paused || seqs_[sl[i]].full;
        std::vector<int> order(n);
        for (int i = 0; i < n; i++) order[i] = i;
        // resume queue: in pause order (FIFO, no prio order); strictly in that order (a later one
        // never overtakes the head, so none starves), as many as fit
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const Seq &x = seqs_[sl[a]], &y = seqs_[sl[b]];
            if (x.paused != y.paused) return x.paused;
            if (!x.paused) return false;
            return qe_pool::resumes_first(paused_.at(sl[a]).at, paused_.at(sl[b]).at);
        });
        bool blocked = false;  // (while the pool is shrunk a head that did not fit blocks nothing behind it, R4-L4)
        for (int i : order) {
            Seq& q = seqs_.at(sl[i]);
            CHECK(q.active, "slot %d not active", sl[i]);
            if (q.paused) {
                Paused& p = paused_.at(sl[i]);
                // (retried after the next release or pool regrow, review N-M5; while the pool is shrunk a head that does
                // not fit does not block the ones behind it)
                if (!blocked && (lone || p.seen != n_release_ + n_room_) && !unpause_slot(sl[i]) && pool_tokens_ >= pool_tokens0_)
                    blocked = true;
                if (q.paused) p.seen = n_release_ + n_room_;
            }
            if (!q.full && !q.paused) {
                resync(q, sl[i]);
                const int need = std::min(q.pos + 2 * (cap + 1) + 1, max_ctx_);
                if (q.pos + 2 * (cap + 1) + 1 > q.max_t && !room_or_pause(sl[i], need) && !q.paused) {
                    // a pool shrunk under VRAM pressure: never an early end (review H2): back as far as memory is free
                    // (a pool total, N-H1), else the sequence pauses (held archive) or, without archive room, waits
                    if (pool_tokens_ < pool_tokens0_ && pool_regrow_now(total_for(sl[i], need)) && room_or_pause(sl[i], need))
                        continue;
                    if (pool_tokens_ < pool_tokens0_) {
                        q.vwait = true;
                        const double tn = vnow_s();
                        // (one pause try per second, N-L1; the time is that of the last try, review R4-M2)
                        if (tn - q.vtry < 1.0) q.waiting = true;
                        else if (q.vtry = tn, !pause_slot(sl[i])) q.waiting = true;
                    } else {
                        q.full = true;  // no room left even alone at the full pool: this sequence ends, the others step without it
                    }
                } else if (!q.paused) {
                    q.vwait = false;
                }
            }
        }
        // (a sequence may pause another one of the set that was checked before it)
        for (int i = 0; i < n; i++) {
            Seq& q = seqs_[sl[i]];
            if (q.full || q.paused || q.waiting) {
                full[i] = 1;
                cnt[i] = q.paused || q.waiting ? 0 : 1;  // paused / waiting for room: no tokens (the stream stalls), ended: its end token
                if (!q.paused && !q.waiting) out[i * 64] = cfg_.eos;
                q.waiting = false;  // (tried again next step)
                continue;
            }
            CHECK(q.pos + cap + 1 <= q.max_t, "context full");
            from[i] = run.size();
            run.push_back(sl[i]);
        }
        if (run.empty()) return;
        bslots_ = run;
        bdrop_.clear();
        bcap_ = cap;
        launch_batch(bbuf_, false);
        binflight_ = true;
    } else {
        for (int i = 0; i < n; i++)
            if (seqs_[sl[i]].full || seqs_[sl[i]].paused) {
                full[i] = 1;
                cnt[i] = seqs_[sl[i]].paused ? 0 : 1;
                if (!seqs_[sl[i]].paused) out[i * 64] = cfg_.eos;
            }
    }
    // queue the next step before waiting for this one (if two steps still fit every slot)
    bool ahead = lookahead_;
    for (int i = 0; i < n; i++)
        if (!full[i]) ahead &= seqs_[sl[i]].pos + 2 * (bcap_ + 1) <= seqs_[sl[i]].max_t;
    if (ahead) {
        // a grammar-constrained sequence in the step waited for now has no mask for its next token
        // yet: it stays out of the step queued ahead (and joins the one after), so the other
        // sequences keep their lookahead and the constrained one advances every other step
        std::vector<int> nxt;
        // a slot whose reply limit (set_limit) might be reached by the step in flight stays out
        // too: it ends now or steps again from its exact position
        for (int i = 0; i < n; i++) {
            const Seq& q = seqs_[sl[i]];
            const bool room = q.end == 0 || q.pos + (from[i] >= 0 ? bkvs_[bbuf_][from[i]] + 1 : 0) < q.end;
            if (!full[i] && room && !((q.constrained || q.no_ahead) && from[i] >= 0)) nxt.push_back(sl[i]);
        }
        if (nxt.empty()) {
            ahead = false;
        } else if (nxt != bslots_) {
            bslots_ = nxt;
            bdrop_.clear();
        }
    }
    if (ahead) launch_batch(bbuf_ ^ 1, true);
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaEventSynchronize(bev_[bbuf_]));
    for (int i = 0; i < n; i++) {
        Seq& q = seqs_[sl[i]];
        if (from[i] < 0) {  // joined after the queued step was launched (or ended: no room)
            if (!full[i]) cnt[i] = 0;
            continue;
        }
        const int* em = batch_host_ + (bbuf_ * kMaxBatch + from[i]) * 64;
        const int c = em[0];
        cnt[i] = c;
        for (int j = 0; j < c; j++) out[i * 64 + j] = em[1 + j];
        const bool lkstep = blkr_[bbuf_][from[i]] > 0;
        q.count_step(lkstep, lkstep ? blkr_[bbuf_][from[i]] : bkvs_[bbuf_][from[i]], c);
        // [q27-bdfl] drafts made by a block-drafting batched launch: not MTP statistics (review M1: recorded per launch;
        // drafts of single-sequence block steps count as on master)
        const bool bstep = bblk_[bbuf_][from[i]] && !lkstep;
        if (!q.constrained && !bclamp_[bbuf_][from[i]] && !lkstep && !bstep) observe(bkvs_[bbuf_][from[i]], c - 1);
        if (bstep) df_steps_++, df_tok_ += c;
        if (lkb_on_) {
            const int s = sl[i];
            if (lkb_len_[s] >= 0) lkb_len_[s] += c;
            static const float ema_min = env_double("QE_LKB_EMA_MIN", 2.f);
            if (lkstep) {
                lkb_ema_[s] = 0.7f * lkb_ema_[s] + 0.3f * (c - 1);
                if (lkb_ema_[s] < ema_min) lkb_mode_[s] = 0, lkb_cool_[s] = 16, lkb_ema_[s] = 3.5f;  // no better than MTP
            }
            if (lkb_cool_[s] > 0) lkb_cool_[s]--;
            else if (em[31] > 0) lkb_mode_[s] = 1, lkb_miss_[s] = 0;
            else if (++lkb_miss_[s] >= lkb_hold_) lkb_mode_[s] = 0;
            lkb_slotsteps_++;
            if (lkstep) lkb_steps_++, lkb_rows_sum_ += blkr_[bbuf_][from[i]], lkb_tok_ += c;
        }
        if (q.want_drafts) q.drafts.assign(em + 32, em + 32 + bkdn_[bbuf_][from[i]]);
        q.rb_pos = q.pos;
        q.rb_rows = c;
        q.rb_batched = true;
        q.rb_epoch = ahead && std::find(bslots_.begin(), bslots_.end(), sl[i]) != bslots_.end() ? -1 : epoch_;
        q.rb_launch = q.rb_epoch < 0 ? -1 : q.launches;
        q.pos += c;
        q.seq.push_back(q.pending);
        for (int j = 0; j + 1 < c; j++) q.seq.push_back(out[i * 64 + j]);
        q.pending = out[i * 64 + c - 1];
        q.used = ++tick_;
    }
    bbuf_ ^= 1;
    binflight_ = ahead;
    static const int lks = env_int("QE_LKB_STATS", 0);
    if (lkb_on_ && lks > 0 && ++lkb_bsteps_ % lks == 0)
        fprintf(stderr, "[lkb] %lld batched steps, %lld slot-steps, lookup %lld (%.1f%%), %.2f rows %.2f tok per lookup step\n",
                lkb_bsteps_, lkb_slotsteps_, lkb_steps_, 100.0 * lkb_steps_ / std::max(1LL, lkb_slotsteps_),
                (double)lkb_rows_sum_ / std::max(1LL, lkb_steps_), (double)lkb_tok_ / std::max(1LL, lkb_steps_));
}

int Engine::spec_step(int* out) {
    vram_tick();
    // the current slot must belong to a running reply: not released, its prompt not still being prefilled (a step there
    // would continue another conversation and hand its tokens to the caller's request)
    if (pf_of(cur_) || !seqs_[cur_].active) {
        static long long n_bug = 0;
        static auto t_bug = std::chrono::steady_clock::time_point{};
        n_bug++;
        const auto now = std::chrono::steady_clock::now();
        if (now - t_bug > std::chrono::seconds(1)) {  // at most one line per second, with the count
            t_bug = now;
            fprintf(stderr, "[qengine] BUG: single step on slot %d (%s): no tokens; the caller must qe_resume its running "
                            "sequence first (%lld refused steps)\n", cur_, pf_of(cur_) ? "its prompt is being prefilled" : "not active", n_bug);
            fflush(stderr);
        }
        return 0;
    }
    Seq& q = seqs_[cur_];
    if (q.paused) {  // stepped alone: resume as soon as its region fits (else no tokens yet)
        if (!unpause_slot(cur_)) return 0;
        resync(q, cur_);
    }
    if (k_ == 0) {  // plain decoding
        q.seq.push_back(q.pending);
        out[0] = q.last_tok = q.pending = decode(q.last_tok);
        if (q.pen) {
            const int t = out[0], at = q.pos;  // decode advanced pos to the new token's
            pool_->run([&](int r) { workers_[r]->pen_host(&t, 1, at); });
        }
        q.count_step(false, 0, 1);
        return 1;
    }
    const int kr = std::max(k_, use_block(cur_) ? kDflDrafts : 0);  // drafts a step may verify (room)
    if (binflight_) {  // switching from batched steps: undo the queued one
        finish_batch();
        resync(q, cur_);
    }
    if (!inflight_ && q.pos + 2 * (kr + 1) + 1 > q.max_t &&  // room for this step and the next
        !room_or_pause(cur_, std::min(q.pos + 2 * (kr + 1) + 1, max_ctx_))) {
        if (q.paused) return 0;  // paused for a sequence worth more: no tokens until it resumes
        const int need = std::min(q.pos + 2 * (kr + 1) + 1, max_ctx_);
        if (pool_tokens_ < pool_tokens0_) {  // shrunk under VRAM pressure: never an early end (review H2)
            if (!(pool_regrow_now(total_for(cur_, need)) && room_or_pause(cur_, need))) {
                q.vwait = true;
                const double tn = vnow_s();
                if (!q.paused && tn - q.vtry >= 1.0) {  // (held archive; else no tokens, retried after a second, R4-M2)
                    q.vtry = tn;
                    pause_slot(cur_);
                }
                return 0;
            }
        } else {
            out[0] = cfg_.eos;  // no room left even alone at the full pool: the sequence ends here (like reaching max tokens)
            return 1;
        }
    }
    q.vwait = false;
    CHECK(q.pos + kr + 1 <= q.max_t, "context full");
    // lookup drafts (QE_LOOKUP): the device history must be this sequence's; a lookup step is launched once the
    // previous step's result is known (no step queued ahead while the text is being copied)
    const bool lk_ok = lk_on_ && !q.constrained && !q.want_drafts && !q.no_lookup;
    if (lk_ok && !inflight_ && lk_slot_ != cur_) {
        std::vector<int> h(q.seq.size() + 1);
        for (size_t j = 0; j < q.seq.size(); j++) h[j] = lk_tok(q.seq[j]);
        h.back() = q.pending;
        pool_->run([&](int r) { workers_[r]->lk_set_history(h.data(), (int)h.size()); });
        CUDA_CHECK(cudaSetDevice(workers_[0]->device));
        lk_next_ = *workers_[0]->lk_cnt_h_;  // (written by lk_set_history's stream before its sync)
        lk_slot_ = cur_;
    }
    const bool lk_live = lk_ok && lk_slot_ == cur_;
    if (!inflight_) {
        int L = lk_live ? lk_next_ : 0;
        if (L > 0) {  // room for the lookup rows and a following MTP step
            const int need = q.pos + L + 2 * (kr + 1) + 1;
            if (need > q.max_t) ensure_cap(cur_, std::min(need, max_ctx_));
            L = std::min(L, std::max(0, q.max_t - q.pos - 2 * (kr + 1) - 1));
        }
        launch_step(buf_, q.pos, L);
        inflight_ = true;
    }
    // queue the next step before waiting for this one (if two steps still fit the slot, and the
    // reply's limit leaves room for a token even if every draft of this one is accepted)
    const int worst = q.pos + buf_kv_[buf_] + 1;  // the slot's position after this step, at most
    ahead_ = lookahead_ && !q.constrained && !q.no_ahead && q.pos + 2 * (kr + 1) <= q.max_t &&
             (q.end == 0 || worst < q.end) && !(lk_live && (lk_next_ > 0 || buf_lk_[buf_]));
    if (ahead_) launch_step(buf_ ^ 1, worst, 0);
    static const bool alog = env_int("QE_AHEAD_LOG", 0) != 0;  // (q27_1card: why a single step is not queued ahead)
    if (alog) {
        static long long n = 0, na = 0, nlk = 0, nlkb = 0, nroom = 0, ncon = 0, nend = 0;
        n++;
        if (ahead_) na++;
        else if (q.constrained || q.no_ahead || !lookahead_) ncon++;
        else if (!(q.pos + 2 * (kr + 1) <= q.max_t)) nroom++;
        else if (!(q.end == 0 || worst < q.end)) nend++;
        else if (lk_live && lk_next_ > 0) nlk++;
        else nlkb++;
        if (n % 200 == 0)
            fprintf(stderr, "[ahead] steps %lld queued ahead %lld | not: lookup found %lld, lookup step %lld, room %lld, end %lld, constrained/off %lld"
                    " | MTP-cache syncs behind a block step %lld\n", n, na, nlk, nlkb, nroom, nend, ncon, mkv_sync_ahead_);
    }
    CUDA_CHECK(cudaSetDevice(workers_[0]->device));
    CUDA_CHECK(cudaEventSynchronize(emit_ev_[buf_]));
    const int* em = emit_host_ + buf_ * 64;
    const int cnt = em[0];
    for (int i = 0; i < cnt; i++) out[i] = em[1 + i];
    q.count_step(buf_lk_[buf_] != 0, buf_kv_[buf_], cnt);
    if (buf_blk_[buf_]) df_steps_++, df_tok_ += cnt;
    if (buf_mkv_[buf_]) {  // [q27-mtpkv-defer] this block step left cnt rows (anchor + accepted drafts) in the ring
        mkv_n_ += cnt;
        buf_mkv_[buf_] = false;
    }
    if (dfl_on_) {  // the slot's copy signal
        if ((int)dcopy_.size() < (int)seqs_.size()) dcopy_.resize(seqs_.size(), 0.f);
        dcopy_[cur_] = 0.8f * dcopy_[cur_] + (buf_lk_[buf_] ? 0.2f : 0.f);
    }
    if (!q.constrained && !buf_lk_[buf_] && !buf_blk_[buf_]) {  // kd = 0 / lookup / block steps would skew the MTP statistics / step-time model
        if (!buf_clamped_[buf_]) observe(buf_kv_[buf_], cnt - 1);  // capped drafts: biased
        observe_time(buf_);
    }
    if (lk_live) {
        lk_next_ = em[31];  // the lookup drafts this step found for the next one
        lk_steps_ += buf_lk_[buf_];
        lk_rows_ += buf_lk_[buf_] ? buf_kv_[buf_] : 0;
        lk_tok_ += buf_lk_[buf_] ? cnt : 0;
        steps_all_++;
    }
    if (q.want_drafts) q.drafts.assign(em + 32, em + 32 + buf_kd_[buf_]);
    q.rb_pos = q.pos;
    q.rb_rows = cnt;
    q.rb_epoch = ahead_ ? -1 : epoch_;
    q.rb_batched = false;
    buf_ ^= 1;
    inflight_ = ahead_;
    q.pos += cnt;
    // processed inputs this step: the pending token and the accepted drafts out[0..cnt-1)
    q.seq.push_back(q.pending);
    for (int i = 0; i + 1 < cnt; i++) q.seq.push_back(out[i]);
    q.pending = out[cnt - 1];
    return cnt;
}

void Engine::debug_hidden(const int* ids, int n, float* out) {
    CHECK(n <= kMaxGemvTokens, "debug_hidden n");
    reset();
    std::vector<float*> bufs(workers_.size());
    for (size_t r = 0; r < workers_.size(); r++) {
        CUDA_CHECK(cudaMallocHost(&bufs[r], (size_t)cfg_.layers * n * cfg_.hidden * 4));
        workers_[r]->debug_hidden = bufs[r];
    }
    step(ids, n, true);
    memcpy(out, bufs[0], (size_t)cfg_.layers * n * cfg_.hidden * 4);
    for (size_t r = 0; r < workers_.size(); r++) {
        workers_[r]->debug_hidden = nullptr;
        cudaFreeHost(bufs[r]);
    }
}

void Engine::logits(float* out, int m) {
    // m == 1: the last row (the prompt end / last token), whatever the last forward's row count
    const int first = m == 1 ? last_rows_ - 1 : 0;
    for (size_t r = 0; r < workers_.size(); r++) {
        const CardPlan& p = plan_[r];
        CUDA_CHECK(cudaSetDevice(workers_[r]->device));
        CUDA_CHECK(cudaMemcpy2D(out + p.vocab.b, (size_t)cfg_.vocab * 4,
                                workers_[r]->logits_ + (size_t)first * p.vocab.size(),
                                (size_t)p.vocab.size() * 4, (size_t)p.vocab.size() * 4, m,
                                cudaMemcpyDeviceToHost));
    }
}

// ---------------------------------------------------------------- VRAM pressure (other processes take memory)

void Engine::vram_marks(size_t* low, size_t* target) const {
    // (marks for the default 1.5 GB reserve, scaled down with a smaller one: the steady free memory sits below it)
    const double sc = std::min(1.0, (double)reserve_min_ / 1.5e9);
    static const size_t low0 = (size_t)env_int("QE_VRAM_LOW_MB", 384) << 20, target0 = (size_t)env_int("QE_VRAM_TARGET_MB", 1024) << 20;
    *low = env_set("QE_VRAM_LOW_MB") ? low0 : std::max<size_t>((size_t)32 << 20, (size_t)(low0 * sc));
    *target = env_set("QE_VRAM_TARGET_MB") ? target0 : std::max<size_t>(*low + ((size_t)64 << 20), (size_t)(target0 * sc));
}

// the pool total that gives slot s room for need positions (its region at its floor next to everything else)
size_t Engine::total_for(int s, int need) const {
    const Seq& q = seqs_[s];
    const size_t want = units(min_cap(need) - q.split), have = units_of(q);
    return pool_tokens_ + (want > have ? want - have : 0) + 1024;
}

void Engine::vram_tick() {
    if (!vram_adapt_ || workers_.empty() || !workers_[0]->pool_vmm() || pool_tokens0_ == 0) return;
    static const double every = env_int("QE_VRAM_CHECK_MS", 200) / 1e3;
    const double now = vnow_s();
    if (now - vlast_ < every) return;
    vlast_ = now;
    // what other processes took on each card (their growth since the start, gpu_others.h): only that is given back,
    // and all of it comes back once they give it up
    size_t low = 0, target = 0;
    vram_marks(&low, &target);
    if (vwatch_.size() != workers_.size()) vwatch_.assign(workers_.size(), qe_gpu_others::Watch{});
    if (vfree0_.size() != workers_.size()) {
        vfree0_.assign(workers_.size(), 0);
        vfree0p_.assign(workers_.size(), 0);
        vfree0t_.assign(workers_.size(), now);
    }
    size_t need_tok = 0, back_bytes = SIZE_MAX;
    long long og_max = 0;
    bool back = pool_tokens_ < pool_tokens0_;
    for (size_t r = 0; r < workers_.size(); r++) {
        auto& w = workers_[r];
        const size_t f = w->free_mem(), stb = w->slot_token_bytes();
        const long long own = (long long)(w->weight_bytes + w->cache_bytes);
        // (NVML on demand below the low mark; while the pool is shrunk every 2 s for the way back, else every 10 s)
        const long long og = vwatch_[r].growth_lazy(f < low, pool_tokens_ < pool_tokens0_ ? 2.0 : 10.0, vnow_s, w->device, f, own,
                                                     384LL << 20, "[qengine]");
        og_max = std::max(og_max, og);
        // (the minimum free at the full pool over a 300 s window: one transient dip of our own does not lower the way
        // back's floor for good, review R5-L6)
        if (pool_tokens_ >= pool_tokens0_ && og <= (64LL << 20)) {  // (per card, review R6-L6)
            if (now - vfree0t_[r] > 300.0) { vfree0p_[r] = vfree0_[r]; vfree0_[r] = 0; vfree0t_[r] = now; }
            vfree0_[r] = vfree0_[r] ? std::min(vfree0_[r], f) : f;
        }
        const long long given = (long long)((pool_tokens0_ - pool_tokens_) * stb);  // what this card gave up so far
        // give back what the others took at most (review N-M3), so that the target is free again
        if (f < low && og > (128LL << 20) && given < og + (64LL << 20)) {
            const long long want = std::min<long long>((long long)(target - f), og + (64LL << 20) - given);
            if (want > 0) need_tok = std::max(need_tok, ((size_t)want + stb - 1) / stb);
        }
        // back: what was given up beyond what the others still hold plus the 64 MB a shrink gives on top (no regrow
        // right after a capped shrink, review R4-L5); all of it once they are down to 64 MB, while this card keeps the
        // low mark + 16 MB free, or what it had free at the full pool less 32 MB when that is lower (a lowered reserve,
        // the desktop card: the way back reaches the start size, review N-M4)
        const long long keep_given = og > (64LL << 20) ? og + (64LL << 20) : 0;
        long long floor_f = (long long)low + (16LL << 20);
        // (the steady minimum: this window's, and the previous window's until this one is 60 s old)
        size_t f0 = vfree0_[r];
        if (vfree0p_[r] && (now - vfree0t_[r] < 60.0 || !f0)) f0 = f0 ? std::min(f0, vfree0p_[r]) : vfree0p_[r];
        if (f0 > (32u << 20))
            floor_f = std::max((long long)low / 2, std::min(floor_f, (long long)f0 - (32LL << 20)));
        const long long b2 = std::min<long long>(given - keep_given, (long long)f - floor_f);
        if (b2 <= 0) back = false;
        else back_bytes = std::min(back_bytes, (size_t)b2);
    }
    if (need_tok) {
        if (now < vback_) return;  // (a shrink that freed nothing: backoff, review M3)
        // hysteresis: right after a regrow, a shrink needs the others to have grown since (review N-M6)
        if (now - vregrow_t_ < 5.0 && og_max <= vregrow_og_ + (64LL << 20)) return;
        const size_t floor_tok = std::min(pool_tokens_, (size_t)16384 + slack_);
        const size_t c = pool_tokens_ > need_tok + 1024 ? (pool_tokens_ - need_tok - 1024) / 1024 * 1024 : 0;
        if (pool_shrink(std::max(c, floor_tok))) vback_step_ = 0.2;
        else {
            vback_ = now + vback_step_;
            vback_step_ = std::min(10.0, vback_step_ * 2);
        }
        return;
    }
    vog_last_ = og_max;
    if (back && back_bytes != SIZE_MAX && pool_regrow(std::min(back_bytes, (size_t)512 << 20))) {
        vregrow_t_ = now;
        vregrow_og_ = og_max;
    }
}

// The pool cannot go below `keep` (computed first, with no side effects: review H3 / M3): the active regions, each
// decoding one with its growth floor (min_cap: no running out of room right after a shrink, H2), plus the referenced
// prefixes (relocatable). Then idle regions are trimmed, compacted, prefixes moved down, idle conversations archived.
bool Engine::pool_shrink(size_t ceil_tokens) {
    if (ceil_tokens >= pool_tokens_) return false;
    size_t keep = 0;  // what stays whatever is evicted
    for (size_t j = 0; j < seqs_.size(); j++) {
        const Seq& x = seqs_[j];
        if (!x.active || x.max_t <= 0) continue;
        const bool decoding = !x.paused && !pf_of(j);
        keep += decoding ? std::max(units_of(x), units(min_cap(std::min(x.pos + 2 * kMaxSpecK + 4, max_ctx_)) - x.split)) : units_of(x);
    }
    for (auto& p : pres_)
        if (p.refs > 0) keep += units(p.n);
    ceil_tokens = std::max(ceil_tokens, (keep + 1023) / 1024 * 1024);
    if (ceil_tokens + 1024 > pool_tokens_) return false;  // (nothing to free: no side effects, the caller backs off)
    QeWdSlow slow;  // (region moves and releases: the peers' waits are not a dead GPU)
    const double t0 = vnow_s();
    finish();
    const size_t p0 = pool_tokens_;
    for (size_t j = 0; j < seqs_.size(); j++) {  // idle conversations: trimmed to their contents
        Seq& x = seqs_[j];
        const int keepr = x.pos ? std::min(x.max_t, (x.pos + 2 * kMaxSpecK + 4 + 1023) / 1024 * 1024) : 0;
        if (!x.active && x.max_t > keepr) place(j, x.off, keepr);
    }
    auto top = [&] {
        size_t t = 0;
        for (const Seq& x : seqs_)
            if (x.max_t > 0) t = std::max(t, x.off + units_of(x));
        for (auto& p : pres_) t = std::max(t, p.off + units(p.n));
        return t;
    };
    // referenced prefixes past the ceiling move down into a gap (the slots reading them are re-pointed), so a pinned
    // system prompt at the pool top no longer blocks the shrink (review H3)
    auto relocate = [&] {
        for (size_t i = 0; i < pres_.size(); i++) {
            GpuPrefix& p = pres_[i];
            if (p.refs == 0 || p.off + units(p.n) <= ceil_tokens) continue;  // (unreferenced ones are dropped, N-L6)
            std::vector<std::pair<size_t, size_t>> used;
            used_intervals(used);
            used.erase(std::remove_if(used.begin(), used.end(), [&](const std::pair<size_t, size_t>& u) { return u.first == p.off; }), used.end());
            used.push_back({ceil_tokens, ceil_tokens});
            std::sort(used.begin(), used.end());
            size_t cur = 0;
            for (auto& u : used) {
                if (u.first >= cur + units(p.n) && cur + units(p.n) <= ceil_tokens && cur < p.off) { move_prefix(i, cur); break; }
                cur = std::max(cur, u.second);
            }
        }
    };
    compact();
    relocate();
    int evicted = 0;
    while (top() > ceil_tokens) {  // unused prefix regions, then idle conversations to the archive (active ones stay)
        if (drop_lru_prefix() || (evict_one(-1, {}) && ++evicted)) { compact(); relocate(); continue; }
        break;
    }
    const size_t nc = std::min(p0, (std::max(top(), ceil_tokens) + 1023) / 1024 * 1024);
    if (nc >= p0) return false;
    size_t freed = 0;
    for (auto& w : workers_) freed = std::max(freed, w->pool_release_above(nc * w->slot_token_bytes()));
    pool_tokens_ = nc;
    if (shrink_why_)  // [dyn-slots-r5] a slot's state takes the room
        fprintf(stderr, "[qengine] slots: KV pool %zu -> %zu tokens for %s (%.0f MB per card freed, %d idle conversation%s archived, "
                "%.0f ms)\n", p0, nc, shrink_why_, freed / 1048576.0, evicted, evicted == 1 ? "" : "s", (vnow_s() - t0) * 1e3);
    else
        fprintf(stderr, "[qengine] VRAM pressure: KV pool %zu -> %zu tokens (%.0f MB per card freed, %d idle conversation%s archived, "
                "%.0f ms); grows back once the memory is free\n", p0, nc, freed / 1048576.0, evicted, evicted == 1 ? "" : "s",
                (vnow_s() - t0) * 1e3);
    return true;
}

bool Engine::move_prefix(size_t i, size_t noff) {
    GpuPrefix& p = pres_.at(i);
    if (noff >= p.off) return false;
    const size_t n = units(p.n), from = p.off;
    pool_->run([&](int r) { workers_[r]->move_pool_bytes(noff, from, n); });
    p.off = noff;
    for (size_t j = 0; j < seqs_.size(); j++)
        if (seqs_[j].pre == (int)i)
            pool_->run([&](int r) {
                workers_[r]->set_prefix((int)j, p.off, p.n);
                workers_[r]->clear_graphs((int)j);
            });
    if (pool_log_) printf("pool: prefix of %d tokens moved %zu -> %zu (VRAM pressure)\n", p.n, from, noff), fflush(stdout);
    return true;
}

bool Engine::pool_regrow(size_t max_add_bytes) {
    size_t stb = 0;
    for (auto& w : workers_) stb = std::max(stb, w->slot_token_bytes());
    const size_t add = std::max<size_t>(1024, max_add_bytes / std::max<size_t>(stb, 1) / 1024 * 1024);
    const size_t nc = std::min(pool_tokens0_, pool_tokens_ + add);
    if (nc <= pool_tokens_) return false;
    QeWdSlow slow;
    for (auto& w : workers_)
        if (!w->pool_map_upto(nc * w->slot_token_bytes())) {  // out of memory again: back to the old ceiling
            for (auto& x : workers_) x->pool_release_above(pool_tokens_ * x->slot_token_bytes());
            return false;
        }
    fprintf(stderr, "[qengine] VRAM free again: KV pool %zu -> %zu tokens (start size %zu)\n", pool_tokens_, nc, pool_tokens0_);
    pool_tokens_ = nc;
    n_room_++;  // (paused slots try again, review N-M5)
    return true;
}

// up to need_tokens of pool (a request or a decoding sequence waits for it): as far as every card keeps the low mark
// free now, without the hold of vram_tick (H1 / H2)
bool Engine::pool_regrow_now(size_t need_tokens) {
    if (!vram_adapt_ || pool_tokens_ >= pool_tokens0_ || need_tokens <= pool_tokens_) return false;
    size_t low = 0, target = 0;
    vram_marks(&low, &target);
    size_t tok = std::min(pool_tokens0_, (need_tokens + 1023) / 1024 * 1024) - pool_tokens_;
    for (auto& w : workers_) {  // (down to the target, not the low mark that shrinks: no back and forth, review N-M6)
        const size_t f = w->free_mem(), stb = w->slot_token_bytes();
        tok = std::min(tok, f > target ? (f - target) / stb / 1024 * 1024 : 0);
    }
    if (tok < 1024 || !pool_regrow(tok * workers_[0]->slot_token_bytes())) return false;
    vregrow_t_ = vnow_s();
    vregrow_og_ = vog_last_;  // (review R4-L5: the hysteresis compares against the growth at this regrow)
    return true;
}

// ---------------------------------------------------------------- [dyn-slots-r5] dynamic slots (lazy slot state)
// [dyn-slots-r45fix] (review M2) the decision in one place: plan_slots makes it, dfl_init's memory check charges one slot by it
bool Engine::lazy_slots_want(int nslots) const {
#ifdef _WIN32
    const bool win = true;   // (device VMM under WDDM untested for the slot state: as the Qwen4 lazy blocks)
#else
    const bool win = false;
#endif
    bool vmm = true;
    for (auto& w : workers_) vmm = vmm && qe_vmm::supported(w->device);
    return nslots > 1 && vram_adapt_ && vmm && !win && env_int("QE_SLOT_LAZY", 1) != 0 &&
           env_int("QE_DYN_SLOTS", env_int("FLASH_DYN_SLOTS", 1)) != 0;
}
size_t Engine::ceiling_for(int nb) const {
    if (!lazy_slots_) return pool_tokens0_;
    size_t c = pool_start_tokens_;
    for (size_t r = 0; r < workers_.size(); r++) {  // (whole chunks of the start's mapping, minus nb - 1 slots' state)
        const Worker& w = *workers_[r];
        c = std::min(c, slotp::pool_ceiling_card(pool_start_end_[r], nb, w.slot_lazy_bytes(), w.pool_chunk(), w.slot_token_bytes()));
    }
    return c / 1024 * 1024;
}
int Engine::slots_backed() const {
    int n = 0;
    for (size_t i = 0; i < seqs_.size(); i++) n += workers_[0]->slot_backed((int)i);
    return n;
}
bool Engine::back_slot(int s, const char* why) {
    if (!lazy_slots_ || workers_[0]->slot_backed(s)) return true;
    auto refuse = [&](const char* what) {
        n_dmap_refused_++;
        if (vnow_s() - dmap_refused_log_t_ >= 60) {
            fprintf(stderr, "[qengine] slots: grow refused for slot %d (%s): an idle slot is reused, else the request waits (%lld refusals so "
                    "far)\n", s, what, n_dmap_refused_);
            dmap_refused_log_t_ = vnow_s();
        }
        return false;
    };
    if (!workers_[0]->pool_vmm()) return refuse("the KV pool is one allocation");
    const int nb = slots_backed();
    const size_t c = ceiling_for(nb + 1), floor = std::min(pool_start_tokens_, (size_t)32768 + slack_);
    if (c < floor) return refuse("the pool would drop below 32K tokens");
    const double t0 = vnow_s();
    const size_t p0 = pool_tokens_;
    finish();
    std::vector<char> ok(workers_.size(), 0);
    static const int fail_n = env_int("QE_TEST_SLOT_MAP_FAIL", 0);  // (tests: every fail_n-th grow refused after the pool shrank)
    static int tries = 0;
    // [dyn-slots-r45fix] (review L10) when every card already has the slot's state free next to its reserve, the map goes
    // first: a refused map then costs no compaction or eviction (and no regrow that could fail); the shrink follows
    bool map_first = pool_tokens_ > c && fail_n == 0;
    for (size_t r = 0; r < workers_.size() && map_first; r++)
        map_first = workers_[r]->free_mem() >= workers_[r]->slot_lazy_bytes() + reserve_min_;
    if (map_first) {
        pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(s); });
        if (std::find(ok.begin(), ok.end(), 0) != ok.end()) {  // all cards or none (the pool is untouched)
            pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
            return refuse("no card memory for its state");
        }
    }
    if (pool_tokens_ > c) {
        shrink_why_ = "a slot's state";
        const bool sh = pool_shrink(c);
        shrink_why_ = nullptr;
        if (!sh || pool_tokens_ > c) {
            if (map_first) pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
            if (pool_tokens_ < p0) pool_regrow((p0 - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
            return refuse("the pool's top holds running conversations");
        }
    }
    const bool test_fail = !map_first && fail_n > 0 && ++tries % fail_n == 0;
    if (!map_first && !test_fail) pool_->run([&](int r) { ok[r] = workers_[r]->slot_map(s); });
    if (!map_first && (test_fail || std::find(ok.begin(), ok.end(), 0) != ok.end())) {  // all cards or none
        pool_->run([&](int r) { workers_[r]->slot_unmap(s); });
        if (pool_tokens_ < p0) pool_regrow((p0 - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
        return refuse(test_fail ? "test hook" : "no card memory for its state");
    }
    pool_tokens0_ = c;  // (VRAM pressure regrows up to here: the slot's state keeps its memory)
    const long long us = (long long)((vnow_s() - t0) * 1e6);
    n_dgrow_++;
    n_dmaps_++;
    dmap_us_ += us;
    dmap_max_us_ = std::max(dmap_max_us_, us);
    dmap_pool_mb_ += (long long)((p0 > pool_tokens_ ? p0 - pool_tokens_ : 0) * workers_[0]->slot_token_bytes() >> 20);
    dpeak_ = std::max(dpeak_, nb + 1);
    fprintf(stderr, "[qengine] slots: grow to %d of %zu (slot %d; %s; KV pool %zu -> %zu tokens, %.1f ms)\n", nb + 1, seqs_.size(), s, why, p0,
            pool_tokens_, us / 1e3);
    return true;
}
bool Engine::give_back(int keep) {
    if (!lazy_slots_) return false;
    int nb = slots_backed(), given = 0;
    const size_t p0 = pool_tokens_;
    std::string list;
    // [dyn-slots-r45fix] (review H1) slot 0 goes back too when it is empty and not selected (a lazy range since the fix; the
    // warm-up graphs use its fixed addresses, slot_map re-initialises it); never the selected slot or `keep`
    auto may = [&](int j) {
        const Seq& x = seqs_[j];
        bool rel = true;
        for (auto& w : workers_) rel = rel && w->slot_releasable(j);
        return slotp::give_back_may(j == keep, j == cur_, workers_[0]->slot_backed(j), rel,
                                    x.active || x.paused || x.pos > 0 || !x.seq.empty() || pf_of(j) || bg_.slot == j);
    };
    {   // (review L7) nothing in flight touches a slot whose state goes back (a batch it was dropped from included)
        bool any = false;
        for (int j = 0; j < (int)seqs_.size() && !any && nb > 1; j++) any = may(j);
        if (!any) return false;
        finish();
    }
    for (int j = (int)seqs_.size() - 1; j >= 0 && nb > 1; j--) {
        Seq& x = seqs_[j];
        if (!may(j)) continue;
        if (x.max_t > 0 || x.pre >= 0) {  // (an empty slot's region holds nothing)
            detach(j);
            place(j, x.off, 0);
        }
        pool_->run([&](int r) { workers_[r]->slot_unmap(j); });
        nb--, given++;
        n_dshrink_++;
        list += (list.empty() ? "" : ", ") + std::to_string(j);
    }
    if (!given) return false;
    pool_tokens0_ = ceiling_for(nb);
    if (pool_tokens_ < pool_tokens0_) pool_regrow((pool_tokens0_ - pool_tokens_) * workers_[0]->slot_token_bytes() * 2);
    fprintf(stderr, "[qengine] slots: back to %d of %zu (empty slot%s %s: state to the KV pool; pool %zu -> %zu tokens)\n", slots_backed(),
            seqs_.size(), given > 1 ? "s" : "", list.c_str(), p0, pool_tokens_);
    return pool_tokens_ > p0;
}
// a conversation that reuses nothing of its own (pick_slot after its own-state steps): src/slot_policy.h steps 1-6. A backed
// slot without a conversation is taken; a grow while the pool keeps every resident conversation (or every idle one is busy /
// warm / would be lost); else -1: 2.0's overwrite order among the backed slots (the cheapest context first)
int Engine::dyn_pick(int n, int k) {
    static const double warm_s = env_double("QE_DYN_WARM_S", 10.0);
    static const long long warm_tok = env_ll("QE_DYN_WARM_TOKENS", 4096);
    const int S = (int)seqs_.size(), nb = slots_backed();
    const double t = mono_s();
    std::vector<slotp::SlotView> v(S);
    size_t held = 0;
    for (int j = 0; j < S; j++) {
        const Seq& q = seqs_[j];
        slotp::SlotView& x = v[j];
        x.conv = q.pos > 0;
        x.active = q.active || pf_of(j);
        x.claimed = x.backed = workers_[0]->slot_backed(j);
        x.idle_s = q.last_s > 0 ? t - q.last_s : 1e9;
        x.turns = q.turns;
        x.tokens = q.pos;
        x.used = q.used;
        if (q.max_t > 0) held += units_of(q);
    }
    size_t held_keep = held;  // (review M3) what a grow's pool shrink cannot drop: prefixes nobody reads go first
    for (auto& p : pres_) {
        held += units(p.n);
        if (p.refs > 0) held_keep += units(p.n);
    }
    const slotp::Scan sc = slotp::scan(v, warm_s, warm_tok);
    const size_t want = units(std::min<size_t>((size_t)n + k + 4096, max_ctx_)), ceil1 = ceiling_for(nb + 1);
    slotp::In in;
    in.claimed = nb;
    in.max = S;
    in.claimed_free = sc.cfree >= 0;
    in.lent_free = sc.lfree >= 0;
    in.grow_free = sc.lfree >= 0 && slotp::grow_keeps_all(held, want, ceil1);
    in.idle_any = sc.v_any >= 0;
    in.idle_cold = sc.v_cold >= 0;
    if (sc.v_cold >= 0 && nb < S) {
        in.no_reuse = slotp::no_reuse_for(archive_budget_ > 0, false, true, false);
        // [dyn-slots-r45fix] (review L9) below the max the cold one leaves only when its copy survives in the archive (as R4 /
        // Flash: copy_fits); else the new conversation grows
        if (in.no_reuse == slotp::Why::NONE) {
            const Seq& q = seqs_[sc.v_cold];
            size_t need = 0;
            for (auto& w : workers_) need += w->archive_bytes(q.split, q.pos);
            if (!slotp::copy_fits(archive_used_, 0, need, 0, ram_budget())) in.no_reuse = slotp::Why::ARCHIVE_TIGHT;
        }
    }
    const slotp::Out d = slotp::decide(in);
    if (d.pick == slotp::Pick::TAKE_FREE) {
        n_dfree_++;
        return sc.cfree;
    }
    // [dyn-slots-r45fix] (review M3) every grow reason: only when the pool's ceiling with one more slot keeps every resident
    // conversation and the new one; else the grow's shrink would evict one (lost with the archive off): reuse / 2.0's order
    if (d.pick == slotp::Pick::GROW && slotp::grow_keeps_all(held_keep, want, ceil1)) {
        const char* why = d.why == slotp::Why::NOT_SHORT ? "the KV pool keeps every resident conversation" : slotp::why_text(d.why);
        if (back_slot(sc.lfree, why)) return sc.lfree;
    }
    if (d.pick == slotp::Pick::QUEUE) n_dqueue_++;
    else n_dreuse_++;
    return -1;
}
int Engine::slot_counters(long long* out, int n) const {
    const int nb = slots_backed();
    const long long v[] = {(long long)seqs_.size(), nb, std::max(dpeak_, nb), n_dgrow_, n_dreuse_, n_dfree_, n_dqueue_, n_dshrink_,
                           lazy_slots_ ? 1 : 0, n_dmaps_, dmap_us_, dmap_max_us_, 0, 0, 0, 0, n_dmaps_, dmap_us_, n_dmap_refused_,
                           dmap_pool_mb_};
    const int m = std::min<int>(n, (int)(sizeof v / sizeof v[0]));
    for (int i = 0; i < m; i++) out[i] = v[i];
    return m;
}

// a worker's out-of-memory while the engine thread waits for the step (no region moves now): the chunks past every
// region and prefix on that card go back; the pool's ceiling drops to that top on every card's view (the other cards
// keep their chunks mapped; vram_tick releases or regrows them later). Review M4
size_t Engine::emergency_release(int r, size_t need) {
    std::lock_guard<std::mutex> lk(vemerg_mu_);
    size_t t = 0;
    for (const Seq& x : seqs_)
        if (x.max_t > 0) t = std::max(t, x.off + units_of(x));
    for (auto& p : pres_) t = std::max(t, p.off + units(p.n));
    Worker& w = *workers_[r];
    // (only what the allocation needs, + 25 %, review N-L3; never into a region)
    const size_t need_tok = (need + need / 4) / std::max<size_t>(w.slot_token_bytes(), 1) + 1024;
    const size_t want = pool_tokens_ > need_tok ? (pool_tokens_ - need_tok) / 1024 * 1024 : 0;
    const size_t nc = std::max({(t + 1023) / 1024 * 1024, std::min(pool_tokens_, (size_t)16384 + slack_), want});
    if (nc >= pool_tokens_) return 0;
    const size_t freed = w.pool_release_above(nc * w.slot_token_bytes());
    if (freed) {
        pool_tokens_ = nc;
        fprintf(stderr, "[qengine] GPU%d out of memory while serving: KV pool tail released (%.0f MB, pool %zu tokens) for a %.0f MB "
                "allocation\n", w.device, freed / 1048576.0, nc, need / 1048576.0);
    }
    return freed;
}

// QE_DECODE_COMM=auto (club-3090 #1926), as Flash-Next's (flash_capi.cpp decode_calibrate): real decode steps of this
// model, P2P SM stores into the peers vs pinned host memory, single sequence and 4 batched sequences separately; the
// faster path per mode (host only when faster by QE_DECODE_CAL_MARGIN), both timings logged. Dummy prompt, greedy,
// lookup off; both paths give bit-identical tokens. reset() afterwards; P2P everywhere frees the host candidates.
void Engine::decode_calibrate() {
    // its reset()s must not forget the disk cache found at start (only files then: nothing in host memory or pinned)
    struct KeepDisk {
        Engine& e;
        std::list<KvArchive> a;
        size_t used;
        explicit KeepDisk(Engine& x) : e(x), a(std::move(x.archives_)), used(x.disk_used_) { e.archives_.clear(); }
        ~KeepDisk() { e.archives_ = std::move(a); e.disk_used_ = used; }
    } keep_disk(*this);
    if (!comm_.dcal) {  // (comm_free_p2p clears it: no peer access, nothing to time, review L3)
        if (comm_.p2p && comm_.dhost)  // forced QE_DECODE_COMM=host: the same set_dpath rules
            pool_->run([&](int r) { workers_[r]->set_dpath(comm_.dxfer, comm_.dxfer); });
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // the background pinning (archive pool slabs, snapshot buffers) held while the steps run: their memset + register
    // made the 27B c=1 legs swing ~30 % (host faster in 2 of 4 rounds by chance); resumed on every exit
    struct Hold {
        Engine* e;
        bool timed_out = false;  // (review round 3 R8: then the result is not cached)
        explicit Hold(Engine* x) : e(x) {
            timed_out = !e->hpool_.pause(true);
            e->snap_pause_ = true;
            const int n = std::max(0, env_int("QE_DECODE_CAL_PAUSE_MS", 3000)) / 10;
            for (int i = 0; i < n && e->snap_busy_; i++) usleep(10000);
            if (e->snap_busy_) {
                timed_out = true;
                fprintf(stderr, "[comm] decode calibration: snapshot pinning still busy after %d ms (timings may be noisy)\n",
                        n * 10);
            }
        }
        ~Hold() { e->hpool_.pause(false); e->snap_pause_ = false; }
    };
    std::unique_ptr<Hold> hold;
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
    const int k = std::max(0, env_int("QE_DECODE_CAL_K", 3));
    const int nb = num_slots() >= 4 ? 4 : 0;
    const std::string dkey = comm_decode_key(devs_.data(), (int)workers_.size(), comm_.p2p, "27B", model_dir_, k, nb, steps, warm, margin,
                                             "slots " + std::to_string(num_slots()) + " ctx " + std::to_string(req_ctx_));
    {  // the start-up cache (comm_cache.h): the same cards, links, driver, build and model measured before
        DecodeCal dc;
        if (!comm_.dcal_fresh && comm_decode_cache_get(dkey, dc)) {
            pool_->run([&](int r) { workers_[r]->set_dpath(dc.x[0], dc.x[1]); });
            if (dc.x[0] == kXferP2P && dc.x[1] == kXferP2P) {
                pool_->run([&](int r) { workers_[r]->free_dhost(); });
                comm_free_decode_host(comm_);
            }
            comm_.dxfer = dc.x[0];
            comm_decode_cache_log(dc);
            return;
        }
    }
    hold.reset(new Hold(this));  // (measuring: the background pinning waits)
    // nothing of the calibration stays (review M1): the legs run with a fixed draft count (adapt_ 0: no spec graph is
    // captured inside a timed window, the dummy prompt's acceptance never reaches the adaptive draft count), and the
    // adaptive-k statistics, the step-time model and the counters go back to their values from before
    struct Keep {
        Engine* e;
        double an[kMaxSpecK + 2], ad[kMaxSpecK + 2], rs[5], c0, c1;
        int adapt, kh;
        long long lks, lkr, lkt, sa, n[6], lb[5];
        std::vector<std::array<long long, 5>> ds;
        explicit Keep(Engine* x) : e(x) {
            memcpy(an, e->acc_num_, sizeof an), memcpy(ad, e->acc_den_, sizeof ad), memcpy(rs, e->rs_, sizeof rs);
            c0 = e->cost0_, c1 = e->cost1_, adapt = e->adapt_, kh = e->k_heur_;
            lks = e->lk_steps_, lkr = e->lk_rows_, lkt = e->lk_tok_, sa = e->steps_all_;
            const long long* m[6] = {&e->n_grow_, &e->n_move_, &e->n_evict_, &e->n_pause_, &e->n_unpause_, &e->n_release_};
            for (int i = 0; i < 6; i++) n[i] = *m[i];
            for (auto& q : e->seqs_) ds.push_back({q.ds[0], q.ds[1], q.ds[2], q.ds[3], q.ds[4]});
            const long long* l[5] = {&e->lkb_steps_, &e->lkb_rows_sum_, &e->lkb_tok_, &e->lkb_bsteps_, &e->lkb_slotsteps_};
            for (int i = 0; i < 5; i++) lb[i] = *l[i];
            e->adapt_ = 0;
        }
        ~Keep() {
            memcpy(e->acc_num_, an, sizeof an), memcpy(e->acc_den_, ad, sizeof ad), memcpy(e->rs_, rs, sizeof rs);
            e->cost0_ = c0, e->cost1_ = c1, e->adapt_ = adapt, e->k_heur_ = kh;
            e->lk_steps_ = lks, e->lk_rows_ = lkr, e->lk_tok_ = lkt, e->steps_all_ = sa;
            long long* m[6] = {&e->n_grow_, &e->n_move_, &e->n_evict_, &e->n_pause_, &e->n_unpause_, &e->n_release_};
            for (int i = 0; i < 6; i++) *m[i] = n[i];
            for (size_t i = 0; i < ds.size() && i < e->seqs_.size(); i++)
                for (int j = 0; j < 5; j++) e->seqs_[i].ds[j] = ds[i][j];
            long long* l[5] = {&e->lkb_steps_, &e->lkb_rows_sum_, &e->lkb_tok_, &e->lkb_bsteps_, &e->lkb_slotsteps_};
            for (int i = 0; i < 5; i++) *l[i] = lb[i];
        }
    };
    std::unique_ptr<Keep> keep(new Keep(this));
    const bool conc0 = concurrent_;
    std::vector<int> ids(96);
    for (int i = 0; i < (int)ids.size(); i++) ids[i] = 1000 + (int)((i * 7919u + 13u) % 60000u);
    std::vector<int> out(64 * 4), cnt(4);
    CommBusyWatch bwatch(devs_.data(), (int)workers_.size());  // (other processes' GPU use, polled after every leg: comm_cache.h)
    bwatch.start(comm_now_us());
    auto leg = [&](int x, bool batched, int xh = -1) -> double {  // xh: attention exchanges (-1: with x)
        const unsigned long long ls = comm_now_us();
        struct Poll { CommBusyWatch& w; unsigned long long t; ~Poll() { w.poll(t); } } poll{bwatch, ls};
        pool_->run([&](int r) { workers_[r]->set_dpath(x, x, xh); });
        set_concurrent(batched);
        std::vector<int> slots;
        for (int i = 0; i < (batched ? nb : 1); i++) {
            std::vector<int> q = ids;
            q[0] += i;
            if (start(q.data(), (int)q.size(), k) < 0) return -1.0;
            slots.push_back(last_slot());
            set_no_lookup(slots.back(), true);
        }
        auto one = [&] {
            if (batched) step_batch(slots.data(), (int)slots.size(), out.data(), cnt.data());
            else spec_step(out.data());
        };
        for (int i = 0; i < warm; i++) one();
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; i++) one();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / steps;
        for (int sl : slots) set_no_lookup(sl, false);  // (lookup back on for the slots: nothing of the calibration stays)
        reset();
        return ms;
    };
    double tp[2] = {-1, -1}, th[2] = {-1, -1};
    int pick[2] = {kXferP2P, kXferP2P};
    const unsigned long long t0us = comm_now_us();  // (the busy check: GPU use by other processes since here)
    bool noisy = false;  // not cached: the pinning wait timed out (27B) or an extra leg failed
    noisy = hold && hold->timed_out;
    bool ok = true;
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
    pool_->run([&](int r) { workers_[r]->set_dpath(pick[0], pick[1]); });
    if (pick[0] == kXferP2P && pick[1] == kXferP2P) {
        pool_->run([&](int r) { workers_[r]->free_dhost(); });
        comm_free_decode_host(comm_);
    }
    comm_.dxfer = pick[0];
    set_concurrent(conc0);
    reset();
    if (lazy_slots_) {  // [dyn-slots-r5] the calibration's batched slots give their state back (slot 0 selected again first)
        use_slot(0);
        give_back(-1);
    }
    if (ok) {
        // not cached (measured again at the next start): rounds that disagree, or another compute process on the cards
        // (review M2)
        // review round 2 (N3): only a host pick that was not unanimous is refused (the risky direction); a P2P pick
        // (host median not faster by the margin) is cached whatever the round count
        bool split = false;
        for (int b = 0; b < (nb ? 2 : 1); b++) split |= pick[b] == kXferHost && hwins[b] != rounds;
        std::string why;
        if (split || noisy || comm_cache_busy(devs_.data(), (int)workers_.size(), why, t0us, &bwatch)) {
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
                        "sequence: %s (P2P %.2f, host memory %.2f ms/step, host faster in %d/%d)%s; calibration %.0f ms\n", rounds, steps, nm(pick[0]), tp[0], th[0], hwins[0], rounds, bl, ms);
    else
        fprintf(stderr, "[comm] decode collectives (QE_DECODE_COMM=auto): calibration could not run a decode step, P2P SM stores "
                        "(%.0f ms)\n", ms);
}

// ---------------------------------------------------------------- DFlash2 block drafter

void Engine::dfl_init(const std::string& model_dir, int req_ctx) {
    std::string d = env_str("QE_DRAFTER") ? env_str("QE_DRAFTER") : "auto";
    for (auto& c : d) c = (char)tolower((unsigned char)c);  // (review L6: as the server reads it)
    drafter_ = d == "mtp" ? 0 : d == "dflash2" ? 1 : 2;
    if (d != "mtp" && d != "dflash2" && d != "auto")
        fprintf(stderr, "qengine: QE_DRAFTER=%s unknown (mtp, dflash2, auto): auto\n", d.c_str());
    if (drafter_ == 0 || !has_mtp()) return;
    // the drafter checkpoint: QE_DFLASH (directory or file), else <model>/dflash2, else a sibling Qwen3.8-27B-DFlash2
    std::vector<std::string> cand;
    if (const char* e = env_str("QE_DFLASH")) cand.push_back(e);
    std::string md = model_dir;
    while (!md.empty() && md.back() == '/') md.pop_back();
    const std::string parent = md.substr(0, md.find_last_of('/') + 1);
    cand.push_back(md + "/dflash2");
    cand.push_back(parent + "Qwen3.8-27B-DFlash2");
    std::string file;
    for (const auto& c : cand) {
        for (const std::string& f : {c, c + "/model.safetensors"}) {
            struct stat sb;
            if (stat(f.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) { file = f; break; }
        }
        if (!file.empty()) break;
    }
    if (file.empty()) {
        printf("DFlash2 drafter: no checkpoint (QE_DFLASH, %s/dflash2 or %sQwen3.8-27B-DFlash2): MTP drafts\n", md.c_str(), parent.c_str());
        return;
    }
    // [q27-bdfl] QE_DF_BATCH = n: batched steps of up to n sequences draft with the block too (each needs its own ring)
    // default 2 on one card (1 card Swift: harness steady state c = 2 +8 %, c = 3 +6 %, c = 4 -5 %; real server, whole
    // replies: c = 2 +2.8 %, c = 3 -0.9 %); 0 (MTP in every batched step) with more cards until
    // measured there
    df_batch_ = std::max(0, env_int("QE_DF_BATCH", workers_.size() == 1 ? 2 : 0));
    int rings = std::max(1, env_int("QE_DF_RINGS", std::max(2, df_batch_ + 1)));
    size_t need = 0;
    dfl_st_.reset(new SafeTensors);
    bool dfl_bf16 = false;
    size_t dfl_tmp = 0;  // BF16 drafter: the extra peak while it is quantized (freed before the pool is planned)
    try {  // any checkpoint the loader does not expect: MTP, one line, never a stop (review M3)
        // [dfl-cfg] the drafter's config.json next to its weights (issue #36): tap layers, MLP size, RoPE base, norm eps,
        // mask token; none (the fetched W4A16 file): the 27B drafter's values; shapes our kernels do not take: refused
        const size_t sl = file.find_last_of('/');
        const std::string cdir = sl == std::string::npos ? "./" : file.substr(0, sl + 1);
        bool cfg_used = false;
        const std::string cwhy = Worker::dfl_config(cdir + "config.json", cfg_.layers, cfg_.hidden, cfg_.vocab, &dfl_cfg_, &cfg_used);
        if (!cwhy.empty()) throw std::runtime_error("drafter config not supported (" + cwhy + ")");
        // (review S2) the MLP split gives every card at least one 128-row group
        if (workers_.size() > 1 && env_int("QE_DF_TP", 1) != 0 && dfl_cfg_.inter / 128 < (int)workers_.size())
            throw std::runtime_error("intermediate_size " + std::to_string(dfl_cfg_.inter) + " is too small to split over " +
                                     std::to_string(workers_.size()) + " cards (QE_DF_TP=0 keeps it whole)");
        dfl_st_->open(file);
        const std::string why = Worker::dfl_schema(*dfl_st_, dfl_cfg_, cfg_.vocab);
        if (!why.empty()) throw std::runtime_error("not a DFlash2 drafter of the 27B's shape (" + why + ")");
        dfl_bf16 = !dfl_st_->has("fc.weight_packed");
        for (int l = 0; l < kDflLayers && !dfl_bf16; l++)
            for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
                dfl_bf16 |= !dfl_st_->has("layers." + std::to_string(l) + "." + n + ".weight_packed");
        if (cfg_used || dfl_bf16) {
            const auto& c = dfl_cfg_;
            printf("DFlash2 drafter %s: %s, taps after layers %d %d %d %d %d, MLP %d, RoPE base %g, eps %g, mask token %d%s\n",
                   file.c_str(), cfg_used ? "settings from its config.json" : "no config.json (27B drafter settings)", c.taps[0], c.taps[1],
                   c.taps[2], c.taps[3], c.taps[4], c.inter, c.theta, c.eps, c.mask,
                   dfl_bf16 ? ", BF16 projections quantized to INT4 at load (RTN, as the MTP head)" : "");
        }
        need = Worker::dfl_weight_bytes(*dfl_st_, dfl_cfg_, (int)workers_.size(), &dfl_tmp) + rings * workers_[0]->dfl_ring_bytes();
    } catch (const std::exception& e) {
        printf("DFlash2 drafter %s: %s: MTP drafts\n", file.c_str(), e.what());
        fflush(stdout);
        dfl_st_.reset();
        return;
    }
    // memory (user 2026-11-12): auto loads the drafter next to MTP only when the requested context (one conversation)
    // and the requested slots still fit every card with it, counted as plan_slots counts them (review M5: slots from
    // QE_MAX_SEQS / QE_SLOTS, the region slack, the per-position buffers of a context past the native one); otherwise
    // MTP only, one line with the numbers and the --max-ctx that fits. dflash2 loads it whenever a 16K-token pool stays.
    int nslots = env_int("QE_MAX_SEQS", default_slots(workers_.size()));
    if (const char* e = env_str("QE_MAX_SEQS")) {
        std::string v(e);
        if (v.find(',') != std::string::npos) nslots = (int)std::count(v.begin(), v.end(), ',') + 1;
    }
    if (const char* e = env_str("QE_SLOTS")) {
        std::string v(e);
        nslots = (int)std::count(v.begin(), v.end(), ',') + 1;
    }
    nslots = std::max(1, nslots);
    // [dyn-slots-r45fix] (review M2) lazy slot state: the load backs one slot (plan_slots' fit charges one), so does this check
    const int nfixed = lazy_slots_want(nslots) ? 1 : nslots;
    std::vector<double> res(workers_.size(), 1.5);
    if (const char* e = env_str("QE_RESERVE_GB")) {
        std::stringstream ss(e);
        size_t r = 0;
        double last = 1.5;
        for (std::string x; std::getline(ss, x, ',') && r < res.size();) res[r++] = last = atof(x.c_str());
        for (; r < res.size(); r++) res[r] = last;
    }
    const long long req = std::min<long long>(req_ctx > 0 ? req_ctx : cfg_.max_pos, cfg_.max_pos);
    // [dyn-slots-r45fix] (user 2026-12-09) one card, auto, no --max-ctx (the server sets QE_CTX_AUTO=1): DFlash2 by default,
    // the context is the largest that fits next to it (as dflash2, with a 32K floor: below it MTP keeps the context); an
    // explicit --max-ctx above that fit serves MTP and the larger context (the line below says how to get DFlash2 back)
    const bool ctx_auto = drafter_ == 2 && workers_.size() == 1 && env_int("QE_CTX_AUTO", 0) != 0;
    const int dm = ctx_auto ? 1 : drafter_;  // (the memory check's mode)
    const long long dfloor = ctx_auto ? 32768 : 16384;
    const bool yarn = req > cfg_.native_ctx;
    long long fit_ctx = LLONG_MAX;  // the context that would fit next to the drafter at these slots (every card)
    int bad = -1;
    size_t bad_fr = 0, bad_keep = 0;
    // [q27-bdfl] review L2: the extra rings of batched block drafts never cost the drafter itself: without room for them
    // the check runs again with 2 rings and batched steps keep MTP (QE_DF_BATCH=0)
    for (int attempt = 0; attempt < 2; attempt++) {
    if (attempt == 1) {
        if (bad < 0 || rings <= 2 || env_set("QE_DF_RINGS")) break;
        need -= (size_t)(rings - 2) * workers_[0]->dfl_ring_bytes();
        rings = 2;
        bad = -1, fit_ctx = LLONG_MAX;
    }
    for (size_t r = 0; r < workers_.size(); r++) {
        Worker& w = *workers_[r];
        const size_t fr = w.free_bytes(), slack = w.region_slack();
        // (the 4-bit cache's prefill staging per position also at native contexts: re-review N2)
        const size_t per = w.slot_token_bytes() + (yarn ? w.ctx_bytes_per_pos((int)req) : w.kv4_stage_bytes_per_key()) +
                           (has_mtp() ? 4 * (size_t)(nslots + 1) : 0);
        const size_t base = (size_t)(res[r] * 1e9) +
                            (dm == 1 ? 0 : (size_t)(nfixed * (double)w.slot_fixed_bytes() * 1.05) + (yarn ? w.ctx_fixed_bytes((int)req) : 0));
        const size_t keep = base + (size_t)((dm == 1 ? dfloor : req + 1024) + slack) * per;
        const long long room = fr > need + base ? (long long)((fr - need - base) / per) - 1024 - (long long)slack : 0;
        fit_ctx = std::min(fit_ctx, room);
        if (fr < need + std::max(keep, dfl_tmp) && bad < 0) bad = (int)r, bad_fr = fr, bad_keep = keep;
    }
    if (attempt == 1 && bad < 0 && df_batch_ > 0) {
        printf("DFlash2 drafter: no room for %d context rings: 2 rings, batched steps draft with MTP (QE_DF_BATCH=0)\n", df_batch_ + 1);
        df_batch_ = 0;
    }
    }
    if (bad >= 0) {
        const long long k = std::max(0LL, fit_ctx) / 1024;
        char how[160];
        if (dm != 1 && k >= 8)
            snprintf(how, sizeof how, "--max-ctx <= %lldK%s or QE_DRAFTER=dflash2", k,
                     workers_.size() == 1 ? " (or no --max-ctx: the one-card default)" : "");
        else snprintf(how, sizeof how, nfixed < nslots ? "more free GPU memory or QE_DRAFTER=dflash2"  // (lazy: slots cost nothing at load)
                                                       : "fewer slots (QE_MAX_SEQS) or QE_DRAFTER=dflash2");
        printf("DFlash2 drafter not loaded (QE_DRAFTER=%s): GPU%d has %.2f GB free after the weights; the drafter needs %.2f GB and "
               "%s %.2f GB (%d slot state%s at load, %lld-token context, %.1f GB reserve): MTP drafts. For DFlash2: %s\n",
               drafter_ == 1 ? "dflash2" : "auto", workers_[bad]->device, bad_fr / 1e9, need / 1e9,
               dm == 1 ? (ctx_auto ? "a 32K-token pool" : "a 16K-token pool") : "the requested context and slots", bad_keep / 1e9,
               dm == 1 ? 1 : nfixed, dm == 1 || nfixed == 1 ? "" : "s", dm == 1 ? dfloor : req, res[bad],
               dm == 1 ? "more free GPU memory" : how);
        fflush(stdout);
        dfl_st_.reset();
        return;
    }
    dfl_req_ = dm == 2 ? (int)req : 0;
    if (ctx_auto)
        printf("DFlash2 drafter on (one card, no --max-ctx): the context is the largest that fits next to it (logged below); "
               "--max-ctx above that serves MTP with the larger context (up to the full pool), QE_DRAFTER=mtp too\n");
    const TensorInfo& pc = dfl_st_->get("candidate_selector.predecessor_codebook");
    const TensorInfo& sc = dfl_st_->get("candidate_selector.successor_codebook");
    dfl_cb_rows_ = (int)pc.shape[0];
    const double cb_gb = (double)(pc.nbytes + sc.nbytes) / 1e9;  // (pc / sc point into dfl_st_, reset below)
    // pinned codebooks (2 x 127 MB): a host-RAM shortage is MTP, not a stop (review L4)
    if (cudaHostAlloc(&dfl_pred_, pc.nbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&dfl_succ_, sc.nbytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        printf("DFlash2 drafter not loaded: no pinned host memory for its codebooks (%.2f GB): MTP drafts\n", 2.0 * pc.nbytes / 1e9);
        fflush(stdout);
        dfl_free_host();
        dfl_st_.reset();
        return;
    }
    memcpy(dfl_pred_, pc.data, pc.nbytes);
    memcpy(dfl_succ_, sc.data, sc.nbytes);
    std::string head = env_str("QE_DF_HEAD") ? env_str("QE_DF_HEAD") : "";
    const bool full = head == "full";
    std::vector<char> ok(workers_.size(), 0);
    pool_->run([&](int r) { ok[r] = workers_[r]->dfl_load(*dfl_st_, dfl_cfg_, dfl_pred_, dfl_succ_, rings, full, dfl_cb_rows_); });
    dfl_st_.reset();  // weights uploaded, codebooks copied: the file mapping is not needed (review L4)
    if (std::count(ok.begin(), ok.end(), 1) != (long)ok.size()) {  // a card ran out of memory: every card drops it (review M4)
        pool_->run([&](int r) { workers_[r]->dfl_unload(); });
        dfl_free_host();
        printf("DFlash2 drafter not loaded: a card ran out of memory while loading it: MTP drafts\n");
        fflush(stdout);
        return;
    }
    drings_.assign(rings, DRing{});
    dfl_on_ = true;
    printf("DFlash2 drafter: %s, %s (codebooks %.2f GB pinned host memory)\n", file.c_str(),
           drafter_ == 1 ? "every single-sequence step (QE_DRAFTER=dflash2)" : df_batch_ > 0 ? "single-sequence steps and batched steps of <= QE_DF_BATCH sequences (QE_DRAFTER=auto)" : "single-sequence steps, MTP in batched steps (QE_DRAFTER=auto)",
           cb_gb);
    fflush(stdout);
}

void Engine::dfl_free_host() {
    if (dfl_pred_) cudaFreeHost(dfl_pred_);
    if (dfl_succ_) cudaFreeHost(dfl_succ_);
    dfl_pred_ = dfl_succ_ = nullptr;
}

bool Engine::use_block(int slot) const {
    return dfl_on_ && drafter_ != 0 && k_ > 0 && !seqs_.at(slot).constrained;
}

void Engine::dfl_bind(int slot, bool keep, int from) {
    if ((int)dring_of_.size() < (int)seqs_.size()) dring_of_.resize(seqs_.size(), -1);
    int r = dring_of_[slot];
    bool fresh = false;
    if (r < 0) {
        // free ring first, then the least recently used one whose owner has no prompt in flight (review L8), then any
        auto rank = [&](int i) { const int o = drings_[i].owner; return o < 0 ? 0 : pf_of(o) ? 2 : 1; };
        r = 0;
        for (int i = 1; i < (int)drings_.size(); i++)
            if (rank(i) != rank(r) ? rank(i) < rank(r) : drings_[i].used < drings_[r].used) r = i;
        if (drings_[r].owner >= 0) dring_of_[drings_[r].owner] = -1;
        drings_[r].owner = slot;
        dring_of_[slot] = r;
        fresh = true;
    }
    DRing& g = drings_[r];
    g.used = ++tick_;
    int inv = -1;
    if (fresh || !keep) inv = 0;
    else if (std::min(from, g.gap) < INT_MAX) inv = std::min(from, g.gap);
    g.gap = INT_MAX;
    if (inv >= 0) g.pinv = g.pinv < 0 ? inv : std::min(g.pinv, inv);
}

void Engine::dfl_gap(int slot, int pos) {
    if (slot < 0 || slot >= (int)dring_of_.size() || dring_of_[slot] < 0) return;
    DRing& g = drings_[dring_of_[slot]];
    g.gap = std::min(g.gap, pos);
}

double Engine::dfl_bench(int iters) {
    if (!dfl_on_) return -1;
    finish();
    std::vector<double> ms(workers_.size());
    pool_->run([&](int r) { ms[r] = workers_[r]->dfl_bench(iters); });
    return *std::max_element(ms.begin(), ms.end());
}

// QE_DF_COPY (opt-in, default off): single-sequence steps only. dcopy_ is updated by single-sequence steps, and batched
// steps (QE_DF_BATCH) pick the block for every sequence that can hold a ring (review q27_bdfl L5: a performance choice)
bool Engine::dfl_copy(int slot) {
    static const double th = env_double("QE_DF_COPY", 1.0);
    return th < 1.0 && slot < (int)dcopy_.size() && dcopy_[slot] > th;
}
