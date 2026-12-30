// Conversations over the engine: which K/V is kept, reused, copied to host memory and given up; which rows a step takes. Host code
// without CUDA; the C API (capi.cpp) and `glimmer_run --turns` use it. One thread.
//
// A conversation (Conv) lives on the card in a slot, in host memory, or both. Between turns it stays in its slot. A new prompt that holds all
// of a conversation, its last reply too, continues it in place. Any other prompt with a common beginning branches off (a client's side request,
// a reply that came back without its reasoning): full pages are shared, never copied, on the card and in host memory; the window comes from the
// rings of the conversation it branches from, or from a kept point (saved in host memory: the end of the system message, the begin of the newest
// message, where the last prompt went on, the last prompt, the last reply). That conversation stays whole; when memory runs short it is the first to go (Conv::left).
// Prompts in flight with a common beginning compute it once: the later ones wait and branch off from the first.
// Host copies are made behind the reply, so a slot can be given up at once when another conversation needs its pages: the least recently used first.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <filesystem>
#include "../../common/lookup_host.h"
#include "../../common/memory_host.h"
#include "drafter_tree.h"
#include "engine.h"

namespace gl {

// Pinned host memory in units of Engine::UNIT_B, allocated in slabs of one window (in the default K/V format). A new slab takes tens of ms: with `ahead` a thread of its own
// keeps SPARE slabs free, so that no request waits for one
class HostUnits {
public:
    HostUnits(Engine& e, size_t bytes, bool ahead);
    ~HostUnits();
    bool take(int n, std::vector<char*>& out, bool now);      // all or nothing; now: a new slab here if none is free, else false
    void give(std::vector<char*>& v);
    size_t used() const { std::lock_guard<std::mutex> l(m_); return total_ - free_.size(); }
    size_t limit() const { return limit_; }
    void set_limit(size_t bytes) { limit_ = bytes / Engine::UNIT_AT; wake_.notify_one(); }
    size_t shrink();                                          // gives slabs without a used unit back to the system; bytes
private:
    // slabs kept free (GLIMMER_SPARE_SLABS): 8; Windows: one for every 8 GB of RAM, 2 to 8 (each 66 MB pinned, which the system never pages out)
    const int SPARE = [] {
        const char* e = getenv("GLIMMER_SPARE_SLABS");        // host slabs of 66 MB kept free for copies of idle conversations, at least 1 and never less than a window
        if (e && *e) return std::max(1, atoi(e));
#ifdef _WIN32
        return std::clamp((int)(qe_hostmem::total() / (size_t)8e9), 2, 8);
#else
        return 8;
#endif
    }();
    size_t spare() const { return std::max(SPARE * Engine::SLAB_UNITS, Engine::win_units()); }   // units kept free: at least a window, which is more than a slab with GLIMMER_KV=16, else no copy ever finds room
    bool grow(std::unique_lock<std::mutex>& l, bool aside);
    Engine& e_;
    mutable std::mutex m_;
    std::condition_variable wake_;
    std::atomic<size_t> limit_;
    size_t total_ = 0;
    std::vector<char*> free_;
    std::map<char*, int> slabs_;                              // first unit -> units
    bool stop_ = false;
    std::thread ahead_;
};

struct HostBlock {                                            // units of host memory; conversations share those of a common beginning
    HostUnits& h;
    std::vector<char*> units;
    ~HostBlock() { h.give(units); }
};
using Units = std::shared_ptr<HostBlock>;
enum Host { EVICT, SPARE_ONLY };                              // memory for a host copy: other copies may go for it, or only what is free now
struct PageCopy { Units b; int n = 0; };                      // of a global page: its first n positions are in it; shared ones are full
struct Kept { int pos; Units b; };                            // a saved window
struct Conv {
    std::vector<int> ids;                                     // all tokens; the last one of a running reply is not computed yet
    int done = 0;                                             // K/V holds positions [0, done)
    int low = 0, high = 0;                                    // the rings were written from .. up to here (a dropped draft too)
    int held = 0;                                             // global pages (of both K/V heads) it has on the card
    // the rings hold the whole window before pos
    bool holds(int pos) const { return slot >= 0 && high - pos <= 2048 && (low == 0 || pos - 2048 >= low); }
    int slot = -1;                                            // on the card
    std::vector<Kept> kept;                                   // by position
    std::map<int, PageCopy> pages;                            // host copies of global pages
    lkb::Hist seen;                                           // its tokens with an index, for copied drafts; brought up to date by Sessions::look
    int same = 0;                                             // `seen` and `ids` agree up to here
    SteerRow steer;                                           // the K/V depends on it: nothing is shared across selections
    int64_t born = 0, used = 0;                               // clock of its begin, of the last use
    int saving = 1 << 30;                                     // the lowest window whose host copy may still be under way
    int prompt = 0, system = 0, start = 0;                    // length of the last prompt; end of its system message; where it went on from what was there
    int head = 0;                                             // begin of the last prompt's newest message: a client may change that message with its next request (a note at its end)
    bool mark = false;                                        // the window there is to be kept before the rings leave it: no kept point is near
    bool left = false;                                        // another conversation has gone on from its last prompt: only its last reply is its own
    int64_t line = 0;                                         // the same for all that went on from each other's last prompts
    int turn() const { return std::max(0, prompt - 2); }      // the kept point of the last prompt, in front of the reply's header: a side request puts another turn there
    bool busy = false;                                        // a prompt or a reply is running
};

struct ImageRun { int pos, n, row; };                          // positions of an image in a prompt; its first row, once it is there
struct Reply {                                                // a running prompt or reply
    Conv* c = nullptr;
    Sampling smp;
    bool fresh = true;                                        // no row of the prompt was computed yet: it may still go on from another one's. Never with absent images: that way can fail, and then nothing is reused
    bool computed = false;                                    // the prompt is; its last row's logits are held by the engine
    int job = 0;                                              // its images (Engine::images_submit), 0: none
    bool ready = false;                                       // their rows are there
    bool starved = false;                                     // its images got no memory for 5 s once: until they are done they may use the pages that the replies keep
    double waits = 0;                                         // since when it waits for them, 0: it does not
    std::vector<ImageRun> images;
    int first = -1;                                           // the first token, once chosen
    int limit = 1 << 30;                                      // tokens the reply may still have
    std::vector<Choices> said;                                // the drafter's table for the next step, empty: none
    std::vector<int> copy;                                    // tokens behind the longest earlier occurrence of the text's end
    int run = 0;                                              // tokens copied in a row so far, in steps that took nothing else
    bool left = false;                                        // the text has left a long copy: it is an edit, and will do so again
    bool copying = false;                                     // it recites: the last 64 tokens and more were copied, and it never left a long copy
    bool no_lookup = false;                                   // no such copies (the server's loop guard)
    std::vector<int> drafts;                                  // of it, the most probable chain: only for callers that ask (tell_drafts, constrained)
    // ---- what may restrict the next token
    bool constrained = false;                                 // rows have masks (Engine::masks), the caller plans the drafts: `io`
    int* io = nullptr;                                        // of the slot, [32]: [0] drafts of the model, [1 ..]; [16] drafts to verify, [17 ..]
    std::vector<int> force;                                   // the next tokens, whatever the model says
    std::vector<int> ban;                                     // up to 7
    int cut_after = -1;                                       // a step ends its tokens at this one
    bool bias = false;
    float presence = 0.f, frequency = 0.f;
    bool tell_drafts = false;                                 // the caller reads the drafts of the next step (stop strings)
    bool capture = false;                                     // raw logits of the last step's rows are kept: [rows][VOCAB]
    std::vector<float> captured;
    std::string fault;                                        // why there is nothing more
    long long steps = 0, drafted = 0, accepted = 0, looked = 0, found = 0;   // the drafter's drafts, those taken; copies, those taken
};

class Sessions {
public:
    Sessions(Engine& e, int slots, size_t host_bytes, bool ahead = false, const char* model_dir = nullptr);   // ahead: host memory is allocated by a thread of its own; model_dir: checkpoint identity for the disk fingerprint
    // A prompt: returns its slot, -1: no room now. reused(slot): positions taken from K/V
    // job: of its images; the i-th run of ids from IMG_TOKEN on is image i. Such ids name the content and are compared as tokens are. The prompt holds
    // the job until its rows are read; begin() refuses with -1 only for want of room. least: the images before this position may be absent, their K/V has to be reused.
    // Is less there, now or behind what the start had to give up, it refuses with IMAGES_DUE, and nothing of the prompt stays
    static constexpr int IMAGES_DUE = -7;                     // qe_start_vision
    int begin(const int* ids, int n, int system_end, const SteerRow& steer, const Sampling& s, int job = 0, int least = 0);
    int reused(int slot) const { return reused_.at(slot); }
    int prefill(int slot, int budget);                        // up to `budget` prompt tokens; 1: done, 0: more to do, -1: the pool is full, -3: its images failed
    // One forward over several prompts, in the order of their priority, up to `budget` tokens together. done[i] as prefill's result, with
    // the reason of a failure in Reply::fault. While a prompt waits for images, the tower gets a slice of time.
    // Returns the number of tokens
    int prefill_multi(const std::vector<int>& slots, int budget, std::vector<int>& done);
    int prefill_pos(int slot) const;
    int first(int slot);                                      // chooses the first token, after prefill returned 1; -1: fault
    // One step of these replies: new tokens per slot (1 .. 64). An empty list: the pool is full for that reply. Rows that the replies leave free are
    // filled with tokens of the prompts in flight, the shortest first
    void step(const std::vector<int>& slots, std::vector<std::vector<int>>& out);
    void release(int slot);                                   // the reply is over (or the prompt dropped); its K/V stays
    void set_limit(int slot, int tokens) { reply(slot).limit = tokens; }
    void set_no_lookup(int slot, bool off) { Reply& r = reply(slot); r.no_lookup = off; if (off) r.copy.clear(); }
    bool keep_distinct = false;                               // no free slot: a conversation that another one stands in for goes before the least recently used one
    long long compare_most = 4 << 20;                         // tokens this may read for a slot (a start compares its prompt with all conversations anyway)
    long long compared = 0, stood_in = 0;                     // for tests: tokens read so far; slots that another one than the least recently used gave up
    int context = 1 << 30;                                    // positions a conversation may have. The server ends a reply 8 before (job.py): no step goes on behind that
    int probe(const int* ids, int n, const SteerRow& steer) const;     // positions a prompt would reuse now
    // Host copies of idle conversations into free host memory, about so many pages; false: nothing left to do, or no memory for it
    bool save_some(int pages);
    int spill();                                              // complete host copies to the disk cache (QE_DISK_CACHE); returns files written
    size_t disk_budget() const { return disk_budget_; }       // QE_DISK_CACHE_GB in bytes
    void disk_info(size_t& n, size_t& bytes) const;           // .bin files in the disk cache, and their bytes
    void squeeze(size_t limit, size_t bytes);                 // host memory: a new limit, and at least so many bytes back to the system if possible
    double share_memory();                                    // of the cards with other programs, about once a second: bytes given (below 0) or taken again
    void forget();                                            // drops every conversation that is not running
    bool room_for(int n) const;                               // a conversation of n positions fits, if idle ones are given up
    int active() const;
    int* io(int slot) { return io_.at(slot).data(); }         // stays where it is as long as the engine lives: callers keep the pointer
    Reply* running(int slot) { return slot >= 0 && slot < (int)replies_.size() ? replies_[slot].get() : nullptr; }
    void refresh_drafts(int slot) { collect(), chain(reply(slot)); }   // likely drafts of the next step into Reply::drafts and io
    long long counters[3] = {0, 0, 0};                        // slots opened, conversations brought back from host memory, given up
    // of step(): from the drafts to the launch of the step (the card waits); behind its tokens until the drafts are launched; steps; of the second: the host's own walk through the
    // tokens (the card waits), the call that takes an accepted branch home (it waits for the launch), the rest is the call that launches context rows and drafts
    double host_s[5] = {0, 0, 0, 0, 0};
    void trim(int slot, int pos);                             // the reply ends at pos tokens (within its last step)
    const std::vector<std::unique_ptr<Conv>>& all() const { return convs_; }
    int conversations() const { return (int)convs_.size(); }
    double image_wait = 180., image_most = 1800.;             // seconds that a prompt waits for its images while the tower brings none, and at most
    bool image_work();                                        // a slice of time for the tower while images are handed over and no prompt waits yet (one that waits brings the slices itself); false: the tower has nothing to do
    size_t host_used() const { return host_.used() * Engine::UNIT_AT; }
    static constexpr int TREE_MOST = 8;                       // chains of a reply's tree
private:
    struct Match { Conv* c = nullptr; int pos = 0; bool branch = false; const Kept* k = nullptr; };   // branch: with the window k, or (null) with the rings' one
    Match best(const int* ids, int n, const SteerRow& steer, const Conv* self = nullptr) const;
    bool branch(const Match& m, Conv& c);                     // c (in a slot, nothing in it) goes on from there
    void join(Conv& c);                                       // a prompt without rows so far: branches off if another one has got further meanwhile
    Conv* ahead(const Conv& c) const;                         // the prompt in flight that is computing a beginning c shares
    bool stow(Conv& c);                                       // to host memory as a whole; false: no room there
    bool disk_write(Conv& c);                                 // one complete host copy to the disk cache; false: not complete, off, or no room
    void disk_restore();                                      // conversations from the disk cache into host memory, at start-up
    void disk_room(const std::filesystem::path& keep);        // the budget (QE_DISK_CACHE_GB): least recently used files go first, never `keep`
    void disk_prune_generations(const std::filesystem::path& keep, const std::string& hash);  // other files of this ids hash, at another done
    std::set<std::pair<uint64_t, int>> disk_written_;        // ids hash + done already on disk in this process
    std::set<std::filesystem::path> disk_loaded_;             // files a conversation was restored from this process; prune never deletes these
    std::string disk_dir_, disk_fp_;                          // QE_DISK_CACHE; the signature of the K/V format a file may be read under
    size_t disk_budget_ = 0;
    Reply& reply(int slot);
    SampleRow row_of(const Reply& r, int slot, int pos, int before) const;   // pos: of the token that is chosen
    void wait_copies();
    int needs(const Conv* c, int n) const;                    // global pages (rings included) a conversation still has to get to hold n positions; null: a new one
    int promised(const Conv* except) const;                   // the same of all prompts in flight
    bool make_room(int pages, const Conv* except);            // gives up idle slots until so many global pages are free
    int free_slot(const Match& m);                            // for a prompt that goes on from m
    void give_up(Conv& c);                                    // off the card
    void drop(Conv* c);                                       // everything
    bool keep(Conv& c, int pos, Host how = EVICT);            // saves the window at pos
    Units host_take(int units, const Conv* except, Host how); // null: no room
    void thin(const Conv& c);                                 // of its line, those that are left behind but for the last three
    static void unsave(Conv& c) { c.kept.clear(), c.pages.clear(); }   // its host copies
    int save_pages(Conv& c, int most, Host how);              // copies launched
    struct Part { int slot, k, row; bool last; };             // prompt tokens in a step: the first one's row
    bool add_prompt(int slot, int most, std::vector<Run>& runs, std::vector<Part>& parts, int& rows);   // up to `most` tokens; false: pool full
    bool fits(Conv& c, int k);                                // pages for the next k tokens of a prompt
    void parts_done(const std::vector<Part>& parts, bool all_wanted, std::vector<Block>& blocks);   // behind the forward
    void keep_system(const Part& p);
    void keep_head(Conv& c);                                  // the newest message's begin, now or never
    void cut(Conv& c, int at);                                // host copies of positions from `at` on are worth nothing
    bool image_rows(Reply& r, int& k);                        // k: how many of the next tokens can be computed now; false: they wait for an image
    int spared() const;                                       // pages the tower leaves: for the prompts in flight, and some for every reply to grow into
    void image_slice(bool nap = true);                        // a slice of time for the tower; nap: 1 ms of sleep when it took none (the caller would spin)
    void image_done(Reply& r);                                // nothing reads the rows any more
    void collect();                                           // waits for the drafts under way and hands them to their replies
    static void chain(Reply& r);
    static void look(Reply& r);

    Engine& e_;
    HostUnits host_;
    std::vector<std::unique_ptr<Conv>> convs_;
    std::vector<Conv*> slots_;
    std::vector<std::unique_ptr<Reply>> replies_;             // by slot, of running prompts and replies
    std::vector<std::array<int, 32>> io_;                     // by slot
    std::vector<int> reused_;
    std::vector<int> drafting_;                               // slots of the drafts under way, in their order
    std::vector<std::vector<int>> mapped_;                    // ids of this step's runs with images: rows in place of contents
    int64_t clock_ = 0;
    long made_ = 0;                                           // Engine::images_made when it last grew
    double made_at_ = 0;                                      // and when that was
    long long copies_ = 0;                                    // host copies launched since the last wait
    const Conv* source_ = nullptr;                            // the conversation a new one branches off from: neither it nor its copies are given up
    Rates rate_;                                              // what the rounds so far were expected to bring (grow_together), by the number of replies
    Learned learned_;                                         // the price of a step by rows, from the steps that ran
public:
    const Learned& learned() const { return learned_; }
    void forget_rates() { rate_ = {}; }                       // measurements: an arm does not begin at the rate of the one before
    void learn_again(const StepPrice& from) { learned_.start(from, true), rate_ = {}; }   // measurements: the learned prices start from this table once more
};

}  // namespace gl
