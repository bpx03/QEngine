// One host thread per card: kernels wait for kernels of other cards, so every card must get its launches without waiting for another card's.
// Card 0 is served by the caller. Host code, no CUDA.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gl {

class Team {
public:
    // begin(r): the first thing thread r does (its card). If that fails, the thread does no work and every round reports it
    void start(int n, const std::function<void(int)>& begin) {
        errors_.resize(n), lost_.resize(n);
        for (int r = 1; r < n; r++) threads_.emplace_back([this, r, begin] { try { begin(r); } catch (...) { lost_[r] = std::current_exception(); } loop(r); });
    }
    ~Team() {
        { std::lock_guard<std::mutex> l(m_); stop_ = true, round_++; }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    // the threads look for work again: called when the next round is near. Waking a sleeping one takes 50 us, and card 0 would wait that long for its card
    void rouse() { if (threads_.empty()) return; { std::lock_guard<std::mutex> l(m_); calls_++; } wake_.notify_all(); }
    // f(0) here, f(r) on thread r; returns when all are through. The first error is thrown again
    void run(const std::function<void(int)>& f) {
        if (threads_.empty()) { f(0); return; }
        f_ = &f, left_ = (int)threads_.size();
        { std::lock_guard<std::mutex> l(m_); round_++; }
        wake_.notify_all();
        call(0);
        for (int i = 0; left_.load(std::memory_order_acquire); i++) if (i > 20000) std::this_thread::yield();
        for (auto& e : errors_) if (e) { std::exception_ptr x = e; for (auto& y : errors_) y = nullptr; std::rethrow_exception(x); }
    }
private:
    static constexpr auto AWAKE = std::chrono::microseconds(300);   // a thread looks for the next round so long before it sleeps
    void call(int r) { if (lost_[r]) { errors_[r] = lost_[r]; return; } try { (*f_)(r); } catch (...) { errors_[r] = std::current_exception(); } }
    void loop(int r) {
        for (unsigned seen = 0, heard = 0;;) {
            const auto t0 = std::chrono::steady_clock::now();
            while (round_.load(std::memory_order_acquire) == seen && std::chrono::steady_clock::now() - t0 < AWAKE) {}
            if (round_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> l(m_);
                wake_.wait(l, [&] { return round_.load() != seen || calls_ != heard; });
                if (round_.load() == seen) { heard = calls_; continue; }
            }
            seen = round_.load();
            if (stop_) return;
            call(r);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    std::vector<std::thread> threads_;
    std::vector<std::exception_ptr> errors_, lost_;           // of this round; of begin()
    const std::function<void(int)>* f_ = nullptr;
    std::atomic<int> left_{0};
    std::atomic<unsigned> round_{0};
    std::atomic<bool> stop_{false};
    unsigned calls_ = 0;                                      // of rouse(), under m_
    std::mutex m_;
    std::condition_variable wake_;
};

}  // namespace gl
