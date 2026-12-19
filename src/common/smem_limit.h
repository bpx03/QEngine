// The dynamic shared-memory limit of a kernel (cudaFuncAttributeMaxDynamicSharedMemorySize) is one value per card and
// kernel for the whole process, and a launch above it fails. Two workers on a card (a TP rank and a context-parallel or
// pipeline worker with another context) can need different values: raise() only ever raises it, so the last worker to load
// does not take it below what an earlier one launches with. A higher limit changes nothing for smaller launches (the
// launch states its own size; kernel variants are picked from the workers' sizes, never from the limit).
// Host only, no CUDA here: `set` is the caller's attribute call (unit test: tests/smem_limit_unit.cpp).
#pragma once
#include <map>
#include <mutex>
#include <utility>

struct SmemLimits {
    // set(): applies `bytes` and returns an error code whose zero value is success; not called when the limit is there.
    // A failed set() is returned and not remembered
    template <class Set>
    auto raise(int dev, const void* kernel, int bytes, Set&& set) -> decltype(set()) {
        std::lock_guard<std::mutex> lk(mu_);  // (held over set(): two workers' calls must not cross)
        const auto key = std::make_pair(dev, kernel);
        const auto it = mx_.find(key);
        if (it != mx_.end() && bytes <= it->second) return decltype(set()){};
        const auto r = set();
        if (r == decltype(set()){}) mx_[key] = bytes;
        return r;
    }

private:
    std::mutex mu_;
    std::map<std::pair<int, const void*>, int> mx_;
};
