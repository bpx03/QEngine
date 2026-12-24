// The end of the process when a card has stopped for good. Host code, no CUDA: tests/glimmer_exit_unit.cpp
#pragma once
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include "../../common/env.h"

namespace gl {

// last: the server's last word, with which the open requests get their error; null: none. It has a thread of its own and QE_EXIT_HOOK_S (5) seconds: the process ends also if it hangs, with
// code 75, as the other engines' does: start it again. last must not call the engine
[[noreturn]] inline void end_process(void (*last)(const char*), const std::string& why) {
    static std::atomic<bool> said{false};
    fflush(stderr);
    if (last) {
        try {
            const char* const text = why.c_str();             // (lives as long as the process: nobody returns from here)
            std::thread([last, text] { last(text), said = true; }).detach();
            const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(env_double("QE_EXIT_HOOK_S", 5.));   // seconds the open requests get to receive their error
            while (!said && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } catch (const std::exception&) {}                    // no thread to be had: without it
    }
    fprintf(stderr, "[glimmer] the process ends with code 75, to be started again\n");
    fflush(stderr), fflush(stdout), _exit(75);
}

}  // namespace gl
