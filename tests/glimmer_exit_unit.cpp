// The end of the Glimmer server's process after a device fault (src/models/glimmer/capi_exit.h). No GPU:
//   g++ -std=c++20 -O1 -pthread -o /tmp/ge tests/glimmer_exit_unit.cpp && /tmp/ge
// Each case is a process of its own: code 75, the server's last word heard, and an end in time also where that word hangs
#ifdef _WIN32
#include <cstdio>
int main() { printf("skipped: no fork here\n"); return 0; }
#else
#include <sys/wait.h>
#include <cstdlib>
#include <cstring>
#include "../src/models/glimmer/capi_exit.h"

static int out[2];
static void quick(const char* why) { if (write(out[1], why, strlen(why)) < 0) _exit(1); }
static void slow(const char* why) { std::this_thread::sleep_for(std::chrono::milliseconds(300)), quick(why); }   // as the server: it waits until its answers are sent
static void hangs(const char*) { for (;;) std::this_thread::sleep_for(std::chrono::seconds(1)); }

struct Case { const char* what; void (*last)(const char*); const char* limit; const char* heard; double least, most; };

int main() {
    int bad = 0;
    for (const Case& c : {Case{"no last word", nullptr, nullptr, "", 0., 1.}, {"a quick one: not a second longer", quick, nullptr, "card 2 has stopped", 0., 1.}, {"one that takes a moment is waited for", slow, nullptr, "card 2 has stopped", .3, 2.},
                          {"one that hangs: QE_EXIT_HOOK_S", hangs, "0.5", "", .5, 2.}, {"one that hangs: 5 seconds without the setting", hangs, nullptr, "", 5., 7.}}) {
        if (pipe(out)) return 1;
        fflush(stdout);
        const auto t = std::chrono::steady_clock::now();
        const pid_t p = fork();
        if (!p) {
            if (c.limit) setenv("QE_EXIT_HOOK_S", c.limit, 1); else unsetenv("QE_EXIT_HOOK_S");
            alarm(10);                                       // an end that never comes: killed by the signal, not by code 75
            gl::end_process(c.last, "card 2 has stopped");
        }
        close(out[1]);
        char text[64] = {};
        size_t n = 0;
        for (ssize_t k; n < sizeof text - 1 && (k = read(out[0], text + n, sizeof text - 1 - n)) > 0;) n += k;
        close(out[0]);
        int st = 0;
        waitpid(p, &st, 0);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 75 && !strcmp(text, c.heard) && s >= c.least - .01 && s <= c.most;
        printf("%-50s code %d, %.2f s, heard \"%s\"  %s\n", c.what, WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st), s, text, ok ? "OK" : "FAILED");
        bad += !ok;
    }
    printf(bad ? "%d cases FAILED\n" : "all passed\n", bad);
    return bad != 0;
}
#endif
