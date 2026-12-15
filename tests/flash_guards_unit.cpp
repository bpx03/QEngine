#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

[[noreturn]] void qe_fatal_check() {
    std::fflush(stderr);
    std::_Exit(75);
}

#include "flash/flash_guards.h"

static int fails = 0;
#define EXPECT(c)                                                            \
    do {                                                                     \
        if (!(c)) { if (fails++ < 25) printf("FAIL %d: %s\n", __LINE__, #c); }  \
    } while (0)

static FgStep st(int slot, int drafter = 1) { return FgStep{nullptr, slot, drafter, 0, 1, 0, 1, 1}; }

static int in_child(void (*fn)()) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t p = fork();
    if (p == 0) {
        fn();
        std::_Exit(0);
    }
    int status = 0;
    if (waitpid(p, &status, 0) != p) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void w_healthy() {
    for (int i = 0; i < 200; i++) FG_WARM_NOTE(st(0), 1, 2);
}
static void w_zero_draft() {
    for (int i = 0; i < 200; i++) FG_WARM_NOTE(st(0), 0, 1);
}
static void w_accept_zero() {
    for (int i = 0; i < 32; i++) FG_WARM_NOTE(st(0), 6, 1);
}
static void w_accept_zero_slot4() {
    for (int i = 0; i < 32; i++) FG_WARM_NOTE(st(4), 6, 1);
}
static void w_two_slots_interleaved() {
    for (int i = 0; i < 16; i++) { FG_WARM_NOTE(st(0), 6, 1); FG_WARM_NOTE(st(1), 6, 1); }
}
static void w_window_closes() {
    for (int i = 0; i < 31; i++) FG_WARM_NOTE(st(0), 6, 6);
    FG_WARM_NOTE(st(0), 6, 1);
}
static void w_next_window_fails() {
    for (int i = 0; i < 31; i++) FG_WARM_NOTE(st(0), 6, 6);
    FG_WARM_NOTE(st(0), 6, 1);
    for (int i = 0; i < 32; i++) FG_WARM_NOTE(st(0), 6, 1);
}
static void w_threshold3() {
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 3; i++) FG_WARM_NOTE(st(0), 6, 1);
}
static void w_threshold3_two() {
    setenv("FLASH_DRF_WARM", "3", 1);
    for (int i = 0; i < 2; i++) FG_WARM_NOTE(st(0), 6, 1);
}
static void w_off() {
    setenv("FLASH_DRF_WARM", "0", 1);
    for (int i = 0; i < 200; i++) FG_WARM_NOTE(st(0), 6, 1);
}
static void w_mtp_good_df2_dead() {
    for (int i = 0; i < 16; i++) FG_WARM_NOTE(st(0, 0), 6, 6);
    for (int i = 0; i < 16; i++) FG_WARM_NOTE(st(0, 1), 6, 1);
}
static void w_mtp_good_df2_dead_full() {
    for (int i = 0; i < 16; i++) FG_WARM_NOTE(st(0, 0), 6, 6);
    for (int i = 0; i < 32; i++) FG_WARM_NOTE(st(0, 1), 6, 1);
}
static void w_unlabelled_is_mtp() {
    for (int i = 0; i < 16; i++) FG_WARM_NOTE(st(0, 2), 6, 1);
    for (int i = 0; i < 16; i++) FG_WARM_NOTE(st(0, 0), 6, 1);
}

int main() {
    setenv("FLASH_DRF_WARM", "32", 1);
    setenv("FLASH_DRF_WARM_STRICT", "1", 1);
    EXPECT(in_child(w_healthy) == 0);
    EXPECT(in_child(w_zero_draft) == 0);
    EXPECT(in_child(w_accept_zero) == 75);
    EXPECT(in_child(w_accept_zero_slot4) == 75);
    EXPECT(in_child(w_two_slots_interleaved) == 0);
    EXPECT(in_child(w_window_closes) == 0);
    EXPECT(in_child(w_next_window_fails) == 75);
    EXPECT(in_child(w_threshold3) == 75);
    EXPECT(in_child(w_threshold3_two) == 0);
    EXPECT(in_child(w_off) == 0);
    EXPECT(in_child(w_mtp_good_df2_dead) == 0);
    EXPECT(in_child(w_mtp_good_df2_dead_full) == 75);
    EXPECT(in_child(w_unlabelled_is_mtp) == 75);

    if (fails) {
        printf("flash_guards_unit: %d failures\n", fails);
        return 1;
    }
    printf("flash_guards_unit: ok\n");
    return 0;
}
