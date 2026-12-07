#pragma once
// [win] posix_spawn* stubs: they fail (ENOSYS); the engine only spawns diagnostics (nvidia-smi) with them
#include "qe_win_compat.h"
typedef struct { int dummy; } posix_spawn_file_actions_t;
typedef struct { int dummy; } posix_spawnattr_t;
static inline int posix_spawn_file_actions_init(posix_spawn_file_actions_t*) { return 0; }
static inline int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t*) { return 0; }
static inline int posix_spawn_file_actions_adddup2(posix_spawn_file_actions_t*, int, int) { return 0; }
static inline int posix_spawn_file_actions_addopen(posix_spawn_file_actions_t*, int, const char*, int, int) { return 0; }
static inline int posix_spawn_file_actions_addclose(posix_spawn_file_actions_t*, int) { return 0; }
static inline int posix_spawnp(pid_t*, const char*, const posix_spawn_file_actions_t*, const posix_spawnattr_t*, char* const*, char* const*) { return ENOSYS; }
static inline int posix_spawn(pid_t*, const char*, const posix_spawn_file_actions_t*, const posix_spawnattr_t*, char* const*, char* const*) { return ENOSYS; }
