#pragma once
// [win] the one pthread call outside std::thread: pthread_atfork (no fork on Windows: nothing to register)
#include "qe_win_compat.h"
static inline int pthread_atfork(void (*)(void), void (*)(void), void (*)(void)) { return 0; }
