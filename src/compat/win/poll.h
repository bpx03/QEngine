#pragma once
// [win] poll() on CRT fds: only what the engine uses it for (waiting with a timeout); returns 0 = timeout
#include "qe_win_compat.h"
#define POLLIN 0x001
#define POLLPRI 0x002
#define POLLOUT 0x004
#define POLLERR 0x008
#define POLLHUP 0x010
#define POLLNVAL 0x020
struct pollfd { int fd; short events; short revents; };
typedef unsigned long nfds_t;
#ifdef __cplusplus
extern "C" {
#endif
int poll(struct pollfd* fds, nfds_t n, int timeout_ms);
#ifdef __cplusplus
}
#endif
