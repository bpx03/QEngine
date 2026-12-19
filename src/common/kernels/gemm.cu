//@ Shared W4 / W4A8 GEMMs, tile selection, split-K plan, the persisted tuning table. The pieces below are included in
//@ their old order (pure split; path map gemm.tsv). The GEMM tune key hashes this file as the pieces rebuilt into the old
//@ gemm.cu: every '//@' line is dropped and each '//@piece' include is replaced by its piece (CMakeLists.txt).
// Tensor-core GEMM for prefill: C[t][n] = sum_k X[t][k] * W[n][k] for many tokens t.
// Weights use the same fragment-packed layouts as the GEMV path (gemv.cuh), so the A operand
// (weights) streams straight from global memory into registers, while token activations are
// staged through shared memory with cp.async and read as B fragments with ldmatrix.
#include "../env.h"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <map>
#include <new>
#include <mutex>
#include <string>
#include <tuple>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <vector>
#include <algorithm>
#include <unistd.h>

// [gemm-src-key] a new local header with kernel code must also go into QE_GEMM_SRC_FILES (CMakeLists.txt)
#include "gemv.cuh"
#include "q8_layout.h"
#include "gemm_tune_key.h"  // (the tuning table's key: host code only, not in QE_GEMM_SRC_FILES)

#include "gemm_w4.cuh"  //@piece
#include "gemm_w4a8.cuh"  //@piece
#include "gemm_w4a8_a.cuh"  //@piece
#include "gemm_w4a8_stream.cuh"  //@piece
#include "gemm_w4a8_w16.cuh"  //@piece
#include "gemm_w4a8_ws.cuh"  //@piece
#include "gemm_select.cuh"  //@piece
#include "gemm_tune.cuh"  //@piece
