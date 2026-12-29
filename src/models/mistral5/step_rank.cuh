// Which card a rank of the split runs on. Piece of engine_base.cuh, in front of state.cuh. In every build that is given to anybody: rank r on card r. Test builds (EXTRA=-DM5_TEST_MAP): step_rank_map.cuh
#ifndef M5_TEST_MAP
static int dev_of(int rank) { return rank; }
static cudaError_t use_rank(int rank) { return cudaSetDevice(rank); }
#else
int dev_of(int rank);                                      // one map for all device files: a context a rank
cudaError_t use_rank(int rank);
#endif
