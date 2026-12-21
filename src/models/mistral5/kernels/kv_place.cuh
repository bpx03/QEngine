// Where a position's rows lie on the cards. Piece of kernels.cuh. SP of the attention's kernels: 0 a copy of the cache on every card; 1 the equal split, the arithmetic of kv_split.h; 2 an uneven
// split (M5_KV_SPLIT, K/V in host memory): the tables of a KvMap. A template argument, so that the equal split pays nothing for it.
__constant__ KvMap g_kvm;              // of this engine, `own`: of this card; only an uneven split writes and reads it (Impl::pool_uneven)
template <int SP> DI int at_turn(int pos) { if constexpr (SP == 2) return g_kvm.turn_of(pos); else return kv_turn_of(pos); }
template <int SP> DI int at_place(int pos) { if constexpr (SP == 2) return g_kvm.place(pos); else return kv_place(pos); }
template <int SP> DI int at_pos(int turn, int row) { if constexpr (SP == 2) return g_kvm.pos(turn, row); else return kv_pos(turn, row); }
template <int SP> DI int at_held(int turn, int n) { if constexpr (SP == 2) return g_kvm.held(turn, n); else return kv_held(turn, n); }
template <int SP> DI int at_row(const Pages& pg, int seq, int place, int step) { if constexpr (SP == 2) return pg.at_pr(seq, place, step, g_kvm.own); else return pg.template at<(SP != 0)>(seq, place, step); }
