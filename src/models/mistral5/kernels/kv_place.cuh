// Where a position's rows lie on the cards. Piece of kernels_base.cuh. SP of the attention's kernels: 0 a copy of the cache on every card; 1 the equal split, the arithmetic of kv_split.h; 2 an uneven
// split (M5_KV_SPLIT, K/V in host memory): the tables of a KvMap. A template argument, so that the equal split pays nothing for it.
__constant__ __align__(8) char g_kvm[sizeof(KvMapOf<MAXCARDS>)];   // a KvMapOf<C> of this engine, `own`: of this card; only an uneven split writes and reads it (Impl::pool_uneven)
template <int C> DI const KvMapOf<C>& kvm_of() { return *(const KvMapOf<C>*)g_kvm; }
// C: the number of cards, a constant of the kernel
template <int C, int SP> DI int at_turn(int pos) { if constexpr (SP == 2) return kvm_of<C>().turn_of(pos, C * KVCB); else return kv_turn_of(pos, C); }
template <int C, int SP> DI int at_place(int pos) { if constexpr (SP == 2) return kvm_of<C>().place(pos, C * KVCB); else return kv_place(pos, C); }
template <int C, int SP> DI int at_pos(int turn, int row) { if constexpr (SP == 2) return kvm_of<C>().pos(turn, row, C * KVCB); else return kv_pos(turn, row, C); }
template <int C, int SP> DI int at_held(int turn, int n) { if constexpr (SP == 2) return kvm_of<C>().held(turn, n, C * KVCB); else return kv_held(turn, n, C); }
template <int C, int SP> DI int at_row(const Pages& pg, int seq, int place, int step) { return pg.at_pr(seq, place, step, SP == 2 ? kvm_of<C>().own : kv_pr(SP != 0, C)); }
