// The unit list of a dense prompt product (PfG::ul = {0, first token, tokens} per unit, PfG::nu its length): `big` units of `tok` tokens first, then units of `small` until T is reached.
// With a list k_pf_gemm takes the units in order, all slabs of a unit, then the next unit: the large blocks start first, and the SMs end closer together than with equal units. A launch ends with
// its fullest SM: 264 equal blocks on 82 SMs with two places take a quarter longer than 240. Piece of kernels_base.cuh; launched by Prefill::listed with one thread.
constexpr int PF_UL_MOST = 32;                           // units of a list at most
HD constexpr int pf_units(int T, int big, int tok, int small) { const int a = T < big * tok ? (T + tok - 1) / tok : big; return a + (T - a * tok > 0 ? (T - a * tok + small - 1) / small : 0); }
template <int = 0> __global__ void k_pf_units(int* ul, int* nu, int T, int big, int tok, int small) {
    int o = 0, n = 0;
    while (o < T && n < PF_UL_MOST) { const int c = min(n < big ? tok : small, T - o); ul[3 * n] = 0, ul[3 * n + 1] = o, ul[3 * n + 2] = c; o += c, n++; }
    *nu = n;
}
