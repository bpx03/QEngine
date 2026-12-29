// Plain structs of the experts that stay or change places on two cards (moe_keep.cuh, moe_promote.cuh; host: moe_promote.cuh). Piece of step_params.cuh; tests/mistral5_{cold,promote}_unit.cpp compile it alone.
constexpr int KEEPS = 24;                                // places of a layer at most
struct KeepL { int at[NEXP], who[KEEPS], last[KEEPS], now; };   // place of an expert, expert of a place (-1: none), when it was used last; calls so far. All bytes 255: empty
struct KeepP { KeepL* k; int* to; int hot, np; };        // to: where the numbers for w1 go; hot: the first expert that lies in host RAM; np: places of the layer (k = 0: nothing is kept)
// What lies by expert in a layer of a card. rd: the router's rows, this card's half, then (all) behind it and its latent rows the other card's; rows: all of them in host memory, by first number
struct PromoL { char *w1, *w2; unsigned char *lo1, *lo2; bf16* rd; const bf16* rows; float* bias; unsigned short *tie, *inv; unsigned* hits; KeepL* keep; };
struct PromoPair { short layer, hot, cold, pad; };
struct PromoP { const PromoL* L; const PromoPair* v; int n, layers, shift; u64 b1, b2; int er, rank; bool all; };   // shift: the counts are halved so many times
constexpr int PROMO_B = 32, PROMO_T = 256;                // blocks of a pair's weights, threads of a block
