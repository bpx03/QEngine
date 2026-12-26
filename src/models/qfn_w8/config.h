// Qwen3.8-Flash-Next model dims (the build without QE_Q35). Included by engine.h inside namespace flash, in place of
// the dims block it held before the R5.2 move (same tokens). Qwen4-35B-A3B: src/models/qwen4/config.h (QE_Q35).
// Other QE_Q35 branches (HC low rank, PLE, prefill chunk, context) stay at their use in engine.h and the pieces.
constexpr int H = 2560, HC = 4, RW = HC * H, LAYERS = 48, NE = 512, TOPK = 10, INTER = 640;
constexpr int VOCAB = 248320, NQ = 24, NKV = 2, HD = 256, ROT = 64;
constexpr int LNK = 16, LNV = 48, DK = 128, DV = 128;
