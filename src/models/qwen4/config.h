// Qwen4-35B-A3B model dims (QE_Q35 builds: flash_run_q35, qflash_q35). The engine code is the Flash-Next family base
// src/models/qfn/ (FAMILY); its engine.h includes this file inside namespace flash when QE_Q35 is defined, in place of
// the dims block it held before the R5.2 move (same tokens). Other QE_Q35 branches stay at their use in the qfn code.
constexpr int H = 2048, HC = 4, RW = HC * H, LAYERS = 40, NE = 256, TOPK = 8, INTER = 512;
constexpr int VOCAB = 248320, NQ = 16, NKV = 2, HD = 256, ROT = 64;
constexpr int LNK = 16, LNV = 32, DK = 128, DV = 128;
