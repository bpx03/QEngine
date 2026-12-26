# Switches of dsv4 (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `DSV4_ADMLOG` | internal | 1 | `state.cuh:1129` | `unset` | R11: admission issue / apply log (M1 diagnosis) |
| `DSV4_AODUMP` | internal | 1 | `moe_prefill.cuh:1200` |  | [dsv4-pf9-hsum] debug DSV4_AODUMP=PREFIX: the FFN output (shared + routed) of layers 0 / 1 of every chunk t... |
| `DSV4_ARCH_FLOOR_GIB` | user | 1 | `capi.cpp:156` |  |  |
| `DSV4_BLASLOG` | internal | 1 | `step_launch.cuh:43` | `unset` | [dsv4-pf3-lazy] debug DSV4_BLASLOG=1: cuBLAS calls whose host enqueue took > 5 ms (lazy kernel loads), logged |
| `DSV4_BLASWARM` | internal | 4 | `load_cards.cuh:138` |  |  |
| `DSV4_CFJP` | internal | 2 | `tier_lane_colform.h:517` | `0` | planes per pass by NR (DSV4_CFJP=1/2/4 forces one; outputs are identical for any JP) |
| `DSV4_CFPFD` | internal | 2 | `tier_lane_colform.h:271` | `unset` | >= 0 |
| `DSV4_CFSPF` | internal | 2 | `tier_lane_colform.h:279` | `unset` |  |
| `DSV4_CFTPU` | internal | 2 | `tier_lane_isa.cpp:910` | `4` |  |
| `DSV4_CKPT` | internal | 2 | `load.cuh:264` |  | (no private default path) |
| `DSV4_CONE` | internal | 2 | `step_layer.cuh:267` |  | [dsv4-pf15-cone] causal cone at prefill: layers > CAND_SRC (20) read far positions only through layer 20's... |
| `DSV4_CONELOG` | internal | 1 | `moe_prefill.cuh:140` | `unset` | [dsv4-pf15-cone] gate (DSV4_CONELOG=1, diagnostic only): this layer's host experts with all rows vs only th... |
| `DSV4_CONE_M` | internal | 2 | `step_layer.cuh:268` | `16` |  |
| `DSV4_CP1` | user | 1 | `moe_decode.cuh:9` |  | [dsv4-200-cp1] one host poller + a device flag (dflag: the card's [NL x 16] ints, nullptr = off); default o... |
| `DSV4_CPUPF_BW` | internal | 2 | `step_launch.cuh:196` | `70.0` |  |
| `DSV4_CPUPF_MAX` | internal | 2 | `step_launch.cuh:195` | `8` | [dsv4-pf2-cpu]: prefill host experts of <= DSV4_CPUPF_MAX rows (default 8, 0 = off) may run on the CPU (exa... |
| `DSV4_CPUPF_MINN` | internal | 2 | `moe_prefill.cuh:47` | `512` | (a chunk of < DSV4_CPUPF_MINN rows, default 512, keeps every expert on the GPUs: an 18-token prompt ran +23... |
| `DSV4_CPUPF_SMT` | internal | 1 | `load_host.cuh:812` |  |  |
| `DSV4_CPU_ISA` | user | 2 | `load_host.cuh:805` | `unset` |  |
| `DSV4_CTX_BASE` | user | 2 | `load_util.cuh:409` | `unset` |  |
| `DSV4_CTX_HOLD_S` | user | 2 | `kv.cuh:207` | `30.0` |  |
| `DSV4_DACC` | internal | 1 | `drafter.cuh:143` | `unset` | R22 drafter acceptance gate (DSV4_DACC=1, opt-in): every call is a one-row step followed by a full draft bl... |
| `DSV4_DISPLAY_RESERVE_GB` | user | 1 | `load.cuh:355` |  | extra GB left free on a card other processes use (0 = off) |
| `DSV4_DPROF` | internal | 1 | `step_launch.cuh:202` | `unset` | decode GPU profile (DSV4_DPROF=1): events at fixed points of each layer on every 8th decode step [r3-ledger... |
| `DSV4_DROP_W` | user | 1 | `capi.cpp:309` |  | [dsv4-rel2-dropw] the R8 adaptive top-k (drop a 5th / 6th choice whose weight is below drop_w; lossy; defau... |
| `DSV4_DRPROF` | internal | 1 | `step_launch.cuh:250` | `unset` | R22 drafter profile (DSV4_DRPROF=1): cudaEvents on the last card's stream at fixed points of draft_window /... |
| `DSV4_DSGRAPH` | internal | 1 | `load_host.cuh:756` | `unset` |  |
| `DSV4_EARLYMR` | internal | 1 | `tier_plan.cuh:16` | `unset` | R11 early prediction of layer l (computed on layer l-1's owner at its routing): one row, same card as l-1 [... |
| `DSV4_EGMIRROR` | user | 3 | `load_host.cuh:843` |  | review pf17b L5 |
| `DSV4_EGNORSORT` | internal | 1 | `step_layer.cuh:196` | `unset` | [dsv4-pf17-egrep] off-switch |
| `DSV4_EGPROF` | internal | 1 | `state.cuh:401` | `unset` | [dsv4-dec5-egprof] DSV4_EGPROF=1: decode Engram batch timers (every clock call behind the flag) |
| `DSV4_EGTHREADS` | internal | 2 | `state.cuh:386` | `unset` |  |
| `DSV4_EGUCAP` | internal | 2 | `state.cuh:403` | `16` | [dsv4-dec5-egcap] reads one ring claims per submit round in a decode-sized batch (< 4096 jobs); 0 = no cap |
| `DSV4_EGUQD` | internal | 2 | `state.cuh:404` | `unset` |  |
| `DSV4_EGURING` | internal | 2 | `state.cuh:391` | `1` | [dsv4-pf5-egu] Engram reads by io_uring: a few threads with deep queues (990 PRO random 4 KB O_DIRECT: 32 s... |
| `DSV4_EGUTHREADS` | internal | 2 | `state.cuh:396` | `unset` |  |
| `DSV4_EGWAITALL` | internal | 1 | `state.cuh:387` | `unset` | off-switch: layer 1 waits for the whole batch |
| `DSV4_FUTREC` | internal | 1 | `state.cuh:1135` |  | dsv4-fut [dsv4-fut-rec]: routing records of every pass (DSV4_FUTREC=PREFIX, off = no work): int32 words, ta... |
| `DSV4_FX16` | internal | 1 | `kernels/format_gguf_fx.cuh:369` | `unset` | m > 32: 16 token tiles per pass |
| `DSV4_FXCHK` | internal | 2 | `moe_prefill.cuh:815` | `unset` | [dsv4-pf8-ovl] the owner's early experts (own arena rows) run on a second stream (sxc, own cuBLAS handle) w... |
| `DSV4_FXLMIN` | internal | 1 | `kernels/format_gguf_fxl.cuh:715` |  |  |
| `DSV4_FXLNT` | internal | 2 | `kernels/format_gguf_fxl.cuh:364` | `unset` |  |
| `DSV4_FXLOV` | internal | 4 | `kernels/format_gguf_fxl.cuh:363` | `16` |  |
| `DSV4_FXMAX` | internal | 2 | `step_launch.cuh:191` | `unset` | [dsv4-pf10-fxl]: default 448 (k_fxm above DSV4_FXLMIN rows; cuBLAS wins beyond ~450 rows), clamped to 0 ..... |
| `DSV4_FXMNT` | internal | 1 | `kernels/format_gguf_fxl.cuh:655` |  |  |
| `DSV4_GDBG` | internal | 1 | `step_graph.cuh:201` | `unset` |  |
| `DSV4_GGPFD` | internal | 6 | `tier_lane_gguf.h:760` | `0` |  |
| `DSV4_GG_FP32` | internal | 2 | `moe_decode_gguf.cuh:6` |  |  |
| `DSV4_GG_GATHER` | internal | 3 | `tier_lane_gguf.h:86` | `unset` | 1 = planes where available (R16 default) |
| `DSV4_GQ8` | internal | 1 | `load_gguf_hooks.h:71` |  | [d14-200-i2a-wire] DSV4_GQ8=1 (opt-in, default off): the decode pool GEMV k_moe_gq8 (int8 x, format_gguf_i2... |
| `DSV4_GQ8CHK` | internal | 2 | `load_gguf_hooks.h:74` |  | DSV4_GQ8CHK=1 (debug, synchronous): after every repack of an admitted slot, the slot is read back, unpacked... |
| `DSV4_GQ8PACK_GRID` | internal | 2 | `kernels/format_gguf_gq8_pack.cuh:99` | `0` |  |
| `DSV4_GQ8PACK_STREAM` | internal | 2 | `load_gguf_hooks.h:78` |  | review M1 / L1 A/B knob: DSV4_GQ8PACK_STREAM=1 runs every repack on the slot card's own lowest-priority str... |
| `DSV4_GSWAP` | internal | 2 | `load_host.cuh:144` |  | the exclusive swap's home ring is reserved before the copies are dropped (it was added after, so the plan e... |
| `DSV4_GSWAP_HOMES` | internal | 2 | `load_host.cuh:145` | `unset` |  |
| `DSV4_GUARD_GIB` | user | 4 | `capi.cpp:164` | `8.0` |  |
| `DSV4_HEAD2` | internal | 1 | `drafter.cuh:205` | `unset` | R22 diagnostic: the head again, timed apart |
| `DSV4_HOSTALLOC` | internal | 2 | `load_util.cuh:251` | `unset` | R24 [dsv4-r24-pin]: default for large arenas (DSV4_HOSTALLOC=1: cudaHostAlloc as before): an anonymous mapp... |
| `DSV4_HOSTGUARD_GIB` | user | 2 | `load_host.cuh:245` | `4.0` |  |
| `DSV4_HPROF` | internal | 1 | `step_launch.cuh:276` | `unset` | R23 [dsv4-r23-hgap] DSV4_HPROF=1: every eager head GEMV (target verify / one-row, drafter) timed per card o... |
| `DSV4_HSRED_NCH` | internal | 2 | `tier_plan.cuh:130` | `8` |  |
| `DSV4_HSUM_TAIL` | internal | 2 | `tier_plan.cuh:131` | `0.12` |  |
| `DSV4_HSUM_TMAXN` | internal | 2 | `tier_plan.cuh:132` | `4096` |  |
| `DSV4_HTRACE` | internal | 2 | `state.cuh:1144` | `-1` | R10: per-layer hashes at this decode pos |
| `DSV4_IDXSR_MINT` | internal | 2 | `attention.cuh:100` | `unset` |  |
| `DSV4_IMAGES` | user | 1 | `load.cuh:490` |  | [dsv4-images] step_vision.cuh |
| `DSV4_KVH_CACHE_MIB` | user | 2 | `kv.cuh:42` | `4096.0` |  |
| `DSV4_KVH_LOG` | internal | 2 | `kv.cuh:40` |  | timing lines per copy |
| `DSV4_KVH_PINNED` | user | 2 | `kv.cuh:94` |  | off-switch: pageable |
| `DSV4_KV_PACKED` | user | 1 | `engine.h:79` |  | 1 = packed 4-bit K/V rows (format_kvpack.h), 0 / unset = bf16 |
| `DSV4_LANEPROF` | internal | 2 | `tier_lane_isa.cpp:643` |  | R24 [dsv4-r24-laneprof] |
| `DSV4_LANESTEAL` | internal | 2 | `tier_lane.cpp:119` | `unset` | R24 [dsv4-r24-steal]: default, =0 off |
| `DSV4_LCHECK` | internal | 1 | `kernels/drafter_i8.cuh:425` | `unset` | R23: DSV4_LCHECK=1 checks the drafter's own launches (debug; any earlier error is cleared first) |
| `DSV4_LDSYNC` | internal | 2 | `load_host.cuh:274` |  | R24 [dsv4-r24-load]: GGUF host copies: the read of a layer overlaps the next layer's pinning (one read in f... |
| `DSV4_LINKLANE` | internal | 2 | `tier_link_engine.h:33` |  | R8 "dev" only |
| `DSV4_LINKLANE_ADMVRAM` | internal | 1 | `tier_link_engine.h:44` | `1` |  |
| `DSV4_LINKLANE_CHK` | internal | 1 | `tier_link_engine.h:43` | `0` | debug: each landed slot read back and compared |
| `DSV4_LINKLANE_CHUNK_MB` | internal | 1 | `tier_link_engine.h:38` | `2.0` | copy chunk (MB) |
| `DSV4_LINKLANE_GBPS` | internal | 1 | `tier_link_engine.h:37` | `0.0` | pacing per link (GB/s, 0 = back to back) |
| `DSV4_LINKLANE_LOG` | internal | 1 | `tier_link_engine.h:42` | `0` | 1: a line per pass, 0: totals only |
| `DSV4_LINKLANE_N` | internal | 1 | `tier_link_engine.h:35` | `2` | pulls per layer |
| `DSV4_LINKLANE_PMIN` | internal | 1 | `tier_link_engine.h:40` | `0.0` | minimum pass-union probability of a pull |
| `DSV4_LINKLANE_PRED` | internal | 1 | `tier_link_engine.h:46` |  |  |
| `DSV4_LINKLANE_RAW` | internal | 1 | `tier_link_engine.h:41` | `0` |  |
| `DSV4_LINKLANE_RING` | internal | 1 | `tier_link_engine.h:36` | `3` | slots per card |
| `DSV4_LINKLANE_START` | internal | 2 | `tier_link_engine.h:39` |  |  |
| `DSV4_LOOKUP` | user | 2 | `drafter_spec.cuh:20` | `0` |  |
| `DSV4_LZ_ZERO` | internal | 2 | `load_util.cuh:404` | `3` |  |
| `DSV4_MHIST` | internal | 1 | `step_launch.cuh:177` | `unset` | [dsv4-pf10-fxl] DSV4_MHIST=1: histogram of the GPU routed experts' rows (count, rows) per m bin, printed at... |
| `DSV4_NC` | user | 1 | `load.cuh:7` |  | cards: 3 (default), 2 or 4 (opt-in) |
| `DSV4_NOASTAGE` | internal | 2 | `attention.cuh:511` | `unset` | R9: old order (each card's whole share in turn) |
| `DSV4_NOATTL` | internal | 1 | `attention.cuh:397` | `unset` | [dsv4-dec2-attl] DSV4_NOATTL=1: the R10 attention kernel k_attn_o (same values) |
| `DSV4_NOATTN2` | internal | 1 | `step_launch.cuh:159` | `unset` | [dsv4-pf-attn2] off: the old prefill attention kernel |
| `DSV4_NOATTS` | internal | 1 | `attention.cuh:401` | `unset` | [dsv4-dec3-atts] k_attn_s (2 blocks per SM, same values) when every block has at most one 32-key tile (nk =... |
| `DSV4_NOCONE` | internal | 1 | `step_layer.cuh:267` | `unset` | [dsv4-pf15-cone] causal cone at prefill: layers > CAND_SRC (20) read far positions only through layer 20's... |
| `DSV4_NOCONE39` | internal | 1 | `step_layer.cuh:291` | `unset` | [dsv4-pf17-cone39] |
| `DSV4_NOCONEKV` | internal | 1 | `step_layer.cuh:290` | `unset` | [dsv4-pf16-conekv] the cone's rows whose output no later layer reads (the first rows of layers 20-38 held b... |
| `DSV4_NOCPUPF` | user | 1 | `step_launch.cuh:195` | `unset` | [dsv4-pf2-cpu]: prefill host experts of <= DSV4_CPUPF_MAX rows (default 8, 0 = off) may run on the CPU (exa... |
| `DSV4_NOCPV` | internal | 1 | `moe_decode.cuh:6` | `unset` |  |
| `DSV4_NOCTXLAZY` | user | 4 | `load_cards.cuh:45` | `unset` |  |
| `DSV4_NODEQ4` | internal | 1 | `kernels/format_gguf.cuh:870` | `unset` | [dsv4-pf-deq4] off-switch: the old kernel |
| `DSV4_NODI8` | internal | 1 | `load_util.cuh:881` | `unset` | R22 [dsv4-r22-di8]: the drafter's attention / shared-expert FP8 linears as int8 + dp4a; DSV4_NODI8=1 = FP8... |
| `DSV4_NODIRECT` | internal | 2 | `load_gguf_hooks.h:265` |  | R24 [dsv4-r24-odirect]: the slices are read with O_DIRECT (4 KB aligned superset into an aligned buffer, no... |
| `DSV4_NODMOE8` | internal | 1 | `load_util.cuh:879` | `unset` | R22 [dsv4-r22-dmoe8]: the drafter's cb3 MoE in int8 (repacked experts, prmt codebook, dp4a); DSV4_NODMOE8=1... |
| `DSV4_NODMOEG` | internal | 1 | `drafter.cuh:34` | `unset` | MoE of a draft stage: 128 experts top-3, all in VRAM (no host part) |
| `DSV4_NODSHS` | internal | 1 | `drafter.cuh:37` | `unset` | R22 [dsv4-r22-dshs]: the drafter's shared expert on the side stream beside its routed experts; DSV4_NODSHS=... |
| `DSV4_NOEAPP` | internal | 1 | `step_launch.cuh:169` | `unset` | R10: next step's tier apply in the head-wait window off |
| `DSV4_NOEGZ` | internal | 1 | `step_engram.cuh:33` | `unset` | [dsv4-dec5-egz] decode Engram rows read in place by the decode kernel from a mapped staging buffer per Engr... |
| `DSV4_NOEMBM` | internal | 1 | `step_launch.cuh:148` | `unset` | R17: decode embedding rows read in place off |
| `DSV4_NOEMBMT` | internal | 1 | `step_layer.cuh:325` |  | [dsv4-pf10-embra] a prefill chunk's embedding rows (host Q8_0 decode, ~58 ms per 10K rows on one thread) de... |
| `DSV4_NOEMBRA` | internal | 1 | `load_host.cuh:839` |  | [dsv4-pf10-embra] the Q8_0 embedding's rows are read on use from the file mapping: a prompt's first touch o... |
| `DSV4_NOENQT` | internal | 2 | `load_host.cuh:713` | `unset` | R9 default (R9-5); DSV4_NOENQT=1: one host thread |
| `DSV4_NOF32K` | internal | 1 | `step_launch.cuh:155` | `unset` | split-K fp32 GEMV off (old kernel) |
| `DSV4_NOF8T` | internal | 1 | `step_launch.cuh:149` | `unset` | R18: K-tiled multi-row FP8 GEMV off |
| `DSV4_NOFUSE` | internal | 1 | `step_launch.cuh:119` | `unset` |  |
| `DSV4_NOFX` | internal | 1 | `step_launch.cuh:175` | `unset` | [dsv4-pf2-fx]: prefill routed experts of <= FXMAX rows as the fused IQ kernels (k_fx13 + k_fx2) instead of... |
| `DSV4_NOFXL` | internal | 2 | `kernels/format_gguf_fxl.cuh:714` |  |  |
| `DSV4_NOGAHEAD` | internal | 1 | `drafter.cuh:35` | `unset` | R19: no speculative capture in draft_block |
| `DSV4_NOGBORROW` | internal | 1 | `load.cuh:470` | `unset` | R19 [dsv4-r19-pool]: the split M23 / GGUF pool lends its tail to long prefills (every expert has a host copy) |
| `DSV4_NOGLUQ` | internal | 1 | `step_launch.cuh:171` | `unset` | R10: fused expert GLU + q_fp8 off |
| `DSV4_NOGRAPH` | user | 2 | `load_host.cuh:755` | `unset` | R10 whole-step decode graph: needs the enqueue thread (capture one step ahead), NVMe Engram rows, no DSpark... |
| `DSV4_NOGUP` | internal | 1 | `step_launch.cuh:168` | `unset` | R10: graph upload ahead of the launch off |
| `DSV4_NOHCF` | internal | 1 | `step_launch.cuh:161` | `unset` | R10: fused mHC boundaries off |
| `DSV4_NOHCFR` | internal | 1 | `step_launch.cuh:162` | `unset` | R20 [dsv4-r20-hcfr]: fused mHC for 2 .. MAXR rows off |
| `DSV4_NOHCFR4` | internal | 1 | `step_launch.cuh:164` | `unset` | [dsv4-dec2-hcfr2] off: k_hc_fused_r (rows in a loop) |
| `DSV4_NOHMMA` | internal | 1 | `head.cuh:8` | `unset` |  |
| `DSV4_NOHOSTHEAD` | internal | 1 | `head.cuh:33` | `unset` | repro switch (race hunt) |
| `DSV4_NOHOSTX` | internal | 1 | `load.cuh:439` | `unset` | (GGUF pool mode only: its splits exchange through LL12 receive words and staged copies alone) |
| `DSV4_NOHSRED` | internal | 1 | `tier_plan.cuh:129` | `unset` | the share of a helper's rows (its last experts) sent as rows after the dense sum (hides the sum's read at t... |
| `DSV4_NOHSTORE` | internal | 1 | `step_launch.cuh:526` | `unset` | R23 [dsv4-r23-hstore]: the split head's m >= 2 rows with k_gemv_bf16s (block-staged 32-128 B stores into th... |
| `DSV4_NOHSUM` | internal | 1 | `tier_plan.cuh:120` | `unset` | [dsv4-pf9-hsum] (in moe_prefill) |
| `DSV4_NOI8P` | internal | 1 | `kernels/drafter_i8.cuh:423` | `unset` | [dsv4-dec2-i8p] off: k_gemv_i8o (R22 kernel) |
| `DSV4_NOIDXC` | internal | 1 | `attention.cuh:94` | `unset` |  |
| `DSV4_NOIDXH` | internal | 1 | `attention.cuh:84` | `unset` | [dsv4-pf5-idx] the indexer's per-64-query work hoisted (prefill): i_wq_b / i_wproj prepared once, the proje... |
| `DSV4_NOIDXPF` | internal | 2 | `attention.cuh:97` | `unset` | [dsv4-ctx2-idxf] prefill (hoisted indexer): index scores on tensor cores fused with the head reduce (k_idx_... |
| `DSV4_NOIDXSR` | internal | 1 | `attention.cuh:93` | `unset` | [dsv4-ctx1-sr] decode (<= MAXR rows): fused index score-reduce from IDXSR_MINT keys (microbench: break-even... |
| `DSV4_NOIDXT` | internal | 1 | `attention.cuh:89` | `unset` | causal trim of the score GEMM off |
| `DSV4_NOIDXTILE` | internal | 1 | `load_util.cuh:48` | `unset` | [dsv4-rel2-p1b] the indexer's score workspace tiled over the keys: S holds 64 query rows x 32 heads x IDX_T... |
| `DSV4_NOILV` | internal | 1 | `tier_plan.cuh:113` | `unset` | [dsv4-pf-ilv] staged / resident interleave: a card's processing order in which the staged experts keep thei... |
| `DSV4_NOKVRING` | internal | 1 | `load_util.cuh:39` | `unset` | [dsv4-rel2-p1] window K/V layout: a ring of ARING rows per layer on the owner (row p & (ARING - 1), the pee... |
| `DSV4_NOKVT` | internal | 1 | `step_launch.cuh:166` | `unset` | R10: fused window-KV tail off |
| `DSV4_NOLANEPAR` | internal | 1 | `tier_lane_isa.cpp:665` | `unset` | phase 0: activation prep. R13: (row, 128-column group) units over the threads; quant_row works per group of... |
| `DSV4_NOLB` | internal | 2 | `load.cuh:475` | `unset` |  |
| `DSV4_NOLLGATE` | internal | 2 | `load.cuh:422` | `unset` |  |
| `DSV4_NOLMR` | internal | 2 | `tier_lane_isa.cpp:570` |  |  |
| `DSV4_NOMK8` | internal | 1 | `load_util.cuh:883` | `unset` | R22 [dsv4-r22-mk8]: Markov bias + argmax fused, int8 head; DSV4_NOMK8=1 = the R8 kernels (at load) |
| `DSV4_NOMTQ` | internal | 1 | `tier_plan.cuh:116` | `unset` | [dsv4-pf-mtq] the remote cards' prefill expert work enqueued by helper threads (the one host thread fed ~12... |
| `DSV4_NOOQ` | internal | 1 | `step_launch.cuh:170` | `unset` | R10: wo_a input quantized by the attention store off |
| `DSV4_NOOVL` | internal | 1 | `moe_prefill.cuh:815` | `unset` | [dsv4-pf8-ovl] the owner's early experts (own arena rows) run on a second stream (sxc, own cuBLAS handle) w... |
| `DSV4_NOP2P` | user | 1 | `load.cuh:375` | `unset` | release prep: DSV4_NOP2P=1 = a stock driver (no peer access enabled at all; the driver stages cross-card co... |
| `DSV4_NOPESNAP` | user | 2 | `capi.cpp:593` |  | off-switch |
| `DSV4_NOPFAS` | internal | 1 | `attention.cuh:681` | `unset` | ---- [dsv4-pf4-asplit] prefill attention split over the cards (n > MAXR, Q8_0 shares). The owner computes q... |
| `DSV4_NOPFORD` | internal | 1 | `tier_lane.cpp:178` | `unset` |  |
| `DSV4_NOPFWOB` | internal | 1 | `attention.cuh:692` | `unset` | [dsv4-pf14-owb] owner-side wo_b from DSV4_PFWOB_MIN rows (DSV4_NOPFWOB=1 off: every card its wo_b rows + fp... |
| `DSV4_NOPFX` | internal | 2 | `load.cuh:474` | `unset` | only where the prefetch can run (pfx_on's static conditions); E_pfx_max = DSV4_PFX_MAX > 0 |
| `DSV4_NOPFXD` | internal | 1 | `attention.cuh:682` | `unset` | [dsv4-pf4-pfxd] off: the predictor before the attention |
| `DSV4_NOPSPLIT` | internal | 1 | `load.cuh:466` | `unset` | R16: the non-FP4 pool (M23 / GGUF packs: every expert has a host copy) spread over the cards, each card run... |
| `DSV4_NOQKV1` | internal | 1 | `step_launch.cuh:157` | `unset` | R8: one input quantization for wq_a + wkv (decode) |
| `DSV4_NOQRB` | internal | 1 | `step_launch.cuh:153` | `unset` | R15: decode qr quantized once (FP8-rounded bf16, the GEMV's own rounding: exact) for wq_b on every card, X1... |
| `DSV4_NORAM` | internal | 1 | `load_host.cuh:748` | `unset` |  |
| `DSV4_NOROPEF` | internal | 1 | `step_launch.cuh:165` | `unset` | R10: ropes inside the split attention kernels off |
| `DSV4_NOROUTEPUB` | internal | 2 | `step_launch.cuh:122` | `unset` | R20 [dsv4-r20-xh16]: bf16 xq in the run-ahead pack; only the fused routing tail writes bf16, so one predica... |
| `DSV4_NORPQ` | internal | 1 | `kernels/router.cuh:241` | `unset` |  |
| `DSV4_NOSHS` | internal | 1 | `step_launch.cuh:150` | `unset` | R17: shared expert on the side stream off |
| `DSV4_NOSWPF` | internal | 1 | `tier_lane_isa.cpp:666` | `unset` | R13: software prefetch in the FP4 kernel |
| `DSV4_NOTAILRA` | internal | 1 | `tier.cuh:56` |  |  |
| `DSV4_NOTC5` | internal | 1 | `attention.cuh:689` | `unset` | [dsv4-pf13-attnsrc] off: k_attn_tc3 (same values) |
| `DSV4_NOVGPOOL` | internal | 1 | `load_util.cuh:597` | `unset` | the plain cudaMalloc pool (no give-back) |
| `DSV4_NOWARM` | internal | 2 | `load_gguf_model.h:273` |  |  |
| `DSV4_NOWQKV` | internal | 1 | `step_launch.cuh:167` | `unset` | R10: wq_a + wkv as one GEMV off |
| `DSV4_NOX1B` | internal | 1 | `attention.cuh:690` | `unset` | [dsv4-pf5-x1b] off: X1 in one piece before the shares |
| `DSV4_NOX2Q` | internal | 1 | `attention.cuh:407` | `unset` | [dsv4-dec2-x2q] X2 as wo_b's int8 input (Q8_0 wo_b, decode rows; DSV4_NOX2Q=1 off: fp32 o2 columns) |
| `DSV4_NOXCALL` | internal | 1 | `capi.cpp:401` | `unset` | off-switch |
| `DSV4_NOXCONE` | internal | 1 | `step_layer.cuh:272` | `unset` | [dsv4-ctx2-xcone] cone across chunks: rows a chunk must be followed by to skip layers 21-39 (layer 21's con... |
| `DSV4_NOXH16` | internal | 1 | `step_launch.cuh:122` | `unset` | R20 [dsv4-r20-xh16]: bf16 xq in the run-ahead pack; only the fused routing tail writes bf16, so one predica... |
| `DSV4_NOXPULL2` | internal | 1 | `attention.cuh:360` | `unset` | R10: one launch for the two peers' pulls |
| `DSV4_NOXQH` | internal | 1 | `tier_plan.cuh:117` | `unset` | [dsv4-pf8-xqh] (in moe_prefill) |
| `DSV4_NO_ROW4` | user | 2 | `tier_lane_gguf_skx.h:735` |  |  |
| `DSV4_NSYS` | internal | 1 | `step_launch.cuh:608` |  |  |
| `DSV4_PD2` | user | 1 | `engine.h:94` |  | [dsv4-pd2] on two cards the R11 distributed prefill runs as on three (its card gates are NC >= 2, DSV4_PD2=... |
| `DSV4_PDCHK` | internal | 5 | `load.cuh:476` | `unset` |  |
| `DSV4_PERT` | internal | 1 | `moe_prefill.cuh:1191` |  | [dsv4-pf2-klfloor] quality-gate noise band (debug): DSV4_PERT=eps:layer scales the layer's FFN output (shar... |
| `DSV4_PFAS_MIN` | internal | 2 | `attention.cuh:687` | `unset` |  |
| `DSV4_PFCOV` | internal | 2 | `main.cpp:660` |  | [dsv4-dec1-pfmr] |
| `DSV4_PFHASH` | internal | 1 | `prefill.cuh:117` | `unset` | [dsv4-pf] exactness check: prompt-end state hash |
| `DSV4_PFHOSTLOG` | internal | 1 | `moe_prefill.cuh:125` | `unset` | [dsv4-pf9-lm] debug: host experts per layer and chunk |
| `DSV4_PFTL` | internal | 2 | `prefill_prof.h:161` |  | [dsv4-pf5-bal] debug: the events of one layer in GPU time order (card 0's clock base each) |
| `DSV4_PFWOB_MIN` | internal | 2 | `attention.cuh:693` | `2048` |  |
| `DSV4_PFXB` | internal | 2 | `load_util.cuh:1061` | `32` | 64: 10K 4.949 s, 32: 4.84 |
| `DSV4_PFXB_MIN` | internal | 2 | `load_util.cuh:1062` | `unset` |  |
| `DSV4_PFXLOG` | internal | 1 | `tier_plan.cuh:216` | `unset` |  |
| `DSV4_PFX_MAX` | internal | 4 | `load.cuh:474` |  | only where the prefetch can run (pfx_on's static conditions); E_pfx_max = DSV4_PFX_MAX > 0 |
| `DSV4_PFX_MIN` | internal | 2 | `tier_plan.cuh:214` | `32` | [dsv4-pf12-pfxmin]: default 32 (was 9; 2.5K sweep 9 / 16 / 24 / 32 / 48: 2nd 1.615 / 1.603 / 1.572 / 1.554... |
| `DSV4_PFX_NMAX` | internal | 2 | `tier_plan.cuh:215` | `6144` |  |
| `DSV4_POOL_BPL_MB` | internal | 1 | `load_slots.cuh:462` |  | R19 test knob DSV4_POOL_BPL_MB=a,b,c: cap each card's pool bytes per layer (an exactness check across days... |
| `DSV4_PPROF` | internal | 2 | `prefill_prof.h:11` | `0` |  |
| `DSV4_PREDLATE` | internal | 2 | `tier_plan.cuh:21` |  | [dsv4-dec1-plate] DSV4_PREDLATE=1: the same-layer predictor joins the main stream only after its input read... |
| `DSV4_PREDREC` | internal | 1 | `state.cuh:1124` |  |  |
| `DSV4_PTIME` | internal | 1 | `step_launch.cuh:158` | `unset` | prefill: per-layer timing log (syncs each layer) |
| `DSV4_RAMPIN` | internal | 2 | `load_host.cuh:129` | `1.0` | ram3 ❌ at 0.5: default 1 (ram2) |
| `DSV4_RAM_RESERVE_GIB` | internal | 2 | `load_host.cuh:247` | `0.0` | DSV4_RAM_RESERVE_GIB: test hook, pretends that much less is available (checks the refusal paths) |
| `DSV4_ROUTE_MARGIN` | user | 1 | `capi.cpp:300` |  | a finite value in (0, 1], else off |
| `DSV4_SEEDTIER` | user | 1 | `step_launch.cuh:139` |  | [d14-200-seedtier] prompt-seeded tier, default on with _LOCAL since [d14-defaults] (DSV4_SEEDTIER=0: the ol... |
| `DSV4_SEEDTIER_CHK` | internal | 1 | `step_launch.cuh:144` |  |  |
| `DSV4_SEEDTIER_HOST` | internal | 2 | `step_launch.cuh:140` | `unset` |  |
| `DSV4_SEEDTIER_LOCAL` | internal | 1 | `step_launch.cuh:143` |  |  |
| `DSV4_SEEDTIER_LOG` | internal | 1 | `step_launch.cuh:145` |  |  |
| `DSV4_SEEDTIER_MAX` | internal | 2 | `step_launch.cuh:142` | `unset` |  |
| `DSV4_SEEDTIER_MIN` | internal | 2 | `step_launch.cuh:141` | `unset` |  |
| `DSV4_SPARSE` | internal | 1 | `load_util.cuh:1183` |  |  |
| `DSV4_SPARSE_DIR` | internal | 1 | `load_util.cuh:1197` |  |  |
| `DSV4_SPARSE_GIB` | internal | 1 | `load_util.cuh:1213` |  |  |
| `DSV4_SPARSE_T0` | internal | 2 | `load_util.cuh:1193` |  |  |
| `DSV4_SPECLOG` | internal | 1 | `main.cpp:609` | `unset` |  |
| `DSV4_SPIN_US` | internal | 2 | `step_launch.cuh:123` | `0` | R20 diagnostic: delay per layer (verify passes) |
| `DSV4_STATS` | user | 2 | `capi.cpp:71` |  | [dsv4-rel6-sched] DSV4_STATS=1 (benches): decode pass statistics summed over dsv4_step calls (as dsv4_run's... |
| `DSV4_SWAPCHK` | internal | 1 | `tier_slots.cuh:44` | `unset` | R14 swap verifier (DSV4_SWAPCHK=1): FP4 bytes of (l, e) as stored in the checkpoint vs a host buffer |
| `DSV4_TEST_DEVS` | test | 1 | `load.cuh:15` |  | test: the device of each rank, repeats allowed |
| `DSV4_TEST_LZFAIL` | test | 2 | `kv.cuh:298` | `0` | [kb-dsv4-ctxgrow] test hook: DSV4_TEST_LZFAIL=N, every growth past N positions fails as if the VRAM were taken |
| `DSV4_TEST_LZMAPFAIL` | test | 2 | `kv.cuh:274` | `0` |  |
| `DSV4_TEST_LZMAPFAIL_ALL` | test | 2 | `kv.cuh:275` |  |  |
| `DSV4_TEST_NOGRAPHGATE` | test | 1 | `step_launch.cuh:370` | `unset` | (test: hangs after a while, to see the message) |
| `DSV4_TEST_POOLFAIL` | test | 6 | `load_gguf_hooks.h:188` | `0` |  |
| `DSV4_TEST_POOL_SLOTS` | test | 3 | `load.cuh:16` | `unset` |  |
| `DSV4_TEST_VRAM_LEAVE_MB` | test | 1 | `load_host.cuh:870` |  | test: after the load, leave only MB free on @card |
| `DSV4_TEST_XCHECK` | test | 1 | `load.cuh:397` |  | test: the start-up test of 4 cards on three real ones |
| `DSV4_THP` | internal | 2 | `load_util.cuh:245` |  |  |
| `DSV4_TIERRESET` | internal | 2 | `main.cpp:479` | `unset` |  |
| `DSV4_VRAM_FLOOR_MB` | user | 1 | `kv.cuh:203` |  | free VRAM per card the guard keeps (MB, 128; 0 = off) |
| `DSV4_VRAM_STEAL_MB` | internal | 1 | `load_util.cuh:1101` |  |  |
| `DSV4_X1A` | user | 2 | `attention.cuh:425` |  | [dsv4-200-chainA] X1a (default on since [d14-defaults], DSV4_X1A=0 = off): in a decode / verify pass the ow... |
| `DSV4_XLOG` | internal | 2 | `step_launch.cuh:382` |  | DSV4_XLOG=1 (debug): an event behind every exchange launch of an eager pass, so a pass that waits for more... |
| `DSV4_XQH_EW` | internal | 1 | `tier_plan.cuh:118` | `unset` |  |
| `DSV4_XQH_PULL` | internal | 1 | `tier_plan.cuh:119` | `unset` | the helpers pull the packed rows after c.ev (any n) |
| `DSV4_XQH_PUSH_MIN` | internal | 2 | `moe_prefill.cuh:39` | `4096` | pushed early from the owner (beside the shared expert) for chunks of >= DSV4_XQH_PUSH_MIN rows (default 409... |
| `DSV4_XRING` | user | 1 | `load.cuh:395` |  | 4 cards with peer access: the decode rings in card (vram, default) or host memory |

236 switches (29 user-facing, 207 internal or test), 355 reads.
