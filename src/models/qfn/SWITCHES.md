# Switches of qfn (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `FLASH_ARCHIVE_CHECK` | user | 1 | `capi_state.inc:292` | `0` | [q4-archive-nan] FLASH_ARCHIVE_CHECK=1 (debug, off by default): every archive blob gets a checksum when its... |
| `FLASH_ARCHIVE_COMPACT` | user | 1 | `capi_kv.inc:872` | `1` |  |
| `FLASH_ARCHIVE_COMPACT_MB` | user | 1 | `capi_kv.inc:873` | `2048` |  |
| `FLASH_ARCHIVE_EARLY` | user | 1 | `capi_state.inc:13` | `kv_ram_mode` | [win-arch-early] WDDM + FLASH_KV=ram: the archive's slabs are pinned synchronously BEFORE the model load (F... |
| `FLASH_ARCHIVE_FAULT_TEST` | test | 1 | `capi_prefill.inc:1091` | `0` | its forward were non-finite (the fault path and the source drop without a real NaN) |
| `FLASH_ARCHIVE_GUARD_BOUND` | user | 1 | `capi_kv.inc:936` | `1` | FLASH_ARCHIVE_GUARD_BOUND=0: no limit (evict until MemAvailable moved); with FLASH_ARCHIVE_COMPACT=0 too th... |
| `FLASH_ARCHIVE_HEADROOM_GB` | user | 1 | `capi_load.inc:1594` |  | the whole budget pinned ahead from the start (issue #25 data: pinned right after the load, before the traff... |
| `FLASH_ARCHIVE_MIN_TOKENS` | user | 1 | `capi_load.inc:1587` | `0` |  |
| `FLASH_ARCHIVE_PINNED` | internal | 2 | `capi_load.inc:962` | `1` |  |
| `FLASH_ARCHIVE_REG_DELAY_TEST_MS` | test | 1 | `capi_state.inc:88` | `0` | (test: FLASH_ARCHIVE_REG_DELAY_TEST_MS makes the first registration that long, the slow start-up case) |
| `FLASH_ARCHIVE_SLAB_MB` | user | 2 | `capi_load.inc:970` | `128` |  |
| `FLASH_ARCHIVE_THP` | user | 1 | `capi_state.inc:63` | `1` |  |
| `FLASH_ARHC` | internal | 3 | `prefill_batch.cuh:393` | `1` |  |
| `FLASH_AROV` | internal | 4 | `prefill_batch.cuh:392` | `1` |  |
| `FLASH_AROV_FAST` | internal | 1 | `prefill_batch.cuh:1061` | `2` | fast = the all-reduce is on the critical path (the last mixer chunk before the MoE half, the first MoE piec... |
| `FLASH_AROV_SPINC` | internal | 1 | `prefill_batch.cuh:1065` | `0` | debug: lag the comm stream (ns) |
| `FLASH_AROV_SPINM` | internal | 1 | `prefill_batch.cuh:1094` | `0` | debug: lag compute |
| `FLASH_ARU` | internal | 2 | `prefill_batch.cuh:417` | `ARU_MAX` |  |
| `FLASH_ATTN_CHUNK` | user | 5 | `capi_prefill.inc:940` | `0` | FLASH_PF_MULTI_MIN: a piece of fewer rows is prefilled on its own, now, not in the shared batch. Alone a pi... |
| `FLASH_ATTN_DEC` | user | 2 | `load_alloc.cuh:810` | `1` | GQA-tile decode attention (0: tc2 / old) |
| `FLASH_ATTN_DMIN` | user | 1 | `load.cuh:360` | `16` |  |
| `FLASH_ATTN_DSPLIT` | internal | 2 | `load_alloc.cuh:814` | `8` |  |
| `FLASH_ATTN_DSPLIT_PF` | internal | 2 | `step_layer.cuh:916` | `1` | prefill rows (a chunk with block selection): enough blocks from the rows, keys not split (no merge) |
| `FLASH_ATTN_PFS` | internal | 2 | `step_layer.cuh:921` | `2` |  |
| `FLASH_ATTN_PFSEL` | user | 1 | `step_layer.cuh:920` | `1` | prefill rows with block selection: 8 rows per block over the union of their blocks (prefill-r3, FLASH_ATTN_... |
| `FLASH_ATTN_ROWS` | internal | 1 | `step_layer.cuh:897` | `1` |  |
| `FLASH_ATTN_SPLIT` | internal | 1 | `load_alloc.cuh:808` | `4` | decode attention key splits (1: old kernel) |
| `FLASH_ATTN_TC` | user | 6 | `load_alloc.cuh:1210` | `2` |  |
| `FLASH_BATCH` | internal | 1 | `capi_load.inc:1584` | `1` |  |
| `FLASH_BATCH_K` | internal | 1 | `capi_step.inc:879` | `64` | drafts per sequence: as the single path, at most rmax rows in all ([scale-m64] brows_max) (FLASH_BATCH_K ca... |
| `FLASH_BATCH_K1_N` | internal | 2 | `capi_step.inc:891` | `4` | [q35-bk1] Qwen4-35B on 1 card: one draft per sequence from 4 decoding sequences (n=4 k=1 +3.2 %, n=8 +1.6 %... |
| `FLASH_BATCH_LK_MIN` | internal | 1 | `kv_seq.cu:384` | `blk_min_` |  |
| `FLASH_BATCH_LOOKUP` | internal | 1 | `kv_seq.cu:383` | `1` |  |
| `FLASH_BATCH_ROWS` | user | 1 | `capi_step.inc:753` | `MAXM` |  |
| `FLASH_BATCH_WIDE` | user | 1 | `capi_step.inc:883` | `kBatchWideDefault` | [scale-wide] more than rmax / 2 sequences (only with FLASH_BATCH_ROWS=32 on Qwen4: 32 slots, 64 rows by def... |
| `FLASH_BDUMP` | internal | 2 | `step_rows.cuh:709` |  |  |
| `FLASH_BGAP` | internal | 1 | `step_rows.cuh:1157` | `0` | (diagnostic) GPU idle between consecutive batched steps |
| `FLASH_BLK_HI` | user | 1 | `kv_seq.cu:391` | `12` | [q35-lookup] a match of >= FLASH_BLK_HI tokens gives the segment up to FLASH_BLK_LMAX lookup drafts (more r... |
| `FLASH_BLK_L0` | internal | 1 | `capi_step.inc:729` | `0` | FLASH_BLK_L0 > 0: the first long-lookup step of a run verifies L0 drafts, each fully accepted one doubles i... |
| `FLASH_BLK_LMAX` | internal | 1 | `kv_seq.cu:392` | `8` |  |
| `FLASH_BLK_Q` | internal | 1 | `capi_step.inc:740` | `4` | (1: any count) |
| `FLASH_BLOOKAHEAD` | user | 1 | `capi_step.inc:765` | `1` |  |
| `FLASH_BOX_REPORT` | user | 1 | `exchange_pp.cpp:1717` | `pptp` |  |
| `FLASH_CAL_RECHECK` | internal | 1 | `exchange_pp.cpp:1545` | `64` |  |
| `FLASH_CARD_CAL` | user | 2 | `capi_load.inc:750` | `1` |  |
| `FLASH_CE_PREWAIT` | user | 1 | `step_layer.cuh:1200` | `1` | Under the CE partial pipeline a pending chunk's copies run on xcs_ (and the slow-link emulation puts a kern... |
| `FLASH_CKPT` | user | 1 | `capi_load.inc:1549` | `e` | 0 (or below): no periodic checkpoints |
| `FLASH_CKPT_FP16` | user | 1 | `engine.h:233` | `0` | prompt checkpoints in fp16 without the drafter rows: more conversations in the archive (default: exact) |
| `FLASH_CKPT_KEEP` | user | 2 | `capi_load.inc:1568` | `e` |  |
| `FLASH_CKPT_MARK` | internal | 1 | `capi_load.inc:1570` | `e` |  |
| `FLASH_CKPT_MIN` | user | 1 | `capi_load.inc:1550` | `e` |  |
| `FLASH_CKPT_NEAR` | user | 1 | `capi_prefill.inc:602` | `0` | ([qfn-ck-near]) not one within ckpt_min rows past a resumed start L > 0: L is a checkpoint already (the liv... |
| `FLASH_CKPT_PE` | user | 1 | `capi_prefill.inc:612` | `1` | [qfn-ttft-pe] the prompt end itself: the state after all n rows is the slot's state when the prefill ends (... |
| `FLASH_CKPT_TAIL` | user | 1 | `capi_load.inc:1569` | `e` |  |
| `FLASH_CKPT_TAIL_SKIP` | internal | 1 | `capi_load.inc:1571` | `e` |  |
| `FLASH_CKPT_TAIL_SNAP` | user | 1 | `capi_load.inc:1572` | `0` |  |
| `FLASH_COLD` | internal | 2 | `capi_load.inc:933` |  |  |
| `FLASH_CON_BATCH` | user | 1 | `capi_step.inc:902` | `1` | [q4-grammar-batch] grammar-constrained slots step in the batched launch: their segment verifies the caller'... |
| `FLASH_CORPUS` | user | 3 | `load_alloc.cuh:993` |  |  |
| `FLASH_CORPUS_FILE` | internal | 1 | `main.cpp:1594` |  | lookup corpus: one answer (comma-separated ids) per line |
| `FLASH_CORPUS_MIN` | user | 2 | `step_rows.cuh:841` | `12` |  |
| `FLASH_CORPUS_SCAN` | user | 1 | `load_alloc.cuh:1008` | `1` |  |
| `FLASH_CP` | internal | 2 | `load_alloc.cuh:425` | `0` | [q4cp-tp-bug1] a context-parallel worker (views, full layers) whose TP rank could not lend it a band runs t... |
| `FLASH_CP_AUTO_CTX` | user | 1 | `capi_load.inc:40` | `786432` |  |
| `FLASH_CP_BAND_ROWS` | internal | 2 | `capi_pp_prefill.inc:129` | `4096` |  |
| `FLASH_CP_BLOCKS` | internal | 2 | `prefill_batch_cp.cuh:599` | `16` |  |
| `FLASH_CP_CKPT` | user | 1 | `capi_pp_prefill.inc:222` | `1` | [q35-d3-ckpt] checkpoints inside a D3 prefill: each C worker keeps a device copy of its recurrent state (ta... |
| `FLASH_CP_CK_CHECK` | internal | 1 | `capi_pp_prefill.inc:333` | `0` |  |
| `FLASH_CP_DYN` | internal | 1 | `memory_lend.cuh:84` | `1` | [q4cp-tp] a context-parallel worker (full layers, views): the band's chunks highest first, interleaved over... |
| `FLASH_CP_DYN_LOG` | internal | 1 | `memory_lend.cuh:209` | `0` |  |
| `FLASH_CP_EVEN` | internal | 1 | `exchange_pp.cpp:1968` | `1` | FLASH_CP_EVEN=1: an even number of equal batches (multiples of 64 rows), so both cards get the same rows |
| `FLASH_CP_FIT` | user | 2 | `capi_load.inc:1206` | `1` | [q4-d3off-kvgrow] (one rank per card: the gate is a barrier of the load threads; a failed hold decides it a... |
| `FLASH_CP_HOLD_GB` | internal | 2 | `capi_pp_prefill.inc:127` | `4.5` | [q4-i59] what each card's D3 C worker needs beside its TP rank, the one set of numbers every D3 memory deci... |
| `FLASH_CP_HOST` | user | 2 | `capi_load.inc:26` | `cp_host_def` |  |
| `FLASH_CP_HOST_EXCL` | user | 1 | `capi_pp_prefill.inc:25` | `1` |  |
| `FLASH_CP_LEND` | internal | 1 | `main.cpp:524` | `1` | [q4cp-tp] FLASH_CP_LEND=1 (default): the C worker's K / V, batch rows, staging ring (and resident copies wi... |
| `FLASH_CP_LEND_TAILS` | user | 1 | `load_alloc.cuh:521` | `1` |  |
| `FLASH_CP_MAX_CTX` | user | 1 | `load.cuh:1153` | `262144` |  |
| `FLASH_CP_MIN_TOKENS` | user | 1 | `capi_pp_prefill.inc:229` | `6144` | (review M5; [q35-pf2c2-xo] 1.7.2 server, empty: TP2 / D3 5.6K 423-436 / 456, 6.1K 433-516 / 459, 6.7K 471-5... |
| `FLASH_CP_MIN_TOKENS_BUSY` | user | 1 | `capi_pp_prefill.inc:237` | `2` |  |
| `FLASH_CP_PACE` | internal | 1 | `capi_pp_prefill.inc:57` | `0` |  |
| `FLASH_CP_POOL_BORROW_MB` | user | 1 | `load_alloc.cuh:307` | `1024.0` |  |
| `FLASH_CP_PRIO` | user | 1 | `capi_load.inc:1186` | `1` | (default on: user 12-04, the ~5 % TTFT cost accepted) |
| `FLASH_CP_SMRES` | user | 3 | `engine.h:73` | `0` | [win] WDDM: a C worker in a green-context partition next to the TP ranks' decode (collectives spinning on h... |
| `FLASH_CP_SMRES_FORCE` | internal | 1 | `exchange_pp.cpp:2091` | `0` |  |
| `FLASH_CP_SMRES_LOG` | internal | 1 | `exchange_pp.cpp:2052` | `0` | FLASH_CP_SMRES_LOG=1 (debug): the card's free memory before / after this worker's batches (partition module... |
| `FLASH_CP_SMRES_MS` | internal | 1 | `exchange_pp.cpp:2092` | `100` |  |
| `FLASH_CP_SPLIT` | internal | 1 | `main.cpp:1283` | `0` | test (FLASH_CP=2): FLASH_CP_SPLIT=i: [0, i) first, handed to TP, gathered back into reset C workers (the se... |
| `FLASH_CP_STALL_MS` | internal | 1 | `exchange_pp.cpp:2133` | `0` | workers' per-layer push flags (host memory) and every registered stream's state (C workers and TP ranks) |
| `FLASH_CP_VRES_OWN` | internal | 1 | `memory_lend.cuh:424` | `1` | (pf2c only the env part static) |
| `FLASH_CP_YIELD_BATCHES` | user | 1 | `capi_pp_prefill.inc:73` | `1` |  |
| `FLASH_CST_PRIO` | internal | 1 | `load_alloc.cuh:679` | `1` | compute kernels they overlap (default priority: an all-reduce waited for MoE / GEMM blocks to retire) |
| `FLASH_CSUM` | internal | 1 | `main.cpp:964` |  |  |
| `FLASH_CTX_FIT` | user | 1 | `capi_load.inc:981` | `1` | the context the cards hold (TP, KV in VRAM): the fixed part per card (dense weights, recurrent state of the... |
| `FLASH_CUT_AFTER` | user | 1 | `capi_control.inc:346` | `1` |  |
| `FLASH_CUT_LOG` | internal | 1 | `capi_control.inc:370` | `0` | (checks: which cuts undid rows) |
| `FLASH_D3_AHEAD` | user | 1 | `capi_pp_prefill.inc:40` | `1` |  |
| `FLASH_D3_OFF_RESTART_GB` | user | 1 | `capi_load.inc:1713` | `1.0` | [q4-d3off-kvgrow] what the expert cache could not take (every expert resident, 2 x 24 GB: all of it, ~4.5 G... |
| `FLASH_DBGHASH` | internal | 5 | `load.cuh:1304` | `0` |  |
| `FLASH_DBGHASH_OUT` | internal | 1 | `main.cpp:1443` |  | cross-process comparison |
| `FLASH_DBG_GU2X` | internal | 3 | `load.cuh:1305` | `0` |  |
| `FLASH_DBG_XQCHK` | internal | 3 | `load.cuh:1305` | `0` |  |
| `FLASH_DEC_INV` | user | 1 | `step_layer.cuh:670` | `1` | decode / verify rows (not prefill): m > 8 rows (lookup drafts) take the m <= 8 kernels (k_qsa_dec, fp32 par... |
| `FLASH_DEC_NOPF` | user | 5 | `load_weights.cuh:1102` |  |  |
| `FLASH_DET` | internal | 1 | `main.cpp:1155` |  | determinism: the prompt twice, residuals of every layer compared (rank 0) |
| `FLASH_DETERMINISTIC` | user | 3 | `load_alloc.cuh:943` | `0` | fixed-order / exact float sums |
| `FLASH_DFLASH` | user | 9 | `capi_load.inc:350` | `dfl_default` | ([q4-small-drafter] issue #121: on a 16 GB-class card the line names where FLASH_DFLASH=1 pays) |
| `FLASH_DFLASH_ADAPT` | user | 1 | `drafter_dfl.cuh:1040` | `1` |  |
| `FLASH_DFLASH_ATTN_MMA` | internal | 1 | `drafter_dfl.cuh:1136` | `1` |  |
| `FLASH_DFLASH_B` | user | 1 | `drafter_dfl.cuh:1041` | `a.on` |  |
| `FLASH_DFLASH_BENCH` | internal | 2 | `main.cpp:1550` | `0` | [q35-dflash-build] the first step verifies the prefill's MTP drafts (as the server; a conversation starts w... |
| `FLASH_DFLASH_CAL` | user | 2 | `drafter_dfl.cuh:1070` |  |  |
| `FLASH_DFLASH_CALDUMP` | user | 2 | `drafter_dfl.cuh:1174` |  |  |
| `FLASH_DFLASH_COSTS` | user | 1 | `drafter_dfl.cuh:1050` |  |  |
| `FLASH_DFLASH_D3TAP` | internal | 1 | `drafter_dfl.cuh:956` | `1` | [q35-dfl-ctx] 2 cards (D3 possible): the D3 tap buffer (optional: none, D3 prompts start with an empty ring... |
| `FLASH_DFLASH_DUMP` | internal | 1 | `drafter_dfl.cuh:1217` |  |  |
| `FLASH_DFLASH_DWELL` | internal | 2 | `drafter_dfl.cuh:1330` | `12` | (own names; the old picker's FLASH_DFLASH_LO / _EXPLORE / _EXPLORE_MAX keep their meaning with ADAPT=0) |
| `FLASH_DFLASH_DWELL0` | internal | 2 | `drafter_dfl.cuh:1330` | `6` | (own names; the old picker's FLASH_DFLASH_LO / _EXPLORE / _EXPLORE_MAX keep their meaning with ADAPT=0) |
| `FLASH_DFLASH_DWELLM` | internal | 2 | `drafter_dfl.cuh:1331` | `8` |  |
| `FLASH_DFLASH_EMA` | internal | 2 | `drafter_dfl.cuh:1327` | `0.1` |  |
| `FLASH_DFLASH_EMA_D` | internal | 2 | `drafter_dfl.cuh:1327` | `0.04` |  |
| `FLASH_DFLASH_EXPLORE` | internal | 1 | `drafter_dfl.cuh:1457` | `96` |  |
| `FLASH_DFLASH_EXPLORE_MAX` | internal | 1 | `drafter_dfl.cuh:1458` | `1536` |  |
| `FLASH_DFLASH_FIRSTBLOCK` | internal | 1 | `main.cpp:1550` | `0` | [q35-dflash-build] the first step verifies the prefill's MTP drafts (as the server; a conversation starts w... |
| `FLASH_DFLASH_FIRSTTRY` | internal | 1 | `drafter_dfl.cuh:1456` | `24` |  |
| `FLASH_DFLASH_HEAD` | internal | 1 | `drafter_dfl.cuh:941` | `0` |  |
| `FLASH_DFLASH_HEAD4` | internal | 1 | `drafter_dfl.cuh:931` | `0` |  |
| `FLASH_DFLASH_HI` | internal | 1 | `drafter_dfl.cuh:1409` | `1.03` |  |
| `FLASH_DFLASH_KFIX` | user | 1 | `drafter_dfl.cuh:1043` | `-1` | test: every step verifies this many (cost table measurements) |
| `FLASH_DFLASH_LO` | internal | 1 | `drafter_dfl.cuh:1409` | `0.97` |  |
| `FLASH_DFLASH_LOG` | internal | 2 | `drafter_dfl.cuh:1360` | `0` |  |
| `FLASH_DFLASH_MODE` | internal | 1 | `drafter_dfl.cuh:1313` | `-1` | test: 1 always DFlash2, 0 always MTP |
| `FLASH_DFLASH_MODEL` | user | 2 | `load_weights.cuh:560` |  |  |
| `FLASH_DFLASH_MTPCOST` | user | 1 | `drafter_dfl.cuh:1049` | `p_.ngpu` |  |
| `FLASH_DFLASH_MTPKV` | internal | 1 | `drafter_dfl.cuh:1290` | `1` |  |
| `FLASH_DFLASH_MTP_PRIOR` | user | 1 | `drafter_dfl.cuh:1328` | `2.0` |  |
| `FLASH_DFLASH_PTAP` | internal | 1 | `drafter_dfl.cuh:948` | `WIN` |  |
| `FLASH_DFLASH_REF` | internal | 2 | `main.cpp:1569` |  | [q35-dflash-build] debug: fixed-text acceptance (ids file: prompt + answer) |
| `FLASH_DFLASH_REXPLORE` | user | 1 | `drafter_dfl.cuh:1331` | `48` |  |
| `FLASH_DFLASH_REXPLORE_MAX` | user | 1 | `drafter_dfl.cuh:1332` | `384` |  |
| `FLASH_DFLASH_RLO` | user | 1 | `drafter_dfl.cuh:1328` | `0.9` |  |
| `FLASH_DFLASH_STORE` | user | 4 | `capi_load.inc:487` | `1` |  |
| `FLASH_DFLASH_TEST_D3OOM` | test | 1 | `drafter_dfl.cuh:956` | `-1` | [q35-dfl-ctx] 2 cards (D3 possible): the D3 tap buffer (optional: none, D3 prompts start with an empty ring... |
| `FLASH_DFLASH_TEST_OOM` | test | 1 | `drafter_dfl.cuh:996` | `-1` | test only |
| `FLASH_DFLASH_W4` | internal | 1 | `drafter_dfl.cuh:822` | `1` |  |
| `FLASH_DISK_CACHE` | user | 2 | `capi_kv_disk.inc:455` |  |  |
| `FLASH_DISK_CACHE_GB` | user | 1 | `capi_kv_disk.inc:467` | `200.0` |  |
| `FLASH_DISK_CHECK` | user | 1 | `tier_disk.cuh:825` | `1` |  |
| `FLASH_DISK_DIR` | user | 1 | `tier_disk.cuh:600` |  |  |
| `FLASH_DISK_EAGER` | user | 1 | `capi_kv_disk.inc:471` | `0` |  |
| `FLASH_DISK_HINT_K` | user | 1 | `tier_disk.cuh:1520` | `12` |  |
| `FLASH_DISK_HINT_RESERVE` | user | 1 | `tier_disk.cuh:1521` | `48` |  |
| `FLASH_DISK_HINT_THREADS` | user | 1 | `tier_disk.cuh:1590` | `d` | ([q4-two-small-r3fix] a TP rank's readers each read with a helper thread: half as many, the same reads in f... |
| `FLASH_DISK_LOAD_S` | user | 1 | `capi_kv_disk.inc:473` | `dk_load_ms` |  |
| `FLASH_DISK_MIN_S` | user | 1 | `capi_kv_disk.inc:470` | `dk_min_ms` |  |
| `FLASH_DISK_MIN_TOKENS` | user | 1 | `capi_kv_disk.inc:469` | `dk_min` |  |
| `FLASH_DISK_PFB` | user | 4 | `load_alloc.cuh:440` | `8192` |  |
| `FLASH_DISK_PF_AHEAD` | user | 1 | `tier_disk.cuh:1519` | `1` |  |
| `FLASH_DISK_PF_AHEAD_ROWS` | user | 1 | `tier_disk.cuh:1522` | `256` |  |
| `FLASH_DISK_PF_PRED_K` | user | 1 | `tier_disk.cuh:1558` | `8` |  |
| `FLASH_DISK_PF_PRED_MIN` | user | 1 | `tier_disk.cuh:1563` | `1` |  |
| `FLASH_DISK_PREFETCH` | user | 1 | `tier_disk.cuh:1518` | `0` | ([disk-tier-r4-hint] off: most hint reads were wasted) |
| `FLASH_DISK_RAM_GB` | user | 6 | `capi_load.inc:600` | `0.0` |  |
| `FLASH_DISK_RESERVE_GB` | user | 1 | `capi_kv_disk.inc:468` | `1.0` |  |
| `FLASH_DISK_SPIN_MS` | user | 1 | `tier_disk.cuh:2359` | `50` |  |
| `FLASH_DISK_STAGE` | user | 2 | `memory_lend.cuh:584` | `0` | [disk-tier-r5] FLASH_DISK_STAGE=1 (opt-in): the disk tier keeps the staging ring, its own part cut to FLASH... |
| `FLASH_DISK_STAGE0_MB` | user | 1 | `memory_lend.cuh:590` | `64` |  |
| `FLASH_DISK_STAGE_CB` | user | 1 | `tier_disk.cuh:1542` | `16` |  |
| `FLASH_DISK_STAGE_FREE` | user | 1 | `tier_disk.cuh:2036` | `3` |  |
| `FLASH_DISK_STAGE_POLL_US` | user | 1 | `tier_disk.cuh:1566` | `200` |  |
| `FLASH_DISK_THREADS` | user | 1 | `tier_disk.cuh:823` | `8` |  |
| `FLASH_DISK_TIER` | user | 4 | `tier_disk.cuh:750` | `-1` |  |
| `FLASH_DISK_VERIFY` | user | 2 | `tier_disk.cuh:824` | `0` |  |
| `FLASH_DISK_XSTAGE` | user | 1 | `engine.h:214` | `1` | [disk-tier-r5b] FLASH_DISK_XSTAGE (default 1): disk-mode prefill stages exactly the touched host-backed gro... |
| `FLASH_DISK_XSTAGE_CB` | user | 1 | `tier_disk.cuh:1575` | `2` |  |
| `FLASH_DISK_XSTAGE_MIN` | user | 1 | `tier_disk.cuh:1572` | `1024` |  |
| `FLASH_DNAB_KS` | user | 1 | `step_rows.cuh:583` | `4` | [qfn-bdec-abks] the a / b GEMV (2 tiles = 2 blocks) with its K over FLASH_DNAB_KS blocks per tile, partials... |
| `FLASH_DNAB_PAR` | internal | 1 | `step_layer.cuh:370` | `1` |  |
| `FLASH_DNCONVF` | user | 2 | `step_layer.cuh:381` | `1` |  |
| `FLASH_DNF` | user | 3 | `step_layer.cuh:218` | `1` |  |
| `FLASH_DNO8` | user | 3 | `step_layer.cuh:219` | `0` |  |
| `FLASH_DNO8W` | user | 2 | `step_layer.cuh:304` | `1` | warp per (row, head); 0: block per |
| `FLASH_DN_CHUNK` | internal | 2 | `step_layer.cuh:217` | `64` |  |
| `FLASH_DN_FUSE` | user | 2 | `step_layer.cuh:405` | `1` | [q35-dnfuse] k_dn_out inside k_dn_rec_d (bit-identical); 0: two kernels |
| `FLASH_DN_QK` | internal | 1 | `step_rows.cuh:580` | `9` | precomputed q / k norms from m rows (0: off) |
| `FLASH_DRAFT_BAL` | user | 2 | `load_weights.cuh:522` | `1` |  |
| `FLASH_DRAFT_V` | internal | 1 | `main.cpp:433` | `65536` |  |
| `FLASH_DUMP` | internal | 2 | `main.cpp:1224` |  | residual after every layer of the first prompt chunk (rank 0) |
| `FLASH_DYN_KVRAM` | user | 3 | `capi_kv.inc:537` | `1` | [dyn-slots-r2] KV in RAM: the rows live in the host pool, so an idle conversation costs the expert cache on... |
| `FLASH_DYN_PREARCHIVE` | user | 1 | `capi_kv_preempt.inc:248` | `1` |  |
| `FLASH_DYN_PREARCHIVE_MB` | user | 1 | `capi_kv_preempt.inc:251` | `32` |  |
| `FLASH_DYN_PREARCHIVE_MS` | user | 1 | `capi_kv_preempt.inc:250` | `30.0` |  |
| `FLASH_DYN_SLOTS` | user | 5 | `capi_control.inc:842` | `1` |  |
| `FLASH_DYN_WARM_S` | user | 2 | `capi_kv_preempt.inc:268` | `env_double` |  |
| `FLASH_DYN_WARM_TOKENS` | user | 2 | `capi_kv_preempt.inc:269` | `4096` |  |
| `FLASH_DYN_WRITE_MB` | user | 2 | `capi_kv_preempt.inc:231` | `256` |  |
| `FLASH_EC` | internal | 2 | `load_weights.cuh:137` | `1` | dynamic expert budget (default with the expert cache): device-resident groups = what fits after everything... |
| `FLASH_EC_ADAPT` | user | 3 | `tier_cache.cuh:418` | `1` |  |
| `FLASH_EC_BUDGET` | internal | 1 | `load_weights.cuh:137` | `1` | dynamic expert budget (default with the expert cache): device-resident groups = what fits after everything... |
| `FLASH_EC_COPIES` | user | 7 | `capi_load.inc:356` | `64` |  |
| `FLASH_EC_COPIES_B` | user | 3 | `tier_cache.cuh:404` | `env_set` |  |
| `FLASH_EC_DECAY` | user | 5 | `capi_load.inc:356` | `0.99` |  |
| `FLASH_EC_DELAY` | internal | 1 | `tier_cache.cuh:1426` | `0u` | FLASH_EC_DELAY=ns: stress test, the copies land late (slot reclaim / pointer switch vs in-flight copies) |
| `FLASH_EC_HYST` | internal | 1 | `tier_cache.cuh:402` | `ec_hyst_` |  |
| `FLASH_EC_LATE` | user | 1 | `step_rows.cuh:938` | `1` | [qfn-bdec5-admit] FLASH_EC_LATE (default 1; 0: in ec_tick): the expert-cache admissions (candidate scan, vi... |
| `FLASH_EC_LOWFIRST` | internal | 1 | `tier_cache.cuh:1293` | `0` | FLASH_EC_LOWFIRST=1: stress test, free slots lowest offset first (the next ones a growing context reclaims) |
| `FLASH_EC_MARGIN` | internal | 4 | `load.cuh:1120` | `256` | rows |
| `FLASH_EC_MARGIN_MB` | user | 1 | `memory.cuh:343` |  |  |
| `FLASH_EC_PF` | user | 2 | `tier_cache.cuh:1024` | `1` |  |
| `FLASH_EC_PF_MIN_ROWS` | user | 2 | `step_layer.cuh:1484` | `9` |  |
| `FLASH_EC_PF_N` | user | 1 | `step_layer.cuh:1458` | `epf_n_` |  |
| `FLASH_EC_PF_STATS` | user | 1 | `step_layer.cuh:1473` | `0` |  |
| `FLASH_EC_PRIOR` | internal | 4 | `capi_load.inc:949` |  |  |
| `FLASH_EC_RECLAIM_ABOVE_MIN` | user | 1 | `capi_kv.inc:586` | `0` |  |
| `FLASH_EC_RECLAIM_ABOVE_S` | user | 1 | `capi_kv.inc:585` | `0.5` | 0.5 s: best turn time of 0 / 0.5 / min size |
| `FLASH_EC_RECLAIM_FAST_S` | user | 1 | `capi_kv.inc:533` | `2.0` |  |
| `FLASH_EC_RECLAIM_S` | user | 2 | `capi_kv.inc:532` |  |  |
| `FLASH_EC_RECLAIM_SS` | user | 1 | `capi_kv.inc:565` | `1` | [i86-vision-decode] the cache is short (cold groups read from host memory even with every state block lent)... |
| `FLASH_EC_RECLAIM_SS_S` | user | 3 | `capi_kv.inc:566` | `10.0` |  |
| `FLASH_EC_REFILL` | user | 1 | `tier_cache.cuh:586` | `1` | (=0: off, 2.4.0 behaviour) |
| `FLASH_EC_REFILL_GAP_MB` | user | 1 | `tier_cache.cuh:1270` | `256` |  |
| `FLASH_EC_REFILL_MB` | user | 1 | `tier_cache.cuh:1269` | `64` |  |
| `FLASH_EC_REFILL_QUIET_MS` | user | 1 | `tier_cache.cuh:1266` | `100.0` | [q4-ondemand] bulk refill outside decode launches: a prefill / forward tick (FLASH_EC_REFILL_MB per tick, i... |
| `FLASH_EC_RESEED` | internal | 1 | `tier_cache.cuh:1168` | `1` |  |
| `FLASH_EC_RESERVE` | internal | 2 | `load.cuh:1121` | `0` |  |
| `FLASH_EC_SCAN_FULL` | user | 1 | `tier_cache.cuh:1298` | `0` | [qfn-hostgap] one pass that keeps only what the loop below can use: at most `need` free slots (the lowest i... |
| `FLASH_EC_SEED` | internal | 1 | `tier_cache.cuh:547` | `1` |  |
| `FLASH_EC_STEPS` | internal | 2 | `main.cpp:1744` |  | per decode step: misses (all cards) and host-timed step ms |
| `FLASH_EC_VERIFY` | internal | 5 | `capi_control.inc:1076` | `0` | FLASH_EC_VERIFY (debug): the expert-cache slots right after the calibration (ec_freeze the frozen steps mus... |
| `FLASH_END_CUT` | internal | 1 | `capi_load.inc:1551` | `e` |  |
| `FLASH_FORCE_BATCH` | user | 1 | `capi_control.inc:277` | `1` |  |
| `FLASH_GRAPH` | user | 7 | `step.cuh:895` | `1` |  |
| `FLASH_GRAPH_LOG` | internal | 1 | `kv_seq.cu:729` | `0` |  |
| `FLASH_GRAPH_LRU_FRAC` | user | 1 | `kv_seq.cu:824` | `0.5` |  |
| `FLASH_GRAPH_MB` | user | 1 | `memory.cuh:368` | `graph_oom` | the cached CUDA graphs' working set (memory_graph.h): its own room, kept by the graph budget (graph_fit). U... |
| `FLASH_GRAPH_PRIO` | user | 1 | `kv_seq.cu:785` | `0` | FLASH_GRAPH_PRIO ([fp-gprio]): cudaGraphInstantiateFlagUseNodePriority, i.e. replays keep the stream priori... |
| `FLASH_GRAPH_PRIO_MIN` | user | 1 | `kv_seq.cu:786` | `4096` |  |
| `FLASH_GREEN_SPLIT` | internal | 1 | `load.cuh:612` | `1` |  |
| `FLASH_GSUM` | internal | 2 | `main.cpp:958` | `0` |  |
| `FLASH_GSUM_OUT` | internal | 2 | `tier_cache.cuh:1853` |  |  |
| `FLASH_GUARD` | user | 2 | `load_alloc.cuh:1033` | `1` |  |
| `FLASH_GUARD_MAX` | user | 1 | `capi_kv.inc:419` | `4` |  |
| `FLASH_GUARD_TEST` | test | 1 | `step_spec.cuh:446` | `0` | test: as if it fired |
| `FLASH_GUARD_TEST_AT` | test | 1 | `step_spec.cuh:450` |  |  |
| `FLASH_HC16` | internal | 1 | `load_weights.cuh:207` | `0` | bit 0: down bf16, bit 1: up bf16 |
| `FLASH_HCDX` | internal | 1 | `step_layer.cuh:148` | `9` | staged-x HC down from m rows (0: off) |
| `FLASH_HCD_KS` | user | 3 | `prefill_batch.cuh:1267` | `2` |  |
| `FLASH_HCF` | internal | 1 | `load_weights.cuh:157` | `1` |  |
| `FLASH_HCL2` | internal | 1 | `load_alloc.cuh:700` | `2` |  |
| `FLASH_HCL2B` | user | 1 | `step_layer.cuh:189` | `1` | [qfn-bdec5-hcl2b] FLASH_HCL2B (default 1; 0 off): batched steps of >= 9 rows prefetch too (trunk_b sets nex... |
| `FLASH_HCPF` | internal | 3 | `prefill_batch.cuh:1266` | `2` |  |
| `FLASH_HCU1` | internal | 1 | `prefill_batch.cuh:1298` | `22` | [q4pf-hcu1] FLASH_HCU1 = NT x 10 + MINB (default 22: 16-row stages, 2 blocks per SM, 2 row splits; 0: k_hcu... |
| `FLASH_HCU3` | user | 2 | `prefill_batch.cuh:1303` | `1` | [q4pf2-hcu3] k_hcu_pf3 (ldmatrix B, swizzled residual staging, staged 16-byte x / xh stores; bit-identical... |
| `FLASH_HCU3_TP` | user | 1 | `step_layer.cuh:89` | `1` |  |
| `FLASH_HEAD4R` | user | 4 | `capi_load.inc:482` | `16` | [q35-rev-m4] the two-stage head's pinned bf16 rows (one copy of the vocabulary rows per engine, ~1 GB) |
| `FLASH_HEAD4R_SAMPLE` | user | 2 | `step.cuh:302` | `1` |  |
| `FLASH_HEAD4R_TOPK` | user | 1 | `step.cuh:306` | `20` |  |
| `FLASH_HEAD_INT8` | user | 1 | `load_weights.cuh:518` | `0` |  |
| `FLASH_HOSTSPEC` | internal | 1 | `main.cpp:1585` |  | device-side speculative steps (one graph per step) |
| `FLASH_HOSTT` | internal | 1 | `tier_cache.cuh:967` | `0` |  |
| `FLASH_IDLE_CAP` | internal | 1 | `kv_seq.cu:941` | `4` |  |
| `FLASH_IDLE_L0` | internal | 1 | `kv_seq.cu:940` | `0` |  |
| `FLASH_IDLE_N` | internal | 1 | `kv_seq.cu:940` | `12` |  |
| `FLASH_IDLE_OUT` | internal | 2 | `kv_seq.cu:966` |  |  |
| `FLASH_IDX_LIVE` | internal | 2 | `step_layer.cuh:524` | `1` |  |
| `FLASH_IDX_LT` | internal | 1 | `step_layer.cuh:449` | `512` |  |
| `FLASH_IDX_PAR` | internal | 1 | `step_layer.cuh:605` | `1` | decode: the indexer projection + key prep on a graph side branch (only the block selection and later steps... |
| `FLASH_IDX_SB` | internal | 1 | `step_layer.cuh:846` | `16` | P2P: several blocks per peer, 16-byte stores (FLASH_IDX_SB blocks per peer, 0 = one block, perf F.2) |
| `FLASH_IDX_SEG` | user | 1 | `load_alloc.cuh:1141` | `1` | [q35-idxseg] FLASH_IDX_SEG (default 1; 0: one k_idx_local block per decode row): decode rows' top-512 in se... |
| `FLASH_IDX_SEG1` | internal | 1 | `step_layer.cuh:824` | `1` | one launch (last block merges); 0: two kernels |
| `FLASH_IDX_SEG_GM` | user | 1 | `load_alloc.cuh:1154` | `1` |  |
| `FLASH_IDX_SEL1` | internal | 2 | `step_layer.cuh:783` | `1` |  |
| `FLASH_IDX_SEL1S` | user | 1 | `step_layer.cuh:793` | `1` | [pfs-sel1s] one pass over the scores (top 16 key bits in shared memory, rows of <= 49,152 blocks = ~196K po... |
| `FLASH_IDX_SELSEG` | internal | 2 | `step_layer.cuh:862` | `1` | [q35-idxsel] 0: k_idx_select |
| `FLASH_IDX_SELSEG256` | internal | 1 | `step_layer.cuh:869` | `0` | [q4-idx-tc-dec] a grid past the 512-thread residency (8 rows x 32 segments at a 262,144 context = 256 > 246... |
| `FLASH_IDX_SELSEG_TP` | user | 1 | `step_layer.cuh:516` | `1` |  |
| `FLASH_IDX_TC` | user | 1 | `step_layer.cuh:766` | `1` | [fp-idxtc] tensor-core scores (bf16 MMA, q hi + lo) for every prefill row, whatever its chunk size, so a po... |
| `FLASH_IDX_TC_DEC` | internal | 2 | `load_alloc.cuh:827` | `0` | [q4-idx-tc-dec] (as step_layer.cuh idx_tc_dec) decode tensor-core |
| `FLASH_IDX_TILE` | internal | 1 | `step_layer.cuh:759` | `1` |  |
| `FLASH_IDX_TILE_DEC` | user | 1 | `step_layer.cuh:501` | `1` |  |
| `FLASH_JOBCHK` | internal | 3 | `main.cpp:1741` | `0` |  |
| `FLASH_JOBSTAT` | internal | 2 | `step_rows.cuh:1202` | `0` |  |
| `FLASH_JOBS_NB` | user | 1 | `step_layer.cuh:1765` | `16` | [qfn-bdec4-jobs] grouped rows: the job list built on FLASH_JOBS_NB blocks (each its slice of the experts; t... |
| `FLASH_K0_SINGLE` | user | 1 | `capi_step.inc:1000` | `0` | [k0-batch-bug] no drafts (--mtp-k 0): the single path is host-driven (forward), so nothing kept the slots'... |
| `FLASH_KCHK` | internal | 1 | `load.cuh:510` | `0` |  |
| `FLASH_KS_MIN_ROWS` | internal | 2 | `step_layer.cuh:1752` | `17` | (16-row steps: measured level / slower, n=4 16.70 -> 16.81 ms) |
| `FLASH_KV` | user | 1 | `load_weights.cuh:1076` |  |  |
| `FLASH_KV4_EMU` | internal | 2 | `load.cuh:1283` | `0` | quality gate only ([qfn-kv4-gate]; builds with -DQE_KV4_EMU=1) |
| `FLASH_KV_ARCHIVE_GB` | user | 3 | `capi_load.inc:535` | `48.0` |  |
| `FLASH_KV_AUTO` | internal | 1 | `load_alloc.cuh:290` | `1` |  |
| `FLASH_KV_AUTO_1CARD` | user | 1 | `load_alloc.cuh:279` | `0` | [q4-pool-1card] (PR #146) one card with more than 24 GiB: as 2 and more cards |
| `FLASH_KV_AUTO_RESERVE_MB` | internal | 1 | `load_alloc.cuh:295` | `flash_pp` |  |
| `FLASH_KV_BITS` | user | 1 | `load_weights.cuh:1092` | `8` |  |
| `FLASH_KV_CACHE_BLOCKS` | user | 1 | `load_alloc.cuh:354` | `65536` | Room for one conversation of the whole context (srows_), at most 65536 blocks (3 GB a card, Qwen4). With le... |
| `FLASH_KV_LAZY` | internal | 1 | `tier_cache.cuh:339` |  | [q4-ondemand] the lazy KV pool (E1) is gone: its gain was the placement, which admission-time placement and... |
| `FLASH_KV_LAZY_CTX` | internal | 1 | `tier_cache.cuh:339` |  | [q4-ondemand] the lazy KV pool (E1) is gone: its gain was the placement, which admission-time placement and... |
| `FLASH_KV_RAM_LAZY` | user | 1 | `load_alloc.cuh:370` | `0` |  |
| `FLASH_KV_RAM_LOG` | internal | 1 | `kv_stream_host.cuh:69` | `1` |  |
| `FLASH_KV_RAM_TOKENS` | user | 1 | `load_weights.cuh:1134` |  |  |
| `FLASH_KV_STREAM` | internal | 2 | `load_weights.cuh:1081` | `kKvRamDefault` |  |
| `FLASH_KV_TOP_LOG` | internal | 1 | `capi_kv.inc:24` | `0` |  |
| `FLASH_LEND_CHECK` | internal | 1 | `prefill_batch_cp.cuh:630` | `0` | debug: lend_audit / lend_use |
| `FLASH_LK_DFL` | user | 1 | `load_alloc.cuh:881` | `1` | [q4-lk-dfl] beside the DFlash2 drafter (was off, [q35-dfl-rev] M1): single-sequence lookup steps from a his... |
| `FLASH_LK_DFL_CTX` | internal | 1 | `load_alloc.cuh:884` | `8192` |  |
| `FLASH_LK_DFL_HI` | internal | 1 | `load_alloc.cuh:882` | `16` |  |
| `FLASH_LK_DFL_HILONG` | internal | 1 | `load_alloc.cuh:885` | `32` | (k_lk_scan caps matches at 32) |
| `FLASH_LK_DFL_MIN` | internal | 1 | `load_alloc.cuh:883` | `8` | (fewer drafts -> the block's step) |
| `FLASH_LK_DFL_OFF` | internal | 1 | `load_alloc.cuh:886` | `16` |  |
| `FLASH_LK_DFL_OFFMAX` | internal | 1 | `load_alloc.cuh:887` | `256` |  |
| `FLASH_LK_HI` | internal | 2 | `load_alloc.cuh:987` | `16` | [q35-lookup] Qwen4-35B: 16 drafts from a 16-token match (c=1, 1 card: explain30k 398 -> 406 tok/s, T 0.7 38... |
| `FLASH_LK_LMAX` | internal | 2 | `load_alloc.cuh:991` | `16` |  |
| `FLASH_LK_LO` | internal | 1 | `load_alloc.cuh:983` | `8` |  |
| `FLASH_LK_LOG` | internal | 1 | `main.cpp:1657` | `0` |  |
| `FLASH_LK_MIN` | internal | 1 | `load_alloc.cuh:982` | `6` | policy (offline sweep over agent / code / edit traces): a match of >= 24 tokens -> 16 drafts, >= 6 -> 8 dra... |
| `FLASH_LK_STATS` | user | 1 | `capi_step.inc:363` | `0` |  |
| `FLASH_LK_STATS_EVERY` | user | 1 | `capi_step.inc:362` | `256` |  |
| `FLASH_LL` | internal | 2 | `prefill_batch.cuh:1024` | `1` |  |
| `FLASH_LOAD_RACE` | internal | 4 | `load_weights.cuh:34` | `0` | debug: the old racy copy |
| `FLASH_LOAD_THREADS` | user | 2 | `load_weights.cuh:906` | `8` |  |
| `FLASH_LOGITS_NEXT` | internal | 4 | `main.cpp:1493` |  | check every repetition (graph replays) |
| `FLASH_LOGITS_NEXT_K` | internal | 2 | `main.cpp:1495` | `1` | FLASH_LOGITS_NEXT_K=k: the same forward k times after this prefill (decode determinism on a fixed state) |
| `FLASH_LOOKAHEAD` | internal | 1 | `capi_step.inc:331` | `1` |  |
| `FLASH_LOOKUP` | user | 3 | `capi_load.inc:920` | `1` |  |
| `FLASH_LP_BATCH` | user | 1 | `capi_control.inc:405` | `1` |  |
| `FLASH_LP_CHECK` | user | 1 | `kv_seq.cu:248` | `0` |  |
| `FLASH_MAX_PREFILLS` | user | 1 | `capi_load.inc:1585` | `8` |  |
| `FLASH_MAX_SEQS` | user | 11 | `capi_load.inc:312` | `16` |  |
| `FLASH_MEM_SPLIT` | internal | 1 | `load_alloc.cuh:1203` | `0` |  |
| `FLASH_MOE_1WIN` | user | 2 | `load_alloc.cuh:105` | `1` |  |
| `FLASH_MOE_DN2` | user | 2 | `step_layer.cuh:1683` | `1` |  |
| `FLASH_MOE_DN_1W` | internal | 1 | `step_rows.cuh:702` | `0` |  |
| `FLASH_MOE_DN_FX` | user | 2 | `capi_step.inc:752` | `env_int` | the batch-invariant mode (FLASH_MOE_DN_FX / FLASH_ATTN_CHUNK: a row's result must not depend on the step's... |
| `FLASH_MOE_DN_PK` | user | 1 | `step_layer.cuh:1679` | `1` | [qfn-moe-ncu] half2 slot stores + 3 blocks per SM (168 registers; ncu: 16 % occupancy, long-scoreboard and... |
| `FLASH_MOE_DQT` | internal | 1 | `step_layer.cuh:1676` | `2` |  |
| `FLASH_MOE_G` | internal | 1 | `step_layer.cuh:1736` | `9` | grouped MoE: from FLASH_MOE_G rows (default 9; 0 off) each job computes only the rows that picked its expert |
| `FLASH_MOE_G128` | internal | 1 | `step_layer.cuh:1597` | `0` | [q4pf-g128] FLASH_MOE_G128=1: MoE input scales per 128-k group (one integer flush per 128 k in gate_up inst... |
| `FLASH_MOE_GUG_NT` | internal | 1 | `step_layer.cuh:1791` | `1` | [q4-gug-nt2] FLASH_MOE_GUG_NT (default 1; 0: always 4 tiles): the grouped gate_up compiled for the tiles of... |
| `FLASH_MOE_GY` | internal | 2 | `step_layer.cuh:1797` | `320` |  |
| `FLASH_MOE_U` | internal | 1 | `prefill_batch.cuh:495` | `-1` | MoE parts: whole units of FLASH_MOE_U rows at most (default: one unit; a larger part reads the expert weigh... |
| `FLASH_MOE_WIN` | user | 1 | `step_layer.cuh:1568` | `1` | slot windows ([qfn-boot-det]): a larger batch (whole-batch MoE over host-backed groups, big batches) runs t... |
| `FLASH_MOE_WT2` | user | 2 | `step_layer.cuh:1606` | `1` |  |
| `FLASH_MOE_ZC_MB` | internal | 1 | `prefill_batch.cuh:508` | `8.0` | a layer whose MoE reads many host-backed groups zero-copy (not staged: a batch below FLASH_PF_STAGE_MIN, or... |
| `FLASH_MTPB` | internal | 2 | `prefill_batch_cp.cuh:790` | `1` | MTP fill inside the batch pipeline |
| `FLASH_MTPB_KV` | user | 2 | `prefill_batch.cuh:882` | `1` | [qfn-mtp-1row] a batch whose MTP block feeds no draft (not the prompt's last batch; several prompts: no pro... |
| `FLASH_MTPCONF` | internal | 1 | `step.cuh:786` |  |  |
| `FLASH_MTP_1ROW` | user | 2 | `prefill_batch.cuh:885` | `1` | [qfn-mtp-1row] step 2: the prompt's last batch: K/V + indexer keys for every row but the last, then the who... |
| `FLASH_MTP_CHAIN` | internal | 1 | `load_alloc.cuh:905` |  |  |
| `FLASH_MTP_CHAIN_B` | internal | 1 | `load_alloc.cuh:912` |  | [q35-rev-m2] batched steps: their own switch FLASH_MTP_CHAIN_B (default pre: main measured -3.1 % at n=2 k=... |
| `FLASH_MTP_CONF` | user | 2 | `load_alloc.cuh:900` | `0` | [q35-conf] Qwen4-35B on 1 card: fixed k (server mtp_k 2) beats the confidence chain (code 371.4 vs 369.5 to... |
| `FLASH_MTP_CONF_KMAX` | user | 1 | `load_alloc.cuh:940` | `5` | (the kept drafts are the next verify rows: <= MAXP, review H1) |
| `FLASH_MTP_CONF_KMIN` | user | 1 | `load_alloc.cuh:941` | `3` |  |
| `FLASH_MTP_FT` | internal | 1 | `engine.h:47` |  |  |
| `FLASH_MTP_K` | user | 2 | `capi_load.inc:270` | `3` |  |
| `FLASH_MTP_TAU` | user | 1 | `load_alloc.cuh:939` | `0.60` |  |
| `FLASH_NF_LAYERS` | internal | 2 | `load_alloc.cuh:1023` | `0` |  |
| `FLASH_NF_SITES` | user | 1 | `load_alloc.cuh:1028` | `0` | [i73-sm120] |
| `FLASH_NF_SITES_TEST` | test | 1 | `step_spec.cuh:406` | `-1` | (test: poison layer*64+site once, to check the report) |
| `FLASH_NGRAM` | user | 2 | `capi_load.inc:436` |  | the INT8 n-gram table (ngram_int8.safetensors, tools/convert_ngram_int8.py) is pinned instead of the BF16 o... |
| `FLASH_NGRAM_FD` | user | 2 | `capi_load.inc:544` | `-1` |  |
| `FLASH_NGRAM_FD_WAIT_S` | internal | 1 | `load.cuh:226` | `900.0` |  |
| `FLASH_NGRAM_HMM` | user | 5 | `capi_kv.inc:994` | `0` |  |
| `FLASH_NGRAM_PIN` | user | 5 | `capi_load.inc:531` | `1` |  |
| `FLASH_NGRAM_RANDOM` | internal | 3 | `capi_kv.inc:1032` | `1` |  |
| `FLASH_NGRAM_READ_THREADS` | user | 2 | `step.cuh:508` | `16` |  |
| `FLASH_NGRAM_ROWCACHE` | user | 3 | `capi_load.inc:592` | `1` | [disk-tier-r45fix] the disk tier's n-gram row cache (table not pinned), before the RAM tier is sized |
| `FLASH_NGRAM_ROWCACHE_MB` | user | 3 | `capi_load.inc:593` | `512` |  |
| `FLASH_NGRAM_SPIN_MS` | user | 1 | `step.cuh:487` | `50` | the request flag is written by the GPU into mapped host memory: no futex to sleep on, the thread polls it.... |
| `FLASH_NGRAM_STAGE_LOG` | internal | 1 | `step.cuh:479` | `0` | the host side: poll the request, copy the rows (page cache / disk through the file mapping), report done |
| `FLASH_OOM_RESERVE_MB` | user | 1 | `kv_seq.cu:618` | `64` |  |
| `FLASH_PAR` | user | 2 | `capi_load.inc:18` |  |  |
| `FLASH_PAR_AUTO_C` | user | 1 | `capi_load.inc:788` |  |  |
| `FLASH_PAR_AUTO_D` | user | 1 | `capi_load.inc:782` | `512` |  |
| `FLASH_PAR_AUTO_P` | user | 1 | `capi_load.inc:781` | `8192` |  |
| `FLASH_PAR_FALLBACK` | user | 1 | `capi_load.inc:807` |  | ([q4-d3off-kvgrow] FLASH_PAR_FALLBACK=d3off: the first start ended with D3 off and its VRAM idle, restart_s... |
| `FLASH_PAR_MARGIN` | user | 1 | `capi_load.inc:783` | `0.10` |  |
| `FLASH_PAR_TP_XMS` | internal | 1 | `capi_load.inc:779` | `-1.0` |  |
| `FLASH_PAR_TP_XSTEP` | internal | 1 | `capi_load.inc:780` | `-1.0` |  |
| `FLASH_PF` | internal | 1 | `main.cpp:1230` | `1` |  |
| `FLASH_PF1R` | user | 4 | `prefill_batch.cuh:1262` | `1` |  |
| `FLASH_PFB` | internal | 8 | `capi_load.inc:1785` | `1` | (pinned rows for base batches now) |
| `FLASH_PFB_ALIAS` | user | 1 | `load_alloc.cuh:387` | `1` | (a stage on the band: no alias of its own) |
| `FLASH_PFB_ALIAS_FRAC` | internal | 1 | `load_alloc.cuh:476` | `0.5` | a small pool: no alias, no rows past mid. FLASH_PFB_ALIAS_FRAC (default 0.5): the share of each K / V array... |
| `FLASH_PFB_BIG` | user | 7 | `capi_pp.inc:303` |  | ([disk-tier-r5bfix] set prefill batch sizes are not lowered by the retry: named. FLASH_DISK_PFB is not amon... |
| `FLASH_PFB_LEND` | internal | 1 | `tier_cache.cuh:502` | `1` | the big-batch buffer tails (bt): after the KV slots (filled last), taken back for every big prefill batch |
| `FLASH_PFB_SLOW_GBPS` | internal | 1 | `load_alloc.cuh:404` | `8.0` | (pipeline stages: 8192 too; the driver picks the micro-batch up to it, exchange_pp_plan.h pick_microbatch)... |
| `FLASH_PFGRAPH_CAP` | internal | 3 | `step.cuh:973` | `4` | LRU bound (FLASH_PFGRAPH_CAP, default 4 per cache): every prompt length is its own key, so a server that se... |
| `FLASH_PFGRAPH_WINDOW` | user | 1 | `engine.h:1276` | `64` | 0 = off |
| `FLASH_PFM_LEND` | user | 1 | `engine.h:1899` | `1` |  |
| `FLASH_PFREP` | internal | 2 | `main.cpp:1210` | `1` | timing: run the prompt N times |
| `FLASH_PFSEL_MAX` | user | 2 | `prefill_batch_cp.cuh:737` |  |  |
| `FLASH_PFS_GRAPH` | internal | 2 | `prefill_batch_cp.cuh:774` | `1` |  |
| `FLASH_PFS_SMCOPY` | user | 1 | `tier_cache.cuh:270` | `8` |  |
| `FLASH_PFT` | internal | 7 | `capi_prefill.inc:1142` |  |  |
| `FLASH_PFT_HOST` | internal | 2 | `main.cpp:1350` |  |  |
| `FLASH_PFX` | internal | 5 | `load.cuh:1304` | `0` |  |
| `FLASH_PF_AHEAD` | user | 1 | `prefill_ngram.h:138` |  |  |
| `FLASH_PF_CACHEPREF` | user | 1 | `prefill_batch_cp.cuh:707` | `1` |  |
| `FLASH_PF_CARVE` | user | 1 | `kv_seq.cu:761` | `100` |  |
| `FLASH_PF_CHUNK_LOG` | internal | 1 | `prefill_batch.cuh:683` | `0` | debug: the chunk rows of every batch (rank 0) |
| `FLASH_PF_MULTI` | user | 1 | `capi_prefill.inc:912` | `1` |  |
| `FLASH_PF_MULTI_LOG` | internal | 3 | `capi_prefill.inc:969` | `0` |  |
| `FLASH_PF_MULTI_MIN` | user | 1 | `capi_prefill.inc:940` | `env_int` | FLASH_PF_MULTI_MIN: a piece of fewer rows is prefilled on its own, now, not in the shared batch. Alone a pi... |
| `FLASH_PF_PACK` | user | 1 | `capi_kv.inc:99` | `1` |  |
| `FLASH_PF_PASS_LOG` | user | 3 | `capi_prefill.inc:705` | `0` |  |
| `FLASH_PF_SP_MIN` | user | 2 | `prefill_batch.cuh:388` | `kPfSpMin` |  |
| `FLASH_PF_STAGE_LOG` | internal | 1 | `tier_cache.cuh:62` |  |  |
| `FLASH_PF_STAGE_MB` | internal | 2 | `memory_lend.cuh:418` | `512` |  |
| `FLASH_PF_STAGE_MIN` | user | 3 | `exchange_pp.cpp:1898` | `kPfStageMinPart` | (planner model as before [qfn-p1-stage]: 1024-2047-row micro-batches stay modelled unstaged) |
| `FLASH_PF_STAGE_SKIP` | user | 1 | `tier_cache.cuh:75` | `1` |  |
| `FLASH_PF_STAGE_XMB` | user | 4 | `capi_load.inc:1220` | `2048` |  |
| `FLASH_PF_TAIL_MERGE` | user | 1 | `prefill_batch.cuh:384` | `1` |  |
| `FLASH_PF_TRACE` | internal | 4 | `prefill_batch.cuh:453` | `0` |  |
| `FLASH_PF_UNIT_IN` | user | 1 | `load_alloc.cuh:652` | `1` |  |
| `FLASH_PF_UNIT_OUT` | user | 1 | `load_alloc.cuh:656` | `1` | [pfs-uout] (FLASH_PF_UNIT_OUT, default 1; needs the unit in-projection) |
| `FLASH_PIN_THP` | user | 2 | `load.cuh:138` | `0` | 4 KB pages by default (as cudaHostAlloc gives): 2 MB pages (FLASH_PIN_THP=1) fault with direct compaction u... |
| `FLASH_PIN_VRAM_MB_PER_GB` | user | 2 | `memory.cuh:353` | `2.0` | host memory registered after load (archive slabs + pinned prefixes, in the background): its GPU page tables... |
| `FLASH_PIN_WAIT_S` | user | 1 | `load.cuh:24` | `60` |  |
| `FLASH_PPB_AHEAD` | internal | 1 | `capi_step.inc:431` | `4` | the slots' region room first (a move settles the pipeline: its steps go to ppb_out, returned below) |
| `FLASH_PPB_CK_SNAP` | internal | 1 | `capi_pp.inc:44` | `-1` | stages that restage host-backed experts every batch (2 cards: ~0.55 s per batch whatever its rows; > 10 GB... |
| `FLASH_PPB_DSHARE` | user | 1 | `exchange_pp.cpp:886` | `0.5` | the decoders' share of the time while prompts are queued (FLASH_PPB_DSHARE, default 0.5 as the server's --p... |
| `FLASH_PPB_GROUPS` | internal | 1 | `exchange_pp.cpp:1020` | `N` | groups at most: N (one per stage; the persistent pipeline has no host turn-around at a call boundary to cov... |
| `FLASH_PPB_HOLD` | internal | 1 | `exchange_pp.cpp:872` | `1` | prompts in the queues: no micro-batch starts while this call's steps run (the running ones finish first), s... |
| `FLASH_PPB_MB` | internal | 2 | `capi_pp.inc:32` | `4096` |  |
| `FLASH_PPB_MB_BUSY` | internal | 1 | `capi_pp.inc:33` | `2048` |  |
| `FLASH_PPB_MB_MIN` | internal | 1 | `capi_pp.inc:31` | `4096` | and at least 4096 rows (the cap allowing): the model misses a per-batch cost that grows with the context (1... |
| `FLASH_PPB_PERSIST` | internal | 2 | `capi_load.inc:785` | `1` |  |
| `FLASH_PPB_PROF` | internal | 1 | `exchange_pp.cpp:1177` | `0` |  |
| `FLASH_PPB_ROUNDS` | internal | 2 | `capi_load.inc:784` | `4` |  |
| `FLASH_PPB_ROUNDS1` | internal | 1 | `capi_step.inc:515` | `2` |  |
| `FLASH_PPB_SPLIT_CTX` | internal | 2 | `capi_load.inc:1249` | `32768` |  |
| `FLASH_PPB_U_X` | internal | 1 | `capi_pp.inc:28` | `0.65` | the cost model is TP's per-layer time x cards (exchanges included as a margin); a stage running its layers... |
| `FLASH_PP_1R` | internal | 1 | `prefill_batch.cuh:1284` | `1` | [q4pp-1r] 1-rank pipeline stages too (FLASH_PP_1R=0: their old overlapped path); their hop runs outside the... |
| `FLASH_PP_A_FORCE` | user | 2 | `capi_load.inc:112` | `0` |  |
| `FLASH_PP_A_MIN_GB` | user | 3 | `capi_load.inc:119` | `20.0` | [q4pp] Qwen4-35B-A3B: a stage's layers (8.3 GB of experts, half of them the TP rank's own) fit next to TP2... |
| `FLASH_PP_CARD_SPEED` | internal | 1 | `exchange_pp.cpp:1568` |  |  |
| `FLASH_PP_CARD_SPLIT` | user | 1 | `exchange_pp.cpp:1613` | `1` |  |
| `FLASH_PP_COST_X` | internal | 1 | `capi_pp_prefill.inc:287` | `0.68` | planner -> measured (mode B 3 cards 90K: 9.3 s vs 13.8 s model) |
| `FLASH_PP_CP` | user | 2 | `capi_load.inc:41` | `1` |  |
| `FLASH_PP_DECODE` | internal | 2 | `main.cpp:861` |  | FLASH_PP_DECODE=batch (default): sequence groups as batched steps on every stage, accept + MTP chain in the... |
| `FLASH_PP_DECODE_W` | internal | 2 | `exchange_pp.cpp:1612` | `0.5` |  |
| `FLASH_PP_H2D_GBPS` | internal | 2 | `exchange_pp.cpp:1597` | `def` |  |
| `FLASH_PP_HOP16` | internal | 1 | `step_spec.cuh:592` | `0` |  |
| `FLASH_PP_HOP_OV` | internal | 2 | `exchange_pp.cpp:1896` | `1` | chunked copies on the copy stream (multi-chunk batches) |
| `FLASH_PP_HOV` | internal | 1 | `main.cpp:1242` | `1` | FLASH_PP_HOV (default 1): each micro-batch's KV goes to the TP ranks right after the stage ran it (overlapp... |
| `FLASH_PP_LAYERS` | user | 2 | `exchange_pp.cpp:1608` |  |  |
| `FLASH_PP_LEND` | internal | 3 | `capi_load.inc:1231` | `1` | [q4pp-lend] the stage's big buffers in the TP rank's band (FLASH_PP_LEND, default on): only the rest kept here |
| `FLASH_PP_LEND_LOG` | internal | 1 | `memory_lend.cuh:163` | `1` |  |
| `FLASH_PP_LEND_RES` | internal | 1 | `memory_lend.cuh:10` | `0` |  |
| `FLASH_PP_LINK_GBPS` | internal | 1 | `exchange_pp.cpp:1892` | `22.0` |  |
| `FLASH_PP_LK_CTX` | user | 2 | `capi_step.inc:449` | `0` |  |
| `FLASH_PP_LOOKUP` | user | 4 | `capi_load.inc:920` | `0` |  |
| `FLASH_PP_MAP` | user | 1 | `exchange_pp.cpp:1722` |  |  |
| `FLASH_PP_MARGIN` | internal | 1 | `capi_pp_prefill.inc:291` | `0.10` |  |
| `FLASH_PP_MB` | internal | 2 | `exchange_pp.cpp:1860` | `4096` |  |
| `FLASH_PP_MB_LOG` | internal | 1 | `exchange_pp.cpp:1902` | `0` |  |
| `FLASH_PP_MB_MIN` | internal | 1 | `exchange_pp.cpp:1900` | `2048` | (the per-row cost model comes from 4096-row batches; below FLASH_PP_MB_MIN, default 2048, it is not trusted) |
| `FLASH_PP_MIN_TOKENS` | internal | 2 | `capi_pp_prefill.inc:290` | `-1` |  |
| `FLASH_PP_P2P` | user | 2 | `exchange_pp.cpp:1603` | `1` |  |
| `FLASH_PP_PRIME_X` | internal | 1 | `exchange_pp.cpp:1883` | `1.65` | (all device weights: an upper bound of the per-batch read) + priming the staging ring at every batch start... |
| `FLASH_PP_RANK_SPIN_US` | internal | 2 | `exchange_pp.cpp:106` | `5000` |  |
| `FLASH_PP_REAL_GBPS` | internal | 1 | `step_spec.cuh:586` | `24.0` |  |
| `FLASH_PP_RX_ROWS` | internal | 1 | `load_alloc.cuh:589` |  | P2P receive buffers (the previous stage copies its rows straight here), before the expert budget takes the... |
| `FLASH_PP_SEQS` | internal | 2 | `main.cpp:627` | `1` | stage slots: each holds full-head DeltaNet state of the stage's layers (~3x a TP card's per slot); sized to... |
| `FLASH_PP_SEQS_AB` | internal | 1 | `main.cpp:804` | `0` | FLASH_PP_SEQS_AB=1: odd sequences take a different prompt (B: the prompt without its last 7 tokens), so a s... |
| `FLASH_PP_SPIN_US` | internal | 1 | `exchange_pp.cpp:31` | `200` |  |
| `FLASH_PP_STAGE_MB` | internal | 8 | `capi_load.inc:1226` | `0` |  |
| `FLASH_PP_TP` | user | 2 | `exchange_pp.cpp:1722` | `2` |  |
| `FLASH_PP_TP_U` | internal | 1 | `capi_pp_prefill.inc:285` | `e` | ms per row and pass (fit: 90K, real link) |
| `FLASH_PP_TRACE` | internal | 3 | `exchange_pp.cpp:614` | `0` | debug: the state row each stage starts from |
| `FLASH_PP_VIEWS` | internal | 1 | `main.cpp:209` | `1` | mode A: the stages on the TP cards view the TP ranks' expert groups (FLASH_PP_VIEWS, default 1: no second e... |
| `FLASH_PP_VIEW_PEER` | internal | 1 | `load_weights.cuh:667` | `1` | peer access to the TP ranks' cards (kernels read peer groups zero-copy, the ring copies them peer-to-peer) |
| `FLASH_PP_VIEW_RES` | internal | 4 | `capi_load.inc:1224` | `1` | [q4pp-res] resident copies of the other ranks' groups instead of the staging ring (FLASH_PP_VIEW_RES) |
| `FLASH_PREFIX_GB` | user | 3 | `capi_load.inc:536` | `8.0` |  |
| `FLASH_PRELOAD` | user | 1 | `load_probe.cu:370` | `1` |  |
| `FLASH_PROF_BATCHES` | user | 1 | `main.cpp:1375` |  |  |
| `FLASH_PROF_PF` | user | 1 | `capi_prefill.inc:680` |  |  |
| `FLASH_PROF_STEPS` | internal | 1 | `capi_step.inc:617` |  |  |
| `FLASH_QD_KV1` | user | 1 | `step_layer.cuh:460` | `1` |  |
| `FLASH_QD_KV1_DEC` | user | 1 | `load.cuh:346` | `1` |  |
| `FLASH_QPF_CE` | user | 1 | `step_layer.cuh:930` | `1` | copy-engine exchanges (FLASH_COMM=ce): FLASH_QPF_CE=1 (default) runs pfsel there too, the q flags waited fo... |
| `FLASH_QPF_CMP` | internal | 1 | `step_layer.cuh:1031` | `0` |  |
| `FLASH_QPF_DBG` | internal | 1 | `step_layer.cuh:922` | `0` |  |
| `FLASH_QPF_NAN` | internal | 1 | `step_layer.cuh:960` | `0` | debug: first NaN (device-side) |
| `FLASH_QSA_A` | user | 2 | `load.cuh:1291` | `0` |  |
| `FLASH_QSA_MCOMB` | user | 2 | `step_layer.cuh:1025` | `1` | [q35-qtail] merge + combine in one kernel (1 card) |
| `FLASH_QSA_PIPE` | internal | 1 | `prefill_batch.cuh:669` | `0` | opt-in: 26K -0.3 % (noise) |
| `FLASH_QSA_PIPE_CE` | internal | 1 | `prefill_batch.cuh:675` | `1` | CE (FLASH_QSA_PIPE_CE, default 1): the same pipeline with the partial copies on a side stream. A peer write... |
| `FLASH_QSA_PIPE_FLUSH` | internal | 1 | `prefill_batch.cuh:696` | `1` | a chunk that qsa() cannot defer (<= 8 rows: a prompt's tail or a 1-row resume segment of a batch) sends wit... |
| `FLASH_QSA_PIPE_HOST` | internal | 1 | `prefill_batch.cuh:83` | `1` | the pipelined partials (CE, and host staging unless FLASH_QSA_PIPE_HOST=0): the side stream of their copies... |
| `FLASH_QSA_ROWP` | user | 1 | `step_layer.cuh:991` | `1` | [q4pf-rowp] rows in pairs over their shared / own selected blocks; FLASH_QSA_ROWP=0 off |
| `FLASH_QSA_ROWT` | user | 1 | `step_layer.cuh:980` | `1` |  |
| `FLASH_QSA_ROWT_TP` | user | 1 | `step_layer.cuh:983` | `1` | [q4pf2c-rowtp] TP ranks too: the peers' q rows from the q exchange (as k_qsa_dec); FLASH_QSA_ROWT_TP=0: TP... |
| `FLASH_QX16_B` | user | 1 | `step_rows.cuh:631` | `1` | [qfn-bdec5-qx16] FLASH_QX16_B (default 1; 0: fp32 rows): the peers' q rows as fp16 * 1/16 (k_qxsend16): k_q... |
| `FLASH_QX16_DEC` | user | 2 | `step_layer.cuh:622` | `1` | [q35-xll] the q send fused into k_qsa_prep (2 ranks, decode, the tagged-word path of the q exchange below) |
| `FLASH_QXPREP` | internal | 1 | `step_layer.cuh:622` | `1` | [q35-xll] the q send fused into k_qsa_prep (2 ranks, decode, the tagged-word path of the q exchange below) |
| `FLASH_QX_LOCAL` | internal | 2 | `load.cuh:1299` | `0` | (host staging, no peer access: on too, the q exchange's D2H -> flags -> H2D round trip per chunk is gone) |
| `FLASH_QX_SIDE` | internal | 1 | `step_layer.cuh:713` | `0` | prefill with block selection: the q exchange on a side stream, under the indexer's score / selection (joine... |
| `FLASH_QX_SIDE_B` | user | 1 | `step_rows.cuh:634` | `1` | [qfn-bdec5-qxside] FLASH_QX_SIDE_B (default 1; 0 off): the q send on the side stream, under the indexer cha... |
| `FLASH_RDUMP` | internal | 2 | `main.cpp:1228` |  | debug: prefill routing (FLASH_GRAPH=0) |
| `FLASH_REUSE_DIRTY` | internal | 2 | `capi_state.inc:640` | `1` |  |
| `FLASH_ROPE_ACC` | user | 1 | `load.cuh:1264` | `1` |  |
| `FLASH_ROUTE` | internal | 2 | `step_layer.cuh:1255` | `0` |  |
| `FLASH_ROUTER8` | internal | 3 | `load.cuh:1303` | `1` | MoE input quantized + routed on the owner (see k_agq_pack); off with the debug paths that read the MoE inpu... |
| `FLASH_ROUTER_KS` | user | 1 | `step_layer.cuh:1751` | `2` | [qfn-bdec-rks] batched steps of FLASH_KS_MIN_ROWS (17)..32 rows: the router's K over FLASH_ROUTER_KS blocks... |
| `FLASH_ROWS_GEMM` | internal | 1 | `load.cuh:370` | `1` | smem-staged GEMM (N % 64 == 0) |
| `FLASH_RQ_MB` | user | 2 | `load.cuh:487` | `1` |  |
| `FLASH_RQ_TA` | user | 1 | `load.cuh:471` | `0` | weight-block width ([fp-rq]): TA weight tiles per warp (32 TA rows per block, one block per SM). Model: wav... |
| `FLASH_RTRACE` | user | 7 | `capi_load.inc:6` |  | [qfn2-pf-p1] measurement: the routing trace from the C API (FLASH_RTRACE=<file> FLASH_RTRACE_CAPI=1, writte... |
| `FLASH_RTRACE_CAPI` | user | 2 | `capi_load.inc:6` | `0` | [qfn2-pf-p1] measurement: the routing trace from the C API (FLASH_RTRACE=<file> FLASH_RTRACE_CAPI=1, writte... |
| `FLASH_RTRACE_RECS` | user | 1 | `step_layer.cuh:1269` | `32768` |  |
| `FLASH_RTRACE_TP` | user | 1 | `step_layer.cuh:1257` | `0` | (rtrace_alloc runs on rank 0 only) |
| `FLASH_RUN_CUTS` | internal | 2 | `main.cpp:1317` |  |  |
| `FLASH_RUN_TIMEOUT_S` | user | 3 | `capi_load.inc:720` | `120.0` |  |
| `FLASH_SEED` | internal | 1 | `main.cpp:1546` | `1234` |  |
| `FLASH_SELWIN` | internal | 2 | `load_alloc.cuh:602` | `0` | KV streaming gate counters (k_sel_win) |
| `FLASH_SEL_SUB` | internal | 2 | `step_layer.cuh:660` | `0` | old: selection per 32 rows |
| `FLASH_SLOT_LAZY` | user | 4 | `capi_load.inc:1021` | `1` | ([dyn-slots-r3fix] Windows: lazy needs host-NUMA VMM chunks, a Linux driver feature: every block at load, a... |
| `FLASH_SLOT_LOG` | user | 4 | `capi_load.inc:1583` | `0` |  |
| `FLASH_SLOT_MAP_RETRY_S` | user | 1 | `capi_kv_preempt.inc:138` | `2.0` |  |
| `FLASH_SLOT_RESERVE` | internal | 1 | `capi_load.inc:1552` | `e` |  |
| `FLASH_SMALL_SPLIT` | user | 2 | `capi_load.inc:360` | `1` |  |
| `FLASH_SMALL_VRAM` | user | 4 | `capi_load.inc:311` | `1` |  |
| `FLASH_SPIN_RANK` | internal | 1 | `step_layer.cuh:695` |  |  |
| `FLASH_SS_LEND` | user | 2 | `kv_seq.cu:408` | `1` |  |
| `FLASH_SS_SEED` | user | 1 | `tier_cache.cuh:525` | `1` | [dyn-slots-r3] the lent blocks (backed, not the bound slot) are live from the start and seeded with the oth... |
| `FLASH_STACK_RESERVE` | internal | 1 | `memory_lend.cuh:397` | `1` | per-thread stack (local memory) for the largest kernel frame, reserved here before the budget. The context... |
| `FLASH_START_SLOW_MS` | user | 1 | `capi_prefill.inc:648` | `200.0` |  |
| `FLASH_STATE16` | user | 2 | `engine.h:225` | `1` |  |
| `FLASH_STATS` | user | 6 | `load.cuh:1304` |  |  |
| `FLASH_STEER_FUSE` | internal | 1 | `step_layer.cuh:111` | `1` | 0: separate kernel (check) |
| `FLASH_STEER_SYNTH` | internal | 1 | `main.cpp:698` |  | gate / debug: random unit directions, mode:lo:hi:alpha:seed |
| `FLASH_STOP_AHEAD` | user | 1 | `capi_step.inc:193` | `1` |  |
| `FLASH_TAILPF` | user | 1 | `step_layer.cuh:73` | `1` |  |
| `FLASH_TAILPF_MB` | user | 1 | `step_layer.cuh:74` | `TPF_MB_DEFAULT` |  |
| `FLASH_TEMP` | internal | 2 | `main.cpp:1545` |  | sampling (temperature, top-p 0.8, top-k 20 as the serving benchmark; FLASH_TOP_P / FLASH_TOP_K / FLASH_SEED) |
| `FLASH_TEST_BIAS_HOST` | test | 1 | `step.cuh:241` | `0` |  |
| `FLASH_TEST_CAL_NOISE` | test | 1 | `exchange_pp.cpp:1521` |  | test hook FLASH_TEST_CAL_NOISE=<ordinal>:<factor>: that card's first (short) measurement is scaled, as a on... |
| `FLASH_TEST_CP_LOAD_OOM` | test | 1 | `load.cuh:1028` | `0` | [q4-i59] (FLASH_TEST_CP_LOAD_OOM=<MB>, test only: a D3 C worker runs out of memory at load once it holds th... |
| `FLASH_TEST_GRAPH_LAUNCH_OOM` | test | 1 | `kv_seq.cu:986` | `0` |  |
| `FLASH_TEST_GRAPH_OOM` | test | 1 | `kv_seq.cu:771` |  |  |
| `FLASH_TEST_GRAPH_OOM_HARD` | test | 1 | `kv_seq.cu:772` | `0` |  |
| `FLASH_TEST_GRAPH_OOM_RANK` | test | 1 | `kv_seq.cu:773` | `-1` |  |
| `FLASH_TEST_GREEN_SMS` | test | 1 | `load.cuh:584` | `0` | [fix201-arcap] test only: FLASH_TEST_GREEN_SMS=N runs a card's only rank in a green context of N SMs (a sma... |
| `FLASH_TEST_LINK_GBPS` | test | 7 | `capi_pp_prefill.inc:274` | `0.0` |  |
| `FLASH_TEST_LINK_HOST` | test | 6 | `capi_load.inc:746` | `0` |  |
| `FLASH_TEST_LINK_SKIP` | test | 1 | `step_layer.cuh:844` | `0` | (emulation of the SM-store path on a slow link: the stores paced to the emulated rate) |
| `FLASH_TEST_PICK_PP` | test | 1 | `capi_load.inc:844` | `0` | (FLASH_TEST_PICK_PP=1, test only: the next lines on fewer cards; the pick lands on pp after the comm was bu... |
| `FLASH_TEST_PREAD_FAIL` | test | 1 | `load.cuh:168` | `0` |  |
| `FLASH_TEST_RUN_STALL` | test | 1 | `capi_load.inc:1433` | `-1.0` | test hook (FLASH_TEST_RUN_STALL=S): the last rank stalls in its first job S seconds after start-up, as a wo... |
| `FLASH_TEST_SLOT_MAP_FAIL` | test | 1 | `tier_cache.cuh:1557` | `-1` |  |
| `FLASH_TEST_SLOT_MAP_FAIL_LATE` | test | 1 | `tier_cache.cuh:1516` | `-1` |  |
| `FLASH_TEST_SLOW_CARD` | test | 1 | `load_probe.cu:134` |  |  |
| `FLASH_TEST_SMALL_UNDER_GB` | test | 1 | `capi_load.inc:1031` | `0.0` | ([small-vram] one small card: the calibrated part without experts, tp_fixed_real) (+ the platform margin, f... |
| `FLASH_TEST_TP4_WINDOW` | test | 1 | `capi_load.inc:713` |  | (FLASH_TEST_TP4_WINDOW=err/stall, test only: the same on fewer cards, with a CUDA error or a stall in the w... |
| `FLASH_TEST_TP_CTX_STOP` | test | 2 | `capi_load.inc:841` | `0` | (test only: the same on fewer cards, with one of the test hooks of these stops) |
| `FLASH_TEST_TP_LOAD_OOM` | test | 2 | `capi_load.inc:841` | `0` | (test only: the same on fewer cards, with one of the test hooks of these stops) |
| `FLASH_TEST_TP_RAM_STOP` | test | 2 | `capi_load.inc:841` | `0` | (test only: the same on fewer cards, with one of the test hooks of these stops) |
| `FLASH_TEST_UNPARK_MISS` | test | 1 | `capi_control.inc:112` | `0` | test: the held copy is lost (idle slot rows and archive copy dropped) |
| `FLASH_TEST_VMM_FALLBACK` | test | 1 | `load.cuh:878` | `0` |  |
| `FLASH_TEST_VRAM_GB` | test | 3 | `load.cuh:1160` |  |  |
| `FLASH_TEST_VRAM_HOG_MB` | test | 2 | `capi_load.inc:1425` |  |  |
| `FLASH_TF` | internal | 4 | `main.cpp:726` |  | teacher-forced log-probabilities (as the TP path below): prefill + forwards of <= 16 rows |
| `FLASH_TF_BATCH` | internal | 1 | `main.cpp:1080` | `0` | prefill_batch of up to tfb rows |
| `FLASH_TF_HID` | internal | 2 | `main.cpp:1047` |  |  |
| `FLASH_TF_M` | internal | 1 | `main.cpp:1114` | `16` | rows per decode forward |
| `FLASH_TF_N` | internal | 2 | `main.cpp:730` | `64` |  |
| `FLASH_TF_OUT` | internal | 3 | `main.cpp:728` |  |  |
| `FLASH_TF_ROW0` | internal | 2 | `main.cpp:751` | `0` | FLASH_TF_ROW0=1: also row 0 (no prefill), KL harness |
| `FLASH_TF_TOP` | internal | 2 | `main.cpp:1048` |  |  |
| `FLASH_TOP_K` | internal | 1 | `main.cpp:1546` | `20` |  |
| `FLASH_TOP_P` | internal | 1 | `main.cpp:1546` | `0.8` |  |
| `FLASH_TP_SPIN_US` | user | 1 | `capi_load.inc:1436` | `5000` | the spin before a worker sleeps (see go_sleepers); -1: never sleeps (the old busy wait) |
| `FLASH_UNPARK_CHUNK` | user | 1 | `capi_control.inc:97` | `4096` |  |
| `FLASH_VMM_FALLBACK` | user | 1 | `load.cuh:878` | `1` |  |
| `FLASH_VRAM_ADAPT` | user | 3 | `engine.h:181` | `1` |  |
| `FLASH_VRAM_CHECK_MS` | user | 1 | `memory.cuh:286` | `200` |  |
| `FLASH_VRAM_CHUNK_MB` | user | 1 | `memory.cuh:37` | `32` |  |
| `FLASH_VRAM_LOG` | user | 1 | `memory.cuh:301` | `0` | (diagnostic: one line per sample) |
| `FLASH_VRAM_LOW_MB` | user | 5 | `capi_pp.inc:416` | `128` | (the engine's own low mark stays free too) |
| `FLASH_VRAM_STEP_MB` | user | 2 | `memory.cuh:110` | `256` |  |
| `FLASH_VRAM_TARGET_MB` | user | 1 | `memory.cuh:290` | `256` |  |
| `FLASH_W4PF8` | user | 2 | `load_weights.cuh:424` | `1` |  |
| `FLASH_W4PF8_CHK` | internal | 1 | `load.cuh:410` | `0` | debug: GEMV of the expansion vs the INT4 GEMV on one bf16 row |
| `FLASH_W8V` | internal | 1 | `load.cuh:1330` | `0` | engine 5.21 -> 5.24 ms: default off |
| `FLASH_WAIT_SLEEP` | user | 2 | `load_alloc.cuh:703` | `0` |  |
| `FLASH_WEIGHTS_COLD` | user | 2 | `capi_load.inc:1291` | `1` | load-time page cache (QE_LOAD_DROP=0 off; also off with FLASH_WEIGHTS_COLD=0, which keeps the files' cache)... |
| `FLASH_WIN_PF_EAGER` | user | 1 | `step.cuh:918` | `1` | [e-fnhang] Flash-Next on Windows without peer access (host-staged prefill exchanges): prefill batches run e... |
| `FLASH_WIN_SHARED_CARD` | user | 1 | `load.cuh:577` | `0` | (FLASH_GREEN_SPLIT=0): the watchdog traps it after 20 s (unspecified launch failure). Refused up front. |
| `FLASH_X16` | internal | 2 | `step_layer.cuh:667` | `1` | fp16 exchanges (prefill) |
| `FLASH_XBYTES` | user | 1 | `main.cpp:1512` | `0` |  |
| `FLASH_XLL` | user | 2 | `step_layer.cuh:40` | `1` |  |
| `FLASH_XLLQ3` | user | 1 | `step_layer.cuh:51` | `1` |  |
| `FLASH_XMERGE` | internal | 1 | `step_layer.cuh:1013` | `1` | [q35-xll] the partial send fused into the merge (the tagged-word partial exchange of this decode chunk) |
| `FLASH_XP2P` | internal | 1 | `step_layer.cuh:655` |  |  |
| `FLASH_XRANK` | internal | 1 | `main.cpp:1628` | `0` | debug: per-rank emitted tokens |
| `FLASH_XS_BLK` | user | 2 | `step_layer.cuh:66` | `8` |  |
| `FLASH_XZC` | user | 1 | `tier_cache.cuh:245` | `3` |  |
| `FLASH_XZC_CB` | user | 1 | `tier_cache.cuh:249` | `8` |  |
| `FLASH_YARN` | user | 4 | `capi_load.inc:242` |  | [q35-ctx-1m] review L2 |
| `QE_CACHE_DIR` | user | 1 | `tier_disk.cuh:609` |  |  |
| `QE_COLL_TIMEOUT_MS` | user | 2 | `load_probe.cu:264` | `20000` |  |
| `QE_DECODE_CAL_MARGIN` | user | 1 | `capi_control.inc:949` | `0.05` |  |
| `QE_DECODE_CAL_NB` | user | 1 | `capi_control.inc:961` | `4` | batched leg: 4 sequences (0: none) |
| `QE_DECODE_CAL_ROUNDS` | user | 1 | `capi_control.inc:954` | `4` | QE_DECODE_CAL_ROUNDS (4) interleaved rounds of a P2P leg and a host leg, the median per path; host only whe... |
| `QE_DECODE_CAL_STEPS` | user | 1 | `capi_control.inc:948` | `12` |  |
| `QE_DECODE_CAL_WARM` | user | 1 | `capi_control.inc:948` | `3` |  |
| `QE_DNF_CHECK` | internal | 1 | `step_layer.cuh:252` | `0` |  |
| `QE_DNF_PREP2` | user | 2 | `step_layer.cuh:246` | `3` |  |
| `QE_HOST_BASE_GB` | user | 4 | `capi_load.inc:478` | `6.0` |  |
| `QE_HOST_DEVFLAG` | internal | 1 | `load_alloc.cuh:1073` | `1` |  |
| `QE_HOST_DEVSLOT` | internal | 2 | `load_alloc.cuh:1064` | `1` | (the test switch QE_HOST_DEVSLOT=0, host-mapped receive slots, is gone: host -> host copy nodes in the pref... |
| `QE_HOST_RESERVE_GB` | user | 5 | `capi_load.inc:477` | `-1.0` |  |
| `QE_HOST_STAGED` | internal | 1 | `load_alloc.cuh:1070` | `1` |  |
| `QE_HOST_XPULL` | internal | 2 | `load_alloc.cuh:1098` | `1` | their device pull slots (xpull, bpx03#21), outside allocs_: free_dhost frees them |
| `QE_HOST_XPULL_IDX` | internal | 1 | `step_layer.cuh:1166` | `1` | kind 2 (indexer keys): flags only. Each row block of k_idx_select reads its peers' rows once (no redundant... |
| `QE_LOAD_DROP` | user | 1 | `capi_load.inc:1291` | `1` | load-time page cache (QE_LOAD_DROP=0 off; also off with FLASH_WEIGHTS_COLD=0, which keeps the files' cache)... |
| `QE_P2P` | user | 6 | `capi_load.inc:916` | `1` | (variables, not setenv: the n-gram thread is running, issue #11) |
| `QE_RAM_WAIT_S` | user | 1 | `capi_load.inc:566` | `20.0` |  |
| `QE_REPLICA_ID` | user | 2 | `capi_load.inc:378` |  |  |
| `QE_REPLICA_SHARE` | user | 4 | `capi_load.inc:542` | `1` | [qwen4-replica] QE_REPLICA_SHARE=N (set by the router for each of its N workers): this engine plans 1/N of... |
| `QE_STEER` | user | 2 | `main.cpp:662` |  | steer.h |
| `QE_STEER_DIR` | user | 2 | `main.cpp:662` |  | steer.h |
| `QE_STEER_LAYERS` | user | 1 | `main.cpp:689` |  |  |
| `QE_STEER_MODE` | user | 1 | `main.cpp:688` |  |  |
| `QE_STEER_OFF` | user | 2 | `main.cpp:684` | `0` |  |
| `QE_STEER_SCALE` | user | 1 | `main.cpp:685` | `1.f` |  |
| `QE_STEER_VEC` | user | 1 | `main.cpp:681` |  |  |
| `QE_WIN_PIN_CAP_GB` | user | 2 | `capi_load.inc:517` | `0.0` |  |

628 switches (320 user-facing, 308 internal or test), 1042 reads.
