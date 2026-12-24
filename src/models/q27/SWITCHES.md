# Switches of q27 (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `FLASH_DYN_SLOTS` | user | 1 | `memory.inc:229` | `1` |  |
| `KVB_NOTAB` | internal | 1 | `capi.cpp:1171` |  |  |
| `KVB_XDIV` | internal | 1 | `capi.cpp:1168` | `0` |  |
| `QE_AB_PAR` | internal | 1 | `step.inc:45` | `1` |  |
| `QE_ADMIT_BY_LIMIT` | user | 1 | `kv_prefix.inc:156` | `1` |  |
| `QE_ADMIT_HEADROOM` | user | 1 | `kv_prefix.inc:148` | `8192` | 16384: 22 of 32 seqs on 2 GPUs |
| `QE_AHEAD_LOG` | internal | 1 | `step_launch.inc:798` | `0` | (q27_1card: why a single step is not queued ahead) |
| `QE_ARCHIVE_MIN` | internal | 2 | `engine_setup.inc:540` | `archive_min_` |  |
| `QE_ARCHIVE_PINNED` | internal | 1 | `engine_setup.inc:545` | `1` |  |
| `QE_ARCHIVE_SLAB_GB` | internal | 2 | `engine_setup.inc:547` | `4.0` |  |
| `QE_ARCHIVE_THP` | user | 1 | `kv_host.inc:179` | `1` | 2 MB pages (THP is madvise-only on this host): 4 KB pages made the registration ~11M pages for 43 GB and sl... |
| `QE_ARCHIVE_WAIT_S` | user | 1 | `kv_host.inc:119` | `30.0` |  |
| `QE_ARCH_DEMOTE` | user | 1 | `prefill_start.inc:395` | `1` | [q27-park-arch] the next turn of the archived conversation that replaced its last reply (a client that send... |
| `QE_ARCH_REPLY` | user | 1 | `prefill_start.inc:269` | `1` | the prompt leaves the slot's content: archive it first. Not when it leaves only inside the reply of the slo... |
| `QE_ARCH_SUBS` | user | 1 | `engine_setup.inc:541` | `arch_subs_` |  |
| `QE_AR_CE` | user | 2 | `prefill.inc:37` | `1` | no peer access (3 cards): the copy-engine all-reduce below is the deferred path (its sums land in the local... |
| `QE_AR_CEOF` | internal | 1 | `prefill.inc:56` | `0` | owner finish on the SM all-reduce (QE_AR_OWNFIN, off: slower) or on the copy-engine one (QE_AR_CEOF) (merge... |
| `QE_AR_OWNFIN` | internal | 1 | `prefill.inc:56` | `0` | owner finish on the SM all-reduce (QE_AR_OWNFIN, off: slower) or on the copy-engine one (QE_AR_CEOF) (merge... |
| `QE_ATTN_DEC8` | internal | 2 | `load.inc:601` | `1` |  |
| `QE_ATTN_DEC8D` | internal | 1 | `load.inc:601` | `2` |  |
| `QE_BATCH_MAXROWS` | internal | 1 | `step_launch.inc:507` | `64` | drafts per sequence. More than 8 sequences: as many rows per sequence as at 8 (rows / 8, at least 2 = one d... |
| `QE_BATCH_ROWS` | internal | 1 | `step_launch.inc:500` | `24` | rows per batched step (up to 8 sequences): 24 = 2 MTP drafts each at 8 sequences, +14% tok/s over 16 rows (... |
| `QE_BENCH_G0` | internal | 2 | `capi.cpp:461` | `6` | the real per-GPU grouping: 6 + 2 q heads (24 q heads / 4 kv heads split over 3 GPUs) QE_BENCH_G0=4: GPU1's... |
| `QE_BENCH_H` | internal | 1 | `capi.cpp:392` | `5120` | hidden size (QFN: 2560) |
| `QE_BENCH_NONORM` | internal | 1 | `capi.cpp:393` | `0` | QFN decode: plain add, no fused norm |
| `QE_BENCH_XH` | internal | 2 | `capi.cpp:425` | `0` |  |
| `QE_CKPT` | internal | 2 | `engine_setup.inc:174` | `ckpt_every_` | checkpoint spacing of a prompt's prefill (state saved every QE_CKPT tokens, multiple of 256) |
| `QE_CKPT_KEEP` | internal | 2 | `engine_setup.inc:184` | `ckpt_keep_` | a prefill keeps at most QE_CKPT_KEEP of its periodic / tail checkpoints (older ones are overwritten): a 200... |
| `QE_CTX_AUTO` | user | 1 | `drafter_dfl.inc:104` | `0` |  |
| `QE_D8_GLUQ` | user | 1 | `arch/gemm_d8.cu:534` | `1` |  |
| `QE_D8_MAX` | user | 1 | `arch/gemm_d8.cu:469` | `kD8MaxRows` |  |
| `QE_DBG_SKIP` | internal | 1 | `step_rows.inc:552` | `0` | QE_DBG_SKIP (timing experiments only, the results are wrong): bit 1 = deferred AR tail (one row kept, it ze... |
| `QE_DEC38_MAX` | internal | 1 | `step_rows.inc:476` | `kD8RsMax` |  |
| `QE_DECODE_CAL_K` | user | 1 | `step_calibrate.inc:55` | `3` |  |
| `QE_DECODE_CAL_MARGIN` | user | 1 | `step_calibrate.inc:43` | `0.05` |  |
| `QE_DECODE_CAL_PAUSE_MS` | user | 2 | `kv_host.inc:110` | `3000` | the slab in flight (a 4 GB memset + register: 0.6-2.4 s), at most QE_DECODE_CAL_PAUSE_MS (3000) |
| `QE_DECODE_CAL_ROUNDS` | user | 1 | `step_calibrate.inc:48` | `4` | QE_DECODE_CAL_ROUNDS (4) interleaved rounds of a P2P leg and a host leg, the median per path; host only whe... |
| `QE_DECODE_CAL_STEPS` | user | 1 | `step_calibrate.inc:42` | `12` |  |
| `QE_DECODE_CAL_WARM` | user | 1 | `step_calibrate.inc:42` | `3` |  |
| `QE_DEC_CHUNK_MIN` | internal | 2 | `load.inc:276` | `-1` |  |
| `QE_DEC_D8` | user | 1 | `engine_worker.h:797` | `17` |  |
| `QE_DEC_GEMM` | user | 1 | `engine_worker.h:790` | `33` |  |
| `QE_DFLASH` | user | 1 | `drafter_dfl.inc:15` |  |  |
| `QE_DF_ATTN_MMA` | user | 1 | `drafter_dflash.cu:695` | `1` | [q27-dfl-attn-mma] 0: the per-key warp loop |
| `QE_DF_BATCH` | user | 1 | `drafter_dfl.inc:37` | `workers_.size` | [q27-bdfl] QE_DF_BATCH = n: batched steps of up to n sequences draft with the block too (each needs its own... |
| `QE_DF_BROWS` | internal | 1 | `step_launch.inc:512` | `32` | [q27-bdfl] block-drafting steps verify the whole block per sequence (8 rows) up to QE_DF_BROWS rows (GEMV p... |
| `QE_DF_MTPKV` | internal | 2 | `drafter.cpp:542` | `1` | [q27-mtpkv-defer] the ring of deferred MTP KV rows (QE_DF_MTPKV_DEFER=0: block steps fill every step, as be... |
| `QE_DF_MTPKV_DEFER` | user | 1 | `drafter.cpp:542` | `1` | [q27-mtpkv-defer] the ring of deferred MTP KV rows (QE_DF_MTPKV_DEFER=0: block steps fill every step, as be... |
| `QE_DF_PLAIN` | user | 1 | `engine_setup.inc:7` | `1` |  |
| `QE_DF_RINGS` | internal | 2 | `drafter_dfl.inc:38` | `std` |  |
| `QE_DF_SIB` | user | 1 | `drafter_spec.inc:108` | `1` | (QE_DF_SIB=0: linear block steps) |
| `QE_DF_SIB_MAXPOS` | user | 1 | `step_launch.inc:61` | `1` | [q27-sib] no tree steps while the host reads the drafts (stop sequences: Seq::drafts / stop_risk; review L1... |
| `QE_DF_SIB_TW` | user | 1 | `drafter.cpp:666` | `0.5` | [q27-sib] single-sequence tree graphs: weak blocks become 4 drafts + 3 sibling leaves (QE_DF_SIB_TW: the th... |
| `QE_DF_TEST_OOM` | test | 1 | `drafter.cpp:528` | `-1` | test only: this card's load fails at its end |
| `QE_DF_TP` | internal | 3 | `drafter.cpp:108` | `1` | the MLP is split over the cards (QE_DF_TP=1, dfl_load): the largest card's share |
| `QE_DF_UNARY_EXACT` | user | 1 | `drafter.cpp:660` | `1` | [q27-dfl-unary] the selector's unary scores from the exact bf16 head rows (one card: the verify head's mapp... |
| `QE_DISK_CACHE` | user | 4 | `kv_disk.inc:297` |  |  |
| `QE_DISK_CACHE_GB` | user | 1 | `kv_disk.inc:300` | `200.0` |  |
| `QE_DISK_EAGER` | user | 1 | `kv_disk.inc:330` | `0` |  |
| `QE_DISK_EAGER_Q` | internal | 1 | `kv_disk.inc:331` | `8` |  |
| `QE_DNB_NK` | internal | 1 | `capi.cpp:1292` | `6` | (QE_DNB_*: other cards' shapes, e.g. 1 card 16 / 48) |
| `QE_DNB_NV` | internal | 1 | `capi.cpp:1292` | `16` | (QE_DNB_*: other cards' shapes, e.g. 1 card 16 / 48) |
| `QE_DN_AB` | internal | 1 | `attention_lsa.inc:292` | `1` |  |
| `QE_DN_CHUNK` | internal | 1 | `capi.cpp:633` | `"1"` |  |
| `QE_DN_CORE2_SINGLE` | internal | 1 | `capi.cpp:1442` | `0` |  |
| `QE_DN_DUMP` | internal | 1 | `step_graph.inc:88` | `0` |  |
| `QE_DN_LAZY` | internal | 1 | `load.inc:382` | `3` | lazy state writes of single-row steps (dn_lazy_of): state written every T-th step |
| `QE_DN_SINGLE_CPT` | internal | 1 | `capi.cpp:1441` | `-1` |  |
| `QE_DRAFTER` | user | 2 | `drafter_dfl.inc:7` |  |  |
| `QE_DRAFT_HEAD_W4` | internal | 1 | `load.inc:402` | `1` |  |
| `QE_DRAFT_VOCAB` | user | 1 | `engine_setup.inc:252` | `98304` | [q27-acc-head] 98,304 (was 65,536): the DFlash2 block drafter reaches the full vocabulary's acceptance (1 c... |
| `QE_DYN_SLOTS` | user | 1 | `memory.inc:229` | `env_int` |  |
| `QE_DYN_WARM_S` | user | 1 | `memory.inc:350` | `10.0` |  |
| `QE_DYN_WARM_TOKENS` | user | 1 | `memory.inc:351` | `4096` |  |
| `QE_EARLY_DEPTH` | internal | 1 | `step.inc:160` | `-1` |  |
| `QE_EARLY_FUSED` | user | 2 | `step.inc:161` | `true` |  |
| `QE_EARLY_GEMV` | user | 1 | `step.inc:148` | `0` |  |
| `QE_EARLY_RANKS` | internal | 1 | `step.inc:157` | `7` | GPUs using it |
| `QE_END_CUT` | internal | 2 | `engine_setup.inc:177` | `end_cut_` | prompt-end state one token before the end when at least QE_END_CUT tokens are prefilled (an identical promp... |
| `QE_GLU` | internal | 2 | `load.inc:251` | `glu_` |  |
| `QE_GRAPHS_BATCH` | internal | 1 | `load.inc:233` | `24` |  |
| `QE_GRAPHS_SPEC` | internal | 1 | `load.inc:232` | `64` | ~7 MB of VRAM per decode-step graph; GPU headroom after the slots is ~1 GB on a card that also drives a des... |
| `QE_GRAPH_RESERVE_MB` | user | 1 | `engine_setup.inc:619` | `128` |  |
| `QE_GRAPH_STATS` | internal | 1 | `step_rows.inc:405` | `0` |  |
| `QE_HEAD4R` | user | 1 | `engine_setup.inc:337` | `16` | none (a split would mix exact and INT8 values across the shards), and only when MemAvailable holds them wit... |
| `QE_HEAD_W8` | internal | 1 | `load.inc:475` | `1` | INT8 (group 128, like GGUF Q8_0) halves the largest per-token read; QE_HEAD_W8=0 keeps bf16 |
| `QE_HOST_BASE_GB` | user | 1 | `engine_setup.inc:486` | `6.0` |  |
| `QE_HOST_CE` | user | 1 | `prefill.inc:37` | `2` | no peer access (3 cards): the copy-engine all-reduce below is the deferred path (its sums land in the local... |
| `QE_HOST_RESERVE_GB` | user | 2 | `engine_setup.inc:485` | `-1.0` |  |
| `QE_KV4_STAGE16` | internal | 2 | `kv_pool.inc:80` | `0` |  |
| `QE_KVQ_EMU` | internal | 1 | `step_rows.inc:493` | `0` | quality gate only: QE_KVQ_EMU fake-quantises the main layers' K / V at the write (bf16 cache, QE_KV_FP8=0);... |
| `QE_KVQ_EMU_MTP` | internal | 1 | `step_rows.inc:493` | `0` | quality gate only: QE_KVQ_EMU fake-quantises the main layers' K / V at the write (bf16 cache, QE_KV_FP8=0);... |
| `QE_KVQ_SINK` | internal | 1 | `step_rows.inc:495` | `0` |  |
| `QE_KV_ARCHIVE_GB` | user | 4 | `engine_setup.inc:320` | `32.0` |  |
| `QE_KV_BITS` | user | 1 | `load.inc:247` | `8` |  |
| `QE_KV_FP8` | user | 3 | `engine_setup.inc:142` | `1` | KV or a bf16 MTP cache (QE_KV_FP8=0 / QE_MTP_FP8=0) go through attention() per sequence |
| `QE_KV_PERIOD` | internal | 2 | `engine_setup.inc:123` | `kvs_.period` |  |
| `QE_KV_SCALES` | user | 3 | `kv_disk.inc:308` |  | FP8 KV scales from a side file |
| `QE_KV_SPLIT` | user | 1 | `engine_setup.inc:122` |  |  |
| `QE_KV_SPLIT_FILE` | internal | 2 | `kv_plan.inc:161` |  |  |
| `QE_KV_XDIV` | internal | 2 | `load.inc:277` | `ash_.xdiv` |  |
| `QE_KV_XSKIP` | internal | 2 | `load.inc:278` | `ash_.xskip` |  |
| `QE_LKB` | internal | 1 | `drafter_spec.inc:18` | `1` | batched steps: a history per slot (QE_LKB=0: off) |
| `QE_LKB_CHECK` | internal | 1 | `step_launch.inc:289` | `0` |  |
| `QE_LKB_EMA_MIN` | internal | 1 | `step_launch.inc:679` | `2.f` |  |
| `QE_LKB_HOLD` | internal | 1 | `kv_plan.inc:274` | `lkb_hold_` | steps without a find before MTP again |
| `QE_LKB_MIN` | internal | 1 | `kv_plan.inc:275` | `lkb_min_` | fewest lookup drafts worth a step |
| `QE_LKB_MUL` | internal | 1 | `step_launch.inc:358` | `1.5f` |  |
| `QE_LKB_Q` | internal | 1 | `step_launch.inc:359` | `1` |  |
| `QE_LKB_ROWS` | internal | 1 | `kv_plan.inc:273` | `lkb_rows_` | rows a batched step may grow to |
| `QE_LKB_STATS` | internal | 1 | `step_launch.inc:704` | `0` |  |
| `QE_LK_LMAX` | internal | 2 | `kv_plan.inc:270` | `kMaxLookupK` |  |
| `QE_LK_MIN` | user | 1 | `kv_plan.inc:269` | `24` | shorter matches: MTP drafts as well (k up to 7) |
| `QE_LL` | internal | 2 | `load.inc:642` | `use_ll_` |  |
| `QE_LL16` | internal | 1 | `step.inc:156` | `1` |  |
| `QE_LOAD_DROP` | user | 2 | `engine_setup.inc:322` |  |  |
| `QE_LOOKUP` | user | 1 | `kv_plan.inc:199` | `1` | QE_LOOKUP=0: off |
| `QE_LSA` | user | 4 | `engine_setup.inc:274` |  | LSA refusals before anything is allocated: one behaviour (off, the reason on stdout) |
| `QE_LSA_BENCH_RUNS` | internal | 1 | `capi.cpp:1884` | `0` | more runs; res[3] = the first run's hash, res[4] = runs that differ from it, res[5] = rows with a duplicate |
| `QE_LSA_BENCH_TIES` | internal | 2 | `capi.cpp:1839` | `0` | QE_LSA_BENCH_TIES=N: N bit-identical centroids right below 100 best ones, so the exact fallback (QE_LSA_FOR... |
| `QE_LSA_CHECK` | internal | 1 | `attention_lsa.inc:132` | `0` | debug: every card's device counts = the host ones |
| `QE_LSA_DEC_MIN` | user | 1 | `attention_lsa.inc:59` | `196608` |  |
| `QE_LSA_DUMP` | internal | 2 | `attention_lsa.inc:240` |  |  |
| `QE_LSA_DUMP_LAYERS` | internal | 1 | `step_rows.inc:563` |  |  |
| `QE_LSA_DUMP_POS` | internal | 2 | `attention_lsa.inc:241` | `-1` |  |
| `QE_LSA_FASTSEL` | user | 1 | `attention_lsa.cu:1439` | `1` |  |
| `QE_LSA_FB_NSPLIT` | internal | 1 | `attention_lsa.cu:1460` | `kLsaFbSplit` | (bench: slices per row) |
| `QE_LSA_FB_SPLIT` | user | 1 | `attention_lsa.cu:1459` | `1` | the exact fallback: decode (few rows) splits each failing row's scores over kLsaFbSplit SMs; prefill runs t... |
| `QE_LSA_FORCE_FALLBACK` | internal | 1 | `attention_lsa.cu:1455` | `0` | bench: every sampled row takes the fallback |
| `QE_LSA_MODE` | user | 1 | `attention_lsa.inc:74` |  |  |
| `QE_LSA_PF_MIN` | user | 1 | `attention_lsa.inc:58` | `65536` | per-length switches: below these positions the dense kernels are faster (and exact) |
| `QE_LSA_QK16` | user | 1 | `attention_lsa.cu:1525` | `0` | fp16-acc Q K^T: no faster, 2x the error |
| `QE_LSA_SEL_ROWS` | user | 1 | `attention_lsa.inc:77` | `64` | v1 path rows, fallback score rows |
| `QE_LSA_STATS` | user | 1 | `prefill_chunk.inc:84` | `0` |  |
| `QE_LSA_TC` | user | 1 | `attention_lsa.cu:1488` | `1` |  |
| `QE_MAX_SEQS` | user | 3 | `drafter_dfl.inc:80` | `default_slots` |  |
| `QE_MTP_ADAPT` | internal | 2 | `engine_setup.inc:171` | `adapt_` |  |
| `QE_MTP_FILE` | user | 4 | `engine_setup.inc:154` |  | QE_MTP_FILE: another MTP head (e.g. a fine-tuned one), same tensor names |
| `QE_MTP_FP8` | internal | 3 | `engine_setup.inc:143` | `1` |  |
| `QE_MTP_SCALE` | internal | 1 | `engine_worker.h:589` | `1.f` |  |
| `QE_MTP_VOCAB` | user | 1 | `engine_setup.inc:253` | `65536` |  |
| `QE_MTP_W4` | internal | 1 | `load.inc:173` | `1` |  |
| `QE_MTP_WINDOW` | internal | 1 | `drafter_mtp.inc:8` | `-1` |  |
| `QE_MTP_WINDOW2` | internal | 1 | `drafter_mtp.inc:8` | `env_int` |  |
| `QE_OVERLAP_MIN` | internal | 1 | `drafter_mtp.inc:140` | `kOverlapMin` |  |
| `QE_PATTN_KSC` | internal | 1 | `capi.cpp:969` | `1` |  |
| `QE_PATTN_KVW` | internal | 2 | `capi.cpp:974` | `32768` |  |
| `QE_PATTN_KVW2` | internal | 2 | `capi.cpp:982` | `16384` |  |
| `QE_PATTN_QF` | internal | 1 | `capi.cpp:991` | `1` |  |
| `QE_PIN_WAIT_S` | user | 1 | `engine_setup.inc:190` | `60` | retried for up to QE_PIN_WAIT_S (60) seconds, with the largest processes in the log |
| `QE_PKP_TRACE` | internal | 2 | `capi.cpp:1002` |  |  |
| `QE_POOL_GROW_FRAC` | internal | 1 | `kv_plan.inc:403` | `0.25` |  |
| `QE_POOL_HEADROOM` | internal | 1 | `kv_plan.inc:402` | `4096` | 16384: 32 regions > 2-GPU pool |
| `QE_POOL_LOG` | internal | 2 | `engine_setup.inc:543` | `0` |  |
| `QE_POOL_MIN_HEAD` | user | 1 | `kv_plan.inc:413` | `2048` |  |
| `QE_POOL_TOKENS` | user | 1 | `kv_plan.inc:15` | `SIZE_MAX` |  |
| `QE_PREFILL_INT8` | internal | 1 | `load.inc:398` | `1` |  |
| `QE_PREFILL_OVERLAP` | internal | 1 | `prefill_chunk.inc:36` | `1` |  |
| `QE_PREFILL_TAIL` | internal | 1 | `prefill_start.inc:674` | `32` | a chunk just past a multiple of 256 rows costs a whole extra block of the prefill GEMMs (1036 tokens: 309 m... |
| `QE_PREFIX_GB` | user | 4 | `engine_setup.inc:320` | `8.0` |  |
| `QE_PROF_AT` | internal | 1 | `prefill_start.inc:677` | `-1` | debug: nsys --capture-range=cudaProfilerApi on one chunk |
| `QE_RAM_WAIT_S` | user | 1 | `engine_setup.inc:526` | `20.0` |  |
| `QE_RESERVE_GB` | user | 3 | `drafter_dfl.inc:93` |  |  |
| `QE_SHARE_PREFIX` | user | 2 | `engine_setup.inc:542` | `share_prefix_` |  |
| `QE_SLOTS` | user | 2 | `drafter_dfl.inc:85` |  |  |
| `QE_SLOT_FIT_LOG` | user | 1 | `kv_plan.inc:56` | `0` |  |
| `QE_SLOT_LAZY` | user | 1 | `memory.inc:228` | `1` |  |
| `QE_SNAPSHOTS` | user | 2 | `engine_setup.inc:395` | `max_snaps_` |  |
| `QE_SNAP_ASYNC` | user | 2 | `engine_control.inc:210` | `1` | [q27-snapasync] the copy runs beside the next step of this slot (QE_SNAP_ASYNC=0: synchronous, as before) |
| `QE_SNAP_CKPT_RESERVE` | internal | 2 | `engine_setup.inc:399` | `snap_reserve0_` |  |
| `QE_SNAP_DEMOTE` | user | 1 | `engine_control.inc:226` | `1` |  |
| `QE_SPEC_COST` | internal | 1 | `engine_setup.inc:172` |  |  |
| `QE_SPLIT` | user | 3 | `engine_setup.inc:111` |  | relative per-GPU work, e.g. "1,1.04,0.98" |
| `QE_TAIL_CKPT` | internal | 2 | `engine_setup.inc:181` | `tail_ckpt_` | tail checkpoints: in the last QE_TAIL_CKPT tokens of a prompt, a checkpoint at chunk boundaries at least kC... |
| `QE_TEST_D8_PF` | test | 1 | `step.inc:8` | `0` | [q27-rows] test only (QE_TEST_D8_PF=1): a 17..48-row prompt chunk runs the batched step's matmul rules (row... |
| `QE_TEST_GRAPH_OOM` | test | 1 | `step_graph.inc:117` | `0` | test: this path on rank 0 as if no graph could be built |
| `QE_TEST_SLOT_MAP_FAIL` | test | 1 | `memory.inc:264` | `0` | (tests: every fail_n-th grow refused after the pool shrank) |
| `QE_TEST_UNPARK_MISS` | test | 1 | `kv_park.inc:233` | `0` | test: the held state does not serve |
| `QE_TIMING` | internal | 1 | `prefill_start.inc:240` | `0` | QE_TIMING=1: one line per start with the time of each phase (slot choice, archiving the slot's previous con... |
| `QE_TOKEN_RANK_FILE` | user | 2 | `engine_setup.inc:254` |  |  |
| `QE_UNPARK_CHUNK` | user | 1 | `kv_park.inc:214` | `4096` |  |
| `QE_VRAM_ADAPT` | user | 2 | `engine_setup.inc:363` | `1` | the load's staging buffers (their room goes to the slots / the pool); QE_VRAM_ADAPT=0: kept, as before |
| `QE_VRAM_CHECK_MS` | user | 1 | `memory.inc:23` | `200` |  |
| `QE_VRAM_CHUNK_MB` | user | 1 | `kv_pool.inc:269` | `64` |  |
| `QE_VRAM_LOW_MB` | user | 2 | `memory.inc:9` | `384` |  |
| `QE_VRAM_TARGET_MB` | user | 2 | `memory.inc:9` | `1024` |  |
| `QE_WIN_PIN_CAP_GB` | user | 2 | `engine_setup.inc:517` | `0.0` |  |
| `QE_YARN` | user | 3 | `engine_setup.inc:86` |  |  |

188 switches (88 user-facing, 100 internal or test), 263 reads.
