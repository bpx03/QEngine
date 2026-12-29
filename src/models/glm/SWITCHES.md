# Switches of glm (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `GLM_ADMIT_BG_BLOCKS` | internal | 1 | `tier_coord.cuh:101` | `2` |  |
| `GLM_ADMIT_CAP` | internal | 1 | `tier_coord.cuh:92` | `64` |  |
| `GLM_ADMIT_EFF` | internal | 1 | `tier_coord.cuh:98` | `1` | round 13 default: the lane-cost model counts only cold experts with a row above tau (GLM_ADMIT_EFF=0 off) |
| `GLM_ADMIT_EFFI` | internal | 1 | `tier_coord.cuh:97` | `1` | round 14 default: skip-only cold experts get no in-step place (GLM_ADMIT_EFFI=0 off) |
| `GLM_ADMIT_HOT_US` | internal | 1 | `tier_coord.cuh:105` | `150.0` |  |
| `GLM_ADMIT_ICAP` | internal | 1 | `tier_coord.cuh:96` | `MXE` | negative = 0 |
| `GLM_ADMIT_LCAP` | internal | 1 | `tier_coord.cuh:93` | `MXE` | admissions per request (PCIe time per layer) |
| `GLM_ADMIT_MARGIN` | internal | 1 | `tier_coord.cuh:60` | `0.5` |  |
| `GLM_ADMIT_PAR` | internal | 1 | `tier_coord.cuh:99` | `1` |  |
| `GLM_ADMIT_RULE` | internal | 1 | `tier_coord.cuh:100` | `2` |  |
| `GLM_ADMIT_TG_US` | internal | 1 | `tier_coord.cuh:103` | `18.0` |  |
| `GLM_ADMIT_TL_US` | internal | 1 | `tier_coord.cuh:104` | `170.0` | round 16: 95 -> 170 (measured lane ~115 us/expert + tail; alternated fixed-text pair -0.5..-2.0 %) |
| `GLM_ADMIT_TP_US` | internal | 1 | `tier_coord.cuh:102` | `190.0` |  |
| `GLM_ADMSTAT` | internal | 1 | `step_release.cuh:175` | `0` | round 14: in-step / background admissions per step, skip-only ones. Review r14 L6: under EFFI the in-step s... |
| `GLM_ARC` | user | 1 | `kv_snap.cu:152` | `1` |  |
| `GLM_ARC_CHK` | internal | 1 | `kv_snap.cu:153` | `0` |  |
| `GLM_ARC_GB` | user | 2 | `kv_snap.cu:157` |  | (release track: QE_KV_ARCHIVE_GB, the other models' archive budget, applies when GLM_ARC_GB is not set) (QE... |
| `GLM_ARC_PAGE` | internal | 1 | `kv_snap.cu:154` | `arc_page` |  |
| `GLM_AR_CE` | internal | 1 | `load.cuh:336` | `2` | round 24: copy-engine all-reduce for the overlapped prefill all-reduces (2, default: 32K -2.9 % with the pa... |
| `GLM_AR_LL` | internal | 2 | `tier_coord.cuh:77` | `1` |  |
| `GLM_AR_LL12` | internal | 1 | `tier_coord.cuh:80` | `1` |  |
| `GLM_AR_P2P` | internal | 4 | `step_layer.cuh:194` | `1` |  |
| `GLM_AR_ROWS` | internal | 1 | `load.cuh:394` | `4096` | round 20: 8192 = one all-reduce block (one owned range) per part |
| `GLM_BG_BOUND` | internal | 1 | `tier_coord.cuh:139` | `16` | round 11: up to 16 background admission copies per step deferred to the step boundary (DMA + untile next to... |
| `GLM_BG_BOUND_BLK` | internal | 1 | `tier_coord.cuh:140` | `24` |  |
| `GLM_BG_BOUND_DMA` | internal | 1 | `tier_coord.cuh:141` | `1` |  |
| `GLM_BG_DEBUG` | internal | 1 | `tier_coord.cuh:160` | `0` |  |
| `GLM_BG_PERL` | internal | 1 | `tier_coord.cuh:143` | `1` |  |
| `GLM_BG_SYNC` | internal | 1 | `tier_coord.cuh:148` | `0` |  |
| `GLM_BG_WAITL` | internal | 2 | `tier_coord.cuh:143` | `3` |  |
| `GLM_BND_DBG` | internal | 1 | `kernels/hc_boundary.cuh:141` |  |  |
| `GLM_CALLER_CPU` | internal | 1 | `load.cuh:48` | `hcpu.caller` | round 11: the owner runs card 0 and spins in cudaStreamSynchronize for the whole step; unpinned it landed o... |
| `GLM_CALLER_STEP` | internal | 1 | `load.cuh:51` | `0` |  |
| `GLM_CHAIN_RAW` | internal | 1 | `tier_coord.cuh:73` | `0` |  |
| `GLM_CHUNK` | internal | 1 | `load.cuh:320` | `pf_pn` | round 10: windows up to 64K rows with the parts (per-row window state ~130 KB, attention scratch per part) |
| `GLM_CK` | user | 2 | `kv_snap.cu:138` | `1` |  |
| `GLM_CK_ANS` | internal | 1 | `kv_snap.cu:753` | `1` |  |
| `GLM_CK_DIV_MIN` | internal | 1 | `kv_snap.cu:148` | `ck_div_min` |  |
| `GLM_CK_HINT_MIN` | internal | 1 | `kv_snap.cu:147` | `ck_hint_min` |  |
| `GLM_CK_LOG` | internal | 1 | `kv_snap.cu:151` | `0` |  |
| `GLM_CK_N` | internal | 1 | `kv_snap.cu:146` | `ck_max` |  |
| `GLM_CK_TAIL` | internal | 1 | `kv_snap.cu:149` | `ck_tail` |  |
| `GLM_CK_TAIL_MIN` | internal | 1 | `kv_snap.cu:150` | `ck_tail_min` |  |
| `GLM_CK_WIN` | internal | 1 | `kv_snap.cu:140` | `1` |  |
| `GLM_CONF_LOG` | internal | 1 | `tier_coord.cuh:168` |  | opt-in: GPU-bound today (two passes ~25 ms GPU-only vs lane ~21 ms) |
| `GLM_CONF_TAU` | internal | 1 | `tier_coord.cuh:135` | `0.7` | 0: fixed k |
| `GLM_CONVS` | user | 3 | `capi.cpp:249` | `8` |  |
| `GLM_COORD_CPU` | internal | 1 | `tier_coord.cuh:174` | `hcpu.coord` |  |
| `GLM_CPU_FIRST` | user | 2 | `tier_coord.cuh:47` |  |  |
| `GLM_CPU_ISA` | user | 1 | `tier_lane.cpp:86` |  |  |
| `GLM_CPU_PF` | internal | 2 | `tier_lane_isa.cpp:44` | `0` |  |
| `GLM_CPU_THREADS` | user | 2 | `tier_coord.cuh:47` |  |  |
| `GLM_DEFER_MIN` | internal | 1 | `tier_coord.cuh:118` | `0` |  |
| `GLM_DEFER_W` | internal | 1 | `tier_coord.cuh:117` | `0.0` |  |
| `GLM_DELAY` | internal | 1 | `tier_coord.cuh:149` |  |  |
| `GLM_DET` | internal | 1 | `tier_coord.cuh:233` | `1` |  |
| `GLM_DRAFT_BAL` | internal | 1 | `load_worker.cuh:357` | `1` | round 21 [glm-r21-dvbal] (GLM_DRAFT_BAL, default 1): the list round-robin over the cards (each reads ~1/3 o... |
| `GLM_DRAFT_VOCAB` | user | 2 | `load_util.cuh:44` |  |  |
| `GLM_DSP` | internal | 2 | `tier_lane_isa.cpp:45` | `unset` | LOSSY opt-in |
| `GLM_ECOLS` | user | 2 | `load.cuh:153` | `unset` |  |
| `GLM_EGROUPS` | user | 3 | `load.cuh:153` | `unset` |  |
| `GLM_FUSE_BND` | internal | 1 | `tier_coord.cuh:133` | `1` |  |
| `GLM_FUSE_COMMIT` | internal | 1 | `tier_coord.cuh:166` | `1` |  |
| `GLM_FUSE_KDA` | internal | 1 | `tier_coord.cuh:134` | `1` | opt-in: ~1.5 us per layer, within noise |
| `GLM_G4_U8` | internal | 2 | `kernels/step_w8a8.cuh:210` |  | round 13: U = 4 by default, capped at 128 registers (MB = 2). Bit-identical to U = 8. Verify T=3 (glm_kbenc... |
| `GLM_GRAPH` | internal | 1 | `tier_coord.cuh:59` | `1` |  |
| `GLM_GU3` | internal | 1 | `load.cuh:223` | `1` |  |
| `GLM_HOG` | internal | 1 | `tier_coord.cuh:151` |  |  |
| `GLM_IDX_DEC` | internal | 3 | `kernels/attention_indexer.cuh:222` |  | at load |
| `GLM_IDX_GRID` | internal | 1 | `kernels/attention_indexer.cuh:238` |  | blocks per row; round 26 default 64 (ctx 163,840: -41 / -26 us per verify at 25 / 8K positions, exact), 0 =... |
| `GLM_IDX_SKIP` | internal | 1 | `tier_coord.cuh:132` | `1` | round 27 (D4 b) |
| `GLM_IDX_SPLIT` | user | 1 | `load.cuh:345` | `1` |  |
| `GLM_IDX_TC` | internal | 1 | `attention_mla.cuh:32` | `1` |  |
| `GLM_IDX_VLIM` | internal | 1 | `kernels/attention_indexer.cuh:243` |  | both kernels sit in the captured step and pick the step by its depth on the device: k_idx_score up to vlim... |
| `GLM_IGNORE_EOS` | internal | 1 | `step_release.cuh:154` | `0` | round 14, bench only: fixed output length (same-length speed pairs). generate() only, not generate2() |
| `GLM_KDA_CFG` | internal | 1 | `kernels/attention_kda.cuh:325` |  |  |
| `GLM_KDA_INT4` | internal | 1 | `load_worker.cuh:143` | `1` | round 9: GPTQ INT4 KDA projections when the checkpoint carries the codes (GLM_KDA_INT4=0: INT8 of the BF16) |
| `GLM_KDA_PK` | internal | 1 | `kernels/attention_kda.cuh:340` |  |  |
| `GLM_KDA_PTR` | internal | 1 | `tier_coord.cuh:165` | `1` |  |
| `GLM_KDA_W4F` | internal | 3 | `kernels/format_int8.cuh:93` |  |  |
| `GLM_KV` | user | 1 | `load.cuh:121` |  | [glm-kv-bits] row form of the K/V cache: bf16, fp8, k4, or the bits 16 / 8 / 4 (default: bf16); an unknown... |
| `GLM_LANE_BTOUCH` | internal | 1 | `tier_lane.cpp:218` |  |  |
| `GLM_LANE_CPUS` | user | 2 | `tier_coord.cuh:47` |  |  |
| `GLM_LANE_DEFER` | user | 1 | `tier_coord.cuh:108` | `0` | round 15 gate (lossy); 2 = exact check of the plumbing |
| `GLM_LANE_STEAL` | internal | 1 | `tier_lane.cpp:217` |  |  |
| `GLM_LAYERS` | internal | 1 | `load.cuh:114` | `NL` |  |
| `GLM_LFU_DECAY` | internal | 1 | `tier_coord.cuh:58` | `0.99` |  |
| `GLM_LOOKUP` | user | 1 | `tier_coord.cuh:63` | `0` | 3 trigram drafts: slower on the standard set (4-row unions) |
| `GLM_MARGIN_MB` | user | 1 | `load.cuh:453` | `300` |  |
| `GLM_MAX_CTX` | user | 1 | `capi.cpp:169` |  |  |
| `GLM_MEMLOG` | internal | 1 | `step_release.cuh:258` | `0` |  |
| `GLM_MLA_DTC` | internal | 1 | `tier_coord.cuh:130` | `24` |  |
| `GLM_MLA_PAGE` | internal | 1 | `load.cuh:117` | `mla_pg` | pages follow one sequence's position: GLM_SEQS=2 keeps the per-layer arrays |
| `GLM_MLA_POS` | internal | 1 | `load.cuh:115` | `1` | round 26 ([glm-p3-mlapos]); the |
| `GLM_MLA_SPLIT` | internal | 1 | `tier_coord.cuh:129` | `1` |  |
| `GLM_MLA_SPTC` | internal | 2 | `attention_mla.cuh:108` | `1` | round 10: consecutive fallback blocks go out as one launch after the loop (a 64-CTA grid per block left mos... |
| `GLM_MLA_TC` | internal | 1 | `attention_mla.cuh:71` | `1` | tensor cores: per block of queries, GEMMs over the union of their keys |
| `GLM_MLA_TC_PREC` | internal | 2 | `kernels/attention_mla.cuh:648` | `3` | bit 0: Q lo, bit 1: P lo |
| `GLM_MLA_UBF` | internal | 3 | `load_worker.cuh:118` | `1` | prefill: fp32 wuk / wuv of one layer |
| `GLM_MLA_UCAP` | internal | 1 | `memory_acts.cuh:55` | `8192` |  |
| `GLM_MTP` | user | 1 | `load.cuh:304` | `1` | GLM_MTP=0: no reply drafts (spec_start), and a prompt does not write the MTP layer's rows. The server sets... |
| `GLM_MTP_COUNT` | internal | 1 | `load.cuh:306` | `0` |  |
| `GLM_MTP_DEV` | internal | 1 | `tier_coord.cuh:76` | `1` | round 19 [glm-mtp-dev]: the draft chain on the device (needs graphs, the P2P all-reduce and one sequence) (... |
| `GLM_MTP_DEV_CHK` | internal | 1 | `tier_coord.cuh:78` | `0` |  |
| `GLM_MTP_FILE` | user | 1 | `load.cuh:205` |  | tuned MTP non-expert weights (same names) shadow the checkpoint |
| `GLM_MTP_Q4` | internal | 1 | `load_worker.cuh:319` | `0` |  |
| `GLM_NGPU` | user | 1 | `load.cuh:125` |  |  |
| `GLM_OWN_AGB` | internal | 1 | `prefill_owner.cuh:106` | `32` |  |
| `GLM_OWN_AGB_OV` | internal | 1 | `prefill_owner.cuh:106` | `4` |  |
| `GLM_OWN_LA` | internal | 1 | `load.cuh:327` | `0` |  |
| `GLM_OWN_PRE_OV` | internal | 1 | `load.cuh:326` | `0` |  |
| `GLM_OWN_SIDE` | internal | 1 | `load.cuh:328` | `1` |  |
| `GLM_P2P` | user | 2 | `load.cuh:396` | `1` |  |
| `GLM_PFSTAT` | internal | 5 | `load.cuh:344` | `0` |  |
| `GLM_PF_CANCEL_MID` | user | 1 | `load.cuh:322` | `1` | [glm-rel3-cancel] 0: a cancel stops at window starts only |
| `GLM_PF_CHUNK` | internal | 1 | `tier_lane.cpp:216` |  |  |
| `GLM_PF_EARLY` | internal | 1 | `tier_coord.cuh:82` | `1` | round 13: default at tau 0.10 (+1.5 %); GLM_PF_EARLY=0 off. Review r13b L5: in the opt-in wave / pair |
| `GLM_PF_EDGE` | internal | 1 | `load.cuh:310` | `2048` |  |
| `GLM_PF_F16` | internal | 1 | `load.cuh:333` | `1` |  |
| `GLM_PF_GATE_MIN` | user | 2 | `capi.cpp:774` | `8192` | ungated: the whole prompt in this call (also short prompts, GLM_PF_GATE_MIN rows, default 8192, which take... |
| `GLM_PF_GUB` | internal | 1 | `load.cuh:315` | `8` |  |
| `GLM_PF_HEAD` | internal | 1 | `load.cuh:316` | `0` |  |
| `GLM_PF_KEEP_MIN` | internal | 1 | `kv_snap.cu:700` | `0` | [glm-rel3-cancel] the first call of a live continuation saves its start for a cancel (GLM_PF_KEEP_MIN rows)... |
| `GLM_PF_KOV` | internal | 1 | `load.cuh:314` | `1` |  |
| `GLM_PF_KRHI` | internal | 1 | `load_worker.cuh:413` | `1` |  |
| `GLM_PF_LANE_MAXT` | internal | 1 | `load.cuh:331` | `4096` |  |
| `GLM_PF_LANE_ROWS` | internal | 1 | `load.cuh:330` | `16` | round 20: default 16 (gate 3: 1K -24 %, closer to the bf16 path); 0 = off |
| `GLM_PF_LAST1` | internal | 1 | `tier_coord.cuh:232` | `1` |  |
| `GLM_PF_MAX` | internal | 2 | `step_spec.cuh:490` | `pf_max` |  |
| `GLM_PF_MHC2` | internal | 1 | `load.cuh:312` | `1` |  |
| `GLM_PF_MM` | internal | 1 | `load.cuh:324` | `1` |  |
| `GLM_PF_MOEN` | internal | 1 | `moe_prefill8.cu:1012` | `1` |  |
| `GLM_PF_MTPFULL` | internal | 1 | `load.cuh:342` | `0` | r12: full MTP prefill pass (off-switch of F5) |
| `GLM_PF_OV` | internal | 1 | `load.cuh:321` | `1` |  |
| `GLM_PF_OWN` | internal | 1 | `load.cuh:325` | `0` | round 20: opt-in (exact with GLM_ROUTER_RB; 32K -3 % at load 12-20, 8K level) |
| `GLM_PF_PART` | internal | 1 | `load.cuh:309` | `8192` |  |
| `GLM_PF_PN` | internal | 1 | `load.cuh:308` | `1` |  |
| `GLM_PF_RING` | internal | 1 | `load.cuh:317` | `128` |  |
| `GLM_PF_RING_EARLY` | internal | 1 | `load.cuh:318` | `-1` | -1: by window size // 32K 3,278 -> 3,293, 8K 2,403 -> 2,316 (event overhead per expert): opt-in |
| `GLM_PF_RLK` | internal | 1 | `load.cuh:338` | `1` | round 27 (P4 b): prefill MoE row lists by a zero-copy kernel |
| `GLM_PF_SKIPLENT` | internal | 1 | `load.cuh:311` | `0` |  |
| `GLM_PF_SLICE_MS` | user | 1 | `capi.cpp:409` |  | (read per call: the check tool switches it) |
| `GLM_PF_SPB` | internal | 1 | `load.cuh:313` | `1` |  |
| `GLM_PF_SS` | internal | 1 | `load.cuh:323` | `1` |  |
| `GLM_PF_TAU` | internal | 1 | `tier_coord.cuh:71` | `0.0` | round 17 (coordinator, lossy budget): the prefill is lossless by default. The tau 0.10 skip in a long promp... |
| `GLM_PF_UBATCH` | internal | 1 | `load.cuh:343` | `1` | r12: batched MLA unions (one sync per call) |
| `GLM_PF_UBF` | internal | 1 | `load.cuh:332` | `1` |  |
| `GLM_PF_W16` | internal | 1 | `load.cuh:340` | `1` | gate: TF and 47K on the floor |
| `GLM_PF_W16B` | internal | 1 | `load.cuh:341` | `1` |  |
| `GLM_PF_W8` | internal | 2 | `load.cuh:320` | `1` | round 10: windows up to 64K rows with the parts (per-row window state ~130 KB, attention scratch per part) |
| `GLM_POOL` | internal | 1 | `load.cuh:19` | `1` |  |
| `GLM_POOL_CPUS` | internal | 1 | `load.cuh:53` |  |  |
| `GLM_PREEMPT_MS` | user | 2 | `capi.cpp:563` | `-1.0` |  |
| `GLM_PREFETCH` | internal | 2 | `step_spec.cuh:491` | `1` |  |
| `GLM_PRIOR` | user | 1 | `tier_coord.cuh:182` |  |  |
| `GLM_PROF_DEC` | internal | 1 | `step_release.cuh:139` | `0` |  |
| `GLM_RESEED_ASYNC` | internal | 1 | `memory_lend.cuh:109` | `1` |  |
| `GLM_ROUTER_RB` | internal | 1 | `load.cuh:329` | `0` |  |
| `GLM_SEL2` | internal | 3 | `kernels/attention_indexer_select.cuh:289` |  |  |
| `GLM_SEQS` | user | 2 | `load.cuh:115` | `1` | round 26 ([glm-p3-mlapos]); the |
| `GLM_SIDE` | internal | 1 | `tier_coord.cuh:107` | `1` |  |
| `GLM_SKIPDUMP` | internal | 1 | `tier_coord.cuh:167` |  | round 17 gate |
| `GLM_SKIP_TAU` | internal | 1 | `tier_coord.cuh:65` | `0.10` |  |
| `GLM_SLICE_MS` | user | 2 | `capi.cpp:557` | `2000.0` |  |
| `GLM_SLICE_X` | user | 2 | `capi.cpp:558` | `8.0` |  |
| `GLM_SLOTCHK` | internal | 1 | `tier_coord.cuh:150` | `0` |  |
| `GLM_SLOTS` | user | 1 | `load.cuh:459` | `1` |  |
| `GLM_STAMP` | internal | 4 | `tier_coord.cuh:30` | `0` |  |
| `GLM_STAMP_DUMP` | internal | 2 | `step_spec.cuh:176` |  |  |
| `GLM_STEP_CAP` | internal | 2 | `capi.cpp:636` | `unset` |  |
| `GLM_STEP_GAP_US` | internal | 1 | `step_release.cuh:156` | `0` | round 25 (gate of [glm-p3-ahead]): host time between steps as the server spends it (busy, us; 0 = none) |
| `GLM_TAU_ALL` | internal | 1 | `tier_coord.cuh:227` | `0` | round 17 gate: the skip rule without residency (KL gate only) |
| `GLM_THP` | internal | 3 | `load.cuh:234` | `1` | round 8: 2 MB pages, pre-faulted below (GLM_THP=0: 4 KB) |
| `GLM_W8A8` | internal | 3 | `load_worker.cuh:320` | `1` | r12 // round 11: draft-only INT4 copies (lm_head slice + MTP eh); verify untouched; |
| `GLM_WARM` | user | 2 | `capi.cpp:181` | `4096` | 4K covers 32K: 8.32 vs 8.30 s (r25 wm0) |
| `GLM_WAVE` | internal | 1 | `tier_coord.cuh:106` | `0` |  |
| `GLM_WAVE_A` | internal | 1 | `tier_coord.cuh:169` | `1` |  |
| `GLM_XG_OLD` | internal | 2 | `kernels/moe_gemv.cuh:298` |  | off-switch: round-21 glu / sum |
| `QE_KV_ARCHIVE_GB` | user | 2 | `kv_snap.cu:157` | `unset` | (release track: QE_KV_ARCHIVE_GB, the other models' archive budget, applies when GLM_ARC_GB is not set) (QE... |
| `QE_P2P` | user | 2 | `load.cuh:416` | `1` | review L3 |

180 switches (33 user-facing, 147 internal or test), 235 reads.
