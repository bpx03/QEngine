# Switches of inkling (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `FLASH_DYN_SLOTS` | user | 2 | `capi.cpp:152` |  |  |
| `INK_1C8` | internal | 2 | `load.inc:111` | `unset` | [ink-1c8] one card: the decode GEMVs and prefill (k_dec8) read INT8 planes of the full matrices (same bits... |
| `INK_AB` | internal | 1 | `exchange_tp_engine.cuh:77` |  | development: run a variant everywhere |
| `INK_ADMIT_REPLY_ROWS` | user | 3 | `capi.cpp:804` | `2048` |  |
| `INK_ARCHIVE_GB` | internal | 2 | `prefill_impl.inc:340` | `64.0` |  |
| `INK_ARCHIVE_SYNC_ROWS` | user | 1 | `capi.cpp:72` |  |  |
| `INK_ATTN_CMP` | internal | 1 | `step_views.inc:113` | `unset` |  |
| `INK_BATCH` | user | 1 | `capi.cpp:1342` | `1` |  |
| `INK_BCUT` | internal | 2 | `main.cpp:340` |  |  |
| `INK_BDIV` | internal | 1 | `main.cpp:317` |  | [ink-tp-tcx] tokens until the first batch != alone token |
| `INK_BF16KEEP` | internal | 1 | `exchange_tp_engine.cuh:55` | `unset` |  |
| `INK_BFULL` | internal | 2 | `main.cpp:338` | `unset` |  |
| `INK_BJUNK` | internal | 2 | `main.cpp:375` | `0` | 1 / junk of the drafts wrong |
| `INK_BK` | internal | 2 | `main.cpp:374` | `1` | rows per slot (anchor + bk - 1 drafts) |
| `INK_BN` | internal | 4 | `main.cpp:243` | `e.slots` |  |
| `INK_BPOL` | user | 4 | `main.cpp:271` | `2` |  |
| `INK_BPOLS` | internal | 2 | `main.cpp:272` |  |  |
| `INK_BR2MIN` | internal | 2 | `step_views.inc:115` | `8` | [ink-b-bres2] two-phase bres of row steps from T rows (A/B 132: off; k2-k6 verify lose 0.1-0.3 ms with it) |
| `INK_BR2TR` | internal | 2 | `step_views.inc:117` | `4` | tokens per phase-B block (router) |
| `INK_BR2TT` | internal | 2 | `step_views.inc:116` | `4` | tokens per phase-B block (z) |
| `INK_BRES_CHK` | internal | 1 | `memory.inc:428` |  |  |
| `INK_BREV` | internal | 2 | `main.cpp:264` |  | [ink-srv-pool] the batched runs on reversed pool intervals |
| `INK_BROKEN_EXIT` | user | 1 | `capi.cpp:384` | `1` |  |
| `INK_BROT` | internal | 2 | `main.cpp:246` | `0` | slot i gets item (i + rot) % items |
| `INK_BRZL` | internal | 2 | `step_ops.inc:69` | `82` | [ink-vp-brzl] z-form blocks above which the 2-block / SM form runs (9999: off) |
| `INK_BSDBG` | internal | 2 | `main.cpp:300` |  |  |
| `INK_B_NOALONE` | internal | 2 | `main.cpp:253` | `unset` |  |
| `INK_CACHE_LOG` | user | 1 | `capi.cpp:38` | `0` |  |
| `INK_CHUNK` | user | 1 | `prefill_impl.inc:37` |  |  |
| `INK_CONVSEG` | internal | 2 | `step_views.inc:120` | `unset` | [ink-tp-convseg] row-step conv chains one block row per segment |
| `INK_CUTTEST` | internal | 1 | `step_api.cuh:148` | `unset` | [ink-pf-cut] last application cut when only the last row matters (INK_NOCUT=1 off; INK_CUTTEST=1 also with... |
| `INK_CUTW` | internal | 4 | `prefill_impl.inc:453` | `unset` |  |
| `INK_DCAL` | user | 1 | `exchange_tp_engine.cuh:64` |  | [ink-dr-drop] 20 values |
| `INK_DENSE8` | user | 1 | `load.inc:22` |  |  |
| `INK_DENSE8_FILE` | user | 3 | `load.inc:24` | `o.model_dir` |  |
| `INK_DENSE8_RTN` | user | 1 | `load.inc:23` |  |  |
| `INK_DRAFTER` | user | 1 | `capi.cpp:964` | `1` |  |
| `INK_DRAFTER_FILE` | user | 1 | `step_rows.inc:91` |  |  |
| `INK_DRAFT_MIN_CTX` | user | 2 | `memory.inc:100` |  |  |
| `INK_DRATT` | internal | 2 | `drafter.inc:299` | `unset` | [ink-tp-dra] the drafter attention by heads: the rank's q heads [q0, q1) and KV heads [kv0, kv1) (the targe... |
| `INK_DRMLP` | internal | 2 | `drafter.inc:283` | `unset` | [ink-tp-drv2b] the drafter MLP by rank: gate / up rows and down columns of [f0, f0 + nf); the down partial... |
| `INK_DRSPLIT` | internal | 2 | `drafter.inc:280` | `unset` | the drafter block at anchor position *dan (host han[0]), anchor token DTOK[0] (embedding row staged in demb... |
| `INK_DR_BF16` | internal | 3 | `drafter.inc:51` | `unset` | [ink-tp-dra] the rank's heads only |
| `INK_DR_EXACT` | internal | 6 | `drafter.inc:123` |  | exact U h + fp16 UO (acceptance reference) |
| `INK_DR_TEST` | test | 5 | `drafter.inc:173` | `unset` | [ink-srv-pool] global: the pool (+ a block) |
| `INK_DYN_SLOTS` | user | 2 | `capi.cpp:151` |  |  |
| `INK_DYN_WARM_S` | user | 1 | `capi.cpp:214` |  |  |
| `INK_DYN_WARM_TOKENS` | user | 1 | `capi.cpp:215` |  |  |
| `INK_EOS` | internal | 2 | `main.cpp:461` |  |  |
| `INK_FAKEPRE` | internal | 2 | `main.cpp:440` | `0` |  |
| `INK_FDIST` | internal | 2 | `main.cpp:662` | `0` |  |
| `INK_FFORCE` | internal | 2 | `sample_filter.inc:41` | `0` | tests: INK_FFORCE=N: every filtered row at a position divisible by N goes to the host pick |
| `INK_FMIN` | internal | 2 | `main.cpp:665` | `6` |  |
| `INK_FSEED` | internal | 2 | `main.cpp:698` | `0` | INK_FSEED: another seed block |
| `INK_GU4P` | internal | 2 | `step_views.inc:131` | `3` | [ink-gu4-pair] from this many verify rows (vbench 2K with the single-entry path: k2 +0.05, k3 -0.15, k4 -0.... |
| `INK_HEAD2` | internal | 2 | `load.inc:234` |  |  |
| `INK_HHCHK` | internal | 2 | `exchange_tp.inc:415` |  |  |
| `INK_HHOP` | internal | 2 | `exchange_tp.inc:414` | `unset` | [ink-n4-hosthop] the split drafter ends every layer with a rank-order all-reduce and its drafts / probabili... |
| `INK_HINT_MIN` | internal | 1 | `capi.cpp:1262` | `256` |  |
| `INK_KMIN` | internal | 1 | `exchange_tp_engine.cuh:62` |  |  |
| `INK_KPS` | internal | 1 | `exchange_tp_engine.cuh:76` |  |  |
| `INK_KV` | user | 1 | `kv_pool.inc:13` |  | K/V cache form: bf16, int8, k4, or the bits 16 / 8 / 4 (default: kv_form.h KV_DEFAULT, 8 bits) |
| `INK_LK` | internal | 1 | `exchange_tp_engine.cuh:72` |  |  |
| `INK_LNDBG` | internal | 1 | `step_verify.inc:280` | `unset` | row steps: eager / captured / replayed (INK_RGSTAT=1 prints them at exit) |
| `INK_MAX_CTX` | user | 1 | `capi.cpp:966` | `1` | the context of one conversation: what the caller asks for (INK_MAX_CTX caps it; the model's own limit 1M) |
| `INK_MINP` | internal | 4 | `main.cpp:38` | `unset` |  |
| `INK_MIXED` | internal | 1 | `main.cpp:42` | `unset` |  |
| `INK_NOBRESP` | internal | 1 | `step_ops.inc:77` | `unset` | review3 L4 |
| `INK_NOCUT` | internal | 2 | `prefill_impl.inc:452` |  | [ink-pf-cut] the tail shapes of the last application too |
| `INK_NOCUTDR` | internal | 2 | `prefill_impl.inc:452` |  | [ink-pf-cut] the tail shapes of the last application too |
| `INK_NOF2H` | internal | 2 | `prefill_impl.inc:198` |  | else written by k_prouter |
| `INK_NOGRAPH` | internal | 4 | `drafter.inc:600` |  | direct collectives: eager |
| `INK_NOMGOR` | internal | 1 | `step_layer.inc:471` | `unset` | [ink-audit-mgor] decode / row steps: norm + router + top-8 from the gate-out kernel's blocks |
| `INK_NONQ3` | internal | 1 | `step_layer.inc:45` | `unset` | [ink-audit-nq3split] full layers, decode / short row steps (the k_bres256 launches): one output per block |
| `INK_NOQFUSE` | internal | 1 | `prefill_impl.inc:103` | `unset` |  |
| `INK_NOSTAGE` | internal | 1 | `kv_slots.inc:97` |  |  |
| `INK_NOWARM` | internal | 1 | `prefill_impl.inc:448` |  |  |
| `INK_NOWAVE` | internal | 2 | `prefill_impl.inc:62` | `unset` | [ink-pf-wave] grow to the largest multiple of 64 rows that fits (<= 8K), then pick, within the top quarter,... |
| `INK_NO_VERIFY12` | internal | 3 | `load_upload.inc:47` | `unset` | decode on the GPU and compare with the original bits |
| `INK_NTG` | internal | 4 | `drafter.inc:516` | `4` | [ink-tcr-dec1] |
| `INK_NTGW` | internal | 4 | `load_upload.inc:139` | `4` | [ink-tcr-dec1] review4 M1: NTG 4 spills (512 threads; see k_g12tcR) |
| `INK_PATTN_CMP` | internal | 1 | `prefill_impl.inc:9` | `unset` | compare with the fp32 CUDA-core kernels (slow) |
| `INK_PCONV_CHK` | internal | 1 | `prefill_impl.inc:221` |  | debug: reference k_pcomb + k_conv into scratch, compare |
| `INK_PF3QKV` | user | 3 | `exchange_tp.inc:126` | `unset` | [ink-pf3-qkv] TP prefill qkv: one GEMM per input (q side / K / V, or one for a shared input) into the rank'... |
| `INK_PF8WOB` | user | 3 | `load_upload.inc:630` | `unset` | (empty = unset) |
| `INK_PFATT` | user | 2 | `prefill_impl.inc:7` |  | tensor-core prefill attention |
| `INK_PFFUSE` | user | 2 | `prefill_impl.inc:218` |  | fused row kernels ([ink-pf-rowfuse]) |
| `INK_PFMG` | user | 2 | `prefill_impl.inc:8` |  | tensor-core message gates (hi/lo) |
| `INK_PFX` | user | 2 | `prefill_impl.inc:3` |  | grouped expert GEMM (INK_PFX=0: per-token GEMVs) |
| `INK_POL` | internal | 2 | `drafter_policy.inc:11` | `unset` | [ink-dpol] depth-aware fallback: measured costs (host ms, EMAs) of a plain step, verify per k, drafter bloc... |
| `INK_POLFIT` | internal | 2 | `step_rows.inc:117` | `unset` | step ms by rows: the measured EMA; [ink-pol-fit] an unmeasured row count from the nearest measured counts o... |
| `INK_POLMIN` | internal | 2 | `drafter_policy.inc:12` | `0` | [ink-tp-polmin] active from this depth (11-24: 0 = every depth, any N; TP2 chat 256 capital 152.6 -> 180.1,... |
| `INK_POOL` | user | 1 | `capi.cpp:988` |  | the pool of all conversations: rows (65536) or GiB of every card (5.5G); unset: every row that fits with th... |
| `INK_POOL_MIN` | internal | 1 | `capi.cpp:972` | `32768` |  |
| `INK_PREEMPT` | user | 1 | `capi.cpp:829` | `1` |  |
| `INK_PROF` | user | 1 | `capi.cpp:515` | `0` |  |
| `INK_Q8TC` | user | 2 | `load_upload.inc:115` | `unset` | [ink-f52-q8occ] INK_Q8TC=0: k_g12tc |
| `INK_Q8W` | user | 2 | `load_upload.inc:141` | `unset` | [ink-1c8] INK_Q8W=0: the k_g12tc INT8 forms |
| `INK_QFUSE_CHK` | internal | 1 | `prefill_impl.inc:261` | `unset` | review3 L2: fused vs k_qpost + plain kernel, bitwise |
| `INK_QSQ` | internal | 4 | `load_upload.inc:24` |  | [ink-vp-qs] INK_QSQ=3: the qkv planes in 3 K parts (opt-in: c = 4 / 8 -2 %); only with tcr_S<H> == 1 |
| `INK_RESUME_ROOM` | user | 1 | `capi.cpp:795` |  |  |
| `INK_RGSTAT` | internal | 1 | `exchange_tp_engine.cuh:240` |  |  |
| `INK_RPW` | internal | 2 | `step_views.inc:119` | `5` | [ink-bres-rpw] verify router bres with 2 experts per warp from this k |
| `INK_SAMP_DEV` | user | 3 | `capi.cpp:1106` | `1` | [ink-samp-dev] INK_SAMP_DEV=0: filters on the host |
| `INK_SCR8` | internal | 4 | `drafter.inc:552` |  | review5 L4 |
| `INK_SCR_CHK` | internal | 1 | `step_verify.inc:423` | `unset` | [ink-scrtc] bound check (INK_SCR_CHK=1, uncaptured: INK_NOGRAPH=1): exact G15 logits of every vocab row vs... |
| `INK_SEED` | internal | 6 | `main.cpp:48` | `1` |  |
| `INK_SEGCAP` | internal | 2 | `step_verify.inc:473` | `unset` | INK_SEGCAP=0: eager first sightings |
| `INK_SLOTS` | user | 5 | `capi.cpp:971` |  | [ink-pf8-1c2] |
| `INK_SLOT_GROW` | user | 1 | `capi.cpp:290` | `2048` |  |
| `INK_SLOT_LAZY` | user | 2 | `kv_pool.inc:62` |  |  |
| `INK_SNAP` | user | 1 | `capi.cpp:626` | `1` | the prompt-end snapshot: the next turn of the conversation starts here when its history is re-rendered (the... |
| `INK_SNAP_MIN` | internal | 1 | `capi.cpp:575` | `16` |  |
| `INK_SNAP_SYNC` | internal | 1 | `kv_slots.inc:290` |  |  |
| `INK_SPEC_ALL` | internal | 1 | `main.cpp:446` | `unset` |  |
| `INK_SPEC_NOPLAIN` | internal | 1 | `main.cpp:451` | `unset` |  |
| `INK_SRVDBG` | internal | 1 | `main.cpp:741` |  |  |
| `INK_SRVSELF` | internal | 1 | `main.cpp:770` | `unset` | another place in the pool (SELF: slot 0's) |
| `INK_STEER_SCALE` | internal | 1 | `main.cpp:109` |  |  |
| `INK_STG_MB` | internal | 2 | `kv_slots.inc:92` | `unset` | (INK_STG_MB: tests) |
| `INK_TAU` | user | 1 | `exchange_tp_engine.cuh:61` |  |  |
| `INK_TAU1` | internal | 1 | `exchange_tp_engine.cuh:63` |  |  |
| `INK_TBLMIN` | user | 2 | `drafter_policy.inc:43` | `1` | local layers: shared-row form from this n (0: never) |
| `INK_TBMIN` | user | 2 | `drafter_policy.inc:37` | `1` | vbench 16K: plain +0.07 ms, k2 +0.18, k4 -1.15, k8 -2.9; 32K: plain level, k4 -3.2, k8 -6.7 |
| `INK_TBMINB` | user | 2 | `drafter_policy.inc:39` | `256` | grids below this many blocks (at 5-row tiles): smaller tiles |
| `INK_TBN1` | user | 2 | `drafter_policy.inc:41` | `640` | [ink-tp-tb1] ... or at any rows while a row has <= this many keys |
| `INK_TBNKV` | user | 2 | `drafter_policy.inc:42` | `1` | [ink-tp-tb1] 0: the latency test counts NKV (old) |
| `INK_TBS1` | user | 2 | `drafter_policy.inc:40` | `0` | [ink-tp-tb1] latency-bound grids: 1-row tiles up to this many rows (0: TP 6, one card 3; review7 M2: one ca... |
| `INK_TBT` | user | 2 | `drafter_policy.inc:38` | `5` | [ink-b-attn-tb] k_attn_tb3 rows per tile (<= 5) |
| `INK_TCX_CHK` | user | 1 | `step_views.inc:129` | `unset` |  |
| `INK_TCX_DV` | user | 2 | `step_views.inc:124` | `0` | NVFP4 down form |
| `INK_TCX_MIN` | user | 2 | `step_views.inc:122` | `0` | [ink-tp-tcx] tensor-core experts from this many rows (0: off; not bitwise) |
| `INK_TCX_PARTS` | user | 2 | `step_views.inc:123` | `15` | bits: 1 NVFP4 gate/up, 2 NVFP4 down, 4 MXFP8 gate/up, 8 MXFP8 down (down needs its gate/up) |
| `INK_TCX_V` | user | 2 | `step_views.inc:125` | `2` | NVFP4 gate/up stage form (2: NS3 SUB2, 3 blocks / SM: best of 0-5 at 16 / 32 rows) |
| `INK_TEMP` | internal | 15 | `main.cpp:43` | `unset` |  |
| `INK_TEST_ROOM_FAIL` | test | 1 | `capi.cpp:1232` | `0` | INK_TEST_ROOM_FAIL=K (tests): the room check of the K-th start (counted from 1) fails (the server's retry p... |
| `INK_TEST_SLOT_MAP_FAIL` | test | 1 | `kv_pool.inc:152` |  |  |
| `INK_TOPK` | internal | 4 | `main.cpp:37` | `0` |  |
| `INK_TOPP` | internal | 4 | `main.cpp:37` | `unset` |  |
| `INK_TPART` | internal | 2 | `exchange_tp.inc:74` | `2` | [ink-tp-art] trailer form from this many rows (epilogue 0, push transport; INK_TPART=99: off) |
| `INK_TPCC` | internal | 2 | `exchange_tp.inc:57` | `1` |  |
| `INK_TPCC_CHK` | internal | 1 | `exchange_tp.inc:71` | `unset` |  |
| `INK_TPCW` | internal | 2 | `exchange_tp.inc:327` | `TPC_MAXR` |  |
| `INK_TPPF2` | internal | 2 | `exchange_tp_engine.cuh:39` |  | [ink-tp-pf2] TP prefill as two half-chunks on two streams (INK_TPPF2=0: one stream) |
| `INK_TPPFK` | internal | 1 | `exchange_tp_engine.cuh:40` |  |  |
| `INK_TPSP` | internal | 2 | `exchange_tp.inc:121` |  | [ink-tp-sp] sequence-parallel rows of the TP prefill: rank r runs the row-local work (residual mixes, messa... |
| `INK_USTAT` | internal | 1 | `step_views.inc:114` | `unset` |  |
| `INK_VASYNC` | internal | 2 | `step_verify.inc:152` | `2` | (11-25 TP2 bspec c = 1, 4 rotations: 0 / 2 / 4 = 258.7 / 274.3 / 268.1 tok/s) |
| `INK_VB_K` | internal | 2 | `main.cpp:530` |  |  |
| `INK_VSEEN` | internal | 2 | `step_verify.inc:161` | `unset` | (A/B 11-24: 4 >= 2 at c = 1 / 2 / 4) |
| `INK_VSTAT` | internal | 1 | `main.cpp:184` |  |  |
| `INK_X8SH` | internal | 2 | `step_views.inc:121` | `64` | [ink-tp-x8sh] shared-decode MXFP8 gate / up above this many entries (INK_X8SH=-1: the old k_gu8) |
| `QE_DEVICES` | user | 3 | `capi.cpp:923` |  |  |
| `QE_EXIT_HOOK_S` | user | 2 | `capi.cpp:372` | `5.0` |  |
| `QE_KV_ARCHIVE_GB` | user | 2 | `capi_cache.cpp:145` | `128.0` |  |
| `QE_KV_ARCHIVE_MARGIN_GB` | user | 1 | `capi_cache.cpp:114` | `8.0` |  |
| `QE_STEER` | user | 2 | `main.cpp:100` |  |  |
| `QE_STEER_DIR` | user | 2 | `main.cpp:100` |  |  |
| `QE_TP_CHK` | internal | 2 | `engine.cu:136` | `0` |  |
| `QE_TP_CHK_FAULT` | internal | 2 | `exchange_tp.inc:461` |  | gate self-test |
| `QE_TP_CLEAR` | internal | 2 | `exchange_tp.inc:447` | `unset` | review6 L2: at most 2^22 launches between clears (tags below ~1e-19 as fp32: k_tpart leaves untagged payloa... |
| `QE_TP_PP` | internal | 2 | `exchange_tp.inc:294` | `unset` | ---- [ink-tpf-ppush] / [ink-tpf-pred] plain-step collectives (one row + conv): the producer's output thread... |
| `QE_TP_W` | internal | 2 | `exchange_tp_engine.cuh:113` |  |  |

163 switches (56 user-facing, 107 internal or test), 322 reads.
