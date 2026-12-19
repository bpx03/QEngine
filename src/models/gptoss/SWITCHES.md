# Switches of gptoss (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `GPTOSS_ADMIT_REPLY_ROWS` | user | 1 | `capi.cpp:216` |  |  |
| `GPTOSS_AR` | user | 1 | `load_build.cuh:48` |  |  |
| `GPTOSS_ARCHIVE_SYNC_ROWS` | user | 1 | `capi_cache.cpp:222` |  |  |
| `GPTOSS_AR_CLEAR` | user | 1 | `load_build.cuh:61` |  |  |
| `GPTOSS_AR_PUSH` | user | 1 | `load_build.cuh:30` |  |  |
| `GPTOSS_AR_TRAIL` | user | 1 | `load_build.cuh:26` |  |  |
| `GPTOSS_ATTN` | user | 1 | `load_build.cuh:43` |  |  |
| `GPTOSS_ATTN_EP` | user | 1 | `load_build.cuh:28` |  |  |
| `GPTOSS_ATTN_GRID` | user | 1 | `load_build.cuh:27` |  |  |
| `GPTOSS_BATCH` | user | 1 | `capi.cpp:499` |  |  |
| `GPTOSS_BROKEN_EXIT` | user | 1 | `capi_srv.cpp:462` | `1` | [gptoss-rel1-exit] a broken engine fails every later call while /health stays ok: end the process (75) so l... |
| `GPTOSS_CACHE_LOG` | user | 1 | `capi.cpp:31` |  |  |
| `GPTOSS_CHUNK` | user | 1 | `capi.cpp:131` |  |  |
| `GPTOSS_COMM` | user | 1 | `load_build.cuh:65` |  |  |
| `GPTOSS_DENSE` | user | 1 | `load_build.cuh:45` |  |  |
| `GPTOSS_DENSE_MMA` | user | 1 | `load_build.cuh:36` |  |  |
| `GPTOSS_DFLASH` | user | 1 | `load_build.cuh:75` |  | [gptoss-r15-dflash] |
| `GPTOSS_DF_CTX` | internal | 1 | `load_build.cuh:76` |  |  |
| `GPTOSS_DF_PF` | internal | 1 | `drafter_dflash.cuh:166` |  |  |
| `GPTOSS_DF_PTAP` | internal | 1 | `drafter_dflash.cuh:173` |  | taps of the own rows that stay in the store: at most cap rows of a chunk survive, spread over the cards by... |
| `GPTOSS_DN_OLD` | user | 1 | `load_build.cuh:33` |  |  |
| `GPTOSS_KV` | user | 1 | `load_build.cuh:37` |  |  |
| `GPTOSS_KV_SIM` | user | 1 | `load_build.cuh:42` |  |  |
| `GPTOSS_LM` | user | 2 | `load_build.cuh:46` |  |  |
| `GPTOSS_LM_SCREEN` | user | 2 | `load_build.cuh:35` |  |  |
| `GPTOSS_LOOKUP` | user | 1 | `capi.cpp:357` |  |  |
| `GPTOSS_LOOKUP_MIN` | user | 1 | `capi.cpp:366` |  |  |
| `GPTOSS_MAX_CTX` | user | 1 | `capi.cpp:119` |  | The context of one conversation is what the caller asks for (GPTOSS_MAX_CTX caps it; the model's own limit... |
| `GPTOSS_PF_AR` | user | 1 | `load_build.cuh:57` |  |  |
| `GPTOSS_PF_ATTN` | user | 1 | `load_build.cuh:49` |  |  |
| `GPTOSS_PF_DN_KB` | user | 1 | `load_build.cuh:32` |  |  |
| `GPTOSS_PF_GEMM` | user | 1 | `load_build.cuh:18` |  |  |
| `GPTOSS_PF_GU_EP` | user | 1 | `load_build.cuh:19` |  |  |
| `GPTOSS_PF_HOSTLANES` | user | 1 | `load_build.cuh:64` |  |  |
| `GPTOSS_PF_LANES` | user | 1 | `load_build.cuh:56` |  |  |
| `GPTOSS_PF_MOE` | user | 1 | `load_build.cuh:44` |  |  |
| `GPTOSS_PF_NLANES` | user | 1 | `load_build.cuh:20` |  |  |
| `GPTOSS_PF_ROUTE` | user | 1 | `load_build.cuh:54` |  |  |
| `GPTOSS_PF_SKIP` | user | 1 | `load_build.cuh:55` |  |  |
| `GPTOSS_PF_STAGGER` | user | 1 | `load_build.cuh:21` |  |  |
| `GPTOSS_POOL_RESERVE_MB` | user | 1 | `capi.cpp:128` |  | A server builds its decode graphs as requests come (row counts 1..16 x 3 split classes, greedy and sampled:... |
| `GPTOSS_POOL_ROWS` | user | 1 | `capi.cpp:122` |  |  |
| `GPTOSS_ROUTER_R` | user | 1 | `load_build.cuh:29` |  |  |
| `GPTOSS_ROW_UNION` | user | 1 | `load_build.cuh:24` |  |  |
| `GPTOSS_SAMP` | user | 2 | `load_build.cuh:47` |  | [gptoss-r15-samp2] |
| `GPTOSS_SLOTS` | user | 2 | `capi.cpp:136` |  | [srv-gptoss-capi] sequence slots (GPTOSS_SLOTS, 1..16): a ring set each (Config.slots), the rows shared. De... |
| `GPTOSS_SLOT_GROW` | user | 1 | `capi_srv.cpp:324` | `2048` |  |
| `GPTOSS_SLOT_ORDER` | user | 1 | `load_build.cuh:25` |  |  |
| `GPTOSS_SNAP` | user | 1 | `capi_srv.cpp:249` | `1` |  |
| `GPTOSS_STEP0` | internal | 1 | `load_build.cuh:63` |  |  |
| `GPTOSS_TAILPF_DN_MB` | user | 1 | `load_build.cuh:22` |  |  |
| `GPTOSS_TAILPF_MB` | user | 1 | `load_build.cuh:34` |  |  |
| `GPTOSS_TEST_CAPTURE_FAIL` | test | 1 | `step.cuh:120` |  | (test hook: GPTOSS_TEST_CAPTURE_FAIL=R fails the instantiation of R-row graphs on card 0 once) |
| `GPTOSS_TEST_FAULT_STEP` | test | 1 | `step.cuh:165` |  | (test hook: GPTOSS_TEST_FAULT_STEP=N throws inside the N-th decode step, after the guard: the engine is bro... |
| `GPTOSS_TEST_PIN_FAIL` | test | 1 | `engine.cu:70` |  |  |
| `GPTOSS_XREG` | user | 1 | `load_build.cuh:31` |  |  |
| `QE_EXIT_HOOK_S` | user | 2 | `capi_srv.cpp:430` | `5.0` |  |
| `QE_KV_ARCHIVE_GB` | user | 1 | `capi_cache.cpp:129` | `128.0` |  |
| `QE_KV_ARCHIVE_MARGIN_GB` | user | 1 | `capi_cache.cpp:62` | `8.0` |  |

59 switches (52 user-facing, 7 internal or test), 64 reads.
