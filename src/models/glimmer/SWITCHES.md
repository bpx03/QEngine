# Switches of glimmer (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `GLIMMER_APART` | internal | 1 | `engine.cu:63` |  |  |
| `GLIMMER_CLOCKS` | internal | 3 | `engine.cu:83` |  |  |
| `GLIMMER_DEPTH_PRICE` | internal | 1 | `drafter_tree.h:102` |  |  |
| `GLIMMER_DRAFTER` | user | 1 | `capi.cpp:70` |  | directory of the drafter, or off (default: <model>-assistant) |
| `GLIMMER_DRAFT_EXACT` | internal | 1 | `engine.cu:62` |  |  |
| `GLIMMER_DRAFT_PACK` | internal | 2 | `drafter_tree.h:125` |  | 0: nine to twelve conversations draft in two passes, as before; measurements change it between arms |
| `GLIMMER_DRAFT_PICK` | internal | 1 | `engine.cu:62` |  |  |
| `GLIMMER_EMBED_VRAM` | user | 1 | `state.cuh:103` |  | 1: the token embedding (0.69 GB) on every card, 0: in pinned host memory |
| `GLIMMER_FRONT` | user | 1 | `kv_fronts.cuh:18` |  |  |
| `GLIMMER_GATES` | internal | 1 | `engine.cu:63` |  |  |
| `GLIMMER_HALVES` | internal | 1 | `engine.cu:46` |  |  |
| `GLIMMER_HELP` | internal | 1 | `engine.cu:63` |  |  |
| `GLIMMER_HOST_GB` | user | 1 | `capi.cpp:121` | `0.35` | host copies of idle conversations, GB |
| `GLIMMER_HOST_PAGEABLE` | user | 1 | `memory_slab.h:28` |  | GLIMMER_HOST_PAGEABLE=1: slabs in pageable memory, never pinned. The system may page them out, and they are... |
| `GLIMMER_IMAGE_CACHE_GB` | user | 1 | `vision_work.cuh:94` |  | GLIMMER_IMAGE_CACHE_GB: the cache of image rows, pinned host memory that grows with use; 2 GB (2^31 bytes).... |
| `GLIMMER_KEEP_DISTINCT` | user | 1 | `capi.cpp:129` | `0` | 1: with all slots taken, one of several near-copies of a prompt goes first |
| `GLIMMER_KEEP_GB` | user | 1 | `state.cuh:78` |  | GB of a card left free for other programs, one value a card in the order of --devices; at least 0.6 |
| `GLIMMER_KP4` | internal | 1 | `engine.cu:59` |  |  |
| `GLIMMER_KV` | user | 1 | `kv_form.h:96` |  | format of the K/V cache: 8, 16 (Meta's scheme, slower) or 4 (more room) |
| `GLIMMER_ONE` | internal | 1 | `engine.cu:63` |  |  |
| `GLIMMER_ORDER` | internal | 1 | `engine.cu:41` |  |  |
| `GLIMMER_PART` | internal | 1 | `engine.cu:195` |  |  |
| `GLIMMER_POOL_GB` | user | 1 | `capi.cpp:71` | `0` | K/V pool of a card, GB; 0: what is free |
| `GLIMMER_ROUND` | internal | 3 | `drafter_tree.h:178` |  | the kernels of before |
| `GLIMMER_ROUTE` | user | 1 | `engine.cu:146` |  |  |
| `GLIMMER_ROWS` | internal | 1 | `engine.cu:47` |  |  |
| `GLIMMER_SCREEN` | internal | 1 | `drafter.cuh:81` |  |  |
| `GLIMMER_SEGMENTS` | internal | 1 | `attention_plan.h:139` |  | 20: as every card had it before. Changes bits |
| `GLIMMER_SHARED_KEYS` | internal | 1 | `attention_plan.h:140` |  |  |
| `GLIMMER_SHARES` | internal | 1 | `engine.cu:234` |  | measurements |
| `GLIMMER_SLAB_WHOLE` | user | 1 | `memory_slab.h:24` |  | a slab in one cudaHostAlloc, as before |
| `GLIMMER_SLOTS` | user | 1 | `capi.cpp:69` | `env_int` | conversations on the cards at once, 1 to 32 |
| `GLIMMER_SPARE_SLABS` | user | 1 | `capi_srv.h:46` |  | host slabs of 66 MB kept free for copies of idle conversations, at least 1 and never less than a window |
| `GLIMMER_STALL` | internal | 1 | `engine.cu:342` |  |  |
| `GLIMMER_STEER_GRAPHS` | internal | 1 | `engine.cu:505` |  | 0: graphs of steps with a steering vector are recorded at first use, not at the start |
| `GLIMMER_TEST_SMS` | test | 1 | `engine.cu:71` |  | tests: smaller cards, unequal ones |
| `GLIMMER_TOGETHER` | internal | 1 | `drafter_tree.h:196` |  |  |
| `GLIMMER_TOWER_AHEAD` | user | 1 | `vision.cu:881` |  | 1: the tower's weights are read behind the start, 0: by the first image |
| `GLIMMER_TOWER_REST_S` | user | 1 | `vision.cu:864` |  | seconds without an image until the tower's pinned weights (1.7 GB) go back; 0: never |
| `GLIMMER_ZERO` | internal | 1 | `engine.cu:54` |  | rows[,row tiles a piece[,form in hex]]: the last two for measurements |
| `QE_EXIT_HOOK_S` | user | 1 | `capi_exit.h:22` | `5.` | seconds the open requests get to receive their error |
| `QE_MAX_SEQS` | user | 1 | `capi.cpp:69` | `16` | conversations on the cards at once, 1 to 32 |
| `QE_P2P` | user | 2 | `engine.cu:219` |  |  |
| `QE_VISION_CARDS` | user | 1 | `vision_work.cuh:103` |  | its cards: card 0 (images), then every other one that has memory to lend. QE_VISION_CARDS=1: card 0 alone,... |
| `QE_VISION_LOG` | internal | 1 | `vision.cu:133` | `0` | a line per pass |
| `QE_VRAM_ADAPT` | user | 1 | `memory_guard.cuh:43` |  |  |
| `QE_WARMUP` | user | 1 | `capi.cpp:120` | `1` | here, not in qe_warmup: the pool gives way for the graphs, and the context below is what then fits |
| `QE_WIN_PIN_CAP_GB` | user | 1 | `engine.cu:705` |  | host memory that a card may map, GB; 0: no limit |

48 switches (23 user-facing, 25 internal or test), 54 reads.
