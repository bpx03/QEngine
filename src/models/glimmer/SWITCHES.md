# Switches of glimmer (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `GLIMMER_APART` | internal | 1 | `engine.cu:55` |  |  |
| `GLIMMER_CLOCKS` | internal | 3 | `engine.cu:71` |  |  |
| `GLIMMER_DEPTH_PRICE` | internal | 1 | `drafter_tree.h:102` |  |  |
| `GLIMMER_ABLATE` | user | 1 | `capi.cpp:71` | | OpenUncensored `abliteration_edit.safetensors` path (empty: off) |
| `GLIMMER_DRAFTER` | user | 1 | `capi.cpp:68` |  | directory of the drafter, or off (default: <model>-assistant) |
| `GLIMMER_DRAFT_EXACT` | internal | 1 | `engine.cu:54` |  |  |
| `GLIMMER_DRAFT_PICK` | internal | 1 | `engine.cu:54` |  |  |
| `GLIMMER_FRONT` | user | 1 | `kv_fronts.cuh:19` |  |  |
| `GLIMMER_GATES` | internal | 1 | `engine.cu:55` |  |  |
| `GLIMMER_HALVES` | internal | 1 | `engine.cu:44` |  |  |
| `GLIMMER_HELP` | internal | 1 | `engine.cu:55` |  |  |
| `GLIMMER_HOST_GB` | user | 1 | `capi.cpp:114` | `0.35` | host copies of idle conversations, GB |
| `GLIMMER_KP4` | internal | 1 | `engine.cu:51` |  |  |
| `GLIMMER_ONE` | internal | 1 | `engine.cu:55` |  |  |
| `GLIMMER_ORDER` | internal | 1 | `engine.cu:39` |  |  |
| `GLIMMER_PART` | internal | 1 | `engine.cu:166` |  |  |
| `GLIMMER_POOL_GB` | user | 1 | `capi.cpp:69` | `0` | K/V pool of a card, GB; 0: what is free |
| `GLIMMER_ROUND` | internal | 3 | `drafter_tree.h:166` |  | the kernels of before |
| `GLIMMER_ROUTE` | user | 1 | `engine.cu:117` |  |  |
| `GLIMMER_ROWS` | internal | 1 | `engine.cu:45` |  |  |
| `GLIMMER_SCREEN` | internal | 1 | `drafter.cuh:80` |  |  |
| `GLIMMER_SEGMENTS` | internal | 1 | `attention_plan.h:134` |  | 20: as every card had it before. Changes bits |
| `GLIMMER_SHARED_KEYS` | internal | 1 | `attention_plan.h:135` |  |  |
| `GLIMMER_SHARES` | internal | 1 | `engine.cu:204` |  | measurements |
| `GLIMMER_SLOTS` | user | 1 | `capi.cpp:67` | `env_int` | conversations on the cards at once, 1 to 32 |
| `GLIMMER_STALL` | internal | 1 | `engine.cu:312` |  |  |
| `GLIMMER_TEST_SMS` | test | 1 | `engine.cu:63` |  | tests: smaller cards, unequal ones |
| `GLIMMER_TOGETHER` | internal | 1 | `drafter_tree.h:183` |  |  |
| `GLIMMER_ZERO` | internal | 1 | `engine.cu:47` |  | rows[,row tiles a piece[,form in hex]]: the last two for measurements |
| `QE_EXIT_HOOK_S` | user | 1 | `capi_exit.h:22` | `5.` | seconds the open requests get to receive their error |
| `QE_MAX_SEQS` | user | 1 | `capi.cpp:67` | `16` | conversations on the cards at once, 1 to 32 |
| `QE_P2P` | user | 2 | `engine.cu:189` |  |  |
| `QE_VISION_CARDS` | user | 1 | `vision_work.cuh:92` |  | its cards: card 0 (images), then every other one that has memory to lend. QE_VISION_CARDS=1: card 0 alone,... |
| `QE_VISION_LOG` | internal | 1 | `vision.cu:133` | `0` | a line per pass |
| `QE_VRAM_ADAPT` | user | 1 | `memory_guard.cuh:43` |  |  |
| `QE_WIN_PIN_CAP_GB` | user | 1 | `engine.cu:629` |  | host memory that a card may map, GB; 0: no limit |

35 switches (12 user-facing, 23 internal or test), 40 reads.
