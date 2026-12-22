# Switches of mistral5 (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `M5_CACHE_LOG` | internal | 2 | `capi_cache.cpp:27` |  | a line per conversation that is saved or restored |
| `M5_COLD` | user | 1 | `capi.cpp:52` |  | routed experts per MoE layer in host RAM (the least routed); unset: 3 cards none, 2 cards what VRAM needs |
| `M5_COLD_KEEP_GB` | user | 4 | `load.cuh:263` | `COLD_KEEP_GB` | GiB a card keeps free after the experts (4): more: a longer context, more experts in host RAM |
| `M5_DRAFT_NOISE` | internal | 2 | `step_mtp.cuh:12` | `unset` | 0: a draft is the drafter's most likely token in sampled replies too |
| `M5_GDP` | user | 1 | `capi.cpp:53` |  | int8 (default, the fast mode) or bf16 (the original mode): how the projections of the recurrent layers are... |
| `M5_KV` | user | 1 | `capi.cpp:58` |  | split (default): every card holds the K/V rows of a third of the positions; copy: all of them, a third of t... |
| `M5_KV_CACHE_ROWS` | user | 2 | `capi.cpp:70` |  | M5_KV=ram: K/V rows per layer that each card keeps (32768) |
| `M5_KV_RAM_TOKENS` | user | 1 | `capi.cpp:63` |  | M5_KV=ram: the pool of all conversations together, in positions (4M, 500K) or host memory (20G); default: w... |
| `M5_KV_SPLIT` | internal | 1 | `capi.cpp:71` |  | M5_KV=ram, 3 cards: equal, the cards' shares of the positions (4,1,4), or auto (default): uneven where one... |
| `M5_LK_HI` | internal | 1 | `capi.cpp:91` |  | lookup drafts: a match this long drafts at once (12) |
| `M5_LK_LMAX` | internal | 1 | `capi.cpp:92` |  | lookup drafts: drafts of a long match (7) |
| `M5_LK_LO` | internal | 1 | `capi.cpp:90` |  | lookup drafts: drafts of such a match (4) |
| `M5_LK_MIN` | internal | 1 | `capi.cpp:89` |  | lookup drafts: shortest match that drafts, if the MTP layer agrees (6) |
| `M5_LOOKUP` | user | 1 | `capi.cpp:88` |  | lookup drafts beside the MTP drafts: copies of what followed an earlier match in the conversation (1, on: f... |
| `M5_MTP_WIN` | internal | 2 | `step_mtp.cuh:18` | `unset` | 0: the passes score and select over the whole history, as the main steps do |
| `M5_PF_X` | internal | 2 | `prefill.cuh:76` | `PFX_DEF` |  |
| `M5_ROWS` | user | 1 | `capi.cpp:80` |  | rows that a decode step can have, 8, 16 or 32 (32): fewer need less VRAM, and no more conversations than th... |
| `M5_SCAN_CH` | internal | 2 | `step_rows.cuh:242` | `unset` |  |
| `M5_SCAN_TC` | internal | 2 | `step_split.cuh:57` | `unset` |  |
| `M5_SEL_PRUNE` | internal | 2 | `step_rows.cuh:237` | `unset` | 0: all scores travel, as below PRUNE_CAP |
| `M5_SLOTS` | user | 1 | `capi.cpp:76` |  | conversations that can run at once, 1..32; the others wait |
| `M5_TEST_CARDS` | test | 1 | `step_rank.cuh:13` |  | test only, and only in builds with -DM5_TEST_MAP: the card of each rank (0,1,2,0) |
| `M5_TEST_DEAD` | test | 1 | `capi.cpp:74` |  | test only, see Handle |
| `M5_TEST_NAN` | test | 1 | `capi.cpp:73` |  | test only, see Handle |
| `M5_TEST_POOL` | test | 1 | `capi.cpp:77` |  | test only: pages of the pool instead of what is left of every card |
| `M5_TEST_SMS` | test | 1 | `step.cuh:70` |  | test only: block counts as on a card with so many SMs; the bits have to stay the same |
| `M5_TEST_UNPIN_S` | test | 1 | `capi.cpp:75` |  | test only: seconds idle before the host rows go back (M5_KV=ram; 30) |
| `M5_VISION_ROOM` | user | 1 | `state.cuh:134` |  | set by the server with --vision 1: card:bytes of the largest image |
| `M5_WARM` | user | 1 | `capi.cpp:197` |  | 0: a conversation gives its pages back after every reply and comes back from the archive (1: it keeps them... |
| `M5_XZC` | internal | 1 | `prefill.cuh:257` | `ZC_DEF` | without P2P: prompt exchanges by the copy engines (0), by kernels on pinned host memory (1), these also as... |
| `QE_EXIT_HOOK_S` | user | 1 | `capi_srv.cpp:21` |  |  |
| `QE_HOST_BASE_GB` | user | 1 | `capi.cpp:186` | `6.0` |  |
| `QE_HOST_RESERVE_GB` | user | 2 | `capi.cpp:185` | `-1.0` |  |
| `QE_KV_ARCHIVE_GB` | user | 1 | `capi.cpp:172` |  | host memory for the conversations that are over (GiB); 0: none is kept; unset: the host-RAM plan |
| `QE_P2P` | user | 2 | `step_rank.cuh:15` |  |  |
| `QE_RESERVE_GB` | user | 1 | `state.cuh:131` |  | GB kept free per card beside the K/V pool, "0.8,2,0.8"; default 0.75 GiB, 1.25 on a card that drives a display |

36 switches (17 user-facing, 19 internal or test), 49 reads.
