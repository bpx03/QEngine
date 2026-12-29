# Switches of mistral5 (generated)

Generated from the code by the maintainer; do not edit by hand. Every environment switch the engine reads: its first read site, the default the read line shows (`unset` = off until set; empty = see the code) and the comment at that site. Column `kind`: `user` = a setting, explained in docs/advanced.md or on the model page in docs/models/; `internal` = A/B, debug and probe switches, `test` = test hook: neither is a stable interface.

| switch | kind | reads | first site | default | meaning (comment at the site) |
|---|---|---:|---|---|---|
| `M5_ARCHIVE_MIN_TOKENS` | user | 1 | `capi.cpp:223` | `0` | conversations with fewer tokens behind their shared system prompt are not kept: many short requests do not... |
| `M5_CACHE_LOG` | internal | 3 | `capi_cache.cpp:83` |  | a line per conversation that is saved or restored |
| `M5_COLD` | user | 1 | `capi.cpp:55` |  | routed experts per MoE layer in host RAM (the least routed); unset: 3 cards none, 2 cards what VRAM needs |
| `M5_COLD_AHEAD` | internal | 1 | `load.cuh:54` | `-1` | prompts with experts in host RAM: how many of a layer are copied into VRAM ahead of it at most (80, two car... |
| `M5_COLD_FOLLOW` | user | 1 | `prefill.cuh:1476` | `1` | two cards, experts in host RAM: decode steps keep those they have just used in VRAM, in the scratch of the... |
| `M5_COLD_KEEP_GB` | user | 2 | `load_place.cuh:59` |  | GiB a card keeps free after the experts; unset: one card what the context needs, two cards what context and... |
| `M5_DRAFT_NOISE` | internal | 2 | `step_mtp.cuh:12` | `unset` | 0: a draft is the drafter's most likely token in sampled replies too |
| `M5_GDP` | user | 1 | `capi.cpp:56` |  | int8 (default, the fast mode) or bf16 (the original mode): how the projections of the recurrent layers are... |
| `M5_HIST_SEEN` | internal | 1 | `prefill.cuh:235` | `0` | 1: the peers reach the place of the history's rows (PfCard::rows) too, as before; for a comparison |
| `M5_KV` | user | 1 | `capi.cpp:61` |  | split (default on three and four cards): every card holds the K/V rows of its share of the positions; copy:... |
| `M5_KV_CACHE_ROWS` | user | 2 | `capi.cpp:76` |  | M5_KV=ram: K/V rows per layer that each card keeps (32768) |
| `M5_KV_RAM_TOKENS` | user | 1 | `capi.cpp:69` |  | M5_KV=ram: the pool of all conversations together, in positions (4M, 500K) or host memory (20G); default: w... |
| `M5_KV_SPLIT` | internal | 1 | `capi.cpp:77` |  | M5_KV=ram, 3 cards: equal, the cards' shares of the positions (4,1,4), or auto (default): uneven where one... |
| `M5_LANE` | internal | 2 | `load_place.cuh:108` | `LANE_DEF` |  |
| `M5_LANE_BELOW` | internal | 1 | `prefill_lane.cuh:30` | `stage_wanted` | prompts on one card: the processor lane takes chunks below so many tokens (with M5_STAGE: below M5_STAGE_MI... |
| `M5_LANE_CUT` | internal | 1 | `prefill_lane.cuh:31` | `0` | prompts on one card, processor lane: an expert with at least so many rows in a block is computed in parts b... |
| `M5_LANE_DEBUG` | internal | 1 | `moe_placer.cuh:72` |  | test: the card's activations of four inputs, through the waiting sum (Impl::lane_act) |
| `M5_LANE_EARLY` | internal | 1 | `state.cuh:307` | `1` | 0: prompts on one card make the experts' lists behind the block's mixer, as before the processor lane compu... |
| `M5_LANE_FORM` | internal | 1 | `moe_lane.cpp:278` |  | the CPU lane's form for experts of a prompt in host RAM: avx512 (with VNNI and VBMI), avx2 or scalar; unset... |
| `M5_LANE_PARTS` | internal | 1 | `prefill_lane.cuh:32` | `4` | the parts of such an expert (4) |
| `M5_LANE_ROWS` | internal | 1 | `prefill_lane.cuh:29` | `LANE_ROWS` | prompts on one card: an expert in host RAM that at most so many rows of a block use is computed by the proc... |
| `M5_LANE_SPINS` | internal | 1 | `prefill_lane.cuh:67` | `200000` | empty looks of a lane's worker at its queue before it sleeps (200000: awake across the blocks of a chunk, a... |
| `M5_LANE_STEP` | user | 1 | `state.cuh:290` | `LANE_DEF` | The lane of a step: on where the prompts' lane is and the process has 16 processors or more with AVX-512, 2... |
| `M5_LANE_WORKERS` | user | 2 | `moe_placer.cuh:256` | `lane` | the parts are cut for so many (16: more parts than cores gain nothing, the sums wait for memory) |
| `M5_LINKS` | user | 1 | `exchange_comm.cu:163` | `1` | 0: the exchanges of a prompt are not timed, the common choice stands, as in 2.6.2; off switch for a comparison |
| `M5_LK_HI` | internal | 1 | `capi.cpp:97` |  | lookup drafts: a match this long drafts at once (12) |
| `M5_LK_LMAX` | internal | 1 | `capi.cpp:98` |  | lookup drafts: drafts of a long match (7) |
| `M5_LK_LO` | internal | 1 | `capi.cpp:96` |  | lookup drafts: drafts of such a match (4) |
| `M5_LK_MIN` | internal | 1 | `capi.cpp:95` |  | lookup drafts: shortest match that drafts, if the MTP layer agrees (6) |
| `M5_LK_REST` | internal | 2 | `step_mtp.cuh:400` | `unset` | 0: the index of the copied drafts is made anew at every turn, as in 2.7.1 (1: kept between the turns of a c... |
| `M5_LOOKUP` | user | 1 | `capi.cpp:94` |  | lookup drafts beside the MTP drafts: copies of what followed an earlier match in the conversation (1, on: f... |
| `M5_LOOP_LOG` | internal | 1 | `capi.cpp:226` |  | 1: where the worker's time went, a line at the end of every request (capi_srv.h LoopStat) |
| `M5_MTP_WIN` | internal | 2 | `step_split.cuh:17` | `unset` | 0: the passes score and select over the whole history, as the main steps do |
| `M5_OWN_FFN` | user | 1 | `load_own.cuh:13` |  | prompts: the owner of a token computes its feed-forward and the GDP output projection alone, with whole mat... |
| `M5_PACK` | internal | 1 | `state_pack.cuh:6` | `1` | 0: a cudaMalloc for every tensor and buffer instead of one address range a card |
| `M5_PASS_FORM` | internal | 1 | `step_mtp_stat.cuh:16` | `PASS_FORM` | bits of a draft pass (7 on three cards, else 0): 1 one conversation: its rows from host memory in the launc... |
| `M5_PASS_STAMP` | internal | 1 | `step_mtp_stat.cuh:21` | `0` | 1: card 0 notes the start and the end of every draft pass in host memory, for the times of Engine::pass_stats |
| `M5_PAUSE_MS` | user | 1 | `capi.cpp:231` |  | milliseconds that a prompt chunk lasts at most while a reply is written (350 on three cards; 0: no limit, c... |
| `M5_PF_TURN_SIZES` | internal | 1 | `prefill_check.cuh:487` |  | other lengths behind the history, e.g. 25,64,128 (short turns [m5-pf-small]) |
| `M5_PF_X` | internal | 3 | `prefill.cuh:85` | `PFX_DEF` |  |
| `M5_PLAN` | user | 2 | `step_batch.cuh:146` | `unset` | 0: rows and passes of batches chosen as in 2.6.2 (tokens per ms of the step alone, prices that go back to a... |
| `M5_PROF_BLOCKS` | internal | 1 | `step_profile.cuh:79` |  | M5_PROF_BLOCKS=NAME: the blocks of every job of the launches whose name starts with NAME, card 0, all recor... |
| `M5_PROMOTE` | user | 2 | `capi.cpp:68` |  | two cards: experts in host RAM that are picked often change places with rarely picked ones in VRAM (1, on;... |
| `M5_PROMOTE_EVERY` | internal | 1 | `moe_promote.cuh:128` | `p.cfg.every` | tokens between two passes |
| `M5_PROMOTE_LOG` | internal | 1 | `moe_promote.cuh:133` | `0` | 1: a line for every pass |
| `M5_PROMOTE_MARGIN` | internal | 1 | `moe_promote.cuh:130` | `p.cfg.margin` | picks more than the expert that goes |
| `M5_PROMOTE_MAX` | internal | 1 | `moe_promote.cuh:129` | `p.cfg.most` | pairs of a pass, all layers together |
| `M5_PROMOTE_PRIOR` | internal | 1 | `moe_promote.cuh:131` | `p.cfg.prior` | percent of the picks that an expert's rank in moe_heat.h lets expect, added to its own |
| `M5_PROMOTE_WINDOW` | internal | 1 | `moe_promote.cuh:132` | `p.cfg.window` | rows whose picks count |
| `M5_ROUTE_LOG` | internal | 1 | `step.cuh:354` |  |  |
| `M5_ROUTE_STATS` | internal | 1 | `step.cuh:121` | `1` | 0: no line about the routing record at the end |
| `M5_ROWS` | user | 1 | `capi.cpp:86` |  | rows that a decode step can have, 8, 16 or 32 (32): fewer need less VRAM, and no more conversations than th... |
| `M5_ROWZERO` | internal | 2 | `state.cuh:157` | `ng_pick` | 0: the FFN launch of 5 to 8 rows as in 2.6.2 (default 1 on three cards, 0 on two and four) |
| `M5_SCAN_CH` | internal | 2 | `step_rows.cuh:276` | `unset` |  |
| `M5_SCAN_TC` | internal | 2 | `step_split.cuh:13` | `unset` |  |
| `M5_SCORES` | internal | 1 | `step_split.cuh:18` | `1` | 0: decode steps: buffers for the scores of all positions of all cards, as before |
| `M5_SEL_OWN` | internal | 2 | `prefill.cuh:1140` | `unset` | 0: prompts: the cutoff of a token's list does not count the rows of its own lane, as in 2.7.1 (1: it does;... |
| `M5_SEL_PRUNE` | internal | 2 | `step_rows.cuh:271` | `unset` | 0: all scores travel, as below PRUNE_CAP |
| `M5_SLOTS` | user | 1 | `capi.cpp:82` |  | conversations that can run at once, 1..32; the others wait |
| `M5_STAGE` | internal | 1 | `prefill_stage.cuh:68` | `Engine` | 1: prompts on one card copy a layer's routed experts from host RAM onto the card ahead of its products (0:... |
| `M5_STAGE_MIN` | internal | 2 | `prefill_lane.cuh:30` | `STAGE_MIN` | prompts on one card: the processor lane takes chunks below so many tokens (with M5_STAGE: below M5_STAGE_MI... |
| `M5_STAGE_SLOTS` | internal | 1 | `prefill_stage.cuh:84` | `960` | slots that the staging borrows from the exchange when a chunk of M5_STAGE_MIN tokens or more begins (960: w... |
| `M5_STAGE_TOP` | internal | 1 | `prefill_stage.cuh:23` | `STAGE_TOP` | prompts on one card: of a layer's experts in the order of their use (moe_heat.h) only the first so many are... |
| `M5_START_LINGER_US` | user | 1 | `capi.cpp:227` |  | microseconds the worker waits for the next call of a request that starts, before a round of the other repli... |
| `M5_SWAP` | internal | 3 | `load_place.cuh:68` | `SWAP_DEF` | (without the exchange: the slots that can be given back at once, as before) |
| `M5_SWAP_LOG` | internal | 1 | `moe_placer.cuh:262` |  |  |
| `M5_SWAP_RING` | internal | 1 | `moe_placer.cuh:239` | `sc.ring` |  |
| `M5_SWAP_ROWS` | internal | 1 | `step_rows.cuh:64` | `1` | (the lane of a step serves every step form) 1: the exchange also serves steps of several rows (its placer's... |
| `M5_SWAP_URGENT` | internal | 1 | `moe_placer.cuh:239` | `sc.urgent` |  |
| `M5_SWAP_WIN` | internal | 1 | `moe_placer.cuh:239` | `sc.win` |  |
| `M5_TEST_CACHED` | test | 1 | `step_pool.cuh:375` |  | test only: 1: every cached row of the pages that stayed is compared with its host row |
| `M5_TEST_CARDS` | test | 1 | `step_rank.cuh:13` |  | test only, and only in builds with -DM5_TEST_MAP: the card of each rank (0,1,2,0) |
| `M5_TEST_DEAD` | test | 1 | `capi.cpp:80` |  | test only, see Handle |
| `M5_TEST_LINKS` | test | 1 | `exchange_comm.cu:110` |  | test only: GB/s by P2P and through host memory instead of the measurement ("3.4,12"), of a short turn behin... |
| `M5_TEST_NAN` | test | 1 | `capi.cpp:79` |  | test only, see Handle |
| `M5_TEST_POOL` | test | 1 | `capi.cpp:83` |  | test only: pages of the pool instead of what is left of every card |
| `M5_TEST_SMS` | test | 3 | `step.cuh:41` |  | one card: the selection's launch in steps of several rows holds 3 blocks an SM (130 to 168 registers), not... |
| `M5_TEST_UNPIN_S` | test | 1 | `capi.cpp:81` |  | test only: seconds idle before the host rows go back (M5_KV=ram; 30) |
| `M5_TURNS` | internal | 2 | `step_rows.cuh:133` | `unset` | 0: the GDP projections of 4 to 8 rows by TcR, as in 2.6.2 |
| `M5_VISION_ROOM` | user | 3 | `capi.cpp:137` |  | (the server sets it with --vision 1) |
| `M5_WARM` | user | 1 | `capi.cpp:235` |  | 0: a conversation gives its pages back after every reply and comes back from the archive (1: it keeps them... |
| `M5_WARM_ROWS` | internal | 2 | `capi_cache.cpp:249` | `unset` | M5_KV=ram, 0: a conversation that kept its pages leaves the row cache of the cards at every turn, as in 2.7... |
| `M5_XALIAS` | internal | 6 | `capi.cpp:54` |  |  |
| `M5_XCOPY` | internal | 1 | `load_place.cuh:67` | `-1` | Slots that keep a home (M5_XCOPY): the exchange takes its victims among them and the staging its free slots... |
| `M5_XFREE` | internal | 1 | `load_place.cuh:35` | `0` | (the prompts' staging borrows its slots from the exchange when a long chunk begins: Impl::placer_lend) |
| `M5_XSLOTS` | internal | 1 | `load_place.cuh:64` | `-1` | test: so many slots (in pairs: an odd number would split an expert) |
| `M5_XSPARE` | internal | 3 | `load.cuh:375` | `0` |  |
| `M5_XSTAMP` | internal | 1 | `step.cuh:115` | `0` | the stamps of the window without the exchange: no place counts as "no slot", so nothing waits |
| `M5_XTAB_COPY` | internal | 1 | `load.cuh:375` | `0` |  |
| `M5_XTAB_HOME` | internal | 1 | `load.cuh:374` | `0` |  |
| `M5_XTAB_SEED` | internal | 1 | `load.cuh:374` | `1` |  |
| `M5_XZC` | internal | 1 | `prefill.cuh:318` | `ZC_DEF` | without P2P: prompt exchanges by the copy engines (0), by kernels on pinned host memory (1), these also as... |
| `QE_COMM_PROBE` | user | 1 | `exchange_comm.cu:165` | `1` |  |
| `QE_EXIT_HOOK_S` | user | 1 | `capi_srv.cpp:21` |  |  |
| `QE_HOST_BASE_GB` | user | 1 | `capi.cpp:213` | `6.0` |  |
| `QE_HOST_RESERVE_GB` | user | 2 | `capi.cpp:212` | `-1.0` |  |
| `QE_KV_ARCHIVE_GB` | user | 1 | `capi.cpp:199` |  | host memory for the conversations that are over (GiB); 0: none is kept; unset: the host-RAM plan |
| `QE_P2P` | user | 2 | `step_rank.cuh:15` |  |  |
| `QE_RESERVE_GB` | user | 1 | `state.cuh:167` |  | GB kept free per card beside the K/V pool, "0.8,2,0.8"; default 0.75 GiB, 1.25 on a card that drives a display |

99 switches (28 user-facing, 71 internal or test), 135 reads.
