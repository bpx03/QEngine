# Muse Glimmer 1.5 30B engine

1 to 3 cards: `qe_create` takes those that help and logs which.

## Layout

| File | Holds |
|---|---|
| `config.h`, `engine.h` | constants of the model; `Engine`: slots, steps of several runs, logits |
| `engine.cu` | construction, K/V pages of a slot |
| `state.cuh` | a card |
| `load.cuh`, `kernels/load_pack.cuh` | checkpoint to card, repacked there |
| `step.cuh` | one step, all layers |
| `drafter.cuh`, `kernels/drafter.cuh` | DFlash-2 drafter: loader, context rows, blocks of 16 |
| `kernels/drafter_*.cuh`, `drafter_basis.*` | its head behind a screen, and the basis of that |
| `drafter_tree.h` | the drafts of a step's replies as trees, grown on the host |
| `sample_rule.h`, `kernels/sample.cuh` | which token a row's logits, the seed and the position give |
| `capi_srv.h`, `capi_srv.cpp` | conversations: reuse, branches, host copies, who gives way; rows of a step |
| `capi.cpp`, `capi_exit.h` | C API (`server/qe_capi.h`) |
| `kv_pool.h` | page pool, pages shared |
| `kv_fronts.cuh`, `kv_copies.h` | three cards: copies of old keys on card 1 |
| `main.cpp`, `build.sh` | `glimmer_run`: tests and measurements |
| `kernels/exchange_link.cuh`, `kernels/exchange.cuh`; `prefill_ranges.cuh` | several cards: rows gathered where needed; prompt chunks by token ranges |
| `exchange_cards.h`, `exchange_team.h`, `exchange_order.h` | choice of cards; a host thread for each; check of the launch order |
| `kernels/step_early.cuh`, `step_half.cuh` | tiles that start before their input; half a layer a launch |
| `kernels/step_norm.cuh` | embedding; residual, steering, norms, INT8 rows |
| `format.h` | layouts of the INT4 weights and INT8 activations, host reference of a product |
| `attention_plan.h` | layouts of the K/V tiles, work plan of an attention launch |
| `kernels/format.cuh` | tensor-core operations, copies, scales |
| `attention.cu`, `kernels/attention.cuh`, `attention_zero.cuh`, `attention_moves.cuh` | raw q / k / v / gate rows to o's input; `_zero`: window, small rounds |
| `kernels/step_products.cuh`, `prefill_products.cuh`, `prefill_chunk.cuh` | INT4 products of few, of many, of over 112 rows |
| `step_round.*`, `kernels/step_round.cuh` | the same, one card, 17 to 32 rows |
| `kernels/step_quant.cuh`, `step_rows.cuh` | INT8 rows; one card: by columns |
| `vision_work.cuh` | the tower between steps, in lent memory |
| `memory_guard.cuh`, `memory_slab.h` | pool memory for others; host slabs |
| `vision.h` | the image tower's interface |
| `vision.cu`, `vision_kernels.cuh`, `vision_video.cuh` | weights, batches, launches; kernels; video |
| `vision_layout.h`, `vision_resize.h`, `vision_cache.h` | host only: layouts; resize; places of rows |

From common: head, kv, memory, steer, lookup (`lookup_host.h`).

Not used: moe, router, tier, hc.

## Build

- `bash src/models/glimmer/build.sh` -> `build_glimmer/glimmer_run`, `build_glimmer/libqglimmer.so`. Windows: `CMakeLists.txt` -> `qglimmer.dll`.
- Variables: `SWITCHES.md`; a user's own: `GLIMMER_SLOTS` (default `QE_MAX_SEQS`, else 16; at most 32), `GLIMMER_HOST_GB` (host copies; default 35 % of the RAM; given back under pressure), `GLIMMER_POOL_GB` (default: what is free), `QE_VRAM_ADAPT=0` (the pool never gives way), `GLIMMER_DRAFTER` (directory, `off`; off by itself with too little memory), `GLIMMER_FRONT=0` (no copies of old keys on card 1), `GLIMMER_ROUTE=0` (three cards: every card stores into two others, also where that is slow), `QE_VISION_CARDS=1` (videos on card 0), `QE_VISION_LOG=1` (its passes), `QE_EXIT_HOOK_S`.
- The image tower alone: `tools/glimmer/vision_test.sh build`; without `-use_fast_math`, with `--expt-relaxed-constexpr`.

## Without P2P

- `QE_P2P=0`, or no peer access: what the cards and the tower (`Options::peer` false) exchange goes through pinned host memory. Same bits.

## Checks before a PR

- No GPU: `tools/glimmer/win_check.sh` (MSVC refuses); `tests/glimmer_*_unit.cpp` (pages, order check, choice of cards, conversations); `tests/glimmer_close_unit.py`; `python3 tests/test_glimmer_vision.py` (resize, layouts, cache; with nvcc also `vision.cu` on a CUDA stand-in).
- Benches in `tools/glimmer/`: `go_test.sh`, `pf_test.sh` (products; chunks), `round_test.sh`, `att_test.sh` (attention; `GL_BITS=1`: same bits).
- Tuning: `glimmer_run --arms "-;kp4=0;pick=128;segs=24"`: settings in turn, one table.
- Engine: `tests/glimmer_start_test.py`; `glimmer_run --nll` (`tools/glimmer/gl_ref.py`), `--bits`, `--turns`, `--arms "A;B" --twin 2` (real rounds).
- Several cards: `--devices 0,1,2 --bits --ref FILE` gives the bits of one card (its run wrote FILE). After a change of an exchange or a launch also with `GLIMMER_STALL=N` (cards late at random) and `GLIMMER_ORDER=1` (bits can be right by luck).
- Server: `tests/glimmer_live_test.py`, `tests/glimmer_image_live_test.py`, `tests/glimmer_video_live_test.py`, `tests/glimmer_params_live_test.py` (start the server with its vector), `tests/glimmer_long_test.py` (long histories; also with `GLIMMER_POOL_GB=0.9`), `tests/glimmer_vram_test.py`.
- Images: `vision_test.sh run one --contract IMG` (the interface), `run one IMG` (rows against `gl_vref.py`; also one of fewer than 224 tokens, no multiple of 16); after a change to streams, events or memory `run all --cards 3 [--no-peer] --jitter IMG`: every bit must stay; pairs: `--cards 3 --deal VID..`.

## Pitfalls

- A step that would overwrite what a host copy still reads waits for it (`Conv::saving`). The rings hold a window only between `Conv::low` and `high`.
- The conversation a new one branches off from (`source_`) must survive the making of room. Host copies are shared (`Units`): a shared block is never written again.
- Every C function starts with `H(p)`: makes the card the thread's.
- fp32 rows of `HID` values lie in the order `f32_at`: use `ld16` / `st16`.
- INT8 rows cannot show NaN: one that is not finite says so in its largest value (`int8_row`).
- `AttP::q8` holds row tiles for `Card::qtiles` in all: a launch with more K/V heads divides them (`qcap`).
- Pages hold any old data. What is read for a position not written yet must have no effect, not even by NaN: `--bits` overwrites all pages first.
- The server asks for `qe_spec_io` and `qe_mask_buffer` once per slot and keeps the pointers.
- Several cards: no sum may cross a card. A launch in `prefill_ranges.cuh` reports its memory (`note`) for the order check.
- A gathered step writes the window rows of its K/V head only: `Impl::synced`.
- Cards may have unequal numbers of SMs: a table's layout follows `most_sms` (test: `GLIMMER_TEST_SMS`).
- The text must not depend on drafts: `glimmer_run --gen N`, `--drafts 0` and 15: same tokens.
- Trees of drafts (`Run::parent`): a branch's K/V lies in private copies of the last tiles (`attention_plan.h`), its ancestors at their true positions, until `Engine::accept`, before the next step. That moves whole tiles: keys behind the accepted row are anybody's (`Conv::high`). Rows do not follow their ancestors: what looks at "the rows before" (penalties, masks) takes one chain.
- A step brings up to 64 tokens (`qe_step_tokens`: the server holds the limit that long before a forced close).
- Attention: a row's keys are cut by its own position only (`seg_tiles`), never by the launch: else a batch has other bits.
- Products: every kernel rounds a group's term by `term` (`kernels/format.cuh`) and adds it as int32: a row's bits do not depend on kernel, row count or grid.
- Launches whose blocks wait row by row for other cards: never more blocks than fit on the card (`waiting_blocks`), else unequal cards stand.
- Attention kernels wait for all their blocks: one block per SM, no second one on the card. `attention_zero.cuh` repeats the other's arithmetic: change both.
- `Conv::ids` name an image's positions by its content (ids from `IMG_TOKEN` on, compared as tokens are); only the ids of a run name rows.
- Pages of the pool can move (`Engine::Impl::clear`): page numbers live in `Slot` and its device tables only.
- Writers of a pool page call `KvPool::written`: card 1 may have a copy.
- Image rows are normalized already.
- Image tower: q, k, v and the wide activations share one region of the work block: a writer waits for its last user.
- Image tower: up to 64 patches behind a list's end are multiplied with 0: keep them finite.
- Its rules: head of `vision.h`.
