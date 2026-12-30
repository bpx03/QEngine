# Muse Glimmer 1.5 30B engine

1 to 3 cards, 4 with `GLIMMER_CARDS=4`: `qe_create` takes those that help and logs which. Of four, cards 0 and 3 hold the K/V heads, cards 1 and 2 compute the gates of one head each (`Card::g0`, `gn`).

## Layout

| File | Holds |
|---|---|
| `config.h`, `engine.h` | constants of the model; `Engine`: slots, steps of several runs, logits |
| `engine.cu` | construction, K/V pages of a slot |
| `state.cuh` | a card |
| `load.cuh`, `kernels/load_pack.cuh` | checkpoint to card, repacked there |
| `step.cuh` | one step, all layers |
| `drafter.cuh`, `drafter_dir.h`, `kernels/drafter.cuh` | DFlash-2: loader, context, blocks |
| `kernels/drafter_*.cuh`, `drafter_basis.*` | its head behind a screen, and the basis of that |
| `drafter_tree.h` | drafts as trees; 9 to 12 replies share a pass |
| `sample_rule.h`, `kernels/sample.cuh` | the token of a row |
| `capi_srv.h`, `capi_srv.cpp` | conversations: reuse, branches, host copies; rows of a step |
| `capi.cpp`, `capi_exit.h` | C API (`server/qe_capi.h`) |
| `kv_pool.h` | page pool |
| `kv_fronts.cuh`, `kv_copies.h` | three cards: copies of old keys on card 1 |
| `main.cpp`, `build.sh` | `glimmer_run`: tests, measurements |
| `kernels/exchange_link.cuh`, `kernels/exchange.cuh`; `prefill_ranges.cuh` | several cards: rows gathered where needed; prompt chunks by token ranges |
| `exchange_cards.h`, `exchange_team.h`, `exchange_order.h` | choice of cards; their threads; check of the launch order |
| `kernels/step_early.cuh`, `step_half.cuh` | tiles that start early; half a layer a launch |
| `kernels/step_norm.cuh` | embedding, residual, steering, norms |
| `format.h` | layouts of weights and activations, host reference of a product |
| `attention_plan.h` | K/V tiles, work plan of an attention launch |
| `kv_form.h`, `kernels/kv_rows.cuh` | formats of the K/V cache; a row packed and read |
| `attention_small.cu`, `attention_wide.cu`, `kernels/attention_wide.cuh` | attention for `GLIMMER_KV` 4; 16 |
| `kernels/format.cuh` | tensor-core operations, copies, scales |
| `attention.cu`, `kernels/attention.cuh`, `attention_zero.cuh`, `attention_moves.cuh` | raw q / k / v / gate rows to o's input; `_zero`: window, small rounds |
| `kernels/step_products.cuh`, `prefill_products.cuh`, `prefill_chunk.cuh` | INT4 products: few, many, over 112 rows |
| `step_round.*`, `kernels/step_round.cuh` | the same, one card, 17 to 32 rows |
| `kernels/step_quant.cuh`, `step_rows.cuh` | INT8 rows; one card: by columns |
| `vision_work.cuh` | the tower between steps, in lent memory |
| `memory_guard.cuh`, `memory_slab.h` | memory for others; host slabs |
| `vision.h` | its interface |
| `vision.cu`, `vision_kernels.cuh`, `vision_video.cuh` | weights, batches, launches; kernels; video |
| `vision_layout.h`, `vision_resize.h`, `vision_cache.h` | host only |

From common: head, kv, memory, steer, lookup.
Not used: moe, router, tier, hc.

## Build

- `bash src/models/glimmer/build.sh` -> `build_glimmer/glimmer_run`, `build_glimmer/libqglimmer.so`. Windows: `CMakeLists.txt` -> `qglimmer.dll`.
- Variables: `SWITCHES.md`. Conversations: `GLIMMER_SLOTS` (`QE_MAX_SEQS`, else 16; at most 32); memory: `GLIMMER_KV`, `GLIMMER_HOST_GB`, `GLIMMER_POOL_GB`, `GLIMMER_KEEP_GB=a,b,c` (left free, as `--devices`), `QE_VRAM_ADAPT=0` (fixed pool); `GLIMMER_FRONT=0` (no copies on card 1), `GLIMMER_ROUTE=0` (each card stores into both others).
- The image tower alone: `tools/glimmer/vision_test.sh build`; without `-use_fast_math`, with `--expt-relaxed-constexpr`.

## Format of the K/V cache

`GLIMMER_KV`: bits of the window layers: 8 (default), 16 (Meta's scheme: BF16, attention in fp16), 4. Global layers: the trained 4 bits; drafter: INT8. A new one: an entry in `kv_form.h`, its branches in `kernels/kv_rows.cuh`. The default's kernels keep their instructions.

## Without P2P

- `QE_P2P=0`, or no peer access: what the cards and the tower (`Options::peer` false) exchange goes through pinned host memory. Same bits.

## Checks before a PR

- No GPU: `tools/glimmer/win_check.sh` (MSVC refuses); `tests/glimmer_*_unit.cpp` (pages, K/V formats, order, cards, conversations; `slab`: on a card); `tests/glimmer_close_unit.py`; `python3 tests/test_glimmer_vision.py` (resize, layouts, cache; with nvcc also `vision.cu` on a CUDA stand-in).
- Benches: `tools/glimmer/*_test.sh`.
- Engine: `tests/glimmer_start_test.py`; `glimmer_run --nll` (`tools/glimmer/gl_ref.py`), `--bits`, `--turns`, `--arms "A;B" --twin 2` (real rounds).
- Several cards: `--devices 0,1,2 --bits --ref FILE` gives the bits of one card. After a change of an exchange or a launch also with `GLIMMER_STALL=N` (cards late at random) and `GLIMMER_ORDER=1`.
- Server: `tests/glimmer_live_test.py`, `tests/glimmer_image_live_test.py`, `tests/glimmer_video_live_test.py`, `tests/glimmer_params_live_test.py` (start the server with its vector), `tests/glimmer_long_test.py` (long histories; also with `GLIMMER_POOL_GB=0.9`), `tests/glimmer_vram_test.py`.
- Images: `vision_test.sh run one --contract IMG` (the interface), `run one IMG` (rows against `gl_vref.py`; also one of fewer than 224 tokens, no multiple of 16); after a change to streams, events or memory `run all --cards 3 [--no-peer] --jitter IMG`: every bit must stay; pairs: `--cards 3 --deal VID..`.

## Pitfalls

- A step that would overwrite what a host copy still reads waits for it (`Conv::saving`). The rings hold a window only between `Conv::low` and `high`.
- The conversation a new one branches from (`source_`) must survive making room. Host copies are shared (`Units`): never written again.
- Every C function starts with `H(p)`: sets the thread's card.
- fp32 rows of `HID` values: order `f32_at`, use `ld16` / `st16`.
- INT8 rows cannot show NaN: one that is not finite says so in its largest value (`int8_row`).
- `AttP::q8` holds row tiles for `Card::qtiles` in all: a launch with more K/V heads divides them (`qcap`).
- Pages hold old data: what is read for a position not written yet must have no effect, not even by NaN (`--bits`).
- The server keeps the pointers of `qe_spec_io`, `qe_mask_buffer`.
- Several cards: no sum may cross a card. Launches in `prefill_ranges.cuh` report their memory (`note`).
- A gathered step writes the window rows of its K/V head only: `Impl::synced`.
- Cards may have unequal numbers of SMs: a table's layout follows `most_sms` (test: `GLIMMER_TEST_SMS`).
- The text must not depend on drafts: `--gen N`, `--drafts 0` and 15: same tokens.
- Trees of drafts (`Run::parent`): a branch's K/V lies in private copies of the last tiles (`attention_plan.h`), its ancestors at their true positions, until `Engine::accept`, before the next step. That moves whole tiles: keys behind the accepted row are anybody's (`Conv::high`). Penalties and masks take one chain.
- A step brings up to 64 tokens (`qe_step_tokens`: the server's limits count on it).
- Attention: a row's keys are cut by its own position only (`seg_tiles`), never by the launch: else a batch has other bits.
- Products: every kernel rounds a group's term by `term` (`kernels/format.cuh`) and adds it as int32: a row's bits do not depend on kernel, row count or grid.
- Launches whose blocks wait for other cards: never more than fit on the card (`waiting_blocks`), else unequal cards stand.
- Attention kernels wait for all their blocks: one block per SM, no second one on the card. `attention_zero.cuh` repeats the other's arithmetic: change both. It knows INT8 rings only.
- `attention_wide.cu`: no fast math, `-fmad=false`: its kernels must add in one order.
- `Conv::ids` name an image's positions by its content (ids from `IMG_TOKEN` on); only the ids of a run name rows.
- `qe_vision_job`: absent images need their K/V, `Sessions::begin` checks (`least`, else -7); such a prompt joins no other (`fresh`).
- `qe_create` records the graphs, steered ones last; the pool gives way (`pool_leaves`), then the context is set.
- Pages of the pool can move (`Engine::Impl::clear`): page numbers live in `Slot` and its device tables only.
- Writers of a pool page call `KvPool::written`: card 1 may have a copy.
- Image tower: q, k, v and the wide activations share one region of the work block: a writer waits for its last user.
- Image tower: 64 patches behind a list's end are multiplied with 0: keep them finite.
