# DSV4 engine (DeepSeek-V4.1-Flash, 2 to 4 x 24 GB + host RAM): agent notes

MoE model from a GGUF split set: hot experts in VRAM, the rest in host RAM on a CPU expert lane; DSpark drafts.
Namespace `dsv4`. Needs 3 x 24 GB cards and about 170 GB of host RAM; 2 and 4 cards are opt-in (`DSV4_NC=2` / `DSV4_NC=4`).
Without peer access 3 and 4 cards exchange through pinned host memory (slower); 2 run with the attention unsplit.

## Layout

One device translation unit, `engine.cu`: it includes the top-level `.cuh` pieces in a fixed order inside
`namespace dsv4`. Pieces are not standalone headers.

| File | Holds |
|---|---|
| `engine_plan.h` | split plan from the card count: attention / wo_b shares, head rows, layer cut, `MAXCARDS`, `DSV4_NC` (CPU only) |
| `engine.h` | model constants (`D`, `NL`, `NE`, ...), `Options`, the C++ engine API used by `main.cpp` / `capi.cpp` |
| `state.cuh` | `Engine`, `Card`, `Layer` and the other runtime structs |
| `load.cuh`, `load_cards.cuh`, `load_layers.cuh`, `load_slots.cuh`, `load_host.cuh`, `load_util.cuh` | `create()` (one function: its head, then body pieces in order); load helpers |
| `load_gguf.cpp/.h`, `load_gguf_model.h`, `load_gguf_hooks.h` | GGUF reader; model from a GGUF split set + DSpark container; GGUF expert-mode hooks (setup, pool layout, host copies, gq8 repack) |
| `format_kvpack.h` | packed 4-bit rows of the compressed K/V pool (`DSV4_KV_PACKED`): sizes, codes, unpack; host and device |
| `vision_rows.h`, `step_vision.cuh` | rows of images by the ids of their positions (>= 2^30, made of the content); what is different at such a position (embedding, `bias_vl`, no Engram, no copied draft) |
| `format_gguf_iq.h`, `format_gguf_xfmt.h`, `format_m23.h` | weight formats: GGUF i-quant engine layout (type table from `src/common/qtypes.h`, grids and scalar decode from `src/common/qtypes_gguf.h`), per-layer expert format, FP4 -> M23 load conversion |
| `step_launch.cuh`, `step_layer.cuh`, `step_graph.cuh`, `step_engram.cuh`, `step.cuh` | launch helpers and profile names (`LPN`); layer forward; whole-step decode graph; dump / mHC mixes / Engram; decode entry points and setters |
| `attention.cuh`, `moe_prefill.cuh`, `moe_decode.cuh`, `head.cuh`, `prefill.cuh` | attention + indexer host side; routed experts (prefill / decode); LM head; `prefill()` |
| `moe_decode_gguf.cuh` | GGUF mode decode GEMV dispatch `gg_moe` (+ `DSV4_GG_FP32`); included by `load_util.cuh` after `load_gguf_hooks.h` |
| `tier.cuh`, `tier_plan.cuh`, `tier_slots.cuh` | expert tiers: reports and reset; prediction and prefill plan; VRAM slots and admissions |
| `tier_lane.cpp/.h`, `tier_lane_isa.cpp`, `tier_lane_*.h` | CPU expert lane (built three times: Zen 4 AVX-512, opt-in Skylake-SP AVX-512BW, and AVX2, picked at run time); GGUF lane kernels, prefill-on-CPU, column form |
| `tier_link*.h`, `tier_seed*.h`, `tier_sparse.h` | link lane (`DSV4_LINKLANE`, refused at start: not finished), seed tier (`DSV4_SEEDTIER`, default on), sparse expert reads |
| `kv.cuh`, `kv_seq.cuh` | compressed K/V pool, lazy context; sequence snapshots, trim, park / unpark |
| `memory_borrow.cuh`, `memory_guard.cuh/.h` | workspace borrowing; host memory guard and VRAM guard (`vram_guard`) |
| `drafter.cuh`, `drafter_spec.cuh` | DSpark draft head, verify, rollback; speculative decode |
| `prefill_prof.h` | `DSV4_PPROF` prefill stage profile |
| `kernels.cuh` + `kernels/` | device code by role: `kernels.cuh` includes `format*`, `hc`, `attention*`, `router`, `moe`, `head`, `steer_hc`, `drafter`, `exchange`; `engine.cu` includes `format_gguf*` (GGUF pool GEMV, fused prefill experts, gq8 pack), `tier_link`, `drafter_i8` directly |
| `main.cpp`, `capi.cpp`, `sample.cu/.h` | `dsv4_run` CLI; C API of `libqdsv4.so` (server); sampling over `src/common/kernels/sample.cu` |
| `SWITCHES.md` | generated list of every env switch |

arch/ (DSV4 only, no canonical role): `arch/engram.cuh`: Engram row kernels (`k_eg_*`, conditional memory of layers 1 and 14).

From common: none (no role file of `src/common/`; its JSON, safetensors, steering, diagnostics, ledger and sampling code is used).

Not used: config (the compile-time constants live in `engine.h`).

## Build

CMake targets `dsv4_run` and `qdsv4` (`libqdsv4.so`), defined in `CMakeLists.txt` here (Linux only, not in `all`).

- `bash src/models/dsv4/build.sh`: configures and builds `build_dsv4/`, where the server looks. `OUT=<dir>` moves it (a
  relative `OUT` is taken from `src/models/dsv4/`); `CXX=` picks the host compiler (default the first `g++-15` on PATH,
  else `g++`; GCC >= 13).
- Flags that must not change: the header of `CMakeLists.txt` here (sm_86 only, no fast math, no `-DNDEBUG`, no
  `-march`, static CUDA runtime).

## Flags

- User settings: `docs/models/deepseek-v4.1-flash.md` and `docs/advanced.md`.
- Every env switch: `SWITCHES.md` (grep it). `kind` `user`, `internal` (A/B, debug, probes) or `test` (test hooks).

## Checks before a PR

- CPU unit (ctest): `dsv4_vguard_unit` (VRAM guard), `dsv4_plan_unit` (split plan), `dsv4_kvpack_unit` (packed K/V rows); `tests/test_dsv4_card_arrays.py` (finds
  arrays with a literal size that are indexed or filled by card). The engine must build (`build.sh`).
- 3 against 4 cards: `tools/dsv4/cards_compare.py` (equal tokens and logits with the same experts in VRAM, a soak, then speed).
- A kernel that polls for another card's words or stores them runs on the card's main stream (`c.st`), the push before the pull; else cards can hang.
- Output and speed need 3 cards and the host RAM. Runner, before and after in one session (`CONTRIBUTING.md`):
  `build_dsv4/dsv4_run --gguf <GGUF dir> --profile data/dsv4/expert_profile_maya_s.txt --dyn-window -1 --ids ids.txt --gen 256 --out run.txt`
  Compare `run.txt` (token ids); the `prefill` and `decode` lines on stderr give tok/s. `--dyn-window -1` keeps the expert
  tiers fixed: for output checks only, leave it out for speed.
- Server side: `tests/test_dsv4_shared.py` (CPU; needs `QE_DSV4_MODEL=<GGUF dir>`).
- Model packages: `tools/dsv4/gguf_set.py` checks a package directory (a GGUF set plus `dspark/` with a manifest) and
  makes its expert files from the quantizer's originals; test `tests/test_dsv4_gguf_set.py` (CPU, no model).

## Pitfalls

- The text depends on which experts sit in VRAM (another sum order): compare builds only with the same free VRAM on
  every card, from a fresh start. A card that also drives a display holds fewer experts.
- No first launch of a kernel, no allocation on a card inside a pass: the driver may wait for a card whose kernel waits for this thread (20 s, then `unspecified launch failure`).
  Own kernels load at the start (`preload_kernels`; the sampler's by a dry run), others on these cards (the image encoder) launch inside `qe_drv_gate`.
- Token ids can be >= 2^30 (rows of an image): never index a table of the vocabulary with `toks` unchecked.
- `deq_elems` also decides how many experts of a prompt are summed together: another size is another text (runner: compare the ids with the last release).
- The CPU lane code depends on the host compiler: build both sides with the same one.
- A card index (`Layer::card`, position in `Engine::cards`) is not a CUDA device number (`Card::dev`): compare cards by index.
- The exchange kernels for two peers (3 cards) and for more (`*_n`) carry the same words: change both.
- The compressed K/V rows and index keys have two forms (bf16, or packed with `DSV4_KV_PACKED=1`): take addresses from
  `kv_rowp` / `ik_rowp`, sizes from `kv_row_b` / `ik_row_b`, never `HD * 2`. A kernel that reads them is a template on the
  form (`PK`) with its instance picked in `step_launch.cuh` (`KR_*`), so the flag-off machine code stays as it is.
- `create()` stays one function: `load_cards.cuh` .. `load_host.cuh` are body pieces using its locals.
