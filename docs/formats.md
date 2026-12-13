# QEngine checkpoint formats

Back to the [README](../README.md).

This page describes the files QEngine reads for Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B, so that other tools
can write them and other engines can read them. It is format version 1.

The normative code is the numpy reference decoder in `tools/qformats/spec.py`.
`python3 tools/qengine_convert.py verify DIR` (numpy only, CPU) checks a directory against this page (file set, index, every quantized tensor's container, the tag tables, the layer rules, a
decoded sample of each tensor class, the side files). Where this page and `spec.py` disagree, `spec.py` is right and
this page has a bug.

Words used here:

- **N, K**: a weight matrix in `nn.Linear` orientation, N output rows by K input columns.
- **group**: 128 consecutive columns of one row share one scale (g128). Every quantized format here is g128,
  symmetric, with no zero point.
- **packed words**: `I32` tensors read as unsigned 32-bit little-endian words. Field j of word c holds column
  `(32 / bits) x c + j`, least significant bits first.
- Tensor dtypes are safetensors names (`I32`, `I8`, `U8`, `F16`, `BF16`, `F32`, `I64`).

## File sets

### Qwen3.8-27B

| file | content |
|---|---|
| `model.safetensors` | the whole trunk in one file (embeddings, every layer, lm_head, vision tower); sharded checkpoints are refused at start |
| `model_mtp.safetensors` | the MTP layer (`mtp.*`), 16-bit; optional (without it the engine drafts without MTP). 27B: a projection may also come already packed (`weight_packed` + `weight_scale`, 4-bit symmetric, group 128, BF16 scales, no zero points or `g_idx`); it is then used as stored instead of being rounded to INT4 at load. Each group the engine loads as one matrix (q / k / v, gate / up) is either all packed or all 16-bit. The 27B import keeps an export's quantized MTP projections this way when they fit |
| `model_mtp_ft.safetensors` | an MTP head tuned on the base trunk; optional, used only when its tensor names and shapes match `model_mtp.safetensors` (a packed projection counts by its unpacked name and shape) |
| `token_rank.bin` | the draft vocabulary (below); optional |
| `config.json` | the Hugging Face config; `quantization_config` in compressed-tensors `pack-quantized` form |

### Flash family (Qwen3.8-Flash-Next, Qwen4-35B-A3B)

| file | content |
|---|---|
| `base.safetensors` | embeddings, lm_head, the final mixer, the vision tower |
| `layer-LL.safetensors` | one file per layer (`LL` = 00, 01, ...) |
| `experts-LL.safetensors` | optional: the routed experts of layer LL in their own file (often a link) |
| `ngram_int8.safetensors` | the n-gram (PLE) table, INT8 rows (below) |
| `mtp.safetensors`, `mtp-int4.safetensors` | the MTP layer: both must exist (the server opens both); a name present in both must have identical bytes |
| `model.safetensors.index.json` | `weight_map` name -> file |
| `token_rank.bin`, `expert_prior.bin`, `cold_experts.json` | side files (below), optional |
| `dflash2/` | the DFlash2 drafter (Qwen4), optional |
| `qengine-assets/` | the converter's release assets of an official Qwen4 checkpoint (manifest, Hessians, `SHA256SUMS`; below); never loaded |

How the engine opens them: every `*.safetensors` at the top level of the directory (subfolders are not read) whose
name does not start with `mtp` is one tensor store; `mtp.safetensors` + `mtp-int4.safetensors` are a second one. The
file names inside a store do not matter. A tensor name may appear in two files of one store only with the same dtype,
shape and bytes.

Dtypes: in the Flash family every tensor that is not one of the quantized containers below is **BF16**, in both stores
(norms, `A_log`, `dt_bias`, `conv1d`, gates, the router, attention, hyper-connection matrices, the MTP layer, the vision
tower). The engine reads these without a dtype check, so an F16 or F32 tensor there loads as wrong values. The only
other dtypes are the containers (`I32` packed words, `I8` GDN levels, `F16` / `BF16` scales, `F16` tags), the n-gram
table (`U8`) and the PLE index constants (`ple.ple_embedding.layer_multipliers`, `ngram_heads_offsets`,
`ngram_heads_vocab_sizes`, `I64`). This differs from the 27B, which reads `A_log`, `dt_bias` and the KV scales as F32
when they are F32.

The index: the engine does not read it, but the server loads the vision tower (`model.visual.*`) through it, so those
entries must be right. Writers list every tensor of every top-level `*.safetensors` file in the directory (links
included) and nothing else; converter assets (`qengine_*.safetensors`) are not checkpoint files: the tools leave them
out of every file list (index, manifest, verify), and `verify` warns about one in the top level, which the engine would
map; `verify` reports other gaps as warnings. The indexes of the official Qwen4-35B-A3B checkpoints published
before 2.2 are stale outside `model.visual.*` (expert tensors missing, entries no file holds) and the Flash-Next ones
miss the n-gram table; `qengine_convert.py index DIR --out FILE` (or `--write`) rebuilds an index from the files.

## INT4 g128

Used for: 27B layer projections; Flash-family routed experts (checkpoints A, B, Flash-Next), shared experts, GDN and PLE
projections when quantized, and the MTP block in `mtp-int4.safetensors`.

| tensor | dtype | shape |
|---|---|---|
| `<name>.weight_packed` | I32 | `[N, K/8]`, or `[E, N, K/8]` for stacked experts |
| `<name>.weight_scale` | BF16 or F16 (by class, below) | `[N, K/128]`, or `[E, N, K/128]` |
| `<name>.weight_shape` (27B only) | I64 | `[2]` = `[N, K]` |

Decoding: nibble j of word c is column `8c + j` and stores `u = q + 8` (0..15). The weight is `w = (u - 8) x s`, where
s is the scale of the column's group.

Scale dtype by class:

| class | scale |
|---|---|
| 27B layer projections | BF16 |
| Flash routed experts, shared expert (trunk and MTP) | F16 |
| Flash GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, PLE `key_proj` / `value_proj`, MTP attention and `fc_*` | BF16 |

Stacked experts: `mlp.experts.gate_up_proj` is `[E, 2I, H]` with the gate rows first, then the up rows;
`mlp.experts.down_proj` is `[E, H, I]`. The shared expert uses the same gate-then-up stacking in
`mlp.shared_expert.gate_up_proj`.

## INT8 g128

### 27B

| tensor | dtype | shape |
|---|---|---|
| `<name>.weight_packed` | I32 | `[N, K/4]`: byte j of word c is column `4c + j`, storing `u = q + 128` |
| `<name>.weight_scale` | BF16 | `[N, K/128]` |
| `<name>.weight_shape` | I64 | `[N, K]` |

`w = (u - 128) x s`. One width per checkpoint: all layer projections are INT4, or all are INT8.

### Flash GDN projections

| tensor | dtype | shape |
|---|---|---|
| `<name>.weight` | I8 | `[N, K]`, levels -127..127 |
| `<name>.weight_scale` | BF16 | `[N, K/128]` |

`w = q x s`.

`in_proj_qkv` is `[2 x lk + lv, H]`, `in_proj_z` `[lv, H]` and `out_proj` `[H, lv]`, with lk = `linear_num_key_heads x
linear_key_head_dim` and lv = `linear_num_value_heads x linear_value_head_dim` from the config.

### BF16 tensors the engine turns into INT8 at load

Many BF16 tensors (attention q/k/v/o, the router, lm_head, the hyper-connection matrices, a BF16 shared expert, BF16
PLE k / v, BF16 GDN projections) are quantized to INT8 g128 when the engine loads them. The rule, per row and group of
128 values v:

- `s = bf16(max|v| / 127)`, rounded to nearest even;
- `q = clamp(round_half_even(v x (1 / s)), -127, 127)`, and q = 0 when s = 0.

The engine is built with fast GPU math, so its `max|v| / 127` and its `1 / s` are the GPU's approximate division and
reciprocal. A CPU writer that divides correctly rounded (`spec.quantize_w8`) matched every scale and all but about 7
codes per million (each off by one at an exact .5 tie) on 2.08 billion GDN values of the Flash-Next D2 checkpoint. That
is a measurement on one checkpoint, not a proof for all inputs. To store exactly the engine's values, use the engine's
own kernel (`build/qe_w8q`, needs a GPU).

## NF4 and kf (Qwen4-35B-A3B routed experts only)

| tensor | dtype | shape |
|---|---|---|
| `mlp.experts.{gate_up,down}_proj.weight_packed` | I32 | `[E, N, K/8]`: nibble j of word c = column `8c + j`, the code itself (0..15, no bias) |
| `mlp.experts.{gate_up,down}_proj.weight_scale` | F16 | `[E, N, K/128]` = group scale / 8 |
| tag `mlp.experts.nf4_levels` or `mlp.experts.kf_levels` | F16 | `[16]` = fp16(8 x level), ascending |

The code indexes the ascending level table. The tag selects the format of the layer, and the engine checks it bit for
bit against its own table, so it must hold exactly these fp16 values:

| format | tag (fp16 bits, codes 0..15) |
|---|---|
| NF4 | c800 c592 c433 c252 c08d bdea b9d4 0000 3918 3d26 3fe0 4168 430d 4480 45c9 4800 |
| kf | c800 c610 c4bb c354 c17a bf99 bc78 b5e3 35e3 3c78 3f99 417a 4354 44bb 4610 4800 |

The NF4 levels are QLoRA's table. The kf levels are symmetric: magnitudes 0.046, 0.1396, 0.2374, 0.3423, 0.458,
0.5914, 0.7577, 1.0, each rounded as fp16(8 x m) / 8; codes 0..7 are the negative levels from -1 up, codes 8..15 the
positive ones.

Numerics: the decode kernels compute `w = tag[c] x scale` in fp16 (tag = 8 x level, scale = group scale / 8), so the
product is rounded to fp16 once (`spec.lut4_g128`; `spec.lut4_g128_exact` gives the unrounded product). The prefill
kernels use int8 levels `round(127 x level)` and multiply by `8 / 127 x scale`, so prefill sees the levels
rounded to 1/127:

| format | int8 levels in prefill (codes 0..15) |
|---|---|
| NF4 | -127 -88 -67 -50 -36 -23 -12 0 10 20 31 43 56 71 92 127 |
| kf | -127 -96 -75 -58 -43 -30 -18 -6 6 18 30 43 58 75 96 127 |

## INT6 (Qwen4-35B-A3B routed experts only)

| tensor | dtype | shape |
|---|---|---|
| `mlp.experts.{gate_up,down}_proj.weight_packed` | I32 | `[E, N, K/8]`: the low 4 bits of each code |
| `mlp.experts.{gate_up,down}_proj.weight_hi` | I32 | `[E, N, K/16]`: the high 2 bits (field j of word c = column `16c + j`); its presence is the format tag |
| `mlp.experts.{gate_up,down}_proj.weight_scale` | F16 | `[E, N, K/128]` |

`c = low | high << 4` (0..63), `w = (c - 32) x s`.

## Layer rules (Flash family)

These are the engine's load-time checks. `verify` applies them before you try to load the model.

- **Qwen3.8-Flash-Next** reads routed experts, the shared expert and PLE `key_proj` / `value_proj` as INT4 only. NF4,
  kf and INT6 experts, a BF16 shared expert and BF16 PLE key / value exist only in the Qwen4-35B-A3B engine: the
  Flash-Next engine would read NF4 / kf / INT6 codes as INT4 (wrong values) and stops at load on a missing INT4 shared
  expert or PLE tensor. The rules below that mention them are Qwen4-35B-A3B rules.
- One routed-expert format per layer: INT4 (no tag), NF4, kf or INT6. A layer cannot carry both tags, or a tag and
  `weight_hi`.
- One expert group size per checkpoint: if any layer is INT6, layer 0 must be INT6 and no layer may be NF4 / kf. INT4
  layers in an INT6 checkpoint are read as INT6 codes, which is lossless.
- The shared expert is either INT4 (`mlp.shared_expert.gate_up_proj` / `down_proj`, F16 scales) or BF16
  (`mlp.shared_expert.{gate,up,down}_proj.weight`, INT8 at load).
- A BF16 shared expert needs NF4, kf or INT6 experts in that layer.
- kf experts need the BF16 shared expert.
- QSA attention q/k/v/o stay BF16 (INT8 at load). An INT4 q_proj is read only when no BF16 q_proj is present.
- GDN `in_proj_qkv` and `in_proj_z` share one form: both INT4 packed, both INT8 or both BF16 (the engine stops at load on
  a mix). `out_proj` may differ from them.
- PLE `key_proj` `[hc_count x ple_embed_dim, H]` and `value_proj` `[H, ple_embed_dim]` must exist on layer 1 (INT4; on
  Qwen4-35B-A3B also BF16, quantized to INT8 at load).

## n-gram (PLE) table

`ngram_int8.safetensors` holds 128 tensors `model.language_model.layers.1.ple.ple_embedding.ngram_q8.shard_<i>`, each
`U8 [R, D + 2]`. Each row is D int8 values followed by the row's fp16 scale (little-endian), and `x = q x scale`.

| model | R | D |
|---|---|---|
| Qwen3.8-Flash-Next | 2,500,012 | 160 |
| Qwen4-35B-A3B | 1,250,028 | 128 |

The original BF16 table (`ngram_embedding.shard_<i>.weight`, BF16 `[R, D]`) is also read when no INT8 table is present.

## Side files

| file | format |
|---|---|
| `token_rank.bin` | int32 token ids, most frequent first, all distinct and below the vocabulary size. The 27B engine reads min(98,304, vocabulary) ids, the Flash engine the first 65,536 |
| `expert_prior.bin` | float32 `[layers][experts]`, exactly that many values (another model's file is ignored) |
| `cold_experts.json` | `{"layers": [[expert ids], ...]}` |
| `qengine_convert.json` | written by `tools/qengine_convert.py`: format version, source, the merged LoRA adapter (id, rank, alpha, rsLoRA, patterns, initialisation, merged tensor count, sha256 of its weights and of its adapter_config.json), method per tensor class (with which classes are lossy), what came from another checkpoint (KV scales, MTP head, tokenizer files and their origin, side files, the DFlash2 drafter, the base of a fast conversion and its check), the config fields taken from the source (`config_carried_from_source`), and the checks (27B: the largest scale rounding; Flash-Next: the number of expert matrices checked bit for bit and the RTN error per class; fast mode: every requantized unit decoded and held against the source and its written bytes read back, `requantized_check` per class: units, mean / max relative error and bound, the largest per-group relative error and max ratio and their bounds; with a LoRA, `edit_survival` per class and per touched tensor: the share of the adapter's change the requantized codes carry over the official ones, its cosine, the change relative to the weight, and the RTN error relative to the change) |
| `qengine-assets/qengine_manifest.json` | a base manifest (below) |
| `qengine-assets/qengine_hessians.safetensors` | the base's layer-mean GPTQ Hessians for quality mode (below) |
| `qengine-assets/SHA256SUMS` | sha256 of the two files above and of `model.safetensors.index.json`, paths from the checkpoint directory (`sha256sum -c qengine-assets/SHA256SUMS`) |
| `qengine_report.json`, `qengine_report.md` | written by `qengine_convert.py report` (below): the quality report of a converted Qwen4 model, a verdict (PASS / WARN / FAIL) and the status of each part |

## Base manifests (fast mode)

`qengine_manifest.json` describes one official checkpoint against the BF16 checkpoint it was built from.
`qengine_convert.py convert --mode fast --base DIR` uses it to keep the official bytes of every unit a BF16 fine-tune
(or a BF16 model with a merged LoRA adapter, `--lora DIR`) left unchanged and to quantize again (RTN, in the base's own
format) only what changed. Converting the base BF16 itself reproduces the official files byte for byte.

Schema (JSON, `manifest_version` 1):

| key | content |
|---|---|
| `manifest_version`, `format_version` | 1 and the format version of this page; other values are refused |
| `target`, `family` | the target name (`qwen4:a-kf`, ...) and the family adapter |
| `base` | `id` (the published repo of the checkpoint in a released manifest; for one you build: `--base-id`, else the checkpoint id, else the directory name), `dir_name`, `config_id` (`qengine_checkpoint` of the base's config.json, or null) |
| `source` | `id` (a label: `--source-id`, else the directory name) and the sha256 of the BF16 checkpoint's `model.safetensors.index.json` (what identifies it) |
| `src_info` | per source tensor (official name): `[dtype, shape]` |
| `units` | per unit: sha256 of its bytes. A unit key is the tensor name, or `name#e` for expert e of a stacked `[E, ...]` tensor |
| `files` | per official file (a plain `*.safetensors` name, no directory part): `size`, `header_sha256` (the 8-byte length plus the JSON header), `sha256` (whole file), optional `sha256_accepted` (the whole-file sha256 of the same file in other published revisions of the repo: same size and header, other bytes), `tensors` |
| `files.*.tensors` | per tensor: `kind` (`pass`: the source tensor as is; `q`: quantized; `split`: rows of one expert of a fused source tensor, `rows` = `[r0, r1]` or null; `ngram`: INT8 rows of one n-gram shard; `tag`: an NF4 / kf level table), `units` (a list of units, each a list of `[source name, expert or null]` members, concatenated along rows), `class`, `official` (how the official file made it); `q` adds `fmt` (`int4` / `kf` / `nf4` / `int6`), `sdt` (the scale dtype) and `stacked` |
| `side_files` | per side file of the base (`config.json`, the tokenizer group, the chat template, the generation / processor configs, `token_rank.bin`, `expert_prior.bin`, `cold_experts.json`): `sha256`, `size`, optional `sha256_accepted` (as in `files`) |
| `revisions` | optional: per accepted later revision, `label` and the `files` it changed |
| `dflash2` | the DFlash2 drafter the engine picks for the base (`dflash2/` in it, else the sibling `Qwen4-35B-A3B-DFlash2/`): `where`, `sha256`, `size`; or null |

What the converter checks before it writes: every file name is a plain name (no directory part, drive, Windows
device name such as `CON`, `CONIN$`, `CLOCK$`, `COM1`-`COM9` / `COM¹`-`COM³`, no `<>"|?*` or control characters,
and no two names that differ only in case); the base's `config.json` `qengine_checkpoint` equals `base.config_id` (a base config without it is refused
when the manifest has one); each file's size and header hash; and, unless `--trust-base`, the sha256 of every file the
output takes bytes from (`sha256` or one of `sha256_accepted`: every published revision of the repo is accepted, and
the output takes the bytes of the revision you downloaded): the tensor files, every base file it copies (`config.json`, the tokenizer group, the chat
template, the side files) and the drafter. A copied file the manifest has no hash for (a manifest built by an earlier
version) and a drafter the manifest does not list are copied with a plan note naming them as unchecked. The source must
have every `src_info` tensor with that dtype and shape (the MTP layer and the vision tower may be absent as wholes: then
the base's are used); a unit only partly present and a changed unit with NaN / Inf are refused by name. A text-only save
(`model.layers.*`) and per-expert experts (`mlp.experts.<e>.{gate,up,down}_proj.weight`) are read under the official
names: expert e of a fused tensor is byte for byte gate_e then up_e, so the unit hashes are the same.

With a LoRA adapter (`--lora DIR`) the source must be the BF16 the base was built from: any unit whose own bytes (before
the merge, inside or outside the adapter's tensors) differ from the manifest is refused, so a LoRA is never merged
into another fine-tune. The adapter is refused when its initialisation changes the base
(`init_lora_weights` PiSSA / OLoRA / CorDA / LoRA-GA / LoftQ, or a `loftq_config` / `corda_config` / `lora_ga_config`:
such an adapter is right only on its residual base; PEFT converts it into a plain LoRA with
`save_pretrained(..., path_initial_model_for_weight_conversion=...)`), for DoRA and the other variants,
any other true `use_*` flag (only `use_rslora` is applied), `fan_in_fan_out`, a `layers_pattern` other than `layers`, tensors excluded by `exclude_modules` or outside
`layers_to_transform` or the targets, and NaN / Inf values. Per-expert LoRAs (`mlp.experts.<e>.*_proj`) are placed on
expert e of the fused tensors. A tokenizer group saved in the adapter's directory is used when its vocabulary, added
tokens, merges, normalizer and pre-tokenizer equal the source's (refused otherwise; other differences, such as the
decoder or the added tokens' flags, are noted); a chat template alone (`chat_template.jinja` or the `chat_template` key
of its `tokenizer_config.json`) replaces the source's template. The checkpoint id covers the tokenizer group and the
template the output carries.

After writing, every requantized unit is decoded with the reference decoders and its relative error held against the
source (bounds per unit: INT4 / kf / NF4 0.2, INT6 0.05, n-gram rows 0.05; per group of 128, or per n-gram row, above a
floor of 1 % of the unit's median group norm: relative error 0.9 for the 4-bit formats and 0.5 for INT6 / n-gram rows,
largest decoded value at most 1.2 / 1.1 times the source's largest), and the written bytes are read back from the file
and compared. A requantized unit is not byte-identical to a torch-made RTN of the same values in every group
(near-ties of the clip search can rank differently), so requantized units are checked by decoding, not by bytes.
In fast mode requantized units use RTN, so a changed routed expert loses the official GPTQ calibration; `edit_survival`
in the record shows how much of a LoRA's change the new codes keep.

## Quality mode and shipped Hessians

`--mode quality` quantizes the changed units of the calibrated classes (routed experts; the shared expert and PLE
`key_proj` / `value_proj` where the target stores them in 4 bits) with GPTQ: act-order, static g128 scales chosen by an
H-diagonal-weighted search over clip candidates, damping, the official recipe of each target (A-KF / A-INT6 / A-NF4
one recipe, A / B the INT4 one). On the official calibration rows the tool reproduces the official A-KF and A codes
byte for byte. Other changed classes are RTN as in fast mode. The Hessians come from either

- `--calib FILE`: a calibration forward of the source (+ LoRA) through its BF16 trunk; routed experts get per-expert
  Hessians (routing-weighted, plus a layer-mean prior), or
- `--hessians FILE`: a Hessian file measured once on the base (below); routed experts share one Hessian per layer and
  projection.

Checks after GPTQ, per unit: the output error tr(dW H dW^T) / tr(W H W^T) of the stored arrays (decoded with the
reference decoders) at most 0.1 and below the same unit's RTN error on the same H; relative weight error at most 0.35
(4-bit) / 0.1 (INT6); per group 3.0; the largest decoded value at most the recipe's largest level times its largest
scale candidate (+1 %). GPTQ moves weights along directions the calibration data does not use, so the per-group bound
is looser than RTN's.

The Hessian file (`qengine_hessians.safetensors`, F32 tensors, `L` = the layer):

| tensor | shape | content (x = the layer's MoE input rows of the BF16 trunk, T = the calibration rows) |
|---|---|---|
| `model.language_model.layers.L.moe_gate_up` | `[H, H]` | sum over t of (sum over the top-k routing weights w_tk^2) x_t x_t^T, / T |
| `model.language_model.layers.L.moe_down` | `[I, I]` | sum over routed (t, e) of w_te^2 h h^T with h = silu(gate_e x_t) * up_e x_t of the base expert, / T |
| `model.language_model.layers.L.shared_gate_up` | `[H, H]` | sum over t of g_t^2 x_t x_t^T, g = sigmoid(shared_expert_gate x_t), / T (targets with an INT4 shared expert) |
| `model.language_model.layers.L.shared_down` | `[Is, Is]` | the same weights over the shared expert's h, / T |
| `model.language_model.layers.L.ple_kv` | `[P, P]` | sum over t of x_t x_t^T of the PLE input, / T (layers with PLE, targets with INT4 PLE k / v) |

Metadata (strings): `format` = `qengine-hessians`, `version` = `1` (another version is refused), `family`, `form` =
`layer-mean`, `source` (JSON: `id` and the sha256 of the BF16 index, as the manifest's `source`), `calibration` (JSON:
the case file's name, sha256, `cases`, `tokens`, `set`, the pinned `files`, `exclude`: the evaluation files whose
12-grams the set leaves out, by sha256, and `tokens_per_pool`), `rows`, `cases`, `layers`, `classes`, `target`,
`base`, `tool`, and `made` only when the maker passed a date (without it the same inputs give the same bytes). The
converter refuses a file whose family or form differ from the base manifest's, whose BF16 source differs (by the index
sha256 when both name one, else by id; equal shas with different ids are a note), that lacks a layer and class the
conversion needs, holds one of a wrong width, or has NaN / Inf in a matrix the conversion reads.
GPTQ is invariant to a common scale of H, so the division by T changes no code beyond float rounding.

## Quality report (`qengine_convert.py report`, Qwen4, Linux)

`report --model DIR --build ROOT --work DIR --src BF16 [--lora DIR] [--official DIR]` measures a converted model and
writes `qengine_report.json` and `qengine_report.md` into it:

- **KL against the source**: the engine's teacher-forced log-probabilities on every row of a KL case set plus four
  short chat probes against a CPU fp32 forward of the source BF16. With `--lora` the reference applies the adapter in
  fp32 (W + scale B A, no bf16 rounding), as the adapter computes when served unmerged; `--merge-loss` adds the
  bf16-merged reference and reports what the merge's one rounding costs. Probes are scored on their reply rows (from
  the row that predicts the first reply token), and the first reply token's KL is shown on its own. Every case must be
  scored and finite, or the part fails.
- **Fine-tune survived** (with `--official`, the conversion's base): the share of the edit the conversion carried,
  (KL(src || official) - KL(src || converted)) / (KL(src || official) - KL(base || official)). The denominator is the
  edit the official checkpoint lacks, above its own quantisation floor; below 10 % of that floor the edit is "not
  measurable". A share below 0.25 fails, below 0.75 warns. Without an edit (the source is the base) the raw ratio
  KL(src || converted) / KL(src || official) is shown and should be about 1.
- **Server start**: the build's `server/run.sh`, `/health`, one request (17 x 23 -> 391), stopped by its process group.
- **Drafter and c=1 speed**: tokens per step and decode tok/s with the default drafter and with MTP only, on two
  built-in prompts (a code task and an essay; `--prompts DIR` replaces them); the recommendation follows decode tok/s.

`--kl-cases FILE` takes `[{id, token_ids}]` or `{"cases": [...]}`; `--kl-ids a,b,...` picks cases in that order, and
`--kl-ids qwen4` the 10 cases of my Qwen4 KL set from the public reference set's `corpus/all-cases.json`.

Each part reads ok, warn, failed (with the reason) or skipped (with the reason, e.g. `--quick`, no `--official`); the
exit code is 0 for PASS / WARN, 1 for FAIL and 2 when refused. A previous report is moved into the work directory when
a new one starts; the new one is written atomically, also when a part fails or the run is interrupted. Results in the
work directory are reused only when their content key matches: the sha256 of every file of the model and source
directories (cached by size, mtime and inode), the adapter's weights and config, the cases, the engine binary, the GPU
name, the prompts and the run parameters; failed runs are never reused, and `--fresh` recomputes everything. GPU runs
take the `--gpu-lock` flock one at a time.

## What is not a format

At load, the engine rearranges words into its kernels' fragment order (nibble interleaving, byte permutes, NF4 / kf
register layouts, the INT8 tile layout). Those orders are internal and change between versions. Files always use the
plain row-major layouts above.

## Test vectors

One group of 128 columns, codes in column order:

- INT4: codes `0, 1, ..., 15, 0, 1, ...` give words `0x76543210, 0xfedcba98` (repeated). With scale bf16 `0x3c00`
  (2^-7), column 0 decodes to `(0 - 8) x 2^-7 = -0.0625`.
- INT6: codes `c_i = 5i mod 64` (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 1, 6, 11, ...) give low words
  `0x3e94fa50, 0xb61c72d8, ...` and the first high word `0x03fa9500`.

`tests/test_qformats.py` checks these vectors, the tag tables against the kernels' constants, and each reference
decoder against an independent writer.
