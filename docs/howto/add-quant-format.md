# How to add a weight quant format

## When to use

A new on-disk weight format for an engine (codes + scales of a new bit width or grid), or an existing format for a
new tensor class (e.g. INT8 instead of INT4 routed experts). Not for a new GGUF type of the DeepSeek engine.

## Steps

Worked example: INT8 g128 routed experts for Flash-Next (`qfn`; not implemented). The format itself exists
(`QT_INT8_G128`: GDN INT8 and the at-load shared-expert records); what is new is its use for routed experts.

1. Table entry (skip when the format exists). Add one line to `qtypes::TABLE` in `src/common/qtypes.h` and the same
   line, same position, to `_ROWS` in `tools/qformats/qtypes.py`: name, kind (`K_G128` / `K_ROW` / `K_GGUF` /
   `K_PLAIN`), ggml id or `GG_NONE`, block, block bytes, code bits, scale group, scale bytes, `deq`. Write the host
   dequant in `qtypes::deq()` with the converter's numerics (fp32 multiply; fp16 rounding only where the kernels
   round). A GGUF i-quant or K-quant goes in `qtypes::deq_gguf()` (`src/common/qtypes_gguf.h`; `deq()` returns
   false for those, Q8_0 stays in `deq()`; callers use `deq(..) || deq_gguf(..)`); the Python twin keeps one `deq()`.
   Example: `QT_INT8_G128` = 128 weights, 130 bytes (128 int8 + one bf16 scale), `w = q * s`.
2. Reference decoder for the converter: the format's numpy decoder in `tools/qformats/spec.py` (normative, written from
   the rules) and the twin's `qtypes.deq()`. Example: `spec.int8_g128_gdn` already decodes I8 [N, K] + scale [N, K/128].
3. Converter option: the writer in `tools/qformats/` (`gptq.py` `FORMATS` / `rtn.py` / `targets.py`), plus a tag the
   loader can see. Example: an `int8` format that writes `mlp.experts.{gate_up,down}_proj.weight` I8 [NE, rows, K] +
   `weight_scale` BF16 [NE, rows, K / 128] and a tag tensor (as `nf4_levels` / `kf_levels` / `weight_hi` mark NF4 / kf /
   INT6). Add a test case to `tests/test_qformats.py`.
4. Engine format branch: `src/models/<m>/format.cuh` decides the layer's format from the tensors. Example:
   `nf4_layer_format()` returns a new `Layer::wf` code (next free: 7; 6 is reserved)
   with its shape checks. Sizes come from the table: an INT8 group is
   `qtypes::bytes(qtypes::QT_INT8_G128, 3 * GRP * H)` = 998,400 bytes on Flash-Next (INT4: 506,880). Flash-Next has a
   fixed `GRP_BYTES` (`engine.h`, `#else` of `QE_Q35`): make the group size per checkpoint as Qwen4 does for INT6
   (`g_grp_bytes`, `ckpt_format_init`, `c_grp_bytes`), and count the larger groups in the planner
   (`exchange_pp_plan.h` `ckpt_grp_bytes`) and the disk tier header (`dt_decide`).
5. Kernel choice: `step_layer.cuh` picks the MoE kernels by `L.wf` (`gu_wf` / `moe_wf` templates, down kernels
   `k_moe_dn_q2` / `k_moe_dn_pf`), prefill by `wf_has_rec(WF)` in `kernels/moe_prefill_quant.cuh`. Example: the INT8
   shared-expert record path (bit 0 of `MoeJob::gq`, `sh8_fix`) already reads INT8 g128 groups in the WF 1 / 4 / 5
   kernels on Qwen4; a WF 7 instance that takes that path for every group is the smallest kernel change.
6. Keep it opt-in: the new format runs only for checkpoints that carry its tag.
7. Documentation: a section for the format in `docs/formats.md`.

## Checks

| Check | Pass condition |
|---|---|
| `python3 tests/test_qformats.py` | PASS (converter layer; no GPU) |
| table and twin | the same entry at the same position in `qtypes.h` and `qtypes.py`; both `deq()` give bitwise equal weights on a few rows of a real tensor |
| an existing checkpoint, same output before and after (`CONTRIBUTING.md`) | equal tokens: old formats unchanged |
| a checkpoint in the new format | it loads; KL or NLL against the reference, next to the same number for the format it replaces |
| same-session speed, old checkpoint and new | tok/s with units, cards and runs |

## Pitfalls

- The engine checks tag tables bit for bit (`qtypes::NF4_TAG`, `KF_TAG`; the NF4 and kf kernels' byte-plane constants
  are `static_assert`ed equal to them in `format.cuh`). A new grid needs the same three copies to agree: table, kernel
  constants (plus a `static_assert`), converter (`tools/qformats/spec.py`).
- Device code keeps its own decode; `qtypes::deq()` is the host reference only. `ngram_row_bytes()` is called by
  kernels, so it keeps its own formula with a `static_assert` against the table.
- `src/common/qtypes.h` is built by MSVC (Windows `qflash`): plain C++17, no GCC builtins.
- One expert format per checkpoint for the group size: mixed INT4 / INT8 layers need a per-layer group size first.
- The fp16 product of the NF4 / kf decode is rounded once (`f2h_rn`); a decoder that skips the rounding is not bitwise
  equal.

## Files

`src/common/qtypes.h`, `src/common/qtypes_gguf.h`, `src/common/qtypes_gguf_grids.h`, `tools/qformats/qtypes.py`,
`tools/qformats/spec.py`, `tests/test_qformats.py`, `src/models/qfn/format.cuh`, `src/models/qfn/format_ngram.h`,
`src/models/qfn/engine.h`, `src/models/qfn/step_layer.cuh`, `src/models/qfn/kernels/prefill_quant.cuh`,
`src/models/qfn/kernels/moe_prefill_quant.cuh`, `src/models/dsv4/format_gguf_iq.h`.
