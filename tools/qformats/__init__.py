"""qformats: one quantization-format layer for the QEngine converters (numpy only; torch only in gptq.py / the quality
mode's child processes).

  sources.py   source readers: a quantized checkpoint's format -> one intermediate form per Linear (QLinear: integer
               codes as packed words, scales, group size, zero point, bits, symmetric; plus the source's own
               dequantization for the exactness check). GPTQ v1 (AutoRound auto_gptq / gptq) and compressed-tensors
               pack-quantized; every other format is refused by name with the reason.
  targets.py   target writers per engine: the 27B / Flash-Next INT4 layout (weight_packed int32 [N, K/8], weight_scale
               [N, K/128]), the 27B INT8 layout, scale conversion, read-back checks; documented slots for GGUF (GLM,
               DSV4) and NVFP4 / MXFP8 (Inkling).
  families.py  family adapters (tensor-name map, quantized modules, the 16-bit refusal rule, config checks, tuned
               extras by shape) and the 27B import pipeline (single model.safetensors + model_mtp.safetensors).
  st.py        safetensors reader (checked headers, memory-mapped) and writers (safetensors' own byte layout).
  spec.py      reference decoders of the QEngine checkpoint formats (docs/formats.md, the normative code).
  qtypes.py    Python twin of the engines' weight-format table src/common/qtypes.h (block, bytes, bits per format;
               tests/test_qtypes.py keeps the two equal and checks the C++ host dequant against spec.py).
  verify.py    format conformance of a checkpoint directory (qengine-convert verify).
  convert.py   qengine-convert: targets, the plan step (refusals before any write), the conversion through the
               backends (into <out>.partial, renamed at the end), qengine_convert.json and the config fields
               generated from it.
  rtn.py       fast-mode writers: RTN with the per-group clip search into INT4 / NF4 / kf / INT6, n-gram INT8 rows.
  delta.py     base manifests (an official checkpoint against the BF16 it was built from, per tensor / per expert
               sha256) and delta reuse: unchanged units keep the official bytes, changed ones are written again.
  srcview.py   the source as the manifests name it: text-only prefix, per-expert experts as the fused tensors, a LoRA
               merged per unit on demand.
  lora.py      PEFT LoRA adapters: checks, refusals by name, the merge plan (plain modules, fused-expert
               target_parameters, rsLoRA, rank / alpha patterns) srcview applies.
  gptq.py      the GPTQ core of the quality mode (torch, CPU or a GPU): act-order, static g128 scales, the format grids
               (INT4 / INT6 / NF4 / kf), the routed / shared / PLE Hessians; recipe presets of the Qwen4, Flash-Next
               and 27B builds (bit-identical to the private copies they replace).
  quality.py   the quality mode's steps: calibration forward of the source (tools/q35_reference.py calib), GPTQ of the
               changed calibrated units into a per-layer store the delta writer reads.
  calib.py     the public calibration set: pinned files from huggingface.co, token sequences with the model's
               tokenizer, 12-gram exclusion of evaluation sets.
  hessians.py  shipped layer-mean Hessians (quality --hessians FILE): the file format, its checks against the base
               manifest, the per-layer computation of the asset generator.
  report.py    qengine-convert report: KL / top-1 vs the BF16 (+ LoRA) CPU reference, edit survival, server start,
               drafter and speed, verdict.
  index.py     model.safetensors.index.json rebuilt from a checkpoint's files (qengine-convert index).
  assets.py    the per-release assets of the official Qwen4 checkpoints: manifests, Hessians, SHA256SUMS (in the
               checkpoint's qengine-assets/ subfolder, which the engine never maps) and rebuilt indexes.

Command line: tools/qengine_convert.py (plan / convert / verify / manifest); tools/import_checkpoint.py (27B imports, the same code
as qengine-convert --target q27:*); tools/convert_flash_next.py reads its GPTQ sources and writes its files through this
layer (the Flash backend of qengine-convert).
"""
from .sources import Refused  # noqa: F401
