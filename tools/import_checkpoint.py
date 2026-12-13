#!/usr/bin/env python3
"""Import a quantized Qwen3.8-27B-family checkpoint (AutoRound / GPTQ / compressed-tensors W4A16) into the 27B engine's
layout, exactly: the 4-bit (or 8-bit) integer grid is kept word for word; the only rounding is the scale dtype the
engine reads (fp16 -> bf16 for GPTQ / AutoRound exports, reported). Nothing is re-quantized.

  python3 tools/import_checkpoint.py --src DIR --out DIR [--kv-from REF] [--extras-from REF] [--verify N]
  python3 tools/import_checkpoint.py --check OUT --src DIR [--n N]

Reads (tools/qformats/sources.py): GPTQ v1 packing (AutoRound auto_round:auto_gptq / gptq, plain GPTQ) and
compressed-tensors pack-quantized, 4-bit (and 8-bit compressed-tensors), symmetric, group 128, no act-order, single
file or sharded. Anything else (AWQ packing, GPTQ v2, act-order, asymmetric, group 32 / 64, 2 / 3-bit, FP8, NVFP4,
MXFP4 / MXFP8, ModelOpt) is refused by name with the reason, before anything is written.

Rules:
* a layer projection the engine runs quantized (q / k / v / o, in_proj_qkv / in_proj_z / out_proj, gate / up / down)
  that the source left 16-bit is refused by name (no RTN);
* a module the source quantized but the engine reads in 16 bits (lm_head, embeddings, MTP, vision, in_proj_a / b) is
  dequantized and rounded once to bf16, listed in OUT/qengine_import.json with the largest change;
* a quantized MTP projection the engine also reads packed (4-bit symmetric group 128, the whole engine group: fc,
  q / k / v, o, gate / up, down) is kept packed in model_mtp.safetensors (codes as stored, scales rounded to BF16), so
  the engine does not round it a second time; other layouts are dequantized as above (--mtp-dequant: all of them);
* FP8 KV scales: the source's, else copied from --kv-from (a 27B checkpoint: the K / V ranges do not depend on the
  weight format); without them the server runs a bf16 KV cache;
* tokenizer files: the reference's (--kv-from, the files the server is tested with) when the source's tokenizer.json /
  tokenizer_config.json are the same or missing, else the source's (a fine-tune's own tokens); --tokenizer-from
  ref / src forces one side;
* tuned extras (model_mtp_ft.safetensors, token_rank.bin from --extras-from / --kv-from; the DFlash2 drafter and the
  LSA map the server fetches) are picked by shape compatibility with this checkpoint, never by the model card's
  base_model; each choice is logged and recorded, and an extra the import did not use is not fetched by the server
  at start either (qengine_import.json use_release_assets);
* --out must be new or empty (--force removes the files an earlier import wrote there).

This command line is kept as it was; it runs the same code as `qengine_convert.py convert --target q27:int4|q27:int8
--mode exact` (qformats/convert.py import_exact_27b), which also writes qengine_convert.json.

Output: OUT/model.safetensors (one file, the layout check_27b_format and the engine read), model_mtp.safetensors
(BF16, plus the packed MTP projections), config.json (quantization_config in compressed-tensors form), tokenizer files, the extras that fit,
qengine_import.json (source, format, revision, what was dequantized / converted, extras). numpy only; CPU; large
tensors go through in row chunks (peak RAM a few GB). --verify N checks N sampled matrices (-1: all) source == intermediate == read-back while writing;
--check re-reads an output directory against its source.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qformats.convert import import_exact_27b  # noqa: E402
from qformats.families import check_27b  # noqa: E402
from qformats.sources import Refused  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-27B-INT4")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__[__doc__.index("Reads"):],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the quantized checkpoint directory (safetensors + config.json)")
    ap.add_argument("--out", default="", help="output directory")
    ap.add_argument("--family", default="qwen38-27b", choices=["qwen38-27b"])
    ap.add_argument("--kv-from", default=REF, help="27B checkpoint whose k_scale / v_scale and tokenizer files are copied "
                    "('' = none)")
    ap.add_argument("--extras-from", default="", help="directory with model_mtp_ft.safetensors / token_rank.bin to pick "
                    "from by shape (default: --kv-from)")
    ap.add_argument("--no-extras", action="store_true", help="copy no extras (still logs what would fit)")
    ap.add_argument("--dflash", default="", help="a DFlash2 drafter directory to check for compatibility")
    ap.add_argument("--tokenizer-from", choices=["auto", "ref", "src"], default="auto", help="auto: the reference's "
                    "tokenizer files when the source's are the same (or missing), else the source's")
    ap.add_argument("--force", action="store_true", help="--out may hold an earlier import: its files are removed first")
    ap.add_argument("--source-id", default="", help="source identity for qengine_import.json (default: the hf download "
                    "metadata, e.g. the revision)")
    ap.add_argument("--verify", type=int, default=8, help="matrices checked bit for bit while writing (-1: all)")
    ap.add_argument("--mtp-dequant", action="store_true", help="write every quantized MTP projection as BF16 (the "
                    "engine rounds it again at load) instead of keeping the compatible ones packed")
    ap.add_argument("--check", default="", help="verify an output dir against --src")
    ap.add_argument("--n", type=int, default=8, help="matrices sampled by --check (-1: all)")
    a = ap.parse_args()
    kv = a.kv_from if a.kv_from and os.path.isdir(a.kv_from) else None
    if a.kv_from and not kv:
        print(f"--kv-from {a.kv_from} missing: no KV scales, tokenizer files from the source")
    try:
        if a.check:
            res = check_27b(a.check, a.src, a.n)
            return 0 if all(r[1] for r in res) else 1
        if not a.out:
            ap.error("--out or --check")
        import_exact_27b(a.src, a.out, kv_from=kv, extras_from=a.extras_from or kv, tokenizer_from=a.tokenizer_from,
                   verify=a.verify, source_id=a.source_id or None, dflash=a.dflash or None,
                   copy_extras=not a.no_extras, force=a.force, mtp_packed=not a.mtp_dequant)
    except Refused as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
