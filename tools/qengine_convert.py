#!/usr/bin/env python3
"""qengine-convert: bring your own model into the QEngine checkpoint formats (docs/formats.md).

  python3 tools/qengine_convert.py plan     --src DIR [--lora DIR] [--target FAMILY:FORMAT] [--mode auto|exact|fast]
                                            [--base DIR]
  python3 tools/qengine_convert.py convert  --src DIR [--lora DIR] --out DIR [--target FAMILY:FORMAT] [--base DIR] [...]
  python3 tools/qengine_convert.py verify   DIR [--full]                                   # format conformance
  python3 tools/qengine_convert.py manifest --base DIR --src BF16-DIR --target T --out FILE # base manifest (once)
  python3 tools/qengine_convert.py manifest-accept --manifest F --base DIR --out F        # + a later revision
  python3 tools/qengine_convert.py targets                                                 # list the targets
  python3 tools/qengine_convert.py index    DIR [--out FILE | --write]                     # rebuild a Flash index
  python3 tools/qengine_convert.py assets   --src BF16 --calib F --base T=DIR [...] --out DIR # release assets
  python3 tools/qengine_convert.py report   --model DIR --build ROOT --work DIR [--official DIR] [--src BF16 DIR]
                                            [--lora DIR] [--kl-cases FILE --ref-base DIR] [--dev N] [--quick]
                                            [--fresh] [--port N] [--merge-loss]
                                            # quality report next to a converted Qwen4 model (Linux, GPU, CPU reference)

convert runs the plan first and refuses before anything is written; the output is written into <out>.partial and
renamed at the end, and carries qengine_convert.json (what was done per tensor class, what came from another
checkpoint) and a config.json whose quantization fields are generated from it.

Implemented (this version):
  exact  quantized W4A16 sources whose integer grid is kept word for word:
           q27:int4, q27:int8   Qwen3.8-27B GPTQ v1 / AutoRound / compressed-tensors exports (as tools/import_checkpoint.py)
           qfn:d2, qfn:int4     Qwen3.8-Flash-Next AutoRound exports (as tools/convert_flash_next.py with the target's
                                recipe; qfn:d2 stores the GDN projections as INT8 with the engine's own kernel,
                                build/qe_w8q, needs a GPU; Linux + torch)
           qwen4:w4a16          Qwen4-35B-A3B AutoRound / GPTQ / compressed-tensors W4A16 exports, MTP layer included (the
                                default for such a source; same backend, Linux + torch): experts and GDN keep the
                                source grid, QSA q/k/v/o are dequantized to BF16, the shared expert is RTN INT4, PLE k/v
                                stay BF16; an FP8 n-gram table goes through tools/convert_ngram_fp8.py first
                                (MTP experts in groups of 32 / 64 are rounded again to 128: named as lossy in the plan)
  fast   BF16 fine-tunes of Qwen4-35B-A3B (qwen4:a-kf default, qwen4:a, qwen4:a-int6, qwen4:b) with delta reuse:
           --base = the official checkpoint of the target, with its release assets in BASE/qengine-assets/
           (qengine_manifest.json; or --manifest FILE);
           tensors equal to the base's source keep the official (calibrated) bytes, changed ones are RTN'd into the
           base's own format (numpy, any OS); the base is checked against the manifest first (sha256 of its files;
           --trust-base skips it)
  LoRA   --lora DIR: a PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors) merged into the BF16 --src
           (the base model) accumulated in fp64 and rounded to bf16 once, then the fast mode: only the touched units are quantized
           again. Plain modules, fused-expert target_parameters, rsLoRA, rank / alpha patterns; DoRA, a LoRA on the
           n-gram table and the other PEFT types are refused by name
  report KL / top-1 vs the source BF16 (+ LoRA in fp32) (engine teacher-forced rows vs a CPU fp32 reference), the
           share of the fine-tune's edit the conversion carried vs the official checkpoint, a real server start + one
           request, drafter tokens per step and c=1 decode speed, a verdict: qengine_report.md / .json in the model
           directory (qformats/report.py). Exit 0 PASS / WARN, 1 FAIL, 2 refused
  quality BF16 Qwen4 fine-tunes as fast, but the changed routed experts (and shared expert / PLE k, v where the
           target stores them quantized) get GPTQ codes from a calibration forward of the source itself:
           --calib FILE (qengine-convert calib fetch / build: a public set from huggingface.co), --device cpu|cuda:N,
           --work DIR (new / empty, or an earlier run's: content-keyed resume). Each target has the recipe preset of its
           official build (a-kf / a-int6 / a-nf4: the A-KF recipe; a / b: the A / B INT4 recipe), so the base BF16 gives
           the official codes back on the official calibration rows (checked: A-KF and A on one GPU)
           --hessians FILE instead of --calib: the base's layer-mean Hessians
           (BASE/qengine-assets/qengine_hessians.safetensors, published with the official checkpoint): no calibration
           forward, GPTQ only; measured on the base: KL 0.0755 vs 0.0751 with the forward.
           --calib / --hessians / --device / --work / --keep-work / --threads / --ref-python are quality-mode
           inputs: refused in the other modes (never ignored)
  calib  fetch --out RAW (pinned public files from huggingface.co, sha256 checked) / build --raw RAW --tokenizer T
           --out FILE (sequences sharing a 12-gram with the report's probes and any --exclude file are left out)
Not yet: BF16 27B / Flash-Next sources, Qwen4 W4A16 exports.
They are refused by name. Exit codes: 0 ok, 1 output does not conform, 2 refused (nothing written), 3 failed while
writing (the partial output stays in <out>.partial).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qformats import convert as C  # noqa: E402
from qformats.sources import Refused  # noqa: E402
from qformats.verify import verify  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _opts(a):
    w8 = os.environ.get("QE_W8Q") or os.path.join(HERE, "..", "build", "qe_w8q" + (".exe" if os.name == "nt" else ""))
    return {"source_id": a.source_id or None, "dense_gptq": a.dense_gptq or None, "qe_w8q": os.path.abspath(w8),
            "checkpoint_id": a.checkpoint_id or None, "workers": a.workers, "verify": a.verify,
            "kv_from": a.kv_from or None, "extras_from": a.extras_from or None, "tokenizer_from": a.tokenizer_from,
            "no_extras": a.no_extras, "mtp_dequant": a.mtp_dequant, "dflash": a.dflash or None, "force": a.force, "layers": a.layers or None,
            "base": a.base or None, "manifest": a.manifest or None, "no_delta": a.no_delta,
            "requant": [x.strip() for x in a.requant.split(",") if x.strip()] if a.requant else None,
            "rebuild": a.rebuild, "lora": a.lora or None, "lora_id": a.lora_id or None, "trust_base": a.trust_base,
            "out": getattr(a, "out", None), "log": print, "calib": a.calib or None, "device": a.device,
            "work": a.work or None, "ref_python": a.ref_python or None, "keep_work": a.keep_work,
            "gptq_hessian": a.gptq_hessian, "hessians": a.hessians or None, "gpu_lock": a.gpu_lock or None, "llama_swap": a.llama_swap or None,
            "threads": a.threads or None}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qengine-convert", description=__doc__.split("\n\n")[0],
                                 epilog=__doc__[__doc__.index("convert runs"):],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True, help="the source checkpoint directory (safetensors + config.json)")
        p.add_argument("--target", default="", help="FAMILY:FORMAT (qengine-convert targets); default: the family's "
                       "recommended target")
        p.add_argument("--mode", default="auto", choices=["auto", "exact", "fast", "quality"],
                       help="auto: exact for W4A16 sources, fast for BF16 sources; quality: GPTQ for changed units "
                       "(needs --calib: a calibration forward of the source, or --hessians: the base's shipped "
                       "Hessians; a torch Python; CPU or a GPU)")
        p.add_argument("--base", default="", help="(fast) the official checkpoint of the target (layout, reused codes, "
                       "side files); (exact Flash) the tokenizer files of a source without tokenizer.json")
        p.add_argument("--manifest", default="", help="(fast) the base manifest (default: BASE/qengine-assets/qengine_manifest.json, else "
                       "BASE/qengine_manifest.json)")
        p.add_argument("--no-delta", action="store_true", help="(fast) quantize every unit the source holds again "
                       "(RTN); units the source lacks (borrowed MTP / vision) keep the base's bytes")
        p.add_argument("--trust-base", action="store_true", help="(fast) skip the sha256 check of the base's files "
                       "against the manifest (size, header and checkpoint id are still checked)")
        p.add_argument("--lora", default="", help="(fast) a PEFT LoRA adapter directory merged into the BF16 --src")
        p.add_argument("--lora-id", default="", help="adapter identity for the record (e.g. org/name@revision)")
        p.add_argument("--requant", default="", help=argparse.SUPPRESS)  # (tests: classes requantized even unchanged)
        p.add_argument("--rebuild", action="store_true", help=argparse.SUPPRESS)  # (gate: write every tensor, no clones)
        p.add_argument("--source-id", default="", help="source identity for the record (e.g. org/name@revision)")
        p.add_argument("--checkpoint-id", default="", help="config.json qengine_checkpoint (default: derived from the "
                       "source id, the tool version and the recipe; never the base checkpoint's)")
        p.add_argument("--dense-gptq", default="", help="(qfn:*) dir of calibrated dense_LXX.safetensors for the shared "
                       "expert and PLE k/v instead of RTN")
        p.add_argument("--kv-from", default=os.path.join(HERE, "..", "models", "Qwen3.8-27B-INT4"),
                       help="(q27:*) 27B checkpoint whose FP8 KV scales and tokenizer files are copied ('' = none)")
        p.add_argument("--extras-from", default="", help="(q27:*) directory with model_mtp_ft.safetensors / token_rank.bin")
        p.add_argument("--tokenizer-from", choices=["auto", "ref", "src"], default="auto")
        p.add_argument("--no-extras", action="store_true")
        p.add_argument("--mtp-dequant", action="store_true", help="(q27:*) write every quantized MTP projection as BF16 "
                       "instead of keeping the compatible ones packed")
        p.add_argument("--dflash", default="")
        p.add_argument("--workers", type=int, default=8, help="(qfn:*, fast) parallel workers")
        p.add_argument("--verify", type=int, default=None, help="matrices checked bit for bit while writing (exact)")
        p.add_argument("--layers", default="", help=argparse.SUPPRESS)  # (tests: a subset of the Flash layers)
        p.add_argument("--force", action="store_true", help="(q27:*) --out may hold an earlier import")
        p.add_argument("--calib", default="", help="(quality) the calibration case file (qengine-convert calib build, "
                       "or your own [{id, token_ids}])")
        p.add_argument("--device", default="", help="(quality) cpu (default) or cuda:N (PCI order) for the "
                       "calibration forward and GPTQ")
        p.add_argument("--work", default="", help="(quality) work directory for the calibration rows and GPTQ codes "
                       "(default <out>.work; a new or empty directory, or an earlier run's; resumes when the source, "
                       "adapter, calibration set and code are the same; its own files are removed after a successful "
                       "conversion unless --keep-work)")
        p.add_argument("--hessians", default="", help="(quality) the base's shipped layer-mean Hessians "
                       "(BASE/qengine-assets/qengine_hessians.safetensors of the official checkpoint) instead of "
                       "--calib: no calibration forward of the source")
        p.add_argument("--keep-work", action="store_true", help="(quality) keep the work directory")
        p.add_argument("--ref-python", default="", help="(quality) Python with torch + transformers (Qwen4 modules), "
                       "default .venv-ref/bin/python")
        p.add_argument("--threads", type=int, default=0, help="(quality) CPU threads of the forward / GPTQ")
        p.add_argument("--gpu-lock", default="", help="(quality, cuda) the flock file GPU jobs share (default "
                       "<repo>/.gpu.lock)")
        p.add_argument("--llama-swap", default=os.environ.get("QE_LLAMA_SWAP_URL", ""),
                       help="(quality, cuda) wait while this llama-swap has a model loaded")
        p.add_argument("--gptq-hessian", default="full", choices=["full", "layer-mean"], help=argparse.SUPPRESS)
        if name == "convert":
            p.add_argument("--out", required=True)
            p.add_argument("--no-verify-out", action="store_true", help="skip the format check of the output")
    v = sub.add_parser("verify")
    v.add_argument("dir")
    v.add_argument("--full", action="store_true", help="decode every quantized tensor whole: every layer, every expert, "
                   "every row, every n-gram shard (default: a slice of sampled layers)")
    v.add_argument("--samples", type=int, default=4)
    m = sub.add_parser("manifest")
    m.add_argument("--base", required=True, help="the official checkpoint")
    m.add_argument("--src", required=True, help="the BF16 checkpoint it was built from")
    m.add_argument("--target", required=True)
    m.add_argument("--out", required=True, help="the manifest file to write")
    m.add_argument("--source-id", default="")
    m.add_argument("--base-id", default="")
    ma = sub.add_parser("manifest-accept", help="(maintainers) accept another published revision of the official "
                        "checkpoint in a base manifest (same layout, some files with other bytes)")
    ma.add_argument("--manifest", required=True, help="the base manifest")
    ma.add_argument("--base", required=True, help="the other revision, downloaded whole")
    ma.add_argument("--out", required=True, help="the manifest file to write (may be --manifest)")
    ma.add_argument("--label", default="", help="a short label of the revision (written into the manifest)")
    sub.add_parser("targets")
    c = sub.add_parser("calib", help="the public calibration set of --mode quality (fetch from huggingface.co, build)")
    cs = c.add_subparsers(dest="calib_cmd", required=True)
    cf = cs.add_parser("fetch", help="download the pinned public files into a new, empty directory")
    cf.add_argument("--out", required=True)
    cb = cs.add_parser("build", help="token sequences with the model's tokenizer -> a JSON case file")
    cb.add_argument("--raw", required=True, help="the fetch directory")
    cb.add_argument("--tokenizer", required=True, help="the source model's tokenizer.json")
    cb.add_argument("--out", required=True, help="the case file to write ([{id, src, token_ids}])")
    cb.add_argument("--budget", type=int, default=300000, help="tokens in all")
    cb.add_argument("--maxlen", type=int, default=2048)
    cb.add_argument("--seed", type=int, default=0)
    cb.add_argument("--exclude", action="append", default=[], help="a case file (JSON list or {cases}) whose 12-grams "
                    "the set must not contain (an evaluation set, e.g. the report's --kl-cases); repeatable; the "
                    "report's chat probes are always excluded")
    cb.add_argument("--no-default-exclude", action="store_true", help=argparse.SUPPRESS)  # (tests / experiments)
    cb.add_argument("--part", default="", help=argparse.SUPPRESS)  # k/n: every n-th sequence from k (noise checks)
    r = sub.add_parser("report")
    r.add_argument("--model", required=True, help="the converted model directory (the report is written into it)")
    r.add_argument("--build", required=True, help="a QEngine build root (build/flash_run_q35, server/run.sh)")
    r.add_argument("--work", required=True, help="work directory (references, engine rows, logs; official runs cached)")
    r.add_argument("--official", default="", help="the official checkpoint the conversion is compared with")
    r.add_argument("--src", default="", help="the source BF16 checkpoint (needed unless --quick)")
    r.add_argument("--lora", default="", help="the LoRA adapter merged into --src for the reference")
    r.add_argument("--base-src", default="", help="the BF16 the official checkpoint was built from (edit size; "
                   "default --src)")
    r.add_argument("--kl-cases", default="", help="KL cases JSON [{id, token_ids}] or {\"cases\": [...]}, e.g. "
                   "corpus/all-cases.json of the public BF16 reference set (the chat probes are added)")
    r.add_argument("--kl-ids", default="", help="comma-separated case ids of --kl-cases to use, in this order; 'qwen4' "
                   "= the 10-case Qwen4 KL set of the published numbers")
    r.add_argument("--ref-base", default="", help="stored reference rows of --base-src for those cases (reused)")
    r.add_argument("--ref-python", default="", help="python with torch + transformers (default .venv-ref/bin/python)")
    r.add_argument("--dev", type=int, default=0, help="the GPU")
    r.add_argument("--gpu-lock", default="", help="flock file serializing GPU jobs (default <repo>/.gpu.lock)")
    r.add_argument("--prompts", default="", help="dir with code_en.txt / narr_en.txt token id prompts (default: the "
                   "built-in code and essay prompts)")
    r.add_argument("--name", default="", help="file tag of the converted model in the work dir")
    r.add_argument("--quick", action="store_true", help="server start, drafter and speed only (no CPU reference)")
    r.add_argument("--fresh", action="store_true", help="recompute everything (ignore the results cached in --work)")
    r.add_argument("--port", type=int, default=8181, help="the server port of the start check")
    r.add_argument("--merge-loss", action="store_true", help="with --lora: also build the bf16-merged reference and "
                   "report KL(fp32 LoRA || bf16 merged), the cost of the merge's own rounding (one more CPU reference)")
    r.add_argument("--ref-threads", type=int, default=0, help="CPU threads of the reference (default all)")
    r.add_argument("--llama-swap", default=os.environ.get("QE_LLAMA_SWAP_URL", ""),
                   help="llama-swap URL to respect before GPU runs (default $QE_LLAMA_SWAP_URL, empty = none)")
    r.add_argument("--llama-swap-mode", default="wait", choices=["wait", "unload"],
                   help="wait while llama-swap has a model loaded, or ask it to unload")
    ix = sub.add_parser("index", help="rebuild model.safetensors.index.json of a Flash-family checkpoint from its files")
    ix.add_argument("dir")
    ix.add_argument("--out", default="", help="write the index here (default: print the counts only)")
    ix.add_argument("--write", action="store_true", help="replace DIR/model.safetensors.index.json (a link is replaced "
                    "by a file, never written through)")
    s_ = sub.add_parser("assets", help="per-release assets of official Qwen4 checkpoints: manifests, layer-mean Hessians, "
                        "rebuilt indexes, SHA256SUMS in <out>/<target>/ (the repo layout: qengine-assets/ subfolder; "
                        "nothing is uploaded)")
    s_.add_argument("--src", required=True, help="the BF16 checkpoint the official ones were built from")
    s_.add_argument("--calib", required=True, help="the calibration case file of the Hessians (qengine-convert calib)")
    s_.add_argument("--base", action="append", required=True, help="TARGET=DIR of an official checkpoint (repeatable)")
    s_.add_argument("--out", required=True)
    s_.add_argument("--device", default="cuda:0")
    s_.add_argument("--work", default="", help="a new or empty work directory, or an earlier run's (resumes; default "
                    "<out>.work; removed after success)")
    s_.add_argument("--ref-python", default="")
    s_.add_argument("--threads", type=int, default=0)
    s_.add_argument("--source-id", default="", help="the BF16 source's id in the manifests (e.g. Qwen/Qwen4-35B-A3B)")
    s_.add_argument("--base-id", action="append", default=[], help="TARGET=ID: the published id of that base (default: "
                    "the target's official repo)")
    s_.add_argument("--made", default="", help="a date written into the Hessian files (default: none, reproducible "
                    "bytes)")
    s_.add_argument("--gpu-lock", default="")
    s_.add_argument("--llama-swap", default=os.environ.get("QE_LLAMA_SWAP_URL", ""))
    g = sub.add_parser("_gptq", help=argparse.SUPPRESS)  # (quality mode's GPTQ step, run in the torch Python)
    g.add_argument("--job", required=True)
    gh = sub.add_parser("_hessians", help=argparse.SUPPRESS)  # (the assets' Hessian step, in the torch Python)
    gh.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "_gptq":
        from qformats import quality
        return quality.gptq_main(["--job", a.job])
    if a.cmd == "_hessians":
        from qformats import hessians
        return hessians.compute_job(a.job, log=lambda *x: print(*x, flush=True))
    if a.cmd == "index":
        from qformats import index as IX
        try:
            wm, stt = IX.rebuild(a.dir)
        except (OSError, ValueError) as ex:
            print(f"index: {ex}", file=sys.stderr)
            return 2
        print(json.dumps(stt))
        if a.out:
            IX.write(a.out, wm)
        if a.write:
            IX.write(os.path.join(a.dir, IX.NAME), wm)
        return 0
    if a.cmd == "assets":
        if not sys.platform.startswith("linux"):
            print("assets: Linux only (process groups, flock)", file=sys.stderr)
            return 2
        from qformats import assets
        bases, ids = [], {}
        for b in a.base:
            t, _, d = b.partition("=")
            if not d:
                print(f"--base {b!r}: TARGET=DIR", file=sys.stderr)
                return 2
            bases.append((t, d))
        for b in a.base_id:
            t, _, i = b.partition("=")
            if not i:
                print(f"--base-id {b!r}: TARGET=ID", file=sys.stderr)
                return 2
            ids[t] = i
        bad = assets.check_bases(bases, ids)  # (review N5 of R6: refused before anything is written)
        if bad:
            print("refused: " + "; ".join(bad), file=sys.stderr)
            return 2
        try:
            rec = assets.run(a.src, a.calib, bases, a.out, device=a.device, work=a.work or None,
                             py=a.ref_python or None, lock=a.gpu_lock or None, swap=a.llama_swap or None,
                             threads=a.threads or None, source_id=a.source_id or None, base_ids=ids,
                             made=a.made or None)
        except (Refused, ValueError, RuntimeError, OSError, KeyError) as ex:
            print(f"assets failed: {ex}", file=sys.stderr)
            return 3
        print(json.dumps({k: {fn: v["bytes"] for fn, v in c["files"].items()} for k, c in rec["checkpoints"].items()}))
        return 0
    if a.cmd == "report":
        if not sys.platform.startswith("linux"):  # (review L10 of R4)
            print("report: Linux only (the engine binaries, process groups, flock)", file=sys.stderr)
            return 2
        from qformats import report as R
        if not a.quick and not a.src:
            print("report: --src is needed for the KL part (or --quick)", file=sys.stderr)
            return 2
        if a.kl_ids and not a.kl_cases:  # (review L5 of R6: never ignored)
            print("report: --kl-ids selects cases of --kl-cases FILE (e.g. corpus/all-cases.json of the public BF16 "
                  "reference set): give the file", file=sys.stderr)
            return 2
        try:
            rec = R.run(a.model, a.build, a.work, official=a.official or None, src=a.src or None, lora=a.lora or None,
                        base_src=a.base_src or None, kl_cases=a.kl_cases or None, ref_base=a.ref_base or None,
                        py=a.ref_python or None, dev=a.dev, lock=a.gpu_lock or None, prompts=a.prompts or None,
                        quick=a.quick, name=a.name or None, fresh=a.fresh, port=a.port, merge_loss=a.merge_loss,
                        swap_url=a.llama_swap or None, swap_mode=a.llama_swap_mode, ref_threads=a.ref_threads or None,
                        kl_ids=[x for x in a.kl_ids.split(",") if x] or None)
        except R.Refusal as ex:
            print(f"refused: {ex}", file=sys.stderr)
            return 2
        except Exception as ex:  # noqa: BLE001  (the report is written with verdict FAIL before this)
            print(f"report failed: {type(ex).__name__}: {ex}", file=sys.stderr)
            return 1
        print(open(os.path.join(a.model, "qengine_report.md")).read())
        return rec["exit_code"]
    if a.cmd == "calib":
        from qformats import calib as CB
        try:
            if a.calib_cmd == "fetch":
                CB.fetch(a.out)
            else:
                part = tuple(int(x) for x in a.part.split("/")) if a.part else None
                CB.build(a.raw, a.tokenizer, a.out, budget=a.budget, maxlen=a.maxlen, seed=a.seed, exclude=a.exclude,
                         part=part, default_exclude=not a.no_default_exclude)
        except ImportError as ex:  # (review M5 of R6) calib build needs the tokenizers package
            print(f"calib {a.calib_cmd}: {ex.name or ex} is not installed: pip install tokenizers (it is in "
                  "requirements-ref.txt)", file=sys.stderr)
            return 2
        except (ValueError, OSError, KeyError, TypeError) as ex:  # (review N3)
            print(f"calib {a.calib_cmd} failed: {ex}", file=sys.stderr)
            return 3
        return 0
    if a.cmd == "targets":
        for k, t in C.TARGETS.items():
            print(f"{k:14s} {t['family']:18s} modes: {', '.join(t['modes']) or 'none yet':6s}  {t['desc']}")
        return 0
    if a.cmd == "verify":
        r = verify(a.dir, samples=a.samples, full=a.full)
        return 1 if r.errors else 0
    if a.cmd == "manifest-accept":
        from qformats import delta as DL
        try:
            DL.accept_revision(a.manifest, a.base, a.out, label=a.label or None)
        except Refused as ex:
            print(f"refused: {ex}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "manifest":
        try:
            C.build_manifest(a.base, a.src, a.target, a.out, source_id=a.source_id or None, base_id=a.base_id or None)
        except Refused as ex:
            print(f"refused: {ex}", file=sys.stderr)
            return 2
        return 0
    opts = _opts(a)
    kv = opts["kv_from"]
    try:
        fam = C.family_of(os.path.abspath(a.src))[0].name
    except (Refused, OSError, ValueError):
        fam = None
    if fam == "qwen38-27b" and kv and not os.path.isdir(kv):  # (review N1: only where --kv-from applies)
        print(f"--kv-from {kv} missing: no KV scales, tokenizer files from the source")
    if kv and not os.path.isdir(kv):
        opts["kv_from"] = None
    P = C.make_plan(a.src, a.target or None, a.mode, opts)
    for line in P.lines():
        print(line)
    if a.cmd == "plan" or P.refusals:
        return 2 if P.refusals else 0
    try:
        rec = C.convert(P, a.out, opts)
    except Refused as ex:
        print(f"refused: {ex}", file=sys.stderr)
        return 2
    except C.Failed as ex:
        print(f"failed: {ex}", file=sys.stderr)
        return 3
    print(f"wrote {a.out} ({rec.get('seconds')} s); record: qengine_convert.json")
    if not a.no_verify_out and not opts.get("layers"):
        r = verify(a.out)
        return 1 if r.errors else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
