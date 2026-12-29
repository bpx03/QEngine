# Bring your own model: `qengine-convert`

Back to the [README](../README.md).

`tools/qengine_convert.py` turns a fine-tune, a LoRA adapter or a third-party quantized export into a checkpoint
QEngine serves at the speed of my official one: the output has exactly the official checkpoint's layout, so the engine
runs it with the same kernels. It also writes what it did into the output (`qengine_convert.json`, generated
`config.json` fields) and, if you ask, measures the result (`report`).

What it converts today:

| source | target | mode |
|---|---|---|
| Qwen4-35B-A3B BF16 fine-tune (full fine-tune, abliteration, merge) | `qwen4:a-kf` (default), `qwen4:a`, `qwen4:a-int6`, `qwen4:b` | fast or quality |
| Qwen4-35B-A3B BF16 base + a PEFT LoRA adapter (`--lora`) | the same | fast or quality |
| Qwen3.8-27B W4A16 export (GPTQ v1, AutoRound, compressed-tensors; 4-bit symmetric, group 128) | `q27:int4`, `q27:int8` | exact |
| Qwen3.8-Flash-Next AutoRound W4A16 export (Intel layout) | `qfn:d2`, `qfn:int4` | exact |
| Qwen4-35B-A3B W4A16 export (AutoRound, GPTQ, compressed-tensors; 4-bit symmetric, experts in groups of 128), a quantized MTP layer included | `qwen4:w4a16` (default for such a source) | exact |

Not yet: BF16 fine-tunes of Qwen3.8-27B and Qwen3.8-Flash-Next, the other engines' models. They are refused by name, before anything is written. `qengine_convert.py targets` lists the targets; it also
shows `qwen4:a-nf4`, which has no official release: it needs an A-NF4 base you built yourself, with its manifest.

The file formats themselves are in [Checkpoint formats](formats.md).

## Requirements

| what you run | OS | Python packages |
|---|---|---|
| `plan`, `convert` (exact for the 27B, fast), `verify`, `manifest`, `index`, `targets` | any (Windows: see below) | Python 3.10+ with numpy |
| `convert` of a Flash-Next or Qwen4 W4A16 export (exact) | Linux | numpy, torch, a QEngine build (`build/qe_w8q` for `qfn:d2`) |
| `calib fetch`, `calib build` | any | numpy, tokenizers (`calib build`) |
| `convert --mode quality`, `report`, `assets` | Linux (Windows: WSL) | the reference venv below; `report` also a QEngine build (`build/flash_run_q35`, `server/run.sh`) and one GPU |
| `hf download` (the examples) | any | `pip install -U huggingface_hub` |

The reference venv holds torch, transformers with the Qwen4 modules, tokenizers and safetensors:

```bash
python3 -m venv .venv-ref && .venv-ref/bin/pip install -r requirements-ref.txt
```

Quality mode and the report find it at `.venv-ref/bin/python`; `--ref-python PATH` points to another one. I run every
command below with `.venv-ref/bin/python`.

Disk and memory, measured on Qwen4-35B-A3B (the BF16 base is 113.7 GB, the official A-KF / A / B / A-INT6 checkpoints
46.2 / 45.9 / 44.0 / 54.2 GB). Host RAM is the processes' own memory; the checkpoint files are memory-mapped on top of
it, and the page cache holds what fits of them (the operating system frees it as needed):

| step | disk | host RAM (peak) | GPU memory (peak) |
|---|---|---|---|
| inputs of a fast or quality conversion | the BF16 base (or your fine-tune) + the official checkpoint + its release assets: about 160 GB for A-KF | - | - |
| fast conversion (LoRA on A-KF) | the output: up to the official checkpoint's size (44 GB for A-KF); on btrfs / XFS unchanged files are reflinked and cost nothing, elsewhere (ext4, NTFS) they are copied | 8 GB | - |
| quality, `--hessians` | as fast | 13 GB | 1.5 GB (`--device cuda:0`) |
| quality, `--calib` (public set, 305K tokens) | as fast, plus 55 GB in the work directory (the MoE input rows, about 1.25 GB per layer x 40 layers, the PLE rows and the trunk state; deleted after success) | 10 GB in the forward | 5 GB in the forward (the GPTQ step ran on a 24 GB card) |
| `report` | its work directory: about 3 GB | 22 GB for the CPU fp32 reference; the engine and server runs need what serving the model needs (55 GB peak here, 20.8 GB of it the pinned n-gram table) | one card, as when serving (24 GB) |
| `calib fetch` | about 1 GB | - | - |

On Windows, fast mode copies every unchanged file in full (NTFS has no reflinks), so plan for the full output size;
quality mode, the report and `assets` run under WSL.

## What you download

Some exports have no `tokenizer.json`, only `tiktoken.model` and a Python class (`ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound` is
one). The server cannot read those, so pass `--base DIR` with a checkpoint of the same model that has the file, for example mine. The
converter checks that both have the same vocabulary and takes only the tokenizer files from there; without `--base` the plan stops and
says so.

A fast or quality conversion starts from the official checkpoint of the target (`--base`): unchanged tensors keep its
calibrated bytes, and the MTP head, the n-gram table, the DFlash2 drafter, the tokenizer files and the side files come
from it when your source lacks them. Each official Qwen4-35B-A3B checkpoint (A-KF, A, A-INT6, B) carries the
converter's release assets in a `qengine-assets/` folder:

| file | size | what | used by |
|---|---:|---|---|
| `qengine-assets/qengine_manifest.json` | ~6 MB | every official tensor against the BF16 tensors it was made from (sha256 per tensor or expert) | fast and quality mode (needed) |
| `qengine-assets/qengine_hessians.safetensors` | 0.71 GB (A-KF, A-INT6), 1.44 GB (A, B) | the base's layer-mean GPTQ Hessians | quality mode with `--hessians` |
| `qengine-assets/SHA256SUMS` | | sha256 of the two files above and of the index | checking a download |
| `model.safetensors.index.json` | ~0.2 MB | the index, rebuilt from the checkpoint's files (the older indexes were stale) | the server (vision tower) |

The engine and the server read only the top level of a model directory, so the `qengine-assets/` folder is never
loaded when you serve the checkpoint; if you only want to serve it, leave the folder out of the download
(`hf download ... --exclude "qengine-assets/*"`). Check a download from the checkpoint directory with
`sha256sum -c qengine-assets/SHA256SUMS` (Windows: compare `certutil -hashfile <file> SHA256` with the file).

With the folder in the checkpoint directory nothing else is needed: `--base DIR` finds
`DIR/qengine-assets/qengine_manifest.json` (else `DIR/qengine_manifest.json`); elsewhere, pass `--manifest FILE`. You
can also build a manifest yourself from the BF16 model (`manifest --base DIR --src BF16 --target T --out FILE`, CPU).
A Hessian file is matched to the manifest by the sha256 of the BF16 index both were made from, so a manifest you built
yourself from the same BF16 download works with the published Hessians.

## Modes

| mode | for | what happens | needs |
|---|---|---|---|
| exact | W4A16 exports | the integer codes are kept word for word; only the scales change dtype (with a checked bound) | CPU |
| fast (default for BF16) | LoRAs, abliterations, small edits | tensors equal to the base keep the official codes (delta reuse); changed ones are rounded to nearest (RTN with a per-group clip search) in the base's format | CPU |
| quality (`--mode quality`) | full fine-tunes, LoRAs touching many experts | as fast, but changed routed experts (and the shared expert / PLE key, value where the target stores them in 4 bits) get GPTQ codes with the official recipe of the target | the reference venv; CPU or one GPU (`--device cuda:N`) |

Quality mode is chosen only by `--mode quality`. Its inputs (`--hessians`, `--calib`, `--device`, `--work`,
`--keep-work`, `--threads`, `--ref-python`) are refused in the other modes, so a conversion never runs fast mode while
you think it ran GPTQ.

Quality mode has two sources of Hessians:

- `--hessians FILE`: the base's layer-mean Hessians, measured once on the BF16 base with the public calibration set.
  No forward of your model; one GPTQ pass over the changed experts. This is the one I recommend.
- `--calib FILE`: a calibration forward of your own model on a case file (the public set, or your own domain's
  text), then per-expert Hessians. Use it when your fine-tune moves the activations a lot or targets a domain the
  public set does not cover. The forward stores the MoE input rows of every layer in the work directory (about 1.25 GB
  per layer x 40 layers for the public set's 305K tokens, 55 GB in all with the trunk state) and deletes them after
  a successful conversion.

Measured on the base itself (the BF16 base converted to A-KF, every routed expert quantized again, next-token KL
against the BF16 model on my 10-case KL set, December 10, 2026):

| how the 20,480 expert units were made | KL vs BF16 |
|---|---:|
| official A-KF (GPTQ, my calibration set) | 0.0717 |
| fast (RTN) | 0.0843 |
| quality, `--calib` with the public set | 0.0751 |
| quality, layer-mean Hessians (what `--hessians` holds) | 0.0755 |

On a LoRA or an abliteration fast mode is usually enough: only the touched units are rounded again, everything else
keeps the official codes.

## Examples

A LoRA adapter on the recommended target (fast mode):

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B                     # the BF16 base
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir models/Qwen4-A-KF  # the official checkpoint
python3 tools/qengine_convert.py plan    --src models/Qwen4-35B-A3B --lora my-lora --base models/Qwen4-A-KF
python3 tools/qengine_convert.py convert --src models/Qwen4-35B-A3B --lora my-lora --base models/Qwen4-A-KF \
    --out models/Qwen4-A-KF-my-lora --lora-id me/my-lora@abc123
```

A full fine-tune in quality mode with the shipped Hessians (one GPU):

```bash
python3 tools/qengine_convert.py convert --src models/my-finetune --base models/Qwen4-A-KF --mode quality \
    --hessians models/Qwen4-A-KF/qengine-assets/qengine_hessians.safetensors --device cuda:0 --out models/my-finetune-A-KF
```

The same with a calibration forward of your model on the public calibration set:

```bash
python3 tools/qengine_convert.py calib fetch --out calib-raw       # 16 pinned files from huggingface.co, ~1 GB
python3 tools/qengine_convert.py calib build --raw calib-raw --tokenizer models/my-finetune/tokenizer.json \
    --out calib.json [--exclude my-eval-cases.json]
python3 tools/qengine_convert.py convert --src models/my-finetune --base models/Qwen4-A-KF --mode quality \
    --calib calib.json --device cuda:0 --out models/my-finetune-A-KF
```

A 27B AutoRound export (exact; the same as `tools/import_checkpoint.py`):

```bash
python3 tools/qengine_convert.py convert --src models/some-27b-autoround --target q27:int4 --out models/some-27b-QE
```

A quantized MTP layer in such an export (4-bit, symmetric, group 128) stays packed. The engine drafts with the
export's own MTP codes instead of rounding the head again at load. `--mtp-dequant` writes it as BF16 instead (the
earlier output).

A Qwen4-35B-A3B W4A16 export (exact, `qwen4:w4a16` is picked by itself):

```bash
python3 tools/qengine_convert.py convert --src models/qwen4-35b-a3b-w4a16 --out models/qwen4-35b-a3b-w4a16-QE
```

The routed experts (MTP experts too) and the GDN projections keep the export's integer codes; the full-attention
q / k / v / o (trunk and MTP) are dequantized to BF16 and run as INT8, as in the official checkpoints. The shared
expert, which such exports leave in 16 bits, is rounded to INT4 (RTN), because the engine runs it in 4 bits next to
INT4 experts; PLE key / value stay BF16 (INT8 at load). An FP8 n-gram table is converted to per-row INT8 by
`tools/convert_ngram_fp8.py` inside the same run. The plan lists all of this per tensor class.

Some compressed-tensors exports store the MTP experts in groups of 32 or 64. The engine reads groups of 128, so these
are rounded a second time, and the plan marks that row LOSSY. It touches MTP drafts only: the text stays the same, and
the DFlash2 drafter does not read them. Routed experts in another group size than 128 are refused by name.

Then serve the output like any checkpoint (`server/run.sh 8080 --model models/Qwen4-A-KF-my-lora`: the port first).
`verify DIR` checks any directory against [the format page](formats.md); `--full` decodes every tensor.

## Before anything is written

`plan` (and every `convert`, which runs the plan first) reads and checks everything and prints, per tensor class,
source -> method -> target, plus what comes from the base. It refuses, naming the tensor and the reason:

- an architecture or dimensions the family does not have (pruned or added experts, other layer counts), a changed
  vocabulary;
- a quantized format other than 4-bit symmetric g128 GPTQ v1 / AutoRound / compressed-tensors (AWQ, act-order,
  asymmetric, other groups, FP8, NVFP4, MXFP4 are refused by name);
- a base whose files do not match its manifest (sha256 of every file the output takes bytes from; `--trust-base`
  skips only the sha256), a manifest of another target, a source that lacks tensors or holds NaN / Inf in a changed one;
- with `--lora`: a source that is not the BF16 the base was built from, and the adapters listed below;
- in quality mode: a Hessian file measured on another BF16 checkpoint (the sha256 of its index differs from the
  manifest's), without a class or layer the conversion needs, with a matrix of the wrong width or with NaN / Inf in
  one it needs; a calibration file that is not `[{id, token_ids}]` with 1-8,192 ids per case; a non-empty work
  directory that is not the tool's own;
- quality-mode inputs (`--hessians`, `--calib`, `--device`, `--work`, ...) without `--mode quality`.

The output is written into `<out>.partial` and renamed when complete. After writing, every unit that was quantized
again is decoded and held against the source (error bounds per unit and per group; a GPTQ unit must also beat RTN of the
same unit on its own Hessian), and its bytes are read back. A failed check fails the run (exit 3).

## LoRA adapters

`--lora DIR` reads `adapter_config.json` and `adapter_model.safetensors` (a pickled `.bin` adapter is refused, never
loaded). It merges into the BF16 base in fp64 and rounds to bf16 once, then converts like a fine-tune: only the touched
units are quantized again.

Merged: plain modules (attention, linear attention, the shared expert, any Linear), fused experts through PEFT's
`target_parameters` (for example `mlp.experts.down_proj`), per-expert names, embedding LoRAs, rsLoRA, `rank_pattern`
and `alpha_pattern`, text-only (`model.layers.*`) and full (`base_model.model.*`) names, F32 adapters.

Refused by name: DoRA and the other LoRA variants, `modules_to_save` / trainable tokens / layer replication,
initialisations that change the base (PiSSA, OLoRA, CorDA, LoRA-GA, LoftQ: convert them into a plain LoRA with PEFT's
`save_pretrained(..., path_initial_model_for_weight_conversion=...)`), a LoRA on the n-gram table, `fan_in_fan_out`, a
LoRA trained on another fine-tune than the base. A tokenizer or chat template saved with the adapter is used when its
vocabulary, merges, normalizer and pre-tokenizer equal the base's.

The record (`qengine_convert.json`, `edit_survival`) says how much of the adapter's change each quantized tensor
carries.

## The quality report

```bash
hf download jyohukuchan/qwen38-flash-next-bf16-logits --repo-type dataset \
    --revision 5294aa9ab94b0956742fc4c6528c21c1c3c08e42 --include corpus/all-cases.json --local-dir kl-set
python3 tools/qengine_convert.py report --model models/Qwen4-A-KF-my-lora --build . --work report-work \
    --src models/Qwen4-35B-A3B --lora my-lora --official models/Qwen4-A-KF \
    --kl-cases kl-set/corpus/all-cases.json --kl-ids qwen4 --dev 0
```

It writes `qengine_report.md` and `qengine_report.json` into the model directory:

| part | how |
|---|---|
| quality | the engine's teacher-forced log-probabilities on every row of the KL cases plus four short chat probes, against a CPU fp32 forward of the source BF16 (with the LoRA applied in fp32, as it runs unmerged): KL and top-1 agreement |
| fine-tune survived | with `--official`: the share of the edit the conversion carried, compared with the official checkpoint, which lacks the edit |
| server | a real `server/run.sh` start, `/health`, one request (17 x 23 = 391) |
| drafter, speed | tokens per step and c=1 decode speed on a code and an essay prompt, default drafter and MTP only, next to the official checkpoint's |
| calibration overlap | quality-mode outputs: whether the calibration set excluded the KL cases and the probes |

The CPU reference of the KL part runs the whole 35B model layer by layer in fp32 on the CPU; `--quick` skips it
(server, drafter and speed only). `--kl-ids qwen4` picks the 10 cases of my KL
set from the public reference set's corpus (Qwen4-35B-A3B shares Flash-Next's tokenizer).

Verdict: each part reads ok, warn (with the reason), failed (with the reason) or skipped. **PASS** = no warning, **WARN**
= at least one warning (exit code 0), **FAIL** = a part failed (exit code 1); a refusal exits with 2. Warnings come
from: a fine-tune whose edit survived only partly (a share between 0.25 and 0.75) or a share outside -0.5 to 1.5
(the measurement is not stable); a share that is not measurable (the fine-tune's KL to the official checkpoint is
below 10 % of the official floor, or there is no floor); a converted KL far above the official floor (more than
2 x floor + 0.02); a calibration set that may overlap the KL cases; and a self-test whose KL differs from the official
one by more than 5 %. A share below 0.25 (the edit was rounded away) fails. `--kl-ids` needs `--kl-cases`. Results are cached in the work directory by
content (every file's sha256, the adapter, the cases, the engine build, the GPU) and reused; `--fresh` recomputes.

## Calibration set

`calib fetch` downloads 16 pinned files from huggingface.co (non-gated datasets at fixed commits, size and sha256
checked): web text in 9 languages (allenai/c4), chat (OpenAssistant/oasst2), code (sahil2801/CodeAlpaca-20k,
ise-uiuc/Magicoder-OSS-Instruct-75K, codeparrot/codeparrot-clean-valid), tool calls (NousResearch/hermes-function-calling-v1)
and math (TIGER-Lab/MathInstruct). `calib build` tokenizes them with your model's tokenizer into about 300K tokens in
fixed shares, wraps the chat pools in the chat template, and drops every sequence that shares a 12-gram with the
report's chat probes and with any `--exclude` file (pass your evaluation set there). The shipped Hessians were measured
on this set.

## Output

| file | what |
|---|---|
| the tensor files | the official layout; unchanged files are reflinked (btrfs / XFS) or copied |
| `config.json` | the base's, with `quantization_config` and `qengine_quant` generated from the record and a new `qengine_checkpoint` id (never the base's) |
| `qengine_convert.json` | what was done per tensor class, what came from the base, the checks ([format page](formats.md#side-files)) |
| `dflash2/` | the base's DFlash2 drafter (Qwen4); drafts are verified exactly, so a fine-tune keeps its output and the report shows the acceptance |
| `qengine_report.*` | after `report` |

## Docker

The image carries the converter for the CPU modes (exact for the 27B, fast, plan, verify, manifest, index); the
first argument `qengine-convert` runs it instead of the server:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v /path/to/models:/models ghcr.io/bpx03/qengine:latest qengine-convert \
    convert --src /models/my-finetune --base /models/Qwen4-A-KF --out /models/my-finetune-A-KF
```

`--user` makes the output yours (without it the files belong to root). A 27B import in the container needs
`--kv-from /models/Qwen3.8-27B-INT4` for the FP8 KV scales (the default path is outside the mount). Flash-Next and Qwen4 W4A16
exports (exact), quality mode and the report need the source checkout and the reference venv and run on the host; in the
image their plan refuses them (no Flash backend, no reference venv) before anything is written.

## Release assets (maintainers)

`assets --src BF16 --calib CALIB --base qwen4:a-kf=DIR [--base ...] --out DIR --device cuda:0` makes the per-release
files of the official checkpoints, one folder per target (`qwen4-a-kf/`, ...) in the layout of the model repo:
`model.safetensors.index.json` rebuilt from the checkpoint's files (`index DIR`, see [formats](formats.md#file-sets))
and `qengine-assets/` with the manifest, the Hessian file with the classes each target calibrates and `SHA256SUMS`,
from one calibration forward of the BF16 base. The manifests name the published repo (`--base-id TARGET=ID` for a
target without one); without `--made DATE` the files carry no date, so the same inputs give the same bytes. A failed
run resumes in its work directory.

When a model repo gets a new revision with the same file layout (some files with other bytes), `manifest-accept
--manifest FILE --base DIR --out FILE [--label TEXT]` adds it to the manifest: `DIR` is the new revision downloaded
whole; files with another size or header are refused (build a new manifest then). The files that differ get their
sha256 in `sha256_accepted`, so the manifest accepts the earlier and the new revision as `--base`.

`index DIR` exits with 0 (counts printed; `--out FILE` / `--write` writes the index) or 2 (an unreadable directory
or file header).
