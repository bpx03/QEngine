# Steering vectors

Activation-steering vectors shipped with QEngine. They are loaded only when you ask for them
(`QE_STEERING=1` or `QE_STEERING=<name>` in Docker, or `QE_STEER` / `QE_STEER_DIR` for `server/run.sh`);
without that the server runs exactly as if this directory did not exist. In Docker your own vectors
(`*.gguf` + sidecar `.json`) mounted at `/vectors` are loaded next to these.

## refusal_projection (Qwen3.8-Flash-Next only)

| file | what |
|---|---|
| `refusal_projection.gguf` | control-vector GGUF, fp32 per-layer directions for layers 8-33 (hidden size 2560) |
| `refusal_projection.json` | sidecar: mode `project`, layers 8-33, scale 1.0, sha256 of the GGUF, provenance |

Projects out a refusal direction from the residual stream: the model declines far fewer requests.
Removing refusals removes a safety behaviour; you are responsible for the output. It is OFF by default.
It is valid only for Qwen3.8-Flash-Next (the 1.3.4 and the 1.3.4.1 checkpoint); the 27B refuses it at start (other
hidden size).

**Your own vectors.** Since 1.3.4.1 a checkpoint carries its identity in `config.json` (`qengine_checkpoint`, for the
1.3.4.1 Flash-Next files `bpx03/Qwen3.8-Flash-Next-QEngine@1.3.4.1`), and the engine matches it against the sidecar's
`compatibility.model` (a string or a list). Add that id to the `compatibility.model` of your own sidecars to use them
with the 1.3.4.1 files; checkpoints without the field are still matched by directory name.

Use (Docker): `QE_STEERING=1`. With it on, every request is steered unless it sends
`"steering": false` (or picks another loaded vector by name); `GET /v1/steering` lists the vectors.

**Credit.** The direction was measured and published by the Strata project: Niko1221/Strata
(https://github.com/Niko1221/Strata) and its fork sergqwer/Strata-pr (https://github.com/sergqwer/Strata-pr,
commit 841f8c9, `data/experimental-speed-projection`, MIT). The fp32 bytes are unchanged; only the file name
and the sidecar are ours.

**License.** The vector is derived from Qwen3.8-Flash-Next activations, so the model's license applies:
Qwen Community License 1.0. It is not covered by QEngine's own license.

## mistral5_refusal (Mistral 5 Nano, since 2.6.2)

Only the sidecar `mistral5_refusal.json` is here. The vector is a file of 13 KB from
[peasantsmith's page on Hugging Face](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF); download it next to the sidecar under
this name:

```bash
curl -L -o vectors/mistral5_refusal.gguf https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/resolve/main/refusal-directions/NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin
QE_STEER=vectors/mistral5_refusal.gguf server/run.sh --port 8080 --model /path/to/Mistral-5-Nano
```

In Docker put both files into a folder and mount it at `/vectors`. The bytes are used as they are; the server checks the sha256 at start.
The model then declines far fewer requests: in my short test it answered both of the two requests that it refuses otherwise, ordinary
answers kept their length, and writing was about 3 % slower. Removing refusals removes a safety behaviour; you are responsible for the
output. A single request can switch it off with `"steering": false`.

**Credit.** The direction was published by [peasantsmith on Hugging Face](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
Only the sidecar is QEngine's.

## Muse-Glimmer-1.5-30B refusal

Only the sidecar `Muse-Glimmer-1.5-30B-refusal-direction.json` is here. The vector is 1,360,256 bytes from
[alesha-pro's page on Hugging Face](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction); download it next to the sidecar under
this name:

```bash
curl -L -o vectors/Muse-Glimmer-1.5-30B-refusal-direction.gguf https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction/resolve/main/Muse-Glimmer-1.5-30B-refusal-direction.gguf
QE_STEER=vectors/Muse-Glimmer-1.5-30B-refusal-direction.gguf server/run.sh --port 8080 --model /path/to/Muse-Glimmer-1.5-30B-INT4
```

In Docker put both files into a folder and mount it at `/vectors`. The bytes are used as they are; the server checks the sha256 at start.
The model then declines far fewer requests: in the publisher's evaluation on the Q4_K build, harmful-val refusals went from 64/64 to 0/64 and
JailbreakBench from 73/82 to 0/82, with harmless-val at 0/64 in both. Removing refusals removes a safety behaviour; you are responsible for the
output. A single request can switch it off with `"steering": false`. The vector was fitted on the Q4_K quantization; other quantizations
were not tested by the publisher.

**Credit.** The direction was published by [alesha-pro on Hugging Face](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction)
(Apache-2.0). Only the sidecar is QEngine's.
