# QEngine

![QEngine: local AI on RTX 3000, 4000 and 5000 series cards](docs/img/qengine.jpg)

[Quick start](#quick-start) · [Supported models](#supported-models) · [Configuration](#configuration) · [Usage
examples](#usage-examples) · [Documentation](#documentation) · [Buy me a coffee](https://buymeacoffee.com/bpx03)

<p align="center">
  <a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="60"></a>
  <br>
  <sub>Built and tested on one home machine. If QEngine helps you, a coffee keeps it going.</sub>
  <br><br>
  <sub><b>🏆 Hall of Fame</b>: thank you to everyone who supports QEngine<br>
  Hazelhof, bolhaskutya, Predictor Andrzej (also known as Jensen Huang and Sam Altman), HenryK, paul, voidwalker, eddietheengineer, Jun, L2892, shaxs, florett</sub>
</p>

QEngine is an inference server for large language models on consumer NVIDIA GPUs (RTX 3000, 4000 and 5000 series), for
Linux and Windows.

- **Fast on one card:** about 490 tokens per second on code with Qwen4-35B-A3B on a single RTX 3090
- **Eight models,** for setups from one 8 GB card to three 24 GB cards
- **OpenAI and Anthropic APIs,** with streaming, tool calls and, on most models, structured output
- **Automatic setup:** context, number of conversations and memory use are fitted to the cards, the links between them
  and the free memory
- **Several conversations at once,** with a prompt cache and idle conversations kept in RAM
- **Speculative decoding** on every model
- **Long context,** up to 1M tokens on most models
- **Image input** on four models and **steering vectors** on six
- **Windows installer** with a chat page and model downloads

The [feature matrix](docs/features.md) lists what each model supports. The current release is 2.6.2
([release notes](https://github.com/bpx03/QEngine/releases)).

## Quick start

This example runs Qwen4-35B-A3B on one 24 GB card, such as an RTX 3090 or 4090. Cards with 8 to 16 GB run the same
model with the same steps, at lower speed.

Requirements:

- 32 GB of RAM (64 GB recommended)
- 60 GB of free disk space
- an NVIDIA [driver](https://www.nvidia.com/en-us/drivers/) with CUDA 13.1 or newer; `nvidia-smi` shows the version in
  its top lines

### Windows

1. Download and run the
   [installer](https://github.com/bpx03/QEngine/releases/download/v2.6.2/QEngine-2.6.2-win-x64-setup.exe). It is not
   signed. If Windows shows a warning, select "More info", then "Run anyway".
2. Open QEngine from the desktop and download the recommended model on the Models page.
3. Open the Chat page and send a message. The first reply takes longer, because the model has to load.

See the [Windows guide](docs/windows.md) for the other pages of the panel.

### Linux with Docker

<a id="2a-run-with-docker"></a>Install Docker and the [NVIDIA Container
Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then configure
Docker for it and check that the card is visible in a container:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi
```

If Docker reports "permission denied", run the `docker` commands with `sudo`.

Create a folder for QEngine on a drive with enough space and run all following commands in it. Download the model
(46 GB); on Ubuntu and Debian, run `sudo apt install python3-venv` first:

```bash
python3 -m venv qe-env
qe-env/bin/pip install huggingface_hub
qe-env/bin/hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  --exclude "qengine-assets/*" --local-dir models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
```

The download is larger than the card's memory, because a 21 GB lookup table and the least used parts of the model stay
in RAM. The excluded folder is only needed to [convert models](docs/convert.md).

Start the server:

```bash
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  ghcr.io/bpx03/qengine:latest
```

On Fedora and RHEL, add `--security-opt label=disable` after `docker run`.

Follow the log with `docker logs -f qengine` (Ctrl+C closes it). The server is ready when the log shows
`[server] ready`. The first start takes longer than later ones:
it also downloads a 0.8 GB draft model that speeds up decoding.

Send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": "Write a haiku about PCIe."}]
}'
```

The reply is in `content`, the model's reasoning in `reasoning_content`. For a chat interface in the browser, see
[Chat and coding applications](#chat-and-coding-applications).

The container starts again after a reboot. Use `docker stop qengine` to free the card and `docker start qengine` to
start it again. To update, run `docker pull ghcr.io/bpx03/qengine:latest`, remove the container with
`docker rm -f qengine` and repeat the `docker run` command. The [Docker page](docs/docker.md) covers the other
options, image tags and Compose.

### Linux from source

<a id="2b-or-build-from-source"></a>Install the [build requirements](docs/build.md#requirements) and download the
model as above. In the same folder, run:

```bash
git clone https://github.com/bpx03/QEngine
cmake -S QEngine -B QEngine/build -G Ninja
cmake --build QEngine/build --target qflash_q35
source qe-env/bin/activate
pip install -r QEngine/requirements.txt
QEngine/server/run.sh 8080 --model "$PWD/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine"
```

`qflash_q35` is the engine for Qwen4-35B-A3B. See [Build from source](docs/build.md) for the other models.

## Supported models

<a id="models"></a><a id="which-model-for-my-cards"></a>

| Model | Requirements | Download | Text / code, tok/s |
|---|---|---:|---:|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 × 24 GB (8-16 GB: slower) | 46 GB | 298 / 487 |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md) | 1 × 24 GB, RTX 3000 only | 20 GB | 162 / 223 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 2-3 × 24 GB (1: experimental) | 19.5 GB | 275 / 524 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | 2 or more × 24 GB, 140 GB RAM recommended | 129 GB | 315 / 480 |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md) | 3 × 24 GB, RTX 3000 (4000 untested) | 65 GB | 301 / 301 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md) | 3 × 24 GB, 192 GB RAM | 186 GB | 110 / 92 |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) | 3 × 24 GB (not RTX 5000), 170 GB free RAM | 344 GB | 96 / 123 |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md) | 3 × 24 GB (builds of their own for [2](docs/models/mistral-5-nano.md#two-cards) and, experimental, [4](docs/models/mistral-5-nano.md#four-cards) cards), RTX 4000 and 5000 untested | 59 GB | 498 / 606 (2 cards: 256 / 303) |

Decode speed of a single conversation, measured on RTX 3090 cards: one card for the first two models, three cards for
the others. See [Benchmarks](docs/benchmarks.md) for prompt speed, quality and method.

The Mistral 5 Nano row is from December 21, 2026 (2.6.0) and still holds for short prompts. Since 2.6.2 the model reads long
prompts and continues long conversations much faster: a short message in a conversation of 200,000 tokens gets its first
token after 0.09 seconds instead of 0.35 (3 cards, December 22, 2026; [more numbers](docs/models/mistral-5-nano.md#long-conversations)).

Each model page has the download command, the limits and the settings of that model. Windows supports Qwen4-35B-A3B,
Qwen3.8-27B, Qwen3.8-Flash-Next and Mistral 5 Nano; the other models need Linux.

Results from other hardware are collected in
[Discussions](https://github.com/bpx03/QEngine/discussions/categories/benchmarks). Contributions are welcome.

## Configuration

<a id="settings"></a><a id="main-settings"></a>The defaults are fitted to the machine at startup, so no configuration
is required. On Windows, the basic settings are on the Settings page of the panel.

Settings have one of two forms: `NAME=value` is an environment variable, `--name value` is a server option. With
Docker, variables go before the image name with `-e`, and options go at the end. This example allows at most four
conversations at once, limits the RAM for idle conversations to 16 GB and turns thinking off:

```bash
docker rm -f qengine
docker run -d --name qengine --restart unless-stopped \
  --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v "$PWD/models:/app/models:ro" -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  -e QE_MAX_SEQS=4 -e QE_KV_ARCHIVE_GB=16 \
  ghcr.io/bpx03/qengine:latest --think 0
```

A container keeps the settings it was created with, so every change needs `docker rm -f qengine` first. The models and
the cache volume are not affected.

From source, variables go in front of the command:

```bash
QE_MAX_SEQS=4 QE_KV_ARCHIVE_GB=16 QEngine/server/run.sh 8080 \
  --model "$PWD/models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine" --think 0
```

The most common settings:

| Purpose | Setting | Default |
|---|---|---|
| **Basics** | | |
| Model | `QE_MODEL=/app/models/NAME` (source: `--model DIR`) | Qwen3.8-27B if unset |
| GPUs | `QE_DEVICES=0,2` | all cards |
| Port | `-p 127.0.0.1:9000:8080` (source: `run.sh 9000`) | 8080 |
| Access from other computers | `-p 8080:8080` (source: `--host 0.0.0.0`) | this computer only |
| **Memory** | | |
| Context per conversation | `--max-ctx 128K` | 256K on most models, if it fits |
| Conversations at once | `QE_MAX_SEQS=4` | 8 to 32, fewer on small cards |
| RAM for idle conversations, in GB | `QE_KV_ARCHIVE_GB=16` | grows with the machine's RAM (about 50 to 140 on 256 GB), less with little RAM |
| Conversations on disk | `--disk-cache /kv-cache` ([example](#keep-conversations-across-restarts)) | off |
| KV cache bits | `QE_KV_BITS=4` (more context in VRAM) | 8 |
| Free VRAM for a display | `FLASH_EC_MARGIN_MB=2048` (Qwen3.8-27B, Mistral 5 Nano: `QE_RESERVE_GB=3`) | 256 MB (Qwen3.8-27B: 1.5 GB; Mistral 5 Nano: 0.75 GiB, 1.25 on a display card) |
| **Replies** | | |
| Thinking | `--think 0` | on |
| Reasoning effort | `--reasoning-effort low` | set by the model |
| Sampling, if the request sends none | `--temperature 0.6 --top-p 0.95` | set by the model |
| Image input | `--vision 1` | off |
| **Multiple GPUs** | | |
| Transfer path between cards | `QE_COMM=p2p`, `ce` (copy engine) or `host` | chosen at startup |

`QE_KV_BITS` and the disk cache apply to the Qwen models only, `QE_COMM`, the display reserve and image input to the
Qwen models and Mistral 5 Nano. A setting
the loaded model does not support is reported in the log and ignored. If `QE_MAX_SEQS` is too high for the model or
the card, the server uses a number that fits and logs a warning. The `[server] ready` line shows the context and the
number of conversations in use.

See [Advanced settings](docs/advanced.md) for the full list.

## Usage examples

With Docker, examples that change the start command need `docker rm -f qengine` first.

### Chat and coding applications

<a id="connect-your-apps"></a>Any application that supports a custom OpenAI endpoint works with QEngine:

| | Linux | Windows |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | `http://127.0.0.1:9292/v1` |
| API key | any value | any value |

For a chat interface in the browser, start [Open WebUI](https://github.com/open-webui/open-webui) and open
`http://127.0.0.1:3000`:

```bash
docker run -d --name open-webui --network host -v open-webui:/app/backend/data \
  -e HOST=127.0.0.1 -e PORT=3000 \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

Claude Code connects through the Anthropic API:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=dummy CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

See [Clients](docs/clients.md) for model names and for switching models with llama-swap.

### Monitoring

The dashboard at `http://127.0.0.1:9393` shows speed, conversations and GPU use. Prometheus metrics are available at
`/metrics` on the same port.

### Access from other computers

With Docker, replace `-p 127.0.0.1:8080:8080` with `-p 8080:8080`. From source, add `--host 0.0.0.0`. Clients then use
`http://ADDRESS:8080/v1`, where `ADDRESS` is the address printed by `hostname -I` on the server.

The server does not check API keys. Expose the port only on a trusted network, or put an authenticating proxy in
front.

### Image input

Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next and Mistral 5 Nano accept images. With Docker, use the image
`ghcr.io/bpx03/qengine:vision` and add `--vision 1` at the end of the command. From source, add `--vision 1`. On
Windows, PyTorch has to be [installed separately](docs/windows.md#images).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/bpx03/QEngine/main/docs/img/qengine.jpg"}}]}]
}'
```

Local files are sent as `data:image/jpeg;base64,...` in the `url` field.

### Long context

`--max-ctx 1M` raises the limit to about one million tokens per conversation:

| Model | Requirements for 1M |
|---|---|
| Qwen4-35B-A3B | 2 × 24 GB |
| Qwen3.8-27B | 3 × 24 GB |
| Qwen3.8-Flash-Next | 2 or 3 × 24 GB and `FLASH_KV=ram` |
| DeepSeek-V4.1-Flash | 3 × 24 GB |
| Mistral 5 Nano | 3 × 24 GB: about 750K with a desktop on one card, about 1.04M without, the full 1,048,576 with `M5_KV=ram`; 2 × 24 GB: 974,848 |

The two Qwen3.8 models are extended beyond their trained length, which can lower quality on short prompts as well. For
long documents with these models, start a separate server. See
[Context up to 1M tokens](docs/advanced.md#context-up-to-1m-tokens-yarn-opt-in).

### Keep conversations across restarts

Idle conversations are kept in RAM and are lost when the server stops. The Qwen models can also store them on disk.
With Docker, add `-v "$PWD/kv-cache:/kv-cache"` before the image name and `--disk-cache /kv-cache` at the end. From
source, add `--disk-cache DIR`. The cache uses up to 200 GB; `--disk-cache-gb` sets another limit. See [Disk
cache](docs/advanced.md#disk-cache).

### Multiple GPUs

QEngine uses all cards by default. `QE_DEVICES=0,1` selects specific ones. Inkling-2-Mini runs on one card unless
`QE_DEVICES` names two. See [Recipes by card count](docs/hardware.md#recipes-by-card-count).

GPU P2P lets the cards exchange data directly instead of through host RAM, which speeds up long prompts. On GeForce
cards it requires a patched Linux driver. P2P is detected at startup and needs no setting. Without it, all
models work, some of them slower; only Inkling-2-Mini on more than one card and the `--lsa` option of Qwen3.8-27B
need it. See
[With and without GPU P2P](docs/hardware.md#with-and-without-gpu-p2p).

### Steering vectors

<a id="activation-steering"></a>A steering vector changes one trait of the model's replies, such as tone or language,
without a change to the prompt. All models support them except Qwen4-35B-A3B and gpt-oss-120B.

QEngine includes one vector for Qwen3.8-Flash-Next, which makes the model refuse far fewer requests. It is off by
default, and the user is responsible for the output.

| | Docker | From source |
|---|---|---|
| Included vector | `-e QE_STEERING=1` | `QE_STEER=vectors/refusal_projection.gguf` |
| Own vectors | `-v /path/to/vectors:/vectors:ro -e QE_STEERING=NAME` | `QE_STEER_DIR=/path/to/vectors QE_STEER_DEFAULT=NAME` |

From source, relative paths start in the QEngine folder. Each vector consists of a `.gguf` file and a `.json` file
that describes it. A request selects a vector with `"steering": "NAME"` or turns steering off with
`"steering": false`. See [Activation steering](docs/advanced.md#activation-steering) for the file format.

### Custom models

<a id="bring-your-own-model"></a>`tools/qengine_convert.py` converts fine-tunes and LoRA adapters of Qwen4-35B-A3B,
and imports 4-bit exports of the Qwen models. See [Bring your own model](docs/convert.md).

## Troubleshooting

<a id="troubleshooting-and-faq"></a><a id="if-something-goes-wrong"></a>The log (`docker logs qengine`) names the
cause of most problems.

| Problem | Solution |
|---|---|
| Docker does not find the GPU | Install and configure the NVIDIA Container Toolkit, then restart Docker. |
| `model not found at ...` | Start the container in the folder that contains `models`, and check `QE_MODEL`. |
| The desktop stutters | Set `FLASH_EC_MARGIN_MB=2048`, or `QE_RESERVE_GB=3` for Qwen3.8-27B; Mistral 5 Nano: `QE_RESERVE_GB=0.8,2,0.8`. |
| The reply contains only reasoning, or an agent stops early | Raise `max_tokens` in the client, or add `--thinking-budget 4096`. |

See [Troubleshooting](docs/advanced.md#troubleshooting) for more cases. To report a problem, open an
[issue](https://github.com/bpx03/QEngine/issues) and attach the log.

## Documentation

- <a id="hardware-and-interconnect"></a><a id="3-recipes-by-card-count"></a><a id="host-memory-flash-next"></a>[Hardware](docs/hardware.md): tested cards, small cards, P2P, host memory
- [Docker](docs/docker.md), [Windows](docs/windows.md), [Build from source](docs/build.md)
- [Clients](docs/clients.md): model names, Claude Code, llama-swap
- <a id="api"></a>[API](docs/api.md): endpoints, tool calls, thinking, images
- <a id="conversations-at-once-dynamic-slots"></a>[Conversations at once](docs/api.md#conversations-at-once-dynamic-slots): dynamic slots
- [Advanced settings](docs/advanced.md): all settings and the troubleshooting table
- <a id="feature-matrix"></a>[Feature matrix](docs/features.md): support by model
- <a id="benchmarks"></a>[Benchmarks](docs/benchmarks.md): speed, quality and method
- <a id="dflash2-block-drafter-27b-on-when-it-fits"></a>[DFlash2 drafter](docs/models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) for Qwen3.8-27B
- [Checkpoint formats](docs/formats.md): file layouts
- <a id="changelog"></a>[Releases](https://github.com/bpx03/QEngine/releases): changes by version

## Contributors

I build QEngine on one home machine, but not alone. These people wrote code that is in the engine:

- [lh2892](https://github.com/lh2892): the 6-bit n-gram table ([#56](https://github.com/bpx03/QEngine/pull/56))
- [noonghunna](https://github.com/noonghunna): the converter for AutoRound exports of Qwen4-35B-A3B ([#76](https://github.com/bpx03/QEngine/pull/76))
- [jorgermp](https://github.com/jorgermp): GLM-5.3-Flash on four cards ([#43](https://github.com/bpx03/QEngine/pull/43))
- [Hazelhof](https://github.com/Hazelhof): DeepSeek's context in 3.6x less memory ([#194](https://github.com/bpx03/QEngine/pull/194)), Flash-Next's draft limit ([#166](https://github.com/bpx03/QEngine/pull/166))
- [Berberian007](https://github.com/Berberian007): more W4A16 exports in the Flash-Next converter ([#23](https://github.com/bpx03/QEngine/pull/23))
- [aarisr](https://github.com/aarisr): a fix in the NaN diagnostics ([#45](https://github.com/bpx03/QEngine/pull/45))
- [liqlos](https://github.com/liqlos): lookup drafts on pipeline stages ([#124](https://github.com/bpx03/QEngine/pull/124))
- [zhanmu-tw](https://github.com/zhanmu-tw): dashboard statistics that can be selected and copied ([#143](https://github.com/bpx03/QEngine/pull/143))

And these people made it better with bug reports, ideas and tests, often on hardware I do not own:
[paulp83](https://github.com/paulp83), [eddietheengineer](https://github.com/eddietheengineer),
[henrykrinkle01](https://github.com/henrykrinkle01), [scrugo-labs](https://github.com/scrugo-labs),
[cristianflorett](https://github.com/cristianflorett), [tvhdc](https://github.com/tvhdc),
[chimpera](https://github.com/chimpera),
[FurudeErika](https://github.com/FurudeErika), [dgaglioni](https://github.com/dgaglioni),
[gbinka](https://github.com/gbinka), [pancakeseo](https://github.com/pancakeseo),
[andrew-d](https://github.com/andrew-d), [turnavies](https://github.com/turnavies),
[fricwalter](https://github.com/fricwalter), [MistyMoonR](https://github.com/MistyMoonR),
[mdxl](https://github.com/mdxl), [spirkaa](https://github.com/spirkaa), [NasonZ](https://github.com/NasonZ),
[rboliver70](https://github.com/rboliver70), [phuongncn](https://github.com/phuongncn),
[neilitalia](https://github.com/neilitalia), [JanTren](https://github.com/JanTren),
[pewu78](https://github.com/pewu78), [hshamilt](https://github.com/hshamilt),
[wannagoxuf](https://github.com/wannagoxuf), [ben0112](https://github.com/ben0112), [3dh-de](https://github.com/3dh-de).

Thank you also to [club-3090](https://github.com/noonghunna/club-3090): around noonghunna's project a great community has grown,
on GitHub and on Discord, and its benchmark and quality tests are part of my own release tests.

Who did what is in [docs/contributors.md](docs/contributors.md). If your work is in the engine and your name is missing,
please open an [issue](https://github.com/bpx03/QEngine/issues).

## Contributing

Bug reports, benchmark results and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes what a pull
request needs, and [AGENTS.md](AGENTS.md) maps the source code.

## Support

<p align="center"><a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="50"></a></p>

QEngine is built and tested on one machine at home, and every release goes through long benchmark, quality and
stress runs before it ships. If it saves you money or lets you run something you couldn't before, you can
[buy me a coffee](https://buymeacoffee.com/bpx03). It pays for power, disks and memory for new models, and the time
it takes to fix the bugs you report. Bug reports and benchmark results from your own hardware help just as much.

## License

QEngine is released under the [MIT License](LICENSE). Versions up to 1.3.5.7 were released under the PolyForm
Noncommercial License 1.0.0. Model weights are distributed by their authors under their own licenses. The included
[steering vector](docs/advanced.md#included-vector-flash-next) is covered by the license of its model.

The software is provided "as is", without warranty of any kind. The author is not liable for damage, data loss or
incorrect model output. Results on other hardware may differ from the published ones.
