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
  Hazelhof, bolhaskutya, Predictor Andrzej (also known as Jensen Huang and Sam Altman), HenryK, paul, voidwalker, cristianflorett, eddietheengineer, Jun, L2892, shaxs, zhanmu-tw and an anonymous supporter</sub>
</p>

QEngine runs large language models on your own NVIDIA cards (RTX 3000, 4000 and 5000 series), on Linux and Windows.

<p align="center">
  <a href="https://youtu.be/p_ROGwewRIw"><img src="docs/img/film-mistral-vs-glimmer.jpg" alt="Video: Mistral 5 Nano and Muse Glimmer 1.5 on one, two and three RTX 3090" width="640"></a>
  <br>
  <sub><b><a href="https://youtu.be/p_ROGwewRIw">Watch it run</a></b> (2:26): Mistral 5 Nano and Muse Glimmer 1.5 build a pagoda garden from the same prompt,<br>
  on one, two and three RTX 3090. Which one would you choose?</sub>
</p>

**Models by the cards they need:**

- **One 24 GB card:** [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) (also on 8 to 16 GB, slower), [Muse Glimmer
  1.5](docs/models/muse-glimmer-1.5.md), [Mistral 5 Nano](docs/models/mistral-5-nano.md#one-card) (with 64 GB of RAM, Linux)
  and [Inkling-2-Mini](docs/models/inkling-2-mini.md)
- **Two 24 GB cards:** [Qwen3.8-27B](docs/models/qwen3.8-27b.md) and [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md)
- **Three 24 GB cards:** [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) (also on [two](docs/models/deepseek-v4.1-flash.md#two-cards), experimental), [GLM-5.3-Flash](docs/models/glm-5.3-flash.md)
  and [gpt-oss-120B](docs/models/gpt-oss-120b.md)

Speeds, memory and download sizes are under [Supported models](#supported-models), measured quality under [How close to the
original](#how-close-to-the-original).

**What you get:**

- **Fast on one card:** about 490 tokens per second on code with Qwen4-35B-A3B on a single RTX 3090
- **OpenAI and Anthropic APIs,** with streaming, tool calls and, on most models, structured output
- **Automatic setup:** context, number of conversations and memory use are fitted to the cards, the links between them
  and the free memory
- **Several conversations at once,** with a prompt cache and idle conversations kept in RAM
- **Speculative decoding** on every model
- **Long context,** up to 1M tokens on most models
- **Image input** on six models, **video input** on one (Muse Glimmer 1.5) and **steering vectors** on seven
- **Windows installer** with a chat page and model downloads

The [feature matrix](docs/features.md) lists what each model supports. The current release is 2.7.2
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
   [installer](https://github.com/bpx03/QEngine/releases/download/v2.7.2/QEngine-2.7.2-win-x64-setup.exe). It is not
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
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md) | 1 × 24 GB, or 2-3 × 16 GB and more; RTX 4000 and 5000 only run by users | 17.8 GB | 160 / 288 (2 cards: 243 / 411, 3 cards: 339 / 590) |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 2-3 × 24 GB (1: experimental) | 19.5 GB | 275 / 524 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | 2 or more × 24 GB, 140 GB RAM recommended | 129 GB | 315 / 480 |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md) | 3 × 24 GB, RTX 3000 (4000 untested) | 65 GB | 301 / 301 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md) | 3 × 24 GB, 192 GB RAM | 186 GB | 110 / 92 |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) | 3 × 24 GB, or [2](docs/models/deepseek-v4.1-flash.md#two-cards), experimental; 170 GB free RAM; RTX 5000 only run by users | 344 GB | 96 / 123 |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md) | 3 × 24 GB, or [2](docs/models/mistral-5-nano.md#two-cards) × 24 GB with 48 GB RAM, or [1](docs/models/mistral-5-nano.md#one-card) × 24 GB with 64 GB RAM (Linux), or, experimental, [4](docs/models/mistral-5-nano.md#four-cards) × 16 GB; RTX 5000 only run by users (3 and 4 cards), RTX 4000 untested | 59 GB | 535 / 671 (2 cards: 381 / 458, 1 card: 151 / 151) |

Decode speed of a single conversation, measured on RTX 3090 cards: one card for the first three models, three cards
for the others. See [Benchmarks](docs/benchmarks.md) for prompt speed, quality and method.

The rows of Mistral 5 Nano and Muse Glimmer 1.5 are from December 24, 2026 (2.7.0), except for Mistral 5 Nano on two cards: that is 2.7.2
(development build, December 29, 2026) with three texts of each kind, not the club-3090 benchmark of the other numbers. On Mistral 5 Nano a short message in a
conversation of 200,000 tokens gets its first token after 0.07 seconds (3 cards; [more numbers](docs/models/mistral-5-nano.md#long-conversations)).

Each model page has the download command, the limits and the settings of that model. Windows supports Qwen4-35B-A3B,
Qwen3.8-27B, Qwen3.8-Flash-Next, Mistral 5 Nano (two cards or more) and, as an experiment, Muse Glimmer 1.5; the other models need Linux.

Results from other hardware are collected in
[Discussions](https://github.com/bpx03/QEngine/discussions/categories/benchmarks). Contributions are welcome.

### How close to the original

I compare next-token probabilities with a reference computation of the model. KLD is the mean difference (0 = the same
probabilities), "same top token" is how often both find the same token most likely. The texts and references differ, so the rows do
not compare the models with each other.

| Model | KLD | Same top token | Measured on | Reference |
|---|---:|---:|---|---|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#checkpoints), recommended checkpoint | 0.072 | 90.0 % | 10 texts | BF16 model |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md#benchmarks) | 0.00539 | 97.6 % | 25K tokens | the model in fp32 |
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md#how-it-runs) | 0.036 | 93.4 % | 864 places in 9 texts | Meta's INT4 model, not the BF16 original |
| [Qwen3.8-27B](docs/benchmarks.md#headline-numbers), INT4 | 0.0154 | 95.3 % | 320 places | BF16 model |
| [Qwen3.8-Flash-Next](docs/benchmarks.md#quality) | 0.114 | 89.6 % | 32,359 places in 21 texts | BF16 model |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md#benchmarks) | 0.118 | 86.9 % | 11 items | the model in fp32 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md#benchmarks) | 0.45 / 0.54 / 0.77 | 79.4 / 74.6 / 69.0 % | 3 prompts, one value each | official FP8 model |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md#quality), only its quantized experts, computed outside the engine | 0.058 / 0.150 / 0.104 | 94.4 / 91.3 / 86.4 % | model replies (2,130 places) / WikiText-2 (6,138) / a long book text (3,071) | original weights |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md#how-it-runs), 3 cards | 0.0056 | 97.0 % | 768 places in 8 kinds of text | published weights in fp32 |

Dates, builds and the results of the club-3090 8-pack (150 tasks) are under [Benchmarks](docs/benchmarks.md#quality).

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
| Image input | `--vision 1` | off (Muse Glimmer 1.5: on, videos too) |
| **Multiple GPUs** | | |
| Transfer path between cards | `QE_COMM=p2p`, `ce` (copy engine) or `host` | chosen at startup |

`QE_KV_BITS` and the disk cache apply to the Qwen models only, `QE_COMM` and the display reserve to the Qwen models and
Mistral 5 Nano, `--vision 1` to these and DeepSeek-V4.1-Flash. On Muse Glimmer 1.5, `GLIMMER_POOL_GB` limits the card memory for conversations. A setting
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

The dashboard at `http://127.0.0.1:9393` shows speed, conversations and GPU use; point at its chart to read the values of a second. Prometheus metrics are available at
`/metrics` on the same port.

### Access from other computers

With Docker, replace `-p 127.0.0.1:8080:8080` with `-p 8080:8080`. From source, add `--host 0.0.0.0`. Clients then use
`http://ADDRESS:8080/v1`, where `ADDRESS` is the address printed by `hostname -I` on the server.

The server does not check API keys. Expose the port only on a trusted network, or put an authenticating proxy in
front.

### Image input

Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next, Mistral 5 Nano and DeepSeek-V4.1-Flash (after [one more
download](docs/models/deepseek-v4.1-flash.md#images)) accept images. With Docker, use the image
`ghcr.io/bpx03/qengine:vision` and add `--vision 1` at the end of the command. From source, add `--vision 1`. On
Windows, PyTorch has to be [installed separately](docs/windows.md#images). Muse Glimmer 1.5 accepts images too and needs
none of this: image input is on, in every Docker image and on Windows.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/bpx03/QEngine/main/docs/img/qengine.jpg"}}]}]
}'
```

Local files are sent as `data:image/jpeg;base64,...` in the `url` field.

Muse Glimmer 1.5 also reads videos, without their sound: see [how to send one](docs/api.md#videos).

### Long context

`--max-ctx 1M` raises the limit to about one million tokens per conversation:

| Model | Requirements for 1M |
|---|---|
| Qwen4-35B-A3B | 2 × 24 GB |
| Qwen3.8-27B | 3 × 24 GB |
| Qwen3.8-Flash-Next | 2 or 3 × 24 GB and `FLASH_KV=ram` |
| Muse Glimmer 1.5 | 1 × 24 GB |
| DeepSeek-V4.1-Flash | 3 × 24 GB |
| Mistral 5 Nano | 3 × 24 GB: about 750K with a desktop on one card, about 1.04M without, the full 1,048,576 with `M5_KV=ram`; 2 × 24 GB: 1,048,576; 1 × 24 GB: about 1,007,616 |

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
| The desktop stutters | Set `FLASH_EC_MARGIN_MB=2048`, or `QE_RESERVE_GB=3` for Qwen3.8-27B; Mistral 5 Nano: `QE_RESERVE_GB=0.8,2,0.8`; Muse Glimmer 1.5: a smaller `GLIMMER_POOL_GB`. |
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

<table>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/lh2892"><img src="https://github.com/lh2892.png?size=144" width="72" height="72" alt="lh2892" title="lh2892"></a><br><a href="https://github.com/lh2892"><b>lh2892</b></a><br><sub>the 6-bit n-gram table (<a href="https://github.com/bpx03/QEngine/pull/56">#56</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/noonghunna"><img src="https://github.com/noonghunna.png?size=144" width="72" height="72" alt="noonghunna" title="noonghunna"></a><br><a href="https://github.com/noonghunna"><b>noonghunna</b></a><br><sub>the converter for AutoRound exports of Qwen4-35B-A3B (<a href="https://github.com/bpx03/QEngine/pull/76">#76</a>), slow links on three cards (<a href="https://github.com/bpx03/QEngine/pull/199">#199</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/jorgermp"><img src="https://github.com/jorgermp.png?size=144" width="72" height="72" alt="jorgermp" title="jorgermp"></a><br><a href="https://github.com/jorgermp"><b>jorgermp</b></a><br><sub>GLM-5.3-Flash on four cards (<a href="https://github.com/bpx03/QEngine/pull/43">#43</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/Hazelhof"><img src="https://github.com/Hazelhof.png?size=144" width="72" height="72" alt="Hazelhof" title="Hazelhof"></a><br><a href="https://github.com/Hazelhof"><b>Hazelhof</b></a><br><sub>DeepSeek's context in 3.6x less memory (<a href="https://github.com/bpx03/QEngine/pull/194">#194</a>), Flash-Next's draft limit (<a href="https://github.com/bpx03/QEngine/pull/166">#166</a>)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/Berberian007"><img src="https://github.com/Berberian007.png?size=144" width="72" height="72" alt="Berberian007" title="Berberian007"></a><br><a href="https://github.com/Berberian007"><b>Berberian007</b></a><br><sub>more W4A16 exports in the Flash-Next converter (<a href="https://github.com/bpx03/QEngine/pull/23">#23</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/aarisr"><img src="https://github.com/aarisr.png?size=144" width="72" height="72" alt="aarisr" title="aarisr"></a><br><a href="https://github.com/aarisr"><b>aarisr</b></a><br><sub>a fix in the NaN diagnostics (<a href="https://github.com/bpx03/QEngine/pull/45">#45</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/liqlos"><img src="https://github.com/liqlos.png?size=144" width="72" height="72" alt="liqlos" title="liqlos"></a><br><a href="https://github.com/liqlos"><b>liqlos</b></a><br><sub>lookup drafts on pipeline stages (<a href="https://github.com/bpx03/QEngine/pull/124">#124</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/zhanmu-tw"><img src="https://github.com/zhanmu-tw.png?size=144" width="72" height="72" alt="zhanmu-tw" title="zhanmu-tw"></a><br><a href="https://github.com/zhanmu-tw"><b>zhanmu-tw</b></a><br><sub>dashboard statistics that can be selected and copied (<a href="https://github.com/bpx03/QEngine/pull/143">#143</a>)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/wannagoxuf"><img src="https://github.com/wannagoxuf.png?size=144" width="72" height="72" alt="wannagoxuf" title="wannagoxuf"></a><br><a href="https://github.com/wannagoxuf"><b>wannagoxuf</b></a><br><sub>DeepSeek-V4.1-Flash on two cards (<a href="https://github.com/bpx03/QEngine/pull/172">#172</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/auggiesoft"><img src="https://github.com/auggiesoft.png?size=144" width="72" height="72" alt="auggiesoft" title="auggiesoft"></a><br><a href="https://github.com/auggiesoft"><b>auggiesoft</b></a><br><sub>long conversations stay in the archive (<a href="https://github.com/bpx03/QEngine/pull/167">#167</a>), experts that follow the text on two cards (<a href="https://github.com/bpx03/QEngine/pull/216">#216</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/ben0112"><img src="https://github.com/ben0112.png?size=144" width="72" height="72" alt="ben0112" title="ben0112"></a><br><a href="https://github.com/ben0112"><b>ben0112</b></a><br><sub>DeepSeek's processor code for older Xeons (<a href="https://github.com/bpx03/QEngine/pull/168">#168</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/s1arsky"><img src="https://github.com/s1arsky.png?size=144" width="72" height="72" alt="s1arsky" title="s1arsky"></a><br><a href="https://github.com/s1arsky"><b>s1arsky</b></a><br><sub>small screenshots enlarged before they are read (<a href="https://github.com/bpx03/QEngine/pull/144">#144</a>)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/tvhdc"><img src="https://github.com/tvhdc.png?size=144" width="72" height="72" alt="tvhdc" title="tvhdc"></a><br><a href="https://github.com/tvhdc"><b>tvhdc</b></a><br><sub>expert groups that the other cards map only when they read them (<a href="https://github.com/bpx03/QEngine/pull/97">#97</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/hshamilt"><img src="https://github.com/hshamilt.png?size=144" width="72" height="72" alt="hshamilt" title="hshamilt"></a><br><a href="https://github.com/hshamilt"><b>hshamilt</b></a><br><sub>a larger K/V pool on one big card (<a href="https://github.com/bpx03/QEngine/pull/146">#146</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/pewu78"><img src="https://github.com/pewu78.png?size=144" width="72" height="72" alt="pewu78" title="pewu78"></a><br><a href="https://github.com/pewu78"><b>pewu78</b></a><br><sub>formulas (<a href="https://github.com/bpx03/QEngine/pull/221">#221</a>) and scrolling (<a href="https://github.com/bpx03/QEngine/pull/223">#223</a>) in the Windows panel's chat</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/lij768423-svg"><img src="https://github.com/lij768423-svg.png?size=144" width="72" height="72" alt="lij768423-svg" title="lij768423-svg"></a><br><a href="https://github.com/lij768423-svg"><b>lij768423-svg</b></a><br><sub>Muse Glimmer 1.5: several long documents side by side (<a href="https://github.com/bpx03/QEngine/issues/205">#205</a>), the drafter's last rows (<a href="https://github.com/bpx03/QEngine/pull/204">#204</a>)</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="https://github.com/masterjuggler"><img src="https://github.com/masterjuggler.png?size=144" width="72" height="72" alt="masterjuggler" title="masterjuggler"></a><br><a href="https://github.com/masterjuggler"><b>masterjuggler</b></a><br><sub>messages behind an old image that no longer wait (<a href="https://github.com/bpx03/QEngine/pull/225">#225</a>), broken tool calls of Mistral 5 Nano (<a href="https://github.com/bpx03/QEngine/pull/215">#215</a>)</sub></td>
    <td align="center" valign="top" width="25%"><a href="https://github.com/NightKnight64"><img src="https://github.com/NightKnight64.png?size=144" width="72" height="72" alt="NightKnight64" title="NightKnight64"></a><br><a href="https://github.com/NightKnight64"><b>NightKnight64</b></a><br><sub>Mistral 5 Nano on one card on Windows (<a href="https://github.com/bpx03/QEngine/pull/220">#220</a>)</sub></td>
  </tr>
</table>

And these people made it better with bug reports, ideas and tests, often on hardware I do not own:

<a href="https://github.com/paulp83"><img src="https://github.com/paulp83.png?size=96" width="48" height="48" alt="paulp83" title="paulp83"></a>
<a href="https://github.com/eddietheengineer"><img src="https://github.com/eddietheengineer.png?size=96" width="48" height="48" alt="eddietheengineer" title="eddietheengineer"></a>
<a href="https://github.com/henrykrinkle01"><img src="https://github.com/henrykrinkle01.png?size=96" width="48" height="48" alt="henrykrinkle01" title="henrykrinkle01"></a>
<a href="https://github.com/scrugo-labs"><img src="https://github.com/scrugo-labs.png?size=96" width="48" height="48" alt="scrugo-labs" title="scrugo-labs"></a>
<a href="https://github.com/cristianflorett"><img src="https://github.com/cristianflorett.png?size=96" width="48" height="48" alt="cristianflorett" title="cristianflorett"></a>
<a href="https://github.com/chimpera"><img src="https://github.com/chimpera.png?size=96" width="48" height="48" alt="chimpera" title="chimpera"></a>
<a href="https://github.com/FurudeErika"><img src="https://github.com/FurudeErika.png?size=96" width="48" height="48" alt="FurudeErika" title="FurudeErika"></a>
<a href="https://github.com/dgaglioni"><img src="https://github.com/dgaglioni.png?size=96" width="48" height="48" alt="dgaglioni" title="dgaglioni"></a>
<a href="https://github.com/gbinka"><img src="https://github.com/gbinka.png?size=96" width="48" height="48" alt="gbinka" title="gbinka"></a>
<a href="https://github.com/long4994"><img src="https://github.com/long4994.png?size=96" width="48" height="48" alt="long4994" title="long4994"></a>
<a href="https://github.com/pancakeseo"><img src="https://github.com/pancakeseo.png?size=96" width="48" height="48" alt="pancakeseo" title="pancakeseo"></a>
<a href="https://github.com/andrew-d"><img src="https://github.com/andrew-d.png?size=96" width="48" height="48" alt="andrew-d" title="andrew-d"></a>
<a href="https://github.com/turnavies"><img src="https://github.com/turnavies.png?size=96" width="48" height="48" alt="turnavies" title="turnavies"></a>
<a href="https://github.com/fricwalter"><img src="https://github.com/fricwalter.png?size=96" width="48" height="48" alt="fricwalter" title="fricwalter"></a>
<a href="https://github.com/MistyMoonR"><img src="https://github.com/MistyMoonR.png?size=96" width="48" height="48" alt="MistyMoonR" title="MistyMoonR"></a>
<a href="https://github.com/mdxl"><img src="https://github.com/mdxl.png?size=96" width="48" height="48" alt="mdxl" title="mdxl"></a>
<a href="https://github.com/spirkaa"><img src="https://github.com/spirkaa.png?size=96" width="48" height="48" alt="spirkaa" title="spirkaa"></a>
<a href="https://github.com/NasonZ"><img src="https://github.com/NasonZ.png?size=96" width="48" height="48" alt="NasonZ" title="NasonZ"></a>
<a href="https://github.com/rboliver70"><img src="https://github.com/rboliver70.png?size=96" width="48" height="48" alt="rboliver70" title="rboliver70"></a>
<a href="https://github.com/phuongncn"><img src="https://github.com/phuongncn.png?size=96" width="48" height="48" alt="phuongncn" title="phuongncn"></a>
<a href="https://github.com/neilitalia"><img src="https://github.com/neilitalia.png?size=96" width="48" height="48" alt="neilitalia" title="neilitalia"></a>
<a href="https://github.com/JanTren"><img src="https://github.com/JanTren.png?size=96" width="48" height="48" alt="JanTren" title="JanTren"></a>
<a href="https://github.com/3dh-de"><img src="https://github.com/3dh-de.png?size=96" width="48" height="48" alt="3dh-de" title="3dh-de"></a>
<a href="https://github.com/q8atnight"><img src="https://github.com/q8atnight.png?size=96" width="48" height="48" alt="q8atnight" title="q8atnight"></a>
<a href="https://github.com/Vicovac"><img src="https://github.com/Vicovac.png?size=96" width="48" height="48" alt="Vicovac" title="Vicovac"></a>
<a href="https://github.com/ppgsew"><img src="https://github.com/ppgsew.png?size=96" width="48" height="48" alt="ppgsew" title="ppgsew"></a>
<a href="https://github.com/adamjen"><img src="https://github.com/adamjen.png?size=96" width="48" height="48" alt="adamjen" title="adamjen"></a>
<a href="https://github.com/lbgos"><img src="https://github.com/lbgos.png?size=96" width="48" height="48" alt="lbgos" title="lbgos"></a>
<a href="https://github.com/pajitosingh"><img src="https://github.com/pajitosingh.png?size=96" width="48" height="48" alt="pajitosingh" title="pajitosingh"></a>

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
[buy me a coffee](https://buymeacoffee.com/bpx03). Most of it goes into tokens for the AI agents that help me
write, review and test the code, the rest into power, and disks and memory for new models. Bug reports and benchmark results from your own hardware help just as much.

## License

QEngine is released under the [MIT License](LICENSE). Versions up to 1.3.5.7 were released under the PolyForm
Noncommercial License 1.0.0. Model weights are distributed by their authors under their own licenses. The included
[steering vector](docs/advanced.md#included-vector-flash-next) is covered by the license of its model.

The software is provided "as is", without warranty of any kind. The author is not liable for damage, data loss or
incorrect model output. Results on other hardware may differ from the published ones.
