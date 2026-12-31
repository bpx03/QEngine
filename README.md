# QEngine

![QEngine: local AI on RTX 3000, 4000 and 5000 series cards](docs/img/qengine.jpg)

[Quick start](#quick-start) · [Which model for my cards](#supported-models) · [Setup, question by question](docs/start.md) · [Connect your
applications](#connect-your-applications) · [Documentation](#documentation) · [Buy me a coffee](https://buymeacoffee.com/bpx03)

<p align="center">
  <a href="https://buymeacoffee.com/bpx03"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="60"></a>
  <br>
  <sub>Built and tested on one home machine. If QEngine helps you, a coffee keeps it going.</sub>
  <br><br>
  <sub><b>🏆 Hall of Fame</b>: thank you to everyone who supports QEngine<br>
  Hazelhof, bolhaskutya, Predictor Andrzej (also known as Jensen Huang and Sam Altman), HenryK, paul, voidwalker, cristianflorett, eddietheengineer, Jun, L2892, shaxs, zhanmu-tw and an anonymous supporter</sub>
</p>

QEngine runs large language models on your own NVIDIA cards (RTX 3000, 4000 and 5000 series), on Linux and Windows. One server runs every [supported model](#supported-models), and your apps talk to it through the OpenAI or the Anthropic API.

<p align="center">
  <a href="https://youtu.be/p_ROGwewRIw"><img src="docs/img/film-mistral-vs-glimmer.jpg" alt="Video: Mistral 5 Nano and Muse Glimmer 1.5 on one, two and three RTX 3090" width="640"></a>
  <br>
  <sub><b><a href="https://youtu.be/p_ROGwewRIw">Watch it run</a></b> (2:26): Mistral 5 Nano and Muse Glimmer 1.5 build a pagoda garden from the same prompt,<br>
  on one, two and three RTX 3090. Which one would you choose?</sub>
</p>

<a id="what-it-is-good-at"></a>
## Why QEngine

**Not just another inference engine.** QEngine is not a fork, and it is not a shell around somebody else's engine. I wrote it from the ground up, with its own GPU code for every model that it runs. I started with one goal: to get
everything out of the RTX 3090 cards that people have at home. With the help of the [club-3090](https://github.com/noonghunna/club-3090) community it now runs on the RTX 4000 and 5000 series too.

**Three cards work as one.** Sharing every layer of a model between cards (tensor parallel) usually takes 2, 4 or 8 of them. QEngine was built to do it with three, and with two. So another card brings not only more memory, but also faster answers:

| One conversation (c=1), prose / code, tokens per second | 1 card | 2 cards | 3 cards |
|---|:---:|:---:|:---:|
| [Mistral 5 Nano](docs/models/mistral-5-nano.md) | 151 / 151 | 381 / 458 | **535** / 671 |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | **306** / **535** | **417** / **681** | 401 / **680** ¹ |
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md) | 160 / 288 | 243 / 411 | 339 / 590 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | n/a | 225 / 305 | 315 / 480 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 138 / 261 | 211 / 401 | 275 / 524 |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md) | 162 / 223 | 230 / 330 | n/a |

<sub>These are only the speeds of a single conversation, on RTX 3090 cards, with drafts, as every model starts by default; several at once write much more in total ([benchmarks](docs/benchmarks.md)). 100 tokens are about 75 words. Values vary from run to run: prose by about 3 %, code by up to 9 %. n/a: does not run on so many cards.
¹ One conversation uses two of the cards, others go to the third; `--split tp` gives it all three.</sub>

- **Many agents or people at once.** Qwen4-35B-A3B on three cards writes for 32 conversations at the same time, 2,428 tokens per second in all ([every model](docs/benchmarks.md)).
- **Fast with a long context.** Mistral 5 Nano writes as fast after 332,000 tokens, about three novels, as after 62,000 ([numbers](docs/models/mistral-5-nano.md#long-conversations)).
- **A short wait for the first word.** Send it ten pages of text, and on three cards the answer starts after about a third of a second.
- **Ordinary PCIe slots are enough.** No NVLink and no server board. The cards exchange as little as possible, and they can do it [directly](docs/hardware.md#with-and-without-gpu-p2p), past the processor.
- **Conversations are kept, in RAM and on disk.** What was read is not read again: on Inkling-2-Mini 109,000 tokens are back from RAM in 0.3 seconds instead of 12.7. The three Qwen models can also keep them [on disk](docs/advanced.md#disk-cache), over a restart.
- **Steering vectors are built in.** A small file changes the tone or another trait of the answers, for all requests or for one ([how](docs/advanced.md#activation-steering)).
- **Drafts that adapt.** A small helper guesses the next words and the model checks them, so answers come faster and stay the model's own. The surer the helper is, the more it guesses. Two of the helpers I trained further myself.
- **Quality that you can check.** For every model I measured [how far it is from its original](#how-close-to-the-original), and [its weight format](#weight-formats) is written down.

**RTX 4000 and 5000.** I only own RTX 3090 cards, so these numbers come from users: Muse Glimmer 1.5 writes 329 tokens per second on two RTX 5080 with 16 GB and 449 on three ([#196](https://github.com/bpx03/QEngine/issues/196)), and Mistral 5 Nano 711 on four of them
([more](docs/models/mistral-5-nano.md#four-cards)). DeepSeek-V4.1-Flash runs on two RTX 4090 ([more](docs/models/deepseek-v4.1-flash.md#two-cards)).

The current release is 2.7.3 ([release notes](https://github.com/bpx03/QEngine/releases)).

## Quick start

<a id="linux-from-source"></a><a id="2b-or-build-from-source"></a>
### Linux

You need an NVIDIA card of the RTX 3000, 4000 or 5000 series with its [driver](https://www.nvidia.com/en-us/drivers/), 590 or newer, Python 3.10 or newer, and `git` (`sudo apt install git`, or `dnf`). Then two commands:

```bash
git clone https://github.com/bpx03/QEngine && cd QEngine
./start.sh
```

`start.sh` looks at your computer, asks which model you want, downloads it, builds the engine for your cards and starts it. Every question has a recommended answer: press Enter to take
it. This is how it looks on my computer (three RTX 3090, 256 GB of RAM), shortened. The model was there already, so nothing had to be downloaded:

```text
Which model?
  These models fit this computer.
  > 1. Mistral 5 Nano        63.3 GB  95B mixture-of-experts model  recommended
    2. Muse Glimmer 1.5      17.8 GB  Meta's 30B model; reads images and videos
    3. Qwen4-35B-A3B         46.2 GB  all-round model, runs on almost any card
    4. Qwen3.8-27B           19.5 GB  dense 27B model, strong for its size
    5. Qwen3.8-Flash-Next    129.1 GB  large mixture-of-experts model; needs a
                             lot of RAM
    6. gpt-oss-120B          65 GB  OpenAI's open model, all in the cards'
                             memory
    7. Inkling-2-Mini        21.5 GB  small mixture-of-experts model, RTX 3000
                             cards only
    8. GLM-5.3-Flash         186 GB  very large; experts live in RAM
    9. DeepSeek-V4.1-Flash   344 GB  the largest one; experts in RAM, tables on
                             the SSD
  Choice [Enter = 1]: glimmer

Use the recommended settings for this computer?
  > y = 3 cards, context 262K, up to 4 conversations at once, images on,
        thinking xhigh
    n = choose everything myself
  Choice [Y/n]:

===============================================================================
 Muse Glimmer 1.5 on 3 cards
===============================================================================
  Cards                0: RTX 3090 24 GB, 1: RTX 3090 24 GB (screen), 2: RTX
                       3090 24 GB
  Free for the desktop 1.5 GB on card 1
  Images               yes, videos too
  Thinking             xhigh
  Address              http://127.0.0.1:8080/v1 (this computer only)

  GB                           card 0  card 1  card 2     RAM
  Engine, together               24.6    15.7    24.6     5.2
  Free                            0.7     7.6     0.8   170.1

Start the engine?
  > y = start it now
    n = do not start, only show how to start it later (also with llama-swap)
  Choice [Y/n]:

  Ready.  One conversation up to 262K, 4.19M for all together

  OpenAI address      http://127.0.0.1:8080/v1
  Anthropic address   http://127.0.0.1:8080
  Model name          muse-glimmer-1.5-30b-qengine
  API key             any text
  Dashboard           http://127.0.0.1:9393
```

The first start took 28 seconds there, later ones 11 to 14, and building the engine before it 1 minute 42 seconds ([the whole run](docs/start.md#a-real-one-three-cards)).

### Or choose everything yourself

Answer `n` to "Use the recommended settings", and every setting becomes a question. Each one says what it does, what it takes of your cards and RAM, and marks an answer, so Enter still works everywhere and `b` goes back.
For example, how long a conversation may get:

```text
How long may one conversation get (context)?
  262K tokens are about 600 pages. Most people never need more; coding agents
  like 262K.
    1. 131K   fits; a full conversation takes 0.3 GB on 2 of the cards (8 /
              4-bit); room for 21 of them
  > 2. 262K   fits; a full conversation takes 0.6 GB on 2 of the cards (8 /
              4-bit); room for 12 of them  recommended
    3. 524K   fits; a full conversation takes 1.1 GB on 2 of the cards (8 /
              4-bit); room for 6 of them; writing gets slower as it grows
    4. 1M     fits; a full conversation takes 2.2 GB on 2 of the cards (8 /
              4-bit); room for 3 of them; writing gets slower as it grows
    or type any length, e.g. 200K, 800K or 1M
  Choice [Enter = 2, ? = explain]:
```

These are all questions for Muse Glimmer 1.5. The other models have the same ones, as far as they apply:

| Question | What you can answer |
|---|---|
| Which cards? | all of them, or only some |
| How much memory should stay free on the card that draws your screen? | 1.5 GB, 3 GB, or any amount |
| How exactly should conversations be stored? | 8, 16 or 4 bits: how exact, and how much text fits |
| How long may one conversation get? | 131K to 1M tokens, or any length |
| How much memory for all conversations together? | all that is free, or an amount in tokens or GB |
| How many conversations at once? | 1 to 32 |
| How much RAM for conversations that are idle? | an amount, or none |
| Should the model see images and videos? | yes or no |
| Use a steering vector? | no, or your own file |
| How long should the model think before it answers? | low, medium, high or xhigh |
| Who may use it? | this computer, or your network |
| Which port? | 8080, or another one |

At the end you see how much memory of each card and of your RAM it will take, and the command for these settings. You can save them as your default for this model.

### Good to know

**The amounts are [estimates](docs/start.md#estimates).** The engine fits the exact values when it starts. If you want to help, run `./start.sh --share` while a model runs: it prints what the engine really took, without
names or folders, ready to paste into a form. Nothing is sent by itself.

**Why 4 conversations at once?** That is enough for one person with a coding agent and a few helpers. Room for more would be taken from the model or from the length of a conversation on some computers, so more is there when you ask for it: `--max-seqs 16`.

At the end it prints a first request to try, the commands for a chat page and for Claude Code, and an entry for llama-swap. Leave the terminal open: Ctrl+C stops the engine. The next time,
`./start.sh` and one Enter start it with the same settings.

**It asks before it changes anything on your system.**

- **Compiler:** the engine is built on your computer. That needs NVIDIA's CUDA Toolkit, which goes into your home folder (`~/.local/share/qengine`): no administrator rights, and your driver is not
  touched. It is a download of 78 MB for Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next, Muse Glimmer 1.5 and Mistral 5 Nano, and 876 MB for the other four.
- **g++:** if it is missing, `start.sh` shows the command for your system (for example `sudo apt install g++-14 git`) and runs it only when you say yes. `sudo` asks for your password, not the script.
- **Everything else** stays in the `QEngine` folder: the Python packages (about 100 MB, before the first question), CMake, and the models in `models/`, unless you name another folder.

[Setup, question by question](docs/start.md) explains every question, with examples for one and three cards, for agents and for a start without questions (`./start.sh glimmer --yes`). It also says what to do when a start
fails. If you would rather build it yourself: [Build from source](docs/build.md).

Arch Linux and Debian 12 have no g++ that fits in their own packages. Use Docker there.

### Windows

1. Download and run the
   [installer](https://github.com/bpx03/QEngine/releases/download/v2.7.3/QEngine-2.7.3-win-x64-setup.exe). It is not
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

## Supported models

<a id="models"></a><a id="which-model-for-my-cards"></a>

**Not sure?** Take the one that `./start.sh` recommends. On one or two cards that is Qwen4-35B-A3B, on three Mistral 5 Nano. Take Muse Glimmer 1.5 if you want to send images or videos without another download.

The last three columns say how fast one conversation is written, text / code, in tokens per second.

| Model | What it needs | Download | 1 card | 2 cards | 3 cards |
|---|---|:---:|:---:|:---:|:---:|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1 × 24 GB (8-16 GB: slower) | 46 GB | 306 / 535 | 417 / 681 | 401 / 680 ¹ |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md) | 1 × 24 GB, RTX 3000 only | 21.5 GB | 162 / 223 | 230 / 330 | n/a |
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md) | 1 × 24 GB, or 2-3 × 16 GB and more; RTX 4000 and 5000 only run by users | 17.8 GB | 160 / 288 | 243 / 411 | 339 / 590 |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | 2-3 × 24 GB (1: experimental) | 19.5 GB | 138 / 261 | 211 / 401 | 275 / 524 |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) | 2 or more × 24 GB, 140 GB RAM recommended | 129 GB | n/a | 225 / 305 | 315 / 480 |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md) | 3 × 24 GB, RTX 3000 (4000 untested) | 65 GB | n/a | n/a | 301 / 301 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md) | 3 × 24 GB, 192 GB RAM | 186 GB | n/a | n/a | 110 / 92 |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md) | 3 × 24 GB, or [2](docs/models/deepseek-v4.1-flash.md#two-cards) (experimental); 170 GB free RAM; RTX 5000 only run by users | 344 GB | n/a | 79 / 96 | 96 / 123 |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md) | 3 × 24 GB; [2](docs/models/mistral-5-nano.md#two-cards) with 48 GB RAM; [1](docs/models/mistral-5-nano.md#one-card) with 64 GB RAM (Linux). [Other cards](docs/models/mistral-5-nano.md#what-you-need) are less tested | 63 GB | 151 / 151 | 381 / 458 | 535 / 671 |

<sub>Approximate: measured values that vary from run to run, text by about 3 %, code by up to 9 %. n/a: the model does not run on this number of cards. ¹ One conversation uses two of the cards, others go to the third ([why](docs/models/qwen4-35b-a3b.md#three-cards-mixed-replicas)).</sub>

All of this is measured on RTX 3090 cards. See [Benchmarks](docs/benchmarks.md) for prompt speed, quality and method.

Each model page has what the model needs, how to start it, its settings and its limits. Windows supports Qwen4-35B-A3B,
Qwen3.8-27B, Qwen3.8-Flash-Next, Mistral 5 Nano (two cards or more) and, as an experiment, Muse Glimmer 1.5; the other models need Linux.

Speeds from other hardware are collected in
[Discussions](https://github.com/bpx03/QEngine/discussions/categories/benchmarks), what a start took of the memory in [Results](docs/results.md). Contributions are welcome.

### Weight formats

What each model runs, and what else it can load. Formats that are not named here are not supported. You need this table only if you want to load your own version of a model: `./start.sh` downloads the right files by itself. INT4 or MXFP4 means
that a weight takes 4 bits, INT8 or FP8 means 8; "group 128" means that 128 weights share one scale.

| Model | Weights | K/V cache | Your own fine-tune or another export |
|---|---|---|---|
| Qwen4-35B-A3B | experts in 4 bits, group 128 (`kf`), the rest INT8, group 128. Also as downloads: INT6 experts, INT4 experts, or INT4 everywhere | 8 bits; `--kv-bits 4` | yes: BF16 fine-tunes and LoRA adapters; W4A16 exports (AutoRound, GPTQ, compressed-tensors) |
| Qwen3.8-27B | INT4, group 128 (W4A16, compressed-tensors); INT8, group 128 as a second download | 8 bits; `--kv-bits 4` or `16` | W4A16 exports (AutoRound, GPTQ, compressed-tensors), symmetric, group 128 |
| Qwen3.8-Flash-Next | experts INT4, group 128 (AutoRound); DeltaNet projections INT8, group 128; the rest INT8 or calibrated INT4 | 8 bits; `--kv-bits 4` | AutoRound W4A16 exports |
| Mistral 5 Nano | as published: MXFP4 experts, FP8 for other layers. The recurrent layers run in INT8, group 128, or in BF16 as published with `--weights original` | 8 bits (FP8) as published; `--kv-bits 4` or `16` | no |
| Muse Glimmer 1.5 | Meta's INT4 as published, trained for INT4 (QAT), with INT8 inputs | 4 bits in 13 layers, as trained; 8 bits in 39, there `--kv-bits 4` or `16` | no |
| gpt-oss-120B | as published: MXFP4 experts, BF16 for the rest | 16 bits; `--kv-bits 12` or `8` | no |
| Inkling-2-Mini | experts as published: NVFP4 (layers 0 to 19), MXFP8 (20 to 23); attention INT8, group 128, or BF16 as published with `--weights original` | 8 bits; `--kv-bits 16` or `4` | no |
| GLM-5.3-Flash | experts and KDA layers INT4 (GPTQ), in QEngine's own layout | 16 bits; `--kv-bits 8` or `4` | no, only [this checkpoint](docs/models/glm-5.3-flash.md#how-it-runs) |
| DeepSeek-V4.1-Flash | GGUF: experts UD-IQ2_XXS (2.31 bits a weight), dense layers Q8_0, Engram tables Q6_K | 16 bits; `--kv-bits 4` packs the same values | no, only [this set](docs/models/deepseek-v4.1-flash.md#how-it-runs) |

**GGUF files do not load in general.** The one exception is the DeepSeek set above. How to convert a fine-tune, a LoRA adapter or an export: [Bring your own model](docs/convert.md). The file layouts: [Checkpoint
formats](docs/formats.md). The K/V cache is what the model remembers of a conversation. Which format to choose: [K/V cache](docs/kv-cache.md#format). How exact and
how fast each one is, on every model: [K/V formats in numbers](docs/kv-speeds.md).

### How close to the original

I compare next-token probabilities with a reference computation of the model. KLD is the mean difference (0 = the same
probabilities), "same top token" is how often both find the same token most likely. The texts and references differ, so the rows do
not compare the models with each other.

| Model | KLD | Same top token | Measured on | Reference |
|---|---:|---:|---|---|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md#checkpoints), recommended checkpoint | 0.072 | 90.0 % | 10 texts | BF16 model |
| [Inkling-2-Mini](docs/models/inkling-2-mini.md#benchmarks), conversations in 16 bits | 0.00539 | 97.6 % | 25K tokens | the model in fp32 |
| [Muse Glimmer 1.5](docs/models/muse-glimmer-1.5.md#how-it-runs) | 0.036 | 93.4 % | 864 places in 9 texts | Meta's INT4 model, not the BF16 original |
| [Qwen3.8-27B](docs/benchmarks.md#headline-numbers), INT4 | 0.0154 | 95.3 % | 320 places | BF16 model |
| [Qwen3.8-Flash-Next](docs/benchmarks.md#quality) | 0.114 | 89.6 % | 32,359 places in 21 texts | BF16 model |
| [gpt-oss-120B](docs/models/gpt-oss-120b.md#benchmarks) | 0.118 | 86.9 % | 11 items | the model in fp32 |
| [GLM-5.3-Flash](docs/models/glm-5.3-flash.md#benchmarks) | 0.45 / 0.54 / 0.77 | 79.4 / 74.6 / 69.0 % | 3 prompts, one value each | official FP8 model |
| [DeepSeek-V4.1-Flash](docs/models/deepseek-v4.1-flash.md#quality), only its quantized experts, computed outside the engine | 0.058 / 0.150 / 0.104 | 94.4 / 91.3 / 86.4 % | model replies (2,130 places) / WikiText-2 (6,138) / a long book text (3,071) | original weights |
| [Mistral 5 Nano](docs/models/mistral-5-nano.md#how-it-runs), 3 cards | 0.0056 | 97.0 % | 768 places in 8 kinds of text | published weights in fp32 |

Dates, builds and the results of the club-3090 8-pack (150 tasks) are under [Benchmarks](docs/benchmarks.md#quality).

## Settings

<a id="configuration"></a><a id="main-settings"></a>The recommended settings fit your computer, so you do not have to change any. When you want to: run `./start.sh` again and answer "n" to the recommended settings, or name an
option. An option has the same name on every model:

```bash
./start.sh glimmer --max-ctx 1M --yes                        # with the setup, without questions
server/run.sh --model models/Muse-Glimmer-1.5-30B-INT4 --max-ctx 1M     # by hand
```

| Option | What it changes |
|---|---|
| `--cards 0,2` | which cards it uses |
| `--free-vram 1.5` | card memory in GB that stays free, for the desktop or a game |
| `--max-ctx 262K` | how long one conversation may get |
| `--max-seqs 4` | how many are answered at once |
| `--kv-place ram`, `--kv-pool 3M`, `--kv-bits 4` | where conversations lie, how much room they share, how exactly they are stored ([every model has a choice of formats](docs/kv-cache.md#format)) |
| `--idle-ram 40`, `--free-ram 16` | RAM in GB for conversations that wait; RAM that stays free for other programs |
| `--drafts off`, `--links host`, `--cpu-threads 8` | no drafts; cards exchange through RAM instead of directly; fewer processor threads. For comparisons and when something is wrong |
| `--vision 1` | images |
| `--think 0`, `--reasoning-effort low` | no thinking, or less |
| `--host 0.0.0.0`, `--port 9000` | other computers may connect; another port |

What each one does, what it costs in card memory and RAM, and when to change it: [Setup, question by question](docs/start.md). All options, by model, with their costs: [Advanced settings](docs/advanced.md#common-options). With Docker, the same
options go at the end of the command ([Docker](docs/docker.md)); a container keeps the settings it was created with, so remove it with `docker rm -f qengine` first. On Windows the basic settings are on the
Settings page of the panel.

## Connect your applications

<a id="usage-examples"></a><a id="connect-your-apps"></a><a id="chat-and-coding-applications"></a>Any application that supports a custom OpenAI endpoint works with QEngine:

| | Linux | Windows |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | `http://127.0.0.1:9292/v1` |
| API key | any value | any value |

**A chat page in the browser.** On Linux the server has none of its own. Start [Open WebUI](https://github.com/open-webui/open-webui) (needs Docker) and open `http://127.0.0.1:3000`:

```bash
docker run -d --name open-webui --network host -v open-webui:/app/backend/data \
  -e HOST=127.0.0.1 -e PORT=3000 \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

**Claude Code** connects through the Anthropic API:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=dummy CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

Model names, llama-swap and more: [Clients](docs/clients.md).

- <a id="monitoring"></a>**Dashboard:** `http://127.0.0.1:9393` shows speed, conversations and the use of the cards. Prometheus metrics are at `/metrics` on the same port.
- <a id="access-from-other-computers"></a>**From other computers:** add `--host 0.0.0.0` (with Docker, `-p 8080:8080` instead of `-p 127.0.0.1:8080:8080`). They then use `http://ADDRESS:8080/v1`, where `ADDRESS` is what `hostname -I` prints on the
  server. The server does not check API keys, so do this only in a network you trust, or put an authenticating proxy in front.
- <a id="image-input"></a>**Images:** `--vision 1` on the three Qwen models, Mistral 5 Nano and DeepSeek-V4.1-Flash; Muse Glimmer 1.5 reads images and videos without it. How to send them: [API](docs/api.md#images). With Docker, all but Muse
  Glimmer 1.5 need the image `ghcr.io/bpx03/qengine:vision`.
- <a id="long-context"></a>**Up to 1M tokens in one conversation:** `--max-ctx 1M` works on Qwen4-35B-A3B (two cards), Muse Glimmer 1.5 (one), Mistral 5 Nano (one to three), DeepSeek-V4.1-Flash (three), Qwen3.8-27B (three) and
  Qwen3.8-Flash-Next (two or three, with `--kv-place ram`). The two Qwen3.8 models are then [stretched beyond what they were trained for](docs/advanced.md#context-up-to-1m-tokens-yarn-opt-in). Mistral on one card stops at about 1,007,616 tokens; on
  three with a desktop, `--kv-place ram` gives the full length.
- <a id="keep-conversations-across-restarts"></a>**Conversations that survive a restart:** `--disk-cache DIR` on the three Qwen models. **It wears out the SSD:** each save writes the whole conversation again, 2 to 4 GB for 100K tokens. Read [the warning](docs/advanced.md#disk-cache) first.
- <a id="multiple-gpus"></a>**Several cards:** all are used by default, `--cards 0,1` picks some. Inkling-2-Mini takes one; `./start.sh` gives it two when your cards can exchange data directly (P2P). [Recipes by card count](docs/hardware.md#recipes-by-card-count).
- <a id="steering-vectors"></a><a id="activation-steering"></a>**Steering vectors:** `--steer FILE`. QEngine includes one for Qwen3.8-Flash-Next that makes the model refuse far fewer requests. It is off by default, and you are responsible for the output.
  [How they work, and how to use your own](docs/advanced.md#activation-steering).
- <a id="custom-models"></a><a id="bring-your-own-model"></a>**Your own model:** [Bring your own model](docs/convert.md).

## If something goes wrong

<a id="troubleshooting"></a><a id="troubleshooting-and-faq"></a>

| Problem | Solution |
|---|---|
| The start fails | `start.sh` prints the reason and what to change. [More about it](docs/start.md#when-a-start-fails) |
| The desktop stutters | leave more card memory free: `--free-vram 3` |
| The reply contains only reasoning, or an agent stops early | raise `max_tokens` in the client, or add `--thinking-budget 4096` |
| Docker does not find the GPU | install and configure the NVIDIA Container Toolkit, then restart Docker |
| `model not found at ...` (Docker) | start the container in the folder that contains `models`, and check `QE_MODEL` |

More cases: [Troubleshooting](docs/advanced.md#troubleshooting). To report a problem, run `./start.sh --report` and paste what it prints into an [issue](https://github.com/bpx03/QEngine/issues). It shows your hardware and the last start,
without names, serial numbers or folders.

## Documentation

- [Setup, question by question](docs/start.md): every question of `./start.sh`, with examples
- [Results by model and cards](docs/results.md): real starts, mine and those that users send
- <a id="hardware-and-interconnect"></a><a id="3-recipes-by-card-count"></a><a id="host-memory-flash-next"></a>[Hardware](docs/hardware.md): tested cards, small cards, P2P, host memory
- [Docker](docs/docker.md), [Windows](docs/windows.md), [Build from source](docs/build.md)
- [Clients](docs/clients.md): model names, Claude Code, llama-swap
- <a id="api"></a>[API](docs/api.md): endpoints, tool calls, thinking, images
- <a id="conversations-at-once-dynamic-slots"></a>[Conversations at once](docs/api.md#conversations-at-once-dynamic-slots): dynamic slots
- [Advanced settings](docs/advanced.md): all common options by model, the server's settings, troubleshooting
- [Settings of single engines](docs/engine-settings.md): for tests and old setups
- <a id="feature-matrix"></a>[Feature matrix](docs/features.md): support by model
- [K/V cache](docs/kv-cache.md): its format on every model, and why some conversations can lie in RAM and others not
- [K/V formats in numbers](docs/kv-speeds.md): exactness and speed of every K/V choice
- [How-to guides](docs/howto/INDEX.md): focused guides for code changes
- <a id="benchmarks"></a>[Benchmarks](docs/benchmarks.md): speed, quality and method
- <a id="dflash2-block-drafter-27b-on-when-it-fits"></a>[DFlash2 drafter](docs/models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits) for Qwen3.8-27B
- [Bring your own model](docs/convert.md), [Checkpoint formats](docs/formats.md)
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
