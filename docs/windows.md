# QEngine on Windows

QEngine runs on 64-bit Windows since 2.0.0. The installer covers Qwen4-35B-A3B (also on one 8-16 GB card, in
small-VRAM mode), Qwen3.8-Flash-Next, Qwen3.8-27B and, since 2.6.0, [Mistral 5 Nano](#mistral-5-nano) on two or three
24 GB cards (or four with 16 GB; one card needs Linux). [Muse Glimmer 1.5](#muse-glimmer-15) is included as an experiment. DeepSeek-V4.1-Flash, GLM-5.3-Flash, gpt-oss-120B and Inkling-2-Mini need Linux for now.

**Download:** [QEngine 2.7.1](https://github.com/bpx03/QEngine/releases/tag/v2.7.1):
[`QEngine-2.7.1-win-x64-setup.exe`](https://github.com/bpx03/QEngine/releases/download/v2.7.1/QEngine-2.7.1-win-x64-setup.exe)
(installer) and
[`QEngine-2.7.1-win-x64.sha256`](https://github.com/bpx03/QEngine/releases/download/v2.7.1/QEngine-2.7.1-win-x64.sha256)
(checksums). Later versions: the [releases page](https://github.com/bpx03/QEngine/releases); each release with Windows
support lists `QEngine-<version>-win-x64-setup.exe` and `QEngine-<version>-win-x64.sha256` under its assets. It needs
an NVIDIA RTX 30, 40 or 50 series card and a current NVIDIA driver (CUDA 13.1 or newer); nothing else to install:
the CUDA runtime and Python come with it. AMD and Intel graphics (including graphics built into the processor) are
not supported. Laptops with built-in graphics plus an NVIDIA RTX card work; QEngine uses only the NVIDIA card.

## Install

1. Download the setup.exe (link above).
2. **Windows SmartScreen.** The installer is not signed with a paid code-signing certificate, so Windows may say
   "Windows protected your PC". Click **More info**, then **Run anyway**.
3. **Check the download (optional, recommended).** Every release lists `QEngine-<version>-win-x64.sha256` next to the
   installer. In PowerShell:

   ```powershell
   Get-FileHash .\QEngine-2.7.1-win-x64-setup.exe
   Get-Content .\QEngine-2.7.1-win-x64.sha256
   ```

   The `Hash` it prints must equal the setup.exe line of the `.sha256` file (case does not matter). If it does not, delete the file and
   download it again.
4. The installer checks the graphics card (an unsupported card is named and explained; you can cancel), asks where
   to keep models and how many conversations you want at once, and puts a **QEngine** icon on the desktop and in the
   Start menu. It installs for your user only and needs no administrator rights.

## The QEngine panel

The QEngine icon opens the panel in your browser. It runs only on your computer (`http://127.0.0.1:9290`) and works
offline, except for model downloads and update checks.

| page | what it does |
|---|---|
| Chat | a simple chat with your downloaded models: streaming, stop, code blocks with a copy button, a thinking menu with the levels the model supports (Qwen4: off / low / high / xhigh, default high; Flash-Next and 27B: off / low / medium / xhigh; Mistral 5 Nano: low / high / max; Muse Glimmer 1.5: low / medium / high / xhigh), and a line under each reply with tokens in / out, speed and time to the first token. Sending a message starts the server and loads the chosen model if needed (the first load takes a while). Conversations stay in your browser |
| This computer | driver, graphics cards and their memory, RAM, free disk space, hardware-accelerated GPU scheduling; each problem with a "how to fix" link |
| Models | every supported model. The ones your computer can run download with one click (progress, speed, pause / resume, also after a lost connection or a restart); the others are greyed out with the reason (too little VRAM or RAM, unsupported card, driver too old, not enough disk space). One model is recommended for your hardware, with the speed I measured for that setup |
| Server | start / stop, the real status (Stopped / Starting / Loading a model / Ready / Error), logs; errors explained with the log folder |
| Monitor | the server's live dashboard: speed, conversations running and waiting, GPUs |
| Connect other apps | the address for OpenAI-compatible apps (`http://127.0.0.1:9292/v1`, any API key), the model names and short examples |
| Settings | models folder, port, max conversations at once, update checks, start with Windows |

**Your own llama-swap config.** If `%LOCALAPPDATA%\QEngine\config.user.yaml` exists, the launcher runs it instead of
the generated config (it is never overwritten). The Chat, Server and Connect pages then also list its profiles. Each one
is described by its `description` or `name` field, else by the first comment line under the profile's name, else by
the model it serves (the `--model` folder). The thinking menu appears when the profile runs a QEngine model the panel
knows (from the `--model` folder or the `QE_LIB` engine file); `QE_EFFORT_BY_MODEL` aliases for low / xhigh / none are
shown on the Connect page.

**Models folder.** Chosen in the installer, changeable in Settings. Models you already downloaded elsewhere are found
there under their Hugging Face repository name or the folder name the model pages use (`--local-dir`), so they are not
downloaded again.

**Max conversations at once.** The most conversations that run at the same time: 1 = just you chatting, 2-4 = a
chat plus a coding agent, 8-16 = several agents or a small team. "Automatic" (recommended) lets QEngine pick for your
card. Set it in the installer or later in Settings (the server restarts with the new value).

- Qwen4-35B-A3B and Qwen3.8-Flash-Next (since 2.1): it is only a max. The server starts with one conversation slot,
  adds slots as conversations need them, up to the max, and an idle conversation gives its slot back: it waits in RAM
  and continues where it stopped on its next message. A slot without a conversation lends its memory to the model, so
  a high max costs little speed. On Windows each slot's memory is still set aside when the model loads (Linux can
  skip that on 8 GB cards), so on an 8 GB card a higher max leaves less room for context; "Automatic" picks at most 4 there.
- Qwen3.8-27B: on Windows each conversation that can run at the same time keeps memory on the graphics card for itself
  (as in 2.0; on Linux since 2.1 a slot takes that memory only while it is used). On smaller cards that memory would
  otherwise hold the conversations' context, so fewer conversations leave room for a longer context, and more give more
  parallel work.
- Mistral 5 Nano: the number costs no graphics memory. All conversations share one pool, and "Automatic" allows 32.
- Muse Glimmer 1.5: one shared pool too; "Automatic" allows 16.

**Updates.** The panel checks GitHub (new QEngine versions) and Hugging Face (new versions of your downloaded models)
at start and once a day, and offers a one-click update; your settings and models are kept. The update download is
checked against its SHA-256 before it runs. Nothing about your computer is sent. Settings turns the checks off. A
stable install (such as 2.0.0) is told only about stable releases; a preview install (if I publish one) is also
told about later previews.

## Mistral 5 Nano

The Models page offers it when the computer has two or three RTX 30, 40 or 50 series cards with 24 GB or more, or four with 16 GB
or more. On one card the model runs [on Linux only](models/mistral-5-nano.md#one-card). I could test it on two and three RTX 3090 cards only. The panel downloads Mistral's own checkpoint (59 GB, shown as 63 GB in the panel, which counts in powers
of ten), the revision I tested. There is nothing to convert.

| setup | context | what is different | RAM |
|---|---|---|---|
| 3 cards | 262,144 tokens | everything in graphics memory; the fastest | 32 GB, 64 GB recommended |
| 3 cards, 1M | 1,048,576 tokens | the conversation memory is in RAM, for very long documents | 48 GB, 64 GB recommended |
| 2 cards | 262,144 tokens | the least used experts are in RAM; slower | 48 GB, 64 GB recommended |
| 4 cards, from 16 GB each (experimental) | 262,144 tokens | on 16 GB cards the conversation memory is in RAM; I have no computer with four cards, so please tell me how it goes | 48 GB, 64 GB recommended |

With three cards, one of them usually drives the screen. Allow it in Settings > Advanced; QEngine then keeps 1.5 GB free
on that card for the desktop. The setups also appear as profiles for [other apps](#the-qengine-panel):
`qe-m5-3c-262k`, `qe-m5-3c-1m`, `qe-m5-2c-262k` and `qe-m5-4c-262k`.

Speed on Windows, measured with the club-3090 benchmark on RTX 3090 cards (one run, one conversation):

| | 3 cards | 2 cards |
|---|---:|---:|
| prose / code (tok/s) | 404 / 516 | 207 / 267 |
| reading a 10K-token prompt (tok/s) | 8,006 | 5,827 |
| reading a 90K-token prompt (tok/s) | 6,840 | 5,577 |

In the 1M setup, a fact hidden in a prompt of 1,027,633 tokens was found; reading a prompt of that length takes about
five minutes, and the next message in the same conversation starts after about three seconds.

The model itself, its two modes and its settings are on the [model page](models/mistral-5-nano.md).

## Muse Glimmer 1.5

**Experimental:** I have not run it on Windows myself. Users have, on one RTX 4090 ([#200](https://github.com/bpx03/QEngine/issues/200)) and on two cards of different size
([#201](https://github.com/bpx03/QEngine/issues/201)). Please tell me how it goes on yours.

The Models page offers it on one RTX 30, 40 or 50 series card with 24 GB, or on two or three with 16 GB or more. It downloads both parts from Meta,
the model and its assistant (17.8 GB together), at the revisions I tested. The setups appear as profiles for
[other apps](#the-qengine-panel): `qe-gl-262k`, `qe-gl-2c-262k` and `qe-gl-3c-262k`, all with 262,144 tokens of context. Images and videos
need none of the steps below. More on the [model page](models/muse-glimmer-1.5.md).

Videos are decoded by OpenCV, which is part of the installer. I have not tried them on Windows either. On the N editions of Windows,
OpenCV needs Microsoft's Media Feature Pack; without it the server answers a video with an error that asks for OpenCV or `ffmpeg`.

## Images

Muse Glimmer 1.5 reads images and videos as it is installed; the other models need PyTorch for images.

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Mistral 5 Nano can read images. PyTorch is not part of the
installer, so this takes two steps:

1. In the install folder, add the packages (pick the PyTorch CUDA build that matches your driver, see pytorch.org):

   ```powershell
   cd "$env:LOCALAPPDATA\Programs\QEngine"
   python\python.exe -m pip install --target python\Lib\site-packages torch safetensors
   ```

2. Copy `%LOCALAPPDATA%\QEngine\config.yaml` to `config.user.yaml` in the same folder and add `--vision 1` to the
   `cmd` line of the profile you use. Restart the server in the panel. From then on QEngine uses this file, so change
   settings there and not in the panel.

## Notes

- The installer is not code-signed (see SmartScreen above).
- Only the NVIDIA driver is needed (CUDA 13.1 or newer; the panel links the driver page when it is older). AMD and
  Intel graphics, graphics built into the processor and NVIDIA cards older than the RTX 30 series are not supported;
  the installer names the card it found.
- Windows has no GPU P2P, so multi-card setups are somewhat slower than the Linux numbers with P2P; the panel shows
  the speed measured for each setup without P2P, or says that none is measured yet.
- Speeds on one 8-16 GB card (small-VRAM mode) were measured on an RTX 3090 with its memory limited; real cards of
  that size have less memory bandwidth.
- Lazy slot memory (2.1: a conversation slot takes graphics memory only while it is used) is Linux only; it needs a
  CUDA virtual-memory feature that Windows drivers do not offer. On Windows every slot's memory is set aside when the
  model loads, as in 2.0: Qwen4-35B-A3B on an 8 GB card keeps the 2.0 context (40,960 tokens at 4 conversations; Linux
  57,344), and Qwen3.8-27B keeps its 2.0 slot memory. The rest of dynamic slots (idle conversations give their slot
  back, the expert cache gets the memory of unused slots) works on Windows too.

- 2.2: Qwen4-35B-A3B with experts read from disk when host RAM is short, and on two small cards, use the same code on
  Windows, but I have tested both on Linux only so far. The 27B GEMM tuning table is kept in `.cache\qengine` inside
  the QEngine data folder, so later versions with unchanged GEMM code start without tuning again.

## Files

- Program: `%LOCALAPPDATA%\Programs\QEngine` (uninstall from Windows "Installed apps").
- Settings, logs, generated server config: `%LOCALAPPDATA%\QEngine` (kept by the uninstaller).
- Models: the folder you chose (kept by the uninstaller).

The console tools (`qengine`, `qetop`, `claude-local`) are in Start menu > QEngine > Tools; see `README-WINDOWS.txt`
in the install folder.
