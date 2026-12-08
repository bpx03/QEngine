# QEngine on Windows

Windows support is new in **QEngine 2.0.0**. It runs Qwen4-35B-A3B (also on one
8-16 GB card, in small-VRAM mode), Qwen3.8-Flash-Next and Qwen3.8-27B; the other models are Linux only for now.

**Download:** [QEngine 2.0.0](https://github.com/bpx03/QEngine/releases/tag/v2.0.0):
[`QEngine-2.0.0-win-x64-setup.exe`](https://github.com/bpx03/QEngine/releases/download/v2.0.0/QEngine-2.0.0-win-x64-setup.exe)
(installer) and
[`QEngine-2.0.0-win-x64.sha256`](https://github.com/bpx03/QEngine/releases/download/v2.0.0/QEngine-2.0.0-win-x64.sha256)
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
   Get-FileHash .\QEngine-2.0.0-win-x64-setup.exe
   Get-Content .\QEngine-2.0.0-win-x64.sha256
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
| Chat | a simple chat with your downloaded models: streaming, stop, code blocks with a copy button, a thinking menu with the levels the model supports (Qwen4: off / low / high / xhigh, default high; Flash-Next and 27B: off / low / medium / xhigh), and a line under each reply with tokens in / out, speed and time to the first token. Sending a message starts the server and loads the chosen model if needed (the first load takes a while). Conversations stay in your browser |
| This computer | driver, graphics cards and their memory, RAM, free disk space, hardware-accelerated GPU scheduling; each problem with a "how to fix" link |
| Models | every supported model. The ones your computer can run download with one click (progress, speed, pause / resume, also after a lost connection or a restart); the others are greyed out with the reason (too little VRAM or RAM, unsupported card, driver too old, not enough disk space). One model is recommended for your hardware, with the speed I measured for that setup |
| Server | start / stop, the real status (Stopped / Starting / Loading a model / Ready / Error), logs; errors explained with the log folder |
| Monitor | the server's live dashboard: speed, conversations running and waiting, GPUs |
| Connect other apps | the address for OpenAI-compatible apps (`http://127.0.0.1:9292/v1`, any API key), the model names and short examples |
| Settings | models folder, port, max conversations at once, update checks, start with Windows |

**Models folder.** Chosen in the installer, changeable in Settings. Models you already downloaded elsewhere are found
there under their Hugging Face repository name or the folder name the model pages use (`--local-dir`), so they are not
downloaded again.

**Max conversations at once.** Each conversation that can run at the same time keeps memory on the graphics card for
itself. On smaller cards that memory would otherwise hold parts of the model, so fewer conversations give faster
replies and more give more parallel work: 1 = just you chatting (fastest), 2-4 = a chat plus a coding agent, 8-16 =
several agents or a small team. "Automatic" (recommended) lets QEngine pick for your card. Set it in the installer or
later in Settings (the server restarts with the new value).

**Updates.** The panel checks GitHub (new QEngine versions) and Hugging Face (new versions of your downloaded models)
at start and once a day, and offers a one-click update; your settings and models are kept. The update download is
checked against its SHA-256 before it runs. Nothing about your computer is sent. Settings turns the checks off. A
stable install (such as 2.0.0) is told only about stable releases; a preview install (if I publish one) is also
told about later previews.

## Notes

- The installer is not code-signed (see SmartScreen above).
- Only the NVIDIA driver is needed (CUDA 13.1 or newer; the panel links the driver page when it is older). AMD and
  Intel graphics, graphics built into the processor and NVIDIA cards older than the RTX 30 series are not supported;
  the installer names the card it found.
- Windows has no GPU P2P, so multi-card setups are somewhat slower than the Linux numbers with P2P; the panel shows
  the speed measured for each setup without P2P, or says that none is measured yet.
- Speeds on one 8-16 GB card (small-VRAM mode) were measured on an RTX 3090 with its memory limited; real cards of
  that size have less memory bandwidth.

## Files

- Program: `%LOCALAPPDATA%\Programs\QEngine` (uninstall from Windows "Installed apps").
- Settings, logs, generated server config: `%LOCALAPPDATA%\QEngine` (kept by the uninstaller).
- Models: the folder you chose (kept by the uninstaller).

The console tools (`qengine`, `qetop`, `claude-local`) are in Start menu > QEngine > Tools; see `README-WINDOWS.txt`
in the install folder.
