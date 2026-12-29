QEngine for Windows
===================

Getting started
  1. Run the installer. Windows may show "Windows protected your PC" (SmartScreen): the installer is not signed with a
     paid certificate. Click "More info", then "Run anyway". To make sure the file is the real one, compare its SHA-256
     with the .sha256 file on the GitHub release page: in PowerShell run
       Get-FileHash .\QEngine-<version>-win-x64-setup.exe
     and check that the Hash value equals the line for the setup.exe in QEngine-<version>-win-x64.sha256.
  2. The installer checks your graphics card (NVIDIA RTX 30, 40 or 50 series; AMD and Intel graphics are not
     supported), asks for the models folder and how many conversations you want at once, and puts a "QEngine" icon
     on the desktop and in the Start menu. It needs no administrator rights.
  3. The QEngine icon opens the QEngine panel in your browser (it runs only on this computer, http://127.0.0.1:9290):
       This computer   driver, cards, memory and disk checks, each with a "how to fix" link
       Models          every supported model: the ones this computer can run download with one click
                       (progress, pause / resume, delete); the others say why not
       Chat            a simple chat with the downloaded models (conversations stay in your browser)
       Server          start / stop, status, logs
       Connect other apps  the address (http://127.0.0.1:9292/v1) and model names for other apps
       Settings        models folder, port, max conversations at once, update checks, start with Windows
  4. Only the NVIDIA driver is needed (CUDA 13.1 or newer); the CUDA runtime comes with QEngine.

Updates: the panel checks GitHub (QEngine) and Hugging Face (models) at start and once a day and offers a
one-click update; settings and models are kept. Nothing about your computer is sent. Turn it off in Settings.

Advanced use (console): Start menu > QEngine > Tools has the console commands below.

What is in this folder
  build\          engine libraries: qflash.dll (Qwen3.8-Flash-Next), qflash_q35.dll (Qwen4-35B-A3B),
                  qengine.dll (Qwen3.8-27B), qmistral5.dll / qmistral5_2.dll / qmistral5_4.dll (Mistral 5 Nano on 3 / 2 / 4 cards),
                  qglimmer.dll (Muse Glimmer 1.5 30B),
                  cudart64_13.dll (CUDA runtime), qe_build.txt (build id)
  python\         embeddable CPython 3.13 with the server's packages (Lib\site-packages)
  server\         the QEngine server (server\app.py), the same code as on Linux
  llama-swap\     llama-swap.exe: one address for all models, starts / stops the model servers
  launcher\       qengine.ps1, claude-local.ps1, the llama-swap config template
  qengine.bat     checks, config, start / stop
  claude-local.bat  Claude Code against the local server
  qetop.bat       live monitor of the running server
  panel\          the QEngine panel (a small local web app run by python\pythonw.exe)

Models are not included. The panel downloads them; by hand, use the Hugging Face client
(pip install -U huggingface_hub) into the models folder, for example D:\models:
  hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --local-dir D:\models\Qwen4-35B-A3B-KF4-DenseINT8-QEngine
  hf download bpx03/Qwen3.8-Flash-Next-QEngine --local-dir D:\models\Qwen3.8-Flash-Next-QE-INT4
  hf download RedHatAI/Qwen3.8-27B-INT4 --local-dir D:\models\Qwen3.8-27B-INT4
  hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 --local-dir D:\models\Mistral-5-Nano
  hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf --local-dir D:\models\Muse-Glimmer-1.5-30B-INT4
  hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir D:\models\Muse-Glimmer-1.5-30B-INT4-assistant

Console use (instead of the panel)
  qengine config -ModelsDir D:\models     (once; checks the machine and writes the llama-swap config;
                                          -MaxConversations auto|1..32 sets the conversations at once)
  qengine                                 (starts llama-swap on http://127.0.0.1:9292 in the background)
  claude-local                            (or any OpenAI / Anthropic API client on http://127.0.0.1:9292/v1)
  qengine stop                            (stops llama-swap and the model server)

Requirements and checks (qengine check)
  - NVIDIA driver with CUDA 13.1 or newer (nvidia-smi shows "CUDA Version", newer drivers "CUDA UMD Version").
  - Hardware-accelerated GPU scheduling (HAGS) on: Settings > System > Display > Graphics. Without it long-prompt
    prefill on 2 cards is about 35 % slower. The launcher only reports it; it changes no system setting.
  - Cards: the card that drives a display is left out by default. 3-card profiles may use it after
    "qengine config -AllowDisplayCard" (it then keeps extra VRAM free for the desktop). Pick cards by hand with
    "qengine config -Gpus 0,2" (ids in PCI bus order, as "qengine check" lists them; the first id is the card of
    the 1-card profiles).
  - RAM: the engines pin host memory (Flash-Next on 2 cards about 85 GB at start); Windows lets one process map
    about 200 GB of pinned memory over all its cards, and the engines stay below that by themselves.

Files the launcher and the panel write: %LOCALAPPDATA%\QEngine (settings.json, config.yaml, downloads.json,
logs\). Your own llama-swap config instead of the generated one: %LOCALAPPDATA%\QEngine\config.user.yaml.

Logs: %LOCALAPPDATA%\QEngine\logs (the panel's Server > Show logs shows their ends)
  <profile>.log    the model server and its engine, for example qe-gl-262k.log. It goes on over restarts; .1 to .3 are older
                   (16 MB each). Its last line says how the server ended. Attach this file to a problem report.
  llama-swap.log   starts and stops of the model servers; .1 to .3 are the three runs before
QEngine 2.7.1 and before, and a config.user.yaml without QE_LOG_FILE: %USERPROFILE%\.cache\qengine\logs\<profile>.log.

Vision: Muse Glimmer 1.5 reads images as it is. The other models (--vision 1) need PyTorch, which is not in this package:
  python\python.exe -m pip install --target python\Lib\site-packages torch safetensors
  (pick the PyTorch CUDA build that matches your driver, see pytorch.org)

Licences of the bundled third-party parts: python\LICENSE.txt (CPython), llama-swap\LICENSE.md, the packages'
own files in python\Lib\site-packages\*.dist-info. QEngine: LICENSE.
