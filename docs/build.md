# Build from source

Back to the [README](../README.md). Linux; on Windows use the [installer](windows.md).

`./start.sh` does everything on this page for you: it finds what is missing, builds the engine of the model you choose and starts it ([Setup, question by question](start.md)). This page is for those who want to do it by hand,
or who only want to build.

The engines are C++ and CUDA, one shared library for each model. The Python server loads them and handles the API, tool calls, structured output, scheduling and caching.

## Build with questions: `./build.sh`

```text
$ ./build.sh

Which engines should be built?
  Each model has its own engine. Build only what you run; more can be added at
  any time.
  > 1. Qwen4-35B-A3B         recommended
    2. Muse Glimmer 1.5
    3. Mistral 5 Nano
    ...
    or type several numbers, e.g. 1,3, or: all (every model, 9 engines)
  Choice [Enter = 1]: 1,3
  Qwen4-35B-A3B, Mistral 5 Nano

For which cards?
  Code for more kinds of cards takes longer to build. Needed only if the engine
  moves to another computer.
  > 1. the cards of this computer   RTX 3000  recommended
    2. all                          RTX 3000, RTX 4000, RTX 5000
    or type the series, e.g. 3000,5000
  Choice [Enter = 1]: 3000,5000
  RTX 3000, RTX 5000

  The command for this (you can also run it without the questions)

    ./build.sh qwen4 mistral5 --for 3000,5000
```

It then offers to install missing tools and asks "Build now?".

<a id="build"></a>
## Build without questions

With a name it asks nothing:

```bash
./build.sh glimmer                        # one model
./build.sh qwen4 mistral5                 # several
./build.sh all                            # every model
./build.sh glimmer --for 3000,4000,5000   # with code for these cards
```

| Model | Name | The engine lands in | Runs on |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4` | `build/` | RTX 3000, 4000, 5000 |
| Qwen3.8-27B | `qwen3.8-27b` | `build/` | RTX 3000, 4000, 5000 |
| Qwen3.8-Flash-Next | `flash-next` | `build/` | RTX 3000, 4000, 5000 |
| GLM-5.3-Flash | `glm` | `build/` | RTX 3000, 4000, 5000 |
| Muse Glimmer 1.5 | `glimmer` | `build_glimmer/` | RTX 3000, 4000, 5000 |
| Mistral 5 Nano | `mistral5` | `build_mistral5/` | RTX 3000, 4000, 5000 |
| gpt-oss-120B | `gpt-oss` | `build_gptoss/` | RTX 3000; 4000 ¹ |
| Inkling-2-Mini | `inkling` | `build_srv/` | RTX 3000 only |
| DeepSeek-V4.1-Flash | `deepseek` | `build_dsv4/` | RTX 3000, 4000, 5000 ² |

<sub>I test on RTX 3090 cards only. ¹ RTX 4000 cards can run its code, but nobody has tried it yet. ² Its code is made for the RTX 3000 series. RTX 4000 cards run it as it is, and for RTX 5000 cards the driver translates it; users have run it on two RTX 4090 and on two RTX 5080.</sub>

Without `--for` a build has code for the cards in your computer and for the RTX 3000 series. Mistral 5 Nano is one library for one to four cards since 2.7.3, and all other models too are built once for every number of cards. The last three models are always built in the same way and ignore `--for`. `ARCHS="86;89;120"` in front of the command is the older form of
`--for 3000,4000,5000`.

The script checks first that the tools are there, prints a line for each finished step and stops at the first error. The file `engine.cu` takes most of the time. The server finds the finished engine by itself.

<a id="requirements"></a>
## Tools

- **[CUDA Toolkit 13.1](https://developer.nvidia.com/cuda-toolkit-archive)**, the version matters (`nvcc --version` shows it). The easiest way puts it into `~/.local/share/qengine/cuda-13.1`, without administrator rights and without touching the
  driver:

  ```bash
  python3 -m tools.setup.prereq --install-cuda                    # everything: 876 MB
  python3 -m tools.setup.prereq --install-cuda --engine qwen4     # only what this engine needs: 78 MB
  ```

  The small download is enough for `qwen4`, `qwen3.8-27b`, `flash-next`, `glimmer` and `mistral5`; `glm`, `deepseek`, `gpt-oss` and `inkling` also need cuBLAS. `build.sh` finds it there, or on your `PATH`, or in `/usr/local/cuda`.
- **g++ 13, 14 or 15.** nvcc 13.1 refuses version 16. `build.sh` picks one that fits; `CXX=g++-14 ./build.sh ...` names one.
- **CMake 3.24 or newer, and Ninja,** for the first four models of the table. `.venv/bin/python -m pip install cmake==4.5.2 ninja==1.13.2` puts both into the QEngine folder. The other five build without them.
- **Python 3.10 or newer** (I test with 3.12), and git.
- **An NVIDIA driver, 590 or newer,** to run what you have built.

`python3 -m tools.setup.prereq glimmer` lists what your computer lacks for that engine, with the command for each.

| System | g++ | Remark |
|---|---|---|
| Ubuntu 24.04 and newer, Debian 13 | `sudo apt install g++-14 git` | |
| Ubuntu 22.04 | `sudo add-apt-repository -y ppa:ubuntu-toolchain-r/test && sudo apt install g++-13 git` | its own g++ is too old |
| Fedora 44 | `sudo dnf install gcc15-c++ git` | its C library (glibc 2.43) and NVIDIA's own header of CUDA 13.1 do not go together, and nvcc refuses every file. The copy that `--install-cuda` makes is corrected in two lines, so use that one, also when you have a toolkit already |
| older Fedora | `sudo dnf install gcc-c++ git` | |
| openSUSE | `sudo zypper install gcc15-c++ git` | |
| Arch Linux, Debian 12 | none that fits | use [Docker](docker.md) |

Any other system with glibc 2.43 or newer needs the corrected copy too. `build.sh` says so when it meets one.

## By hand, from the clone to the server

Every command after `cd QEngine`, here and on the model pages, runs in the `QEngine` folder:

<a id="setup"></a>On Ubuntu and Debian first: `sudo apt install python3-venv`. Then:

```bash
git clone https://github.com/bpx03/QEngine
cd QEngine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
```

In a new terminal, run `source .venv/bin/activate` in this folder again before you download a model.

The list includes PyTorch, several GB, which only `--vision 1` needs (not Muse Glimmer 1.5: its images and videos work without). To leave it
out, use `pip install $(grep -oE '^[A-Za-z][^ #]*' requirements.txt | grep -v '^torch') huggingface_hub`. For images, install the PyTorch build for your
driver, as the file says.

Then download a model (the command is at the end of its page), build its engine and start the server:

<a id="start"></a>
```bash
./build.sh glimmer
server/run.sh --port 8080 --model models/Muse-Glimmer-1.5-30B-INT4
```

When the log shows `[server] ready`, open `http://127.0.0.1:8080` in a browser: the page shows the addresses for your applications and a first request to try. `--model` takes any path. Without `--port` it is 8080. The older form with the port in front,
`server/run.sh 8080 --model ...`, still works. The options are the same as in the setup: [Common options](advanced.md#common-options); `python3 server/app.py --help` lists all of them.

## CMake

`build.sh` runs CMake for the first four models of the table and a script of its own, `src/models/<model>/build.sh`, for each of the
others. To call CMake yourself:

```bash
cmake -B build -G Ninja
cmake --build build --target qengine                        # Qwen3.8-27B        -> build/libqengine.so
cmake --build build --target flash_run qflash               # Qwen3.8-Flash-Next -> build/libqflash.so, build/flash_run
cmake --build build --target flash_run_q35 qflash_q35       # Qwen4-35B-A3B      -> build/libqflash_q35.so, build/flash_run_q35
cmake --build build --target qglm                           # GLM-5.3-Flash (Linux) -> build/libqglm.so
```

Without a target it builds these four, a weight-conversion helper (`qe_w8q`) and the unit tests. `flash_run` and `flash_run_q35` are
command-line tools for development.

The cards are set with `-DCMAKE_CUDA_ARCHITECTURES="86;120"`; the cmake output names them. `CMakeLists.txt` uses `/usr/bin/g++-15` when it is
there; name another with `-DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14`. On Linux, nvcc runs through
`cmake/nvcc_repro.sh` (no address randomization, fixed temp file names), so two builds of the same source in the same directory give the
same GPU code for nearly every kernel; `-DQE_REPRO_CUDA=OFF` turns this off, and a compiler launcher you pass (e.g.
`-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`) replaces it.

Source layout and tests: [Repository layout and tests](advanced.md#repository-layout-and-tests). To change code, start
with [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).
