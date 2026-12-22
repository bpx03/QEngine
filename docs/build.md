# Build from source

Back to the [README](../README.md). Linux; on Windows use the [installer](windows.md).

The C++/CUDA engines are built as shared libraries. The Python server loads them and handles the API, tool calls,
structured output, scheduling and caching.

## Requirements

- CUDA Toolkit **13.1**
- CMake 3.24 or newer, and Ninja (or Make)
- Python 3.12
- a host compiler nvcc 13.1 accepts. It rejects GCC 16. `CMakeLists.txt` uses `/usr/bin/g++-15` when present;
  otherwise pass e.g. `-DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14`

## Build

```bash
cmake -B build -G Ninja
cmake --build build --target qengine                        # Qwen3.8-27B        -> build/libqengine.so
cmake --build build --target flash_run qflash               # Qwen3.8-Flash-Next -> build/libqflash.so, build/flash_run
cmake --build build --target flash_run_q35 qflash_q35       # Qwen4-35B-A3B      -> build/libqflash_q35.so, build/flash_run_q35
cmake --build build --target qglm                           # GLM-5.3-Flash (Linux) -> build/libqglm.so
python3 -m pip install -r requirements.txt   # torch: install the CUDA build matching your driver (see the file)
```

Build only the models you run. `cmake --build build` without a target builds these four, a weight-conversion helper
(`qe_w8q`) and the unit tests. The other five engines have their own script (`dsv4`, `gptoss` and `inkling` build RTX 3090 code `sm_86` only; `hy4` and `mistral5` build multi-arch SASS + PTX):

```bash
bash src/models/dsv4/build.sh                     # DeepSeek-V4.1-Flash -> build_dsv4/
bash src/models/hy4/build.sh                      # Tencent Hy4-flash   -> build_hy4/
bash src/models/gptoss/build.sh                   # gpt-oss-120B        -> build_gptoss/
OUT=build_srv bash src/models/inkling/build.sh    # Inkling-2-Mini      -> build_srv/
bash src/models/mistral5/build.sh                 # Mistral 5 Nano      -> build_mistral5/
```

A CMake build contains code for the GPUs of the machine it is configured on (their compute capabilities from
`nvidia-smi`; the cmake output names them), always plus RTX 3090 code (sm_86). To build for other cards, name
them: `cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;120"` (or `"86;89;120"`, or just `120`). The Mistral 5 Nano
and Hy4-flash scripts follow the same rule (`ARCHS="86;120" bash src/models/mistral5/build.sh`;
`CUDA_ARCH="80;86;89;90" CU=/usr/local/cuda CPU_TUNE=generic bash src/models/hy4/build.sh`).
On Linux, nvcc runs through `cmake/nvcc_repro.sh` (no address randomization, fixed temp file names), so two builds
of the same source in the same directory give the same GPU code for nearly every kernel; `-DQE_REPRO_CUDA=OFF`
turns this off, and a compiler launcher you pass (e.g. `-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`) replaces it.

## Start

```bash
server/run.sh 8080 --model models/Qwen3.8-Flash-Next-QE-INT4   # Flash-Next on every GPU present, API on 127.0.0.1:8080
server/run.sh 8080                                             # Qwen3.8-27B (the default model directory)
python3 server/app.py --help                                   # all command-line options
```

Put settings in front of the command: `QE_DEVICES=0,2 server/run.sh 8080 --model <dir>`. The main ones are in the
[README](../README.md#main-settings), all of them in [Advanced settings](advanced.md).

Source layout and tests: [Repository layout and tests](advanced.md#repository-layout-and-tests). To change code, start
with [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).
