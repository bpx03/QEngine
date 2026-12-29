# QEngine: notes for coding agents and contributors

QEngine runs a few open-weight LLMs fast on consumer NVIDIA GPUs (built and tuned on 3x RTX 3090, sm_86). Each model
has its own CUDA / C++ engine, built as a shared library. A Python server with an OpenAI- and Anthropic-compatible API
loads it through a C API. This file is the index for code work; read the AGENTS.md of the engine you touch next.

## Repository map

| Path | Holds |
|---|---|
| `src/models/<m>/` | one engine per model: `AGENTS.md` (read it first), `SWITCHES.md` (every env switch, generated) |
| `src/common/` | code shared by the engines (`README.md`: one line per file); `kernels/` = shared GPU kernels |
| `server/` | HTTP server (`AGENTS.md`: request path and layout); `qe_capi.h` = the C API every engine implements |
| `tests/` | C++ unit tests (`*_unit.cpp`, run by ctest), Python tests (`test_*.py`), `mock_engine.c` |
| `tools/` | checkpoint converter (`qengine_convert.py`, `qformats/`), KL and reference tools |
| `docs/` | user docs; `docs/howto/INDEX.md` = task guides for code changes |
| `packaging/windows/`, `src/compat/win/` | Windows installer; POSIX shims (27B, Flash-Next and Qwen4 build on Windows) |

## Engines

| Model | Dir | Build | Output | Needs to run |
|---|---|---|---|---|
| Qwen3.8-27B | `src/models/q27` | `--target qengine` | `build/libqengine.so` | 1-3 x 24 GB (2 x 16 GB works) |
| Qwen3.8-Flash-Next | `src/models/qfn` | `--target flash_run qflash` | `build/libqflash.so`, `build/flash_run` | 2 or more cards |
| Qwen4-35B-A3B | `src/models/qwen4` (dims only; code = `qfn`) | `--target flash_run_q35 qflash_q35` | `build/libqflash_q35.so`, `build/flash_run_q35` | 1 x 24 GB, or 8-16 GB in small-VRAM mode |
| Inkling-2-Mini | `src/models/inkling` | `OUT=build_srv bash src/models/inkling/build.sh` | `build_srv/libqinkling.so`, `build_srv/ink_run` | 1 x 24 GB, sm_86 only |
| gpt-oss-120B | `src/models/gptoss` | `bash src/models/gptoss/build.sh` | `build_gptoss/libqgptoss.so`, `build_gptoss/gptoss_run` | 3 x 24 GB, sm_86 (sm_89 untested) |
| DeepSeek-V4.1-Flash | `src/models/dsv4` | `bash src/models/dsv4/build.sh` | `build_dsv4/libqdsv4.so`, `build_dsv4/dsv4_run` | 3 x 24 GB (2 or 4: opt-in) + about 170 GB host RAM, sm_86 / sm_89 |
| GLM-5.3-Flash | `src/models/glm` | `--target qglm` (Linux) | `build/libqglm.so` | 3 x 24 GB + about 192 GB host RAM |
| Mistral 5 Nano | `src/models/mistral5` | `bash src/models/mistral5/build.sh` (one build for 1 to 4 cards) | `build_mistral5/libqmistral5.so`, `build_mistral5/m5_run` | 3 x 24 GB; 1 (Linux, 64 GB host RAM), 2, or 4 x 16 GB |
| Muse Glimmer 1.5 | `src/models/glimmer` | `bash src/models/glimmer/build.sh` | `build_glimmer/libqglimmer.so`, `build_glimmer/glimmer_run` | 1 x 24 GB, or 2-3 x 16 GB |

For a person: `./build.sh glimmer` (one entry for every engine, names: `./build.sh`); it runs the commands of this table.
`--target X` means `cmake --build build --target X` after one `cmake -B build -G Ninja`. The scripts print their progress
through `src/common/build_steps.sh`. Requirements (CUDA Toolkit
13.1, CMake 3.24, a host compiler nvcc accepts): docs/build.md. Build only the targets you touch. The
server finds the libraries at the output paths above.

A change in `src/common/kernels/` reaches the 27B, Flash-Next, Qwen4 and GLM engines; a change in `src/models/qfn/`
reaches Flash-Next and Qwen4.

## Code layout rules

- Files with the same job have the same name in every engine: `config`, `state`, `engine`, `load`, `step`, `prefill`,
  `attention`, `moe`, `router`, `hc`, `head`, `sample`, `drafter`, `tier`, `kv`, `memory`, `exchange`, `format`,
  `steer`, `capi`, `main`. A piece adds a suffix: `<role>_<sub>.<ext>`.
- Device code is in `kernels/<role>[_<sub>].cuh`. A part only one model has goes to `arch/` and is named in its AGENTS.md.
- Big translation units are umbrellas: `engine.cu` / `engine.cpp` include their `.cuh` / `.inc` pieces in a fixed
  order. Pieces are not standalone headers. New code goes into the piece of its role.
- An engine never includes another engine's files; shared code goes to `src/common/`.
- A user-facing env switch gets a row in `docs/advanced.md`. `SWITCHES.md` is generated: leave it to the maintainer.
- Windows must keep building: no GCC-only constructs in host code of the 27B, Flash-Next, Qwen4 and `src/common/`.
- `[short-name]` tags in comments are the maintainer's work ids; you don't need them.

## Checks before a PR

1. CPU lane, for every change: `docker build --target test .` (no GPU, no model).
2. Server changes: also the mock-engine tests (`server/AGENTS.md`).
3. Engine changes: build the engine, then the same prompt before and after on your cards: equal tokens with your flag
   off, and tok/s from the same session. Each engine's AGENTS.md has the command.

The full recipe, what to do without the right cards, and the PR template: [CONTRIBUTING.md](CONTRIBUTING.md).

## PR rules in short

- A fix comes with a test that fails before it and passes after it.
- New behaviour or a faster path sits behind an opt-in env flag, default off. Flag off: same output, same speed.
- One topic per PR, the smallest change that does the job. No file moves or renames.
- Read the callers of what you touch: flag-off paths, error paths, one and several cards, Windows.
- Docs in the same PR: the settings row for a new flag, the engine's AGENTS.md when files or roles change.
