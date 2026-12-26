# Contributing to QEngine

Start with [AGENTS.md](AGENTS.md): repository map, engines, build targets, code layout. It is written for people and for
coding agents.

## How a change reaches the repository

The public repository is generated from my development tree: one commit per release. That makes merging a PR with the
merge button difficult. I review it here, then either merge it, re-apply it in the development tree, build the idea in my
own way, or ask you to rebase onto the next release.

## Before you start

- For anything bigger than a fix, open an issue first and say what you want to change and why.
- Check [docs/advanced.md](docs/advanced.md): a switch for it may exist.
- In every report name the model and checkpoint, the cards, driver and CUDA version, and the build hash (start-up log).

## What each kind of change needs

| Change | Needs | Show in the PR |
|---|---|---|
| Fix | a test that fails before the fix and passes after it (a unit test where possible) | the test name, its output before and after |
| Speed | an opt-in env flag, default off; flag off = same output and same speed | before / after table from one session, units, cards |
| New behaviour | an opt-in flag, option or endpoint, default off; a test of the new logic; its docs row | the tests, one real server start and request |
| Converter or weights | unchanged output for existing formats | a quality number against the reference: the `report` command for Qwen4 ([docs/convert.md](docs/convert.md)), `tools/flash_kl_ref.py` for Flash-Next; for another model ask in the issue first |
| Docs | checked against the code | nothing more |
| File moves, renames, reformatting | please don't: they need byte-level proofs that only I can run | |

A flag becomes the default only after the release tests on the 3x RTX 3090 reference machine. That is my step, not yours.

## Before you open a PR

### 1. CPU tests (every PR; no GPU, no model)

```bash
docker build --target test .
```

It runs `ctest` and the model-free Python tests and fails if one fails. It starts from the image's build stage, so the
first run compiles every engine; `--build-arg CUDA_ARCHS=86` compiles RTX 3090 code only. Without Docker (CUDA
Toolkit 13.1 installed, a GPU is not needed; the build requirements are in [docs/build.md](docs/build.md)):

```bash
python3 -m pip install -r requirements-dev.txt
cmake -B build -G Ninja
T=$(ctest --test-dir build -N | sed -n 's/^ *Test *#[0-9]*: //p' | grep -vxE 'vmm_range_unit|d8_unit')
cmake --build build --target $T
ctest --test-dir build -E '^(vmm_range_unit|d8_unit)$' --output-on-failure
(set -e; for t in test_toolcall_parse test_parser_chunks test_sched test_turn_key test_loop_guard test_qformats; do python3 tests/$t.py; done)
```

The two excluded units need a card; `d8_unit` also builds the whole 27B engine. The full model-free Python list is in the
`test` stage of the `Dockerfile`.

### 2. Mock engine (server changes; no GPU)

The server runs on a scripted stand-in for the engine (`tests/mock_engine.c`). It needs only the small files of a
Flash-Next or 27B checkpoint (tokenizer, chat template, configs), not the weights:

```bash
export QE_MOCK_MODEL=/path/to/Qwen3.8-Flash-Next-QE-INT4
python3 tests/test_server_mock.py && python3 tests/test_think_budget.py && python3 tests/test_tool_choice.py
```

### 3. Same output, before and after (engine changes)

Build the release you started from and your branch in two directories. Use the same machine, cards, checkpoint and
prompt, and nothing else on the cards. Run both in one session.

With a runner (Qwen4 on one card here; each engine's AGENTS.md has its command):

```bash
python3 -c 'import sys; from tokenizers import Tokenizer; print(*Tokenizer.from_file(sys.argv[1]).encode(open(sys.argv[2]).read()).ids, sep=",")' <model>/tokenizer.json prompt.txt > ids.txt
FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0 build/flash_run_q35 --model <model> --dev 0 --ids @ids.txt --gen 600 --k 2 --ctx 32768 > run.txt
grep '^generated' run.txt | md5sum
```

`dsv4_run` and `gptoss_run` read ids separated by spaces (`sep=" "`) and take the file name without `@`. `gptoss_run`
prints the tokens in its `gen` line, `dsv4_run` writes them to the `--out` file.

With the server (27B, GLM, Inkling, or any engine): start it fresh for each build, then send the same request.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "<served name>", "messages": [{"role": "user", "content": "Write a C++ LRU cache."}], "temperature": 0, "max_tokens": 600}'
```

With your flag off, the tokens (runner) or the text (server) must be equal. If two runs of the **unchanged** build already
differ, the setup is not deterministic: see [Is greedy output reproducible?](docs/advanced.md#is-greedy-output-reproducible).
With your flag on, they should be equal too; if not, say why and what you measured about quality.

### 4. Same-session speed (engine changes)

Measure both builds in the same session, alternating, at least 3 runs each: one conversation, four at once, and one long
prompt. Runners print prefill time and decode tok/s; every server reply carries `timings`
([docs/api.md](docs/api.md#per-request-timings)). Report it like this:

| Point | Cards | Before | After, flag off | After, flag on | Runs |
|---|---|---:|---:|---:|---|
| 1 conversation, decode (tok/s) | | | | | 3 of 3 |
| 4 conversations, total decode (tok/s) | | | | | 3 of 3 |
| prefill, 10K-token prompt (s) | | | | | 3 of 3 |

### 5. If your cards can't run the engine

| You have | You can check on the GPU |
|---|---|
| 1 card, 8-16 GB | Qwen4-35B-A3B in small-VRAM mode |
| 1 card, 24 GB | Qwen4-35B-A3B; Qwen3.8-27B; Muse Glimmer 1.5; Inkling-2-Mini (RTX 3090 class); with 64 GB of RAM on Linux also Mistral 5 Nano |
| 2 cards | the above and Qwen3.8-Flash-Next; with enough host RAM also DeepSeek-V4.1-Flash (`DSV4_NC=2`) |
| 3 x 24 GB | the above and gpt-oss-120B (RTX 3090 class); with enough host RAM also DeepSeek-V4.1-Flash and GLM-5.3-Flash |

Otherwise build the engine, run the CPU tests, and write in the PR what you could not run. I run the missing GPU checks.

## Code rules

- The layout rules in [AGENTS.md](AGENTS.md#code-layout-rules).
- Keep Windows building (27B, Flash-Next, Qwen4).
- No new dependency without asking first.
- Write your own code: an idea from another engine is fine, its code is not.
- Don't break what works: check the callers, the flag-off path, the error paths, one and several cards.

## Review

I read the code, build it and run a short GPU check. Please fix every finding in the PR, small ones too, and show the new
result.

## PR description

```
What and why:
Type: fix | speed | feature | converter | docs
Model: <which engines it touches>
Flag: <NAME, default off> | none
Tests: <names; for a fix: output before, output after>
Output: <flag off equal to the base: yes / no; tokens compared>
Speed: <the table above> | not affected, because ...
Hardware: <cards, driver, CUDA> | CPU only
Docs: <files>
```
