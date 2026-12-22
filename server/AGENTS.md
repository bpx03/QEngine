# server: OpenAI / Anthropic HTTP server (all models)

Pure Python. It loads one engine library through a C API (ctypes) and does the rest: API, prompt rendering, parsing,
scheduling, structured output, monitoring.

## How a request runs

1. `core/routes_openai.py` / `core/routes_anthropic.py` take the HTTP request; `core/request.py` checks its fields.
2. `core/generator.py` `Generator` renders the prompt (chat format of the model) and queues a `core/job.py` `Job`.
3. One scheduler thread admits jobs (`core/scheduler.py` `Admission`), prefills in chunks and runs batched decode steps
   through `engine.py`, the only thread that calls the engine.
4. `engine.py` binds `qe_capi.h`: tier 0 is required of every engine, the other tiers are optional and checked when the
   library loads. Each engine implements it in `src/models/<m>/capi.cpp`.
5. `core/stream.py` sends the text as SSE or collects the full reply; the chat format parses reasoning and tool calls.

Per-model facts (family detection, library path, sampling and server defaults, which flags and env switches apply):
`model_profile.py`.

## Layout

| File(s) | Holds |
|---|---|
| `run.sh`, `app.py` | entry: `run.sh` picks the cards and starts `app.py`, which runs `core/app.py` `main()`. `import app` still sees every old name (table `_OWNERS`) |
| `core/app.py`, `core/args.py` | app factory, health, models, steering, start log, `main()`; command line, per-model argument defaults, replica layout |
| `core/routes_*.py`, `core/request.py`, `core/stream.py` | endpoints; field checks, efforts, template kwargs, tool choice, content parts; SSE bridge, cancel, retry of empty replies |
| `core/generator.py`, `core/job.py`, `core/scheduler.py`, `core/turns.py` | queue, scheduler thread, prompt render, hang monitor; one request; admission; prefix reuse: turn keys, the same reply sent back |
| `core/detok.py`, `core/stats.py`, `core/runtime.py`, `core/replica.py` | detokenizer; statistics; root path, version, profiling, diagnostics log; replica front |
| `formats/` | chat formats: `base.py` (the `ChatFormat` interface), `__init__.py` (registry), `qwen.py` (27B, Flash-Next, Qwen4), `glm.py`, `dsml.py` (DeepSeek), `harmony.py` (gpt-oss), `inkling.py`, `template.py`, `tools.py` |
| `features/` | `think_budget`, `loop_guard`, `tool_choice`, `grammar`, `logit_bias`, `vision`, `vision_mistral` (Mistral 5 images), `steering` |
| `engine.py`, `qe_capi.h`, `engine_stats.py` | ctypes wrapper; the C API contract; per-request statistics line |
| `model_profile.py`, `qe_env.py` | per-model defaults and knob table; env helpers |
| `dsv4_*.py` | DeepSeek GGUF detection, chat, engine wrapper (`dsv4_app.py`: the older stand-alone server, `QE_DSV4_LEGACY=1`) |
| `m5flash_engine.py` | Mistral 5 Flash (`src/models/mistral5_flash`, `libqm5flash.so`) single-sequence virtual-slot adapter for `core/app.py` |
| `agents.py`, `content_markers.py`, `logtee.py` | agent-thread detection; template markers in message content stay text; rotated log file |
| `assets.py`, `dflash_fetch.py`, `lsa_map.py` | 27B downloads: MTP head and draft ranking; DFlash2 drafter; LSA index map |
| `metrics.py`, `qetop.py`, `dashboard.html`, `templates/` | monitoring port, terminal monitor, web dashboard; chat template |
| `{think_budget,loop_guard,tool_choice,grammar,vision,steering,harmony,inkling,replica}.py` | old names: aliases of the modules in `features/`, `formats/`, `core/` |

New chat format: subclass `ChatFormat`, add it to `_REGISTRY` in `formats/__init__.py`, map the family in `of_profile()`,
set `tool_format=` in the family's `model_profile.py` entry. To keep the tokens of replies that come back from the client (below):
`seg_cut` in the profile and `reply_content` in the format.

## Build

None. The engine library must be built first (`AGENTS.md` at the root, engine table).

## Flags

Common names: `QE_MAX_SEQS`, `QE_KV_ARCHIVE_GB`, `QE_KV_BITS`, `QE_COMM` work on every model that has the function. The
table `COMMON` in `model_profile.py` gives each model's own name; `parse_args` sets it before the engine loads, the own name
wins when it is set. A value from a common name is a wish: `common_fit` lowers it, or leaves the own name unset (the engine's
automatic choice), where it could keep the model from starting; one warning line. `QE_MAX_SEQS` below the engine's own slot
count is kept by the scheduler (`common_seats`, `scheduler.seats_of`, `Admission.cap`). A new engine gets its entries in
`COMMON` and `SEATS_MAX`, its own names stay.

Command line: `python3 server/app.py --help`. User settings: `docs/advanced.md`, `docs/api.md`. Env switches read in
`core/`: `QE_LOGIT_BIAS_FILE` (default `logit_bias` map of every request), `QE_STOP_ROLLBACK`, `QE_SSE_KEEPALIVE`, `QE_NO_ROOM_S`, `QE_GEN_TURNS_TOKENS`, `QE_TURN_KEY_CANON`,
`QE_EMPTY_RETRY`, `QE_DIAG_LOG`, `QE_DSV4_LEGACY`, `DSV4_NC` (the engine's card count, 3 or 4: which `--devices` to warn about); profiling `QE_STEP_PROF`, `QE_REQ_PROF`, `QE_LOOP_PROF`. `M5_KV`, `M5_KV_RAM_TOKENS` (the engine's): read for the warning of a pool below the asked size. A model profile may set `prefill_share_min`, `long_share`, `preempt_max`; the flags win. In `features/vision_mistral.py`: `QE_VISION_WAIT_S` (default 600: how long an image request waits for free
pool pages for the Mistral 5 encoder, then HTTP 503).

## Checks before a PR

- No model needed: `tests/test_toolcall_parse.py`, `tests/test_parser_chunks.py`, `tests/test_sched.py`,
  `tests/test_turn_key.py`, `tests/test_reply_ids.py`, `tests/test_loop_guard.py`, `tests/test_content_markers.py`.
- Mock engine, no GPU (`QE_MOCK_MODEL=<dir>`: the tokenizer, template and config of a Flash-Next or 27B checkpoint):
  `tests/test_server_mock.py`, `tests/test_think_budget.py`, `tests/test_tool_choice.py`, `tests/test_logit_bias.py`,
  `tests/test_toolcall_truncated.py`.
- Then one real start and one request with a model your cards can run.

## Pitfalls

- A reply sent back by the client must keep the tokens the model wrote, else the cache ends in front of it (the model splits words
  its own way, clients reorder arguments, add defaults). Families with `seg_cut` (Mistral 5): `Generator.own_ids`, by place and
  content (reasoning, text, parsed arguments without schema defaults), all or nothing. Qwen: by text (`turns.turn_key`). Others: no
  look-up. Other content is read as sent. Never a reply with a control token outside `REPLY_TAGS` or cut inside a block (`cut_open`).
- Reasoning sent back empty on `/v1/messages`: `ReasoningMemory` gives each reply its own or none (see its docstring).
- Cache lines in `QE_DIAG_LOG`: `REPLY_CHANGED` / `REPLY_REORDERED` (came back in another form), `REPLY_REPREFILLED` (same, rows gone),
  `HEAD_CHANGED` (other tools / system prompt), `HISTORY_CHANGED` (a message differs), `CACHE_PARTIAL` (ended before the last request's end).
- Prompt side picks the format by profile (`of_profile`), reply side by `TOOL_FORMAT`; tests set `TOOL_FORMAT` alone.
- Run-time values (`formats.TOOL_FORMAT`, `formats.PARSER`, `job_mod.STOP_ROLLBACK`, `runtime.SSE_KEEPALIVE_S`,
  generator `NO_ROOM_S` / `GEN_TURNS_TOKENS`, turns `TURN_KEY_CANON`) are read through their module, never
  `from x import NAME`.
- `formats/__init__` and `features/__init__` import nothing optional (glm / harmony / inkling load lazily; `vision`
  loads torch).
- `logit_bias`: `Engine.bias_mode` says what the library can do (`full`, `ban` = the 27B's -100 entries, none). On `ban` the
  banned ids of a constrained slot go into its mask rows before each step (`engine.py` `_bb_masks`).
- Windows: the embedded Python puts `Lib\site-packages` before `..\server`; a pip package named `core`, `formats` or
  `features` would shadow ours.
- A reply the model did not end itself (`Job.reply_cut`, stats `cut`) never returns an unfinished tool call:
  `tool_calls_or_text` takes it off (`ChatFormat.split_cut`) before the lenient parsers run, `reply_finish` gives the
  client's reason. A new format sets `CALL_TAGS` / `VALUE_TAGS` / `CALL_ENDS` (`formats/base.py`) or its own `split_cut`.
- The 27B / Flash-Next / Qwen4 engines write `<|endoftext|>` themselves when the KV has no room, always alone in a step;
  the models can write it too. `Job.end_source` tells them apart; undecided: finish stop, but an open call counts as cut.
