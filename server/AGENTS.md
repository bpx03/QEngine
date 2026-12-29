# server: OpenAI / Anthropic HTTP server (all models)

Pure Python; one engine library through a C API (ctypes).

## How a request runs

1. `core/routes_openai.py` / `core/routes_anthropic.py` take the HTTP request; `core/request.py` checks its fields.
2. `core/generator.py` `Generator` renders the prompt (chat format of the model) and queues a `core/job.py` `Job`.
3. One scheduler thread admits jobs (`core/scheduler.py` `Admission`), prefills in chunks and runs batched decode steps
   through `engine.py`, the only thread that calls the engine.
4. `engine.py` binds `qe_capi.h`: tier 0 is required of every engine, the other tiers are optional and checked when the
   library loads. Each engine implements it in `src/models/<m>/capi.cpp`.
5. `core/stream.py` sends the text as SSE or collects the full reply; the chat format parses reasoning and tool calls.

Per-model facts (family, library, defaults, which switches apply): `model_profile.py`.

## Layout

| File(s) | Holds |
|---|---|
| `run.sh`, `app.py` | entry: `run.sh` picks the cards, `app.py` runs `core/app.py` `main()`. `import app` still sees every old name (`_OWNERS`) |
| `core/app.py`, `core/args.py` | app factory, health, models, start log, `main()`; command line, per-model defaults, replica layout |
| `core/routes_*.py`, `core/request.py`, `core/stream.py` | endpoints; field checks, efforts, template kwargs, tool choice; SSE bridge, cancel, retry of empty replies |
| `core/generator.py`, `core/job.py`, `core/scheduler.py`, `core/turns.py` | queue, scheduler thread, prompt render, hang monitor; one request; admission; prefix reuse |
| `core/history.py`, `formats/settled.py`, `core/read_ahead.py` | kept between turns: known messages, the text in front of the last reply; system parts, for a new start (Mistral 5) |
| `core/detok.py`, `core/stats.py`, `core/runtime.py`, `core/replica.py` | detokenizer; statistics; version, profiling, diagnostics log; replica front |
| `formats/` | chat formats: `base.py` (the interface), `__init__.py` (registry), `qwen.py` (27B, Flash-Next, Qwen4), `glm.py`, `dsml.py` (DeepSeek), `harmony.py` (gpt-oss), `inkling.py`, `mistral.py`, `glimmer.py` with `glimmer_masks.py`, `template.py`, `tools.py`, `dates.py` |
| `features/` | `think_budget`, `loop_guard`, `tool_choice`, `grammar`, `logit_bias`, `vision_input`, `vision`, `vision_{mistral*,deepseek}`, `vision_glimmer` (tower in the engine), `video`, `image_*`, `steering` |
| `engine.py`, `qe_capi.h`, `engine_stats.py` | ctypes wrapper; the C API contract; statistics line |
| `model_profile.py`, `qe_env.py` | per-model defaults and knob table; env helpers |
| `dsv4_*.py` | DeepSeek GGUF detection, chat, engine wrapper (`dsv4_app.py`: older, `QE_DSV4_LEGACY=1`) |
| `agents.py`, `content_markers.py`, `logtee.py` | agent threads; template markers in messages stay text; log, how it ended |
| `assets.py`, `dflash_fetch.py`, `lsa_map.py` | 27B downloads: MTP head and draft ranking; DFlash2 drafter; LSA index map |
| `metrics.py`, `qetop.py`, `dashboard.html`, `templates/` | monitoring port, terminal, web; chat template |
| `{think_budget,loop_guard,tool_choice,grammar,vision,steering,harmony,inkling,replica}.py` | old names of modules in the directories |

New chat format: subclass `ChatFormat`, add it to `_REGISTRY` in `formats/__init__.py`, map the family in `of_profile()`,
set `tool_format=` in the family's `model_profile.py` entry. To keep the tokens of replies that come back from the client (below):
`seg_cut` in the profile and `reply_content` in the format.

## Build

None; first the engine library (root `AGENTS.md`).

## Flags

Common names: `QE_MAX_SEQS`, `QE_KV_ARCHIVE_GB`, `QE_KV_BITS`, `QE_COMM` work on every model that has the function. The
table `COMMON` in `model_profile.py` gives each model's own name; `parse_args` sets it before the engine loads, the own name
wins when it is set. A value from a common name is a wish: `common_fit` lowers or drops it where it could keep the model from
starting (one warning line). `QE_MAX_SEQS` below the engine's own slot count is kept by the scheduler (`common_seats`). A new engine gets its entries in `COMMON` and `SEATS_MAX`.

Command line: `python3 server/app.py --help`. User settings: `docs/advanced.md`, `docs/api.md`. Env switches:
`QE_LOGIT_BIAS_FILE` (default `logit_bias`), `QE_STOP_ROLLBACK`, `QE_SSE_KEEPALIVE`, `QE_NO_ROOM_S`, `QE_GEN_TURNS_TOKENS`, `QE_TURN_KEY_CANON`,
`QE_PROMPT_KEEP`, `QE_PROMPT_THREAD`, `QE_GC_FREEZE` (0: off), `QE_READ_AHEAD` (benchmarks: 0), `QE_SIDE_EFFORT` (Mistral 5, web pages; 0: off), `QE_EMPTY_RETRY`, `QE_DIAG_LOG`, `QE_DSV4_LEGACY`, `DSV4_NC` (2 to 4), `DSV4_VISION_DIR`, `DSV4_IMAGES` (set here), `QE_TOOL_GUIDE=0`, `QE_GL_DATE_MEMO=0`, `QE_GL_IMAGE_SKIP=0` (Glimmer), `GPTOSS_BG_REARM=0` / `INK_BG_REARM=0` / `GLIMMER_BG_REARM=0` (no host copy); profiling `QE_STEP_PROF`, `QE_REQ_PROF`, `QE_LOOP_PROF`. `M5_KV`, `M5_KV_RAM_TOKENS`, `QE_RESERVE_GB` (the engine's): pool warning, kept image weights. A model profile may set `prefill_share_min`, `long_share`, `preempt_max`, `cutin_images`; flags win. Mistral 5: `QE_VISION_WAIT_S`, `QE_VISION_CARDS`, `QE_VISION_DTYPE`, `QE_VISION_KEEP_S`.

## Checks before a PR

- No model (`tests/`): `test_toolcall_parse.py`, `test_parser_chunks.py`, `test_sched.py`,
  `test_turn_key.py`, `test_reply_ids.py`, `test_prompt_keep.py`, `test_read_ahead.py`, `test_side_effort.py`, `test_loop_guard.py`, `test_content_markers.py`, `test_bad_body.py`, `test_image_threads.py`, `test_logtee.py`.
- Mock engine (`QE_MOCK_MODEL`: tokenizer, template, config of a Flash-Next or 27B checkpoint):
  `test_server_mock.py`, `test_think_budget.py`, `test_tool_choice.py`, `test_logit_bias.py`,
  `test_toolcall_truncated.py`.
- Then a start and a request.

## Pitfalls

- A reply sent back by the client must keep the tokens the model wrote, else the cache ends in front of it (the model splits words
  its own way, clients reorder arguments, add defaults). Families with `seg_cut` (Mistral 5, Glimmer): `Generator.own_ids`, by place
  and content (reasoning, text, arguments without schema defaults), all or nothing. Qwen: by text (`turns.turn_key`). Others: no
  look-up. Other content is read as sent. Never a reply with a control token outside `REPLY_TAGS` or cut inside a block (`cut_open`).
- Reasoning sent back empty on `/v1/messages`: `ReasoningMemory` gives each reply its own or none (see its docstring).
- Cache lines in `QE_DIAG_LOG`: `REPLY_CHANGED` / `REPLY_REORDERED` (came back in another form), `REPLY_REPREFILLED` (same, rows gone),
  `HEAD_CHANGED` (other tools / system prompt), `HISTORY_CHANGED` (a message differs), `CACHE_PARTIAL` (ended before the last request's end).
- Prompt side picks the format by profile (`of_profile`), reply side by `TOOL_FORMAT`; tests set `TOOL_FORMAT` alone.
- Run-time values (`formats.TOOL_FORMAT`, `formats.PARSER`, `job_mod.STOP_ROLLBACK`, `runtime.SSE_KEEPALIVE_S`,
  generator `NO_ROOM_S` / `GEN_TURNS_TOKENS`, turns `TURN_KEY_CANON`) are read through their module, never
  `from x import NAME`.
- `formats/__init__` and `features/__init__` import nothing optional (`vision` loads torch).
- `logit_bias`: `Engine.bias_mode` says what the library can do (`full`, `ban` = the 27B's -100 entries, none). On `ban` the
  banned ids of a constrained slot go into its mask rows before each step (`engine.py` `_bb_masks`).
- Requests with images wait in asyncio's threads; long texts go to `Generator.long_texts`.
- Windows: `Lib\site-packages` comes before `..\server`: a pip package named `core`, `formats` or `features` shadows ours.
- A reply the model did not end itself (`Job.reply_cut`, stats `cut`) never returns an unfinished tool call:
  `tool_calls_or_text` takes it off (`ChatFormat.split_cut`) before the lenient parsers run, `reply_finish` gives the
  client's reason. A new format sets `TURN_END`, `CALL_TAGS` / `VALUE_TAGS` / `CALL_ENDS` or its own `split_cut`.
- The 27B / Flash-Next / Qwen4 engines write `<|endoftext|>` themselves when the KV has no room, always alone in a step;
  the models can write it too. `Job.end_source` tells them apart; undecided: finish stop, but an open call counts as cut.
