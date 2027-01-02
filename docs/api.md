# API and serving behaviour

Back to the [README](../README.md). What each model supports: [Feature matrix](features.md).

## A first request

The server answers at `http://127.0.0.1:8080` when you did not choose another port. Any text works as the API key, and the name of the model may be anything:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "any", "messages": [{"role": "user", "content": "Write a haiku about graphics cards."}]}'
```

## API

- **OpenAI**: `POST /v1/chat/completions` (streaming or not), `GET /v1/models`.
- **Anthropic**: `POST /v1/messages`, `POST /v1/messages/count_tokens`.
- `GET /health`, `GET /props` (llama.cpp style), `GET /v1/steering`.

With `--vision 1`, `/health` also reports the image encoder: `{"status": "ok", "vision": "ok"}`, or
`{"status": "degraded", "vision": "broken", "error": ...}` (still HTTP 200, because text is still served) when the encoder
failed on the GPU and did not recover. Image requests then get HTTP 503 (`server_error`) instead of 400. The live
statistics (`/api/stats` on the metrics port) carry a `vision` block: encodes, CUDA errors, recoveries, refused image
requests and the current state. With separate copies (`--split copies`), the router sends image requests only to replicas whose encoder works
(when none does, it routes them as usual). Its `/health` then says `degraded` with `vision_down` (the replica numbers), and
`/replicas` lists `vision_ok`.

`/v1/models` and `/props` report what a client needs to size its requests: `max_model_len` (prompt + reply tokens of
one conversation), `max_num_seqs` (conversations served at once), `max_prompt_tokens`, `max_output_tokens` (`null`:
no cap beyond the context), `kv_pool_tokens` and `kv_cache` (`vram` / `ram`); `/v1/models` adds `input_modalities`,
`/props` adds `modalities.vision`, `total_slots`, `default_generation_settings.n_ctx`, and `chat_template_caps.reasoning_effort_levels` (the thinking-effort levels that render distinctly; the list is empty where the template has none, as on most models). With dynamic slots (Qwen4-35B-A3B,
Flash-Next, since 2.1) `max_num_seqs` and `total_slots` are the max, and `/props` also reports `slots_active` (slots
whose memory is claimed now: holding a conversation or ready for one, not the conversations generating) and
`slots_peak` (its highest value since the start).

**A body that is not valid JSON**, or is JSON but not an object, gets HTTP 400 (`invalid_request_error`) in the error
format of the API that was called; the message names the place of the error.

**Too-long prompts** get HTTP 400 before any streaming starts. The Anthropic path says
`prompt is too long: N tokens > M maximum` (Claude Code compacts the conversation on it). The OpenAI path uses
OpenAI's wording, `This model's maximum context length is M tokens. However, your messages resulted in N tokens ...`
with code `context_length_exceeded`, which harnesses such as verifiers / AutomationBench and LiteLLM recognise as a
context overflow.

**Tool calls**: OpenAI `tools` and Anthropic `tool_use` / `tool_result`. Tools are rendered sorted by name with
sorted JSON keys, so a client that reorders the same tools keeps the prompt cache (`--sort-tools 0`: the client's
order). The chat template is `server/templates/qwen38_syssafe.jinja` (a modified version of the model's template,
accepting several leading system messages). `--template` replaces it. A reply starts as reasoning only if the template's generation prompt opens
`<think>`: with a custom template that does not, a model reasoning without writing the tag shows that text in `content`,
followed by a literal `</think>`. Since 1.3.6 a `<tool_call>` that does not parse as a call (prose inside the tag,
broken markup), or a call that `tool_choice` filters out, reaches the client as plain text in `content`, streamed or
not, on both APIs, instead of an empty reply. Since 2.1.0 a non-string argument the model writes as a Python literal
(`True` / `False`, `None`, `[True, False]`, `{'a': 1}`) is returned as the type the parameter's schema declares (boolean,
null, array, object); JSON values parse as before, and parameters declared `string` are never converted. Since 2.2.0 a
parameter tag the model writes without its closing `>` (`<parameter=usd` followed by a newline) is read as
`<parameter=usd>` when `usd` is a parameter the tool declares (with no declared parameters: a plain identifier), and
the log shows `TOOL_PARAM_REPAIRED`; well-formed calls parse as before. When the call's closing markup is broken
after its last complete parameter (`</function` without `>`, a stray `</` before the closer, or the reply ending on `<`
or `<parameter`), the parameters before it are kept and the log shows `TOOL_CLOSE_REPAIRED`; before, such a call
arrived with no arguments. This holds only for a reply the model ended itself: in a reply cut by `max_tokens`, a stop
string or the context end such a parameter stays missing, so a cut call never runs with a shortened value this way.

On Muse Glimmer 1.5 and (since 2.7.2) Mistral 5 Nano a call whose arguments cannot be read is sent with empty arguments (`{}`) when the
tool has required ones, so the client refuses it and the model can write it again. A call of a tool without required arguments, or of a
tool that is not in the request, stays text in `content`. On Mistral 5 Nano a stray quote behind a number, `true`, `false` or `null` is
taken out first, and a non-streamed, sampled reply that is nothing but such a call is generated again before that (`--empty-retry`).

**A reply cut inside a tool call** (`max_tokens`, the end of the context or of the KV memory, the repetition guard) ends
with `finish_reason: "length"` (Anthropic `stop_reason: "max_tokens"`), for every model, streamed or not. The unfinished
call is not returned as a tool call, so a client cannot run a file write with half of the file: when it is the reply's
only call, its raw text is in `content`; after complete calls it is dropped. Calls that were complete before the cut are
returned as usual, with the same `length` / `max_tokens` reason; a call counts as complete when its tags are closed and
only further calls follow it, not other text. The log shows `TOOL_CALL_CUT`. Send the request again
with a higher `max_tokens` to get the whole call. A client stop sequence that matches inside a call's arguments also
leaves no call; the reason is then `stop` (`end_turn`), or `tool_calls` (`tool_use`) when complete calls came before it. A
model that ends its reply itself but forgets a closing tag still gets its call returned.
Until 2.4 a cut reply with complete calls ended with `tool_calls` (`tool_use`). Claude Code, opencode and loops that run whatever
is in `tool_calls` go on as before; a loop that runs tools only when the reason is `tool_calls` stops there, so let it test
for the calls instead. Known limit: when an argument itself contains a call's closing tags (a file about tool calls) and
the reply is cut right after them, the cut call cannot be told from a complete one and is returned with the shortened value,
with the reason `length`.

**`tool_choice`** on both APIs: `auto` (default), `none` (Anthropic `{"type": "none"}`: the tools stay in the prompt, the
tool-call token is masked, so the model answers in text), `required` (Anthropic `any`) and a named function (OpenAI
`{"type": "function", "function": {"name": ...}}`, Anthropic `{"type": "tool", "name": ...}`): the answer starts with
that call after any thinking. Enforced in the engine: `none` bans the tool-call token in the normal decode path, so
such a reply keeps its batching and speculative drafts and runs as fast as `auto` (with `logprobs` it is masked on the
constrained path instead). A forced call on Qwen4 and Flash-Next thinks under the same token ban (the tool-call token,
the end tokens), so its thinking also keeps batching and drafts, and the call header is then written as forced tokens
inside the batched step; only where several tool names share a start does the name take a few masked steps. With
`logprobs` (and on the 27B) the thinking and the header run on the same masks as structured output. Calls to other tools than a named one are
dropped. Client stop sequences do not cut a forced reply before its call is complete; they
apply after it. Under `none` a call the model writes out as plain text is text and arrives in `content`. An
unknown name, or a forcing choice without tools or together with `response_format`, is a 400.

**Structured output**: `response_format` with `json_object` or `json_schema`, enforced in the engine (llguidance
grammars) together with speculative decoding. Stop sequences are supported.

**Sampling**: values a request doesn't send come from the card of the model that runs; the first lines of the log name them ("sampling defaults"). For the Qwen3.8 models, thinking: temperature 1.0,
top_p 0.95, top_k 20, min_p 0, presence penalty 0. Non-thinking: temperature 0.7, top_p 0.80, top_k 20, min_p 0, presence
penalty 1.5. `--temperature`, `--top-p`, `--top-k`, `--min-p` and `--presence-penalty` set one value for both modes, and a
value in the request wins. Only a missing value takes the default; `0` is a value (also in the Anthropic API):
`top_k: 0` means no top-k cut (27B, Flash-Next and DeepSeek-V4.1-Flash: the 64 candidates their sampler keeps; the
other engines: the full vocabulary), and `top_p: 0` keeps only the most likely token, so the reply is greedy, as with
temperature 0. `seed: 0` is a seed like any other (a request without `seed` gets a time-based one). On Flash-Next and Qwen4-35B-A3B the same seed can give another text when a different part of the prompt comes from the cache: reading a prompt draws random numbers too, and a cached prompt draws fewer. Greedy requests (temperature 0) get no penalty. The cards warn that a higher presence penalty may
occasionally mix languages and slightly lower quality: `--presence-penalty 0`, or `presence_penalty: 0` in a request, turns
it off. The speed cost of presence 1.5 was measured on Flash-Next (3 cards, 8 agents at once):
with a step's verify rows sampled one after another it took 17-20 % of the throughput; since 1.3.6 they are sampled
in parallel (`QE_SAMPLE_PAR`), which gave +16 % on that test (697 → 808 tok/s). Its effect on answer quality and
tool calls has not been measured here.
`presence_penalty` and `frequency_penalty` are applied on the GPU.

**`logit_bias`** (since 2.5, `/v1/chat/completions`): OpenAI's map of token id to a value from -100 to 100, added to the model's score of that
token before penalties and sampling. `-100` bans the token, `100` in practice forces it. The map can be large, for example every token of a script.
`--logit-bias-file FILE` (`QE_LOGIT_BIAS_FILE`) sets a default map for every request on both APIs; a request's map wins token by token, and `0` lifts
a default ([how to build a list](advanced.md#ban-a-script-or-other-tokens-logit_bias)).

- It applies to everything the model writes, the reasoning and tool-call arguments included, as at OpenAI.
- `response_format`, a forced tool call and the server's own close of the thinking come first: where a grammar allows only banned tokens, the reply
  still follows the grammar.
- With `</think>` banned, the thinking ends only when the server closes it (thinking budget, loop guard, or shortly before `max_tokens`). With the end
  token banned, the reply runs to `max_tokens` (`finish_reason` `length`), or until the repetition guard stops a reply that repeats itself.
- `logprobs` report the model's own values, without the bias.
- A wrong id or value gets HTTP 400. Ids belong to the model's tokenizer, so a list for one model does not fit another.
- Qwen4-35B-A3B, Flash-Next, Mistral 5 Nano and Muse Glimmer 1.5 take every value, Qwen3.8-27B only bans (`-100`; other values are ignored). The
  other models ignore the field; the log says so once.

**`logprobs` / `top_logprobs`** on `/v1/chat/completions` (`top_logprobs` 0-20, streamed too; since 1.3.5.4, experimental). The numbers
are the target model's own next-token distribution: raw logits through log-softmax over the full vocabulary, before
temperature, top-p, top-k, min-p and penalties, never a draft head's. Steering, when used, is included. `content` covers
only the tokens of `content`, not reasoning or tool-call tokens; with `logprobs` the non-streamed `content` is not stripped,
so the entries join to it. On Qwen4 and Flash-Next (`tp`) such a request decodes inside the batched step with the other
conversations, with its speculative drafts, at the speed of a normal reply, and the others keep theirs; the GPU reduces
each of its rows to the top 64 tokens per card and the log-sum-exp over the vocabulary (the same numbers as a log-softmax
over the full row). On Qwen4 the tokens its INT4-screen head rescores (the screen's best candidates, among them the
greedy pick) carry their exact BF16 logits, as on the 27B, so a greedy reply's top entry is the emitted token. Like a greedy reply's text the values follow the batched step's kernels, so they can change in
the low digits with the other conversations in the batch (`FLASH_LP_BATCH=0`: the old path). With structured output or a
`tool_choice` constraint, in `pp`, on the 27B and on Inkling-2-Mini (since 2.7.1), such a request decodes one token per step without draft speedup
(about 3x slower on the 27B and in `pp`; Inkling-2-Mini: about 88 tok/s for one conversation on one RTX 3090), and while it runs a normal reply beside it drops to about 0.4-0.45 of its speed alone. In `pp` the numbers carry the mode's own
rounding, so use `tp` for KL-grade measurements. On the 27B the top 64 values of each row are exact BF16 logits; the
normaliser also sums the INT4 screen's values for the rest of the vocabulary (log-prob error about 0.01 at most).
Prompt logprobs and `/v1/completions` are not available.

**Thinking and reasoning effort**: thinking is on by default (`--think 0` turns it off by default;
`chat_template_kwargs.enable_thinking` per request; a top-level `enable_thinking` is accepted too when
`chat_template_kwargs` does not set it, and a `null` counts as not sent). `reasoning_effort` (`xhigh` = the template default, `high` is the
same, `medium`, `low`) per request or as a server default with `--reasoning-effort` / `QE_REASONING_EFFORT`; a
request's value wins. `max` is taken as `xhigh` and `minimal` as `low` (the names other APIs use); other unknown
values render as `medium`. On `/v1/messages` the Anthropic `output_config.effort` is used when the request sends no
`reasoning_effort` (so `max` gets the most reasoning). The OpenAI Responses / OpenRouter form `reasoning: {"effort": ...}`
is read too, on both paths, after `chat_template_kwargs.reasoning_effort` and the top-level `reasoning_effort`.
`none` (any case, in any of these fields) turns thinking off,
the same as `enable_thinking: false`, also when the same request sets `enable_thinking: true` (an "off" always wins).
`QE_REASONING_EFFORT=none` makes thinking off the default; a request that names another effort, sets
`enable_thinking: true` or the Anthropic `thinking.type` `enabled` / `adaptive` still thinks.
The OpenRouter switches are read last: `reasoning: {"enabled": false}` is thinking off when the request sends no other
thinking setting or effort; `"enabled": true` turns thinking on over the server default (`--think 0`,
`--reasoning-effort none`) at the effort the request names, unless the same request turns thinking off.
Mistral 5 Nano (`low`, `high`, `max`) and Muse Glimmer 1.5 (`low`, `medium`, `high`, `xhigh`) have levels of their own and always reason:
thinking off is served as `low`. The names of other models go to the nearest level, and an unknown one gets HTTP 400.
`reasoning: {"exclude": true}` on `/v1/chat/completions`: the model reasons as usual (the reasoning tokens are in
`usage`), but the reply carries no `reasoning_content`, streamed or not.

### Thinking budget and the answer tail

Effort only asks the model to think less. A model can still reason until `max_tokens` runs out and return a turn
with reasoning only (no answer, no tool call), which an agent takes as the end of its task and a benchmark scores as
zero. A budget stops that:

- per request: Anthropic `thinking: {"type": "enabled", "budget_tokens": N}`; OpenAI path `thinking_budget` (top
  level or in `chat_template_kwargs`; `thinking_token_budget`, `max_thinking_tokens`,
  `custom_params.thinking_budget` and `reasoning.max_tokens` are accepted too);
- server default for requests that send none: `--thinking-budget N` / `QE_THINKING_BUDGET=N` (0 = off), one budget
  for every request. A request's value wins; a negative one turns the budget off for that request; 0 turns thinking
  off.
- or a default per reasoning effort: `QE_THINKING_BUDGET=low:4096,medium:16384,xhigh:32768` (the same value works
  for `--thinking-budget`), optionally with `default:N` (or `*:N`) for efforts the map does not list. The effort is
  the one the prompt is rendered with (the request's, else `--reasoning-effort`, else the template's `xhigh`), named
  the way the template renders it: `high` and `max` use the `xhigh` entry, `minimal` the `low` entry, other unknown
  values the `medium` entry. An entry of 0 or below means no budget for that effort (as a plain 0 or negative
  number). Order: the request's budget, then its effort's entry, then `default:`, then none. With a custom
  `--template` whose efforts the server does not recognise, a warning is printed at start-up, efforts are matched as
  sent, and requests without one use the `xhigh` entry.
- since 1.3.4.3 a malformed value (e.g. `8k`, `1.5`, `low:4k`, an unknown effort) stops the server at start-up with an
  error naming the entry; 1.3.4.2 and earlier warned and ran without a budget.
- the start-up line prints the map, and `/api/stats` (`thinking.budget_from`) and the per-request log line
  (`think 66/4096 (effort:low)`) show where each budget came from: `request`, `effort:<level>`, `default`, `off` (the
  request turned the budget off) or `none`.

At the budget the server writes a one-sentence wrap-up and `</think>` (27 tokens; `QE_THINK_WRAP` changes the
sentence), and the model goes on with its answer or tool call. The reasoning holds exactly the budget plus the
wrap-up: near the budget (and near the answer tail) the server caps how many drafts a step may verify, so the close
lands at the same token whatever the drafts (before 1.3.6 it could come up to one decode step late, and the
text then depended on the drafter).

`max_tokens` counts thinking and answer together. **Answer tail**: when `max_tokens` would run out inside `<think>`,
the same close comes early enough to leave the answer an eighth of `max_tokens`, at least 512 tokens and at most half of it (64 to 2048 tokens;
`QE_THINK_TAIL`, a token count, `0` = off), with or without a budget (not with `ignore_eos`). `finish_reason` is `length` only when the answer
itself is cut off; `usage.completion_tokens_details.reasoning_tokens` reports the thinking tokens.
`usage.completion_tokens` (Anthropic `output_tokens`) counts the end-of-turn token the model generated, as vLLM
does: a reply of 7 text tokens that ends on its own reports 8. A reply cut by `max_tokens` or a stop string has no
end token, and neither has structured output that ends when its grammar is complete (the server ends that turn
itself). Before 1.3.6 the end token was never counted.

**Cost of the forced tokens.** They are verified like drafts, up to 4 per step on Flash-Next and up to 8 on the 27B,
together with MTP and lookup drafts. On the 27B a constrained request stays in the batched step with the others. On
Qwen4 and Flash-Next the forced close is a sequence of forced tokens in the batched step, and a structured-output reply
also decodes inside the batched step (its masks apply to its own rows); while such a reply decodes, the batch is not
queued ahead of the server, so the other conversations run a few percent slower than without it (`logprobs` replies
with structured output still step alone). A request without a budget that never
reaches the tail decodes exactly as before.

### Empty replies are sampled again

Now and then a thinking model ends its turn with reasoning only (end-of-turn sampled inside or right after
`<think>`) or with a tool call that does not parse. Agent harnesses (AutomationBench / verifiers and many OpenAI-API
agent loops) end the task on a turn without text and without a tool call. Such a non-streamed, sampled reply
(finish `stop`) is sampled again up to 2 times (`--empty-retry N` / `QE_EMPTY_RETRY`, `0` = off). The prompt is
cached, so a retry costs only its decode. Never retried: streams (the bytes are already sent), greedy (`temperature`
0) and seeded requests, structured output, `ignore_eos`, requests with stop sequences. `usage.completion_tokens`
counts every try; `finish_reason` is the last try's. A tool call that does not parse is retried the same way; when
the last try still does not parse, its text is returned as `content` (streams: at once), so the client never gets an
empty turn from it.

### Per-request timings

Every response carries a llama.cpp-style `timings` object next to `usage` (2.2; before that only DeepSeek-V4.1-Flash
had it), for every model, on both APIs:

- OpenAI `/v1/chat/completions`: a top-level `timings` field; when streaming, in the final chunk that carries `usage`
  (empty `choices`, just before `[DONE]`).
- Anthropic `/v1/messages`: a top-level `timings` field of the message; when streaming, in the `message_delta` event
  next to its `usage`. The official SDKs ignore fields they do not know.

```json
"timings": {"cache_n": 0, "prompt_n": 1056, "prompt_ms": 106.35, "prompt_per_token_ms": 0.101,
            "prompt_per_second": 9929.51, "predicted_n": 162, "predicted_ms": 525.769,
            "predicted_per_token_ms": 3.245, "predicted_per_second": 308.12, "ttft_s": 0.112, "tok_s": 308.12,
            "draft_n": 187, "draft_n_accepted": 87}
```

| field | meaning |
|---|---|
| `cache_n` | prompt tokens reused from the cache (not computed again) |
| `prompt_n`, `prompt_ms`, `prompt_per_second` | prompt tokens actually computed, their wall time, and the rate (prompt chunks interleaved with other requests' decode included) |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | generated tokens (thinking included), decode wall time, and the rate |
| `ttft_s` | queue wait + prefill, in seconds (the server side of time to first token) |
| `tok_s` | the same as `predicted_per_second` (kept for older DeepSeek-V4.1-Flash clients) |
| `draft_n`, `draft_n_accepted` | speculative drafts proposed and accepted in this request (MTP, DFlash and n-gram lookup together) |

The numbers are the ones the server already logs per request (the `[chat]` / `[messages]` line and the `[stats]`
lines); nothing extra is measured. `draft_n` / `draft_n_accepted` appear only when the engine reports draft counters
(27B, Flash-Next, Qwen4, Inkling, Mistral 5 Nano, Muse Glimmer 1.5) and the request drafted something; GLM, gpt-oss and DeepSeek-V4.1-Flash leave them
out. Mean tokens per decode step is not in the block; `[stats] SpecDecoding` in the log has it.

### Images

`--vision 1` (Qwen4-35B-A3B, Flash-Next, the 27B, Mistral 5 Nano and [DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md#images); Docker: the `vision` image) accepts images in OpenAI (`image_url`, data URLs or http(s))
and Anthropic (`image` blocks) messages. The vision encoder runs in PyTorch on the last GPU, on DeepSeek-V4.1-Flash on the first (Flash-Next: ~0.6 GB of
VRAM there, weights streamed from host RAM; 27B: ~1.3 GB; DeepSeek-V4.1-Flash: ~0.7 GB; Mistral 5 Nano: larger images on several GPUs). Image tokens take part in prefix caching, keyed on the image
content. A 1600×900 screenshot is encoded in about 0.14 s on Flash-Next. Unreadable images and video / audio parts get
HTTP 400 ([videos](#videos) work on Muse Glimmer 1.5). No vision quality benchmark yet. Details: [docs/advanced.md](advanced.md#image-input).

Muse Glimmer 1.5 takes the same messages without `--vision 1`: its encoder is part of the engine, needs no PyTorch and works in the standard Docker image.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-qengine",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"},
    {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/bpx03/QEngine/main/docs/img/qengine.jpg"}}]}]
}'
```

For a file on your computer, put `data:image/jpeg;base64,...` in `url`. The formats are JPEG, PNG, GIF,
BMP, WebP and TIFF; any other file gets HTTP 400. An image behind an http(s) URL can have up to 512 MB and has
to arrive within 120 seconds.

### Videos

Muse Glimmer 1.5 also takes videos, with nothing to turn on. The other models answer a video with HTTP 400. On
`/v1/chat/completions` a video is a `video_url` part. This sends the file `clip.mp4`:

```bash
printf '{"model": "muse-glimmer-1.5-30b-qengine", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What happens in this video?"},
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,%s"}}]}]}' "$(base64 -w0 clip.mp4)" |
  curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

On `/v1/messages` it is a `video` block with a `source` like that of an `image` block:

```bash
printf '{"model": "muse-glimmer-1.5-30b-qengine", "max_tokens": 4000, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "What happens in this video?"},
    {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "%s"}}]}]}' "$(base64 -w0 clip.mp4)" |
  curl http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' -d @-
```

For a video on the web, put its http(s) address in `url`, or use `"source": {"type": "url", "url": "https://..."}`. The server downloads
it, so it has to reach that address.

Two optional fields set how many frames the model sees. They stand next to `url` or in `source`, or next to `type`:

| field | default | meaning |
|---|---|---|
| `fps` | `2` | frames taken per second of video |
| `max_frames` | `600` | at most this many frames, 2 to 600, spread evenly over the whole video. Two frames take up to 264 prompt tokens, so `60` keeps a video below 8,000 |

Videos work in tool results too. Their sound is ignored, and audio parts get HTTP 400. A video that cannot be read or is over a limit gets
HTTP 400 with the reason; the limits and file types are on the [model page](models/muse-glimmer-1.5.md#videos). `/v1/models` lists `video`
under `input_modalities`.

### Activation steering

Qwen3.8-27B, Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 can steer the model with control vectors in the llama.cpp
control-vector GGUF format (plus a JSON sidecar), in `add` or `project` mode, chosen per request with a `steering`
field (`"ablate": true / false` is an alias of `"steering": true / false`). DeepSeek-V4.1-Flash, GLM-5.3-Flash and Inkling-2-Mini also take a single
direction for all layers (sidecar `"dir": "shared"`) and project it out of every attention and MoE output. QEngine ships one vector for
Flash-Next, **off by default**: `refusal_projection`, which projects a refusal direction out of the residual stream so
the model declines far fewer requests. Removing refusals removes a safety behaviour of the model; you are responsible
for what it outputs. Turn it on in Docker with `-e QE_STEERING=1`, from source with
`--steer vectors/refusal_projection.gguf`. Vector format, loading your own
vectors, per-request selection and credits: [docs/advanced.md](advanced.md#activation-steering).

## Serving behaviour

**Scheduling.** Shortest-prefill-first queue with aging; long prompts are prefilled in chunks between decode steps
of the running conversations; short requests can cut in between the chunks of a long prefill (Flash-Next: requests
up to 8K tokens, e.g. tool results, join the next prefill batch at once while the long prompt keeps half of it, on
servers whose prefill is bound by host-backed expert copies; `--long-share`). 27B: the time split follows the queue:
while the prompt to prefill next is short (up to `--prefill-short`, 4,096 tokens), prefill passes run back to back
with one decode step between them; a longer one leaves the running conversations a share by head count (running /
(running + waiting), between `--prefill-share-min` 0.10 and `--prefill-share` 0.5), and over any 2 seconds they keep
at least 10 % of the time. With many agents in flight the first token comes several times sooner (numbers under
[Benchmarks](benchmarks.md)); `--prefill-share-min 0.5` restores the fixed half split. 27B with all decode seats
taken and more requests open than seats: two seats (Flash-Next on 3 cards: four, whose prompts share prefill passes)
stay for prompts; a reply prefilled there sends its first token and is parked in host memory until a seat frees
(oldest first; `--park 0` off). A request that does not
fit the KV pool lets smaller ones start first, until it has waited `--backfill-wait` seconds (30).

**Agents.** Requests are grouped by the client's session id (Claude Code `metadata.user_id`) and by message history
(a client without a session id: by system prompt);
the **main agent thread** (the conversation that receives the others' results) is recognised for the logs and
`/api/stats` only: the prefill queue, the shared prefill batches and memory treat every conversation alike (least
left to compute, aged by waiting time). When the pool is full, a request is admitted by pausing the most
recently admitted decoding conversations (the pool's own order) once it has waited `--pause-wait` seconds (3), and not
while another one is paused; they resume where they stopped. `--main-agent-re`
forces the main-thread label by a regex on the system prompt or tool names.

**KV pool under pressure** (both models). Idle conversations go to the host-RAM archive first. The archive frees memory
in one order: least recently used whole conversation first, every conversation alike (the main agent thread too), each
loss with a log line. The same order frees VRAM slots on both models; a generating conversation never leaves VRAM, and an
idle one never makes a request wait. When the running conversations still do not fit, the most recently admitted one
is paused: its KV goes to the archive and its stream pauses without an end token; it resumes exactly where it stopped
once the others keep their headroom. A reply ends early only when a single conversation is larger than the pool.
On Flash-Next every slot release, archive drop and restore from the archive prints one line (conversation id, tokens,
seconds idle, where it went and why), and `/api/stats` (`engine.conversations`, also in `qetop`) lists the known
conversations least recently used first, in a slot or in the archive, so the next one to leave is the first.

**Dynamic slots** (Qwen4-35B-A3B and Flash-Next, since 2.1; not when the cards work one after the other, `--split pp`).
`--max-seqs` is the most conversations held in VRAM at once; the engine starts with one active slot. A slot that
holds no conversation lends its recurrent-state memory to the expert cache. A new conversation takes a fresh slot
while the expert cache has memory to spare, while every resident conversation is busy (generating, prefilling,
paused or parked), or while an idle one is likely to come back soon: it had two or more requests or holds 4,096
tokens or more, and has been idle less than 10 s (`FLASH_DYN_WARM_S`, `FLASH_DYN_WARM_TOKENS`), which keeps agents in
VRAM through their tool calls. Otherwise it takes the slot of the least recently used idle conversation, which moves
to the host-RAM archive; that copy is usually made in idle time beforehand, so the new request does not wait for it.
A conversation gives up its slot only when its copy fits in the archive without pushing anything else out and the
archive keeps room after it; with the archive off or nearly full, or a copy larger than 256 MB per card
(`FLASH_DYN_WRITE_MB`), the new conversation takes a fresh slot instead. Idle conversations also give their slot's
memory back after 10 s while the expert cache is short and another conversation decodes (`FLASH_EC_RECLAIM_SS_S`).
At the max with nothing idle, requests wait in the queue. Each grow and each reuse prints one log line with the
reason; `/props` shows `slots_active` and `slots_peak`, `/api/stats` the counters (`engine.slots_dynamic`). On one
small card in small-VRAM mode on Linux the slots beyond the first are only reserved at start and get their memory,
from the expert cache, the first time they are used, so the context fit counts one slot (one 8 GB card: 57,344
tokens instead of 40,960; `FLASH_SLOT_LAZY`). `FLASH_DYN_SLOTS=0` restores 2.0's order (a never-used slot first).
All switches: [Settings of single engines](engine-settings.md#qwen38-flash-next).

**Speculative decoding.** MTP drafts plus lookup drafts (when recent tokens repeat an earlier part of the
conversation, as in file edits); on the 27B the [DFlash2 block drafter](models/qwen3.8-27b.md#dflash2-block-drafter-27b-on-when-it-fits)
for a conversation that decodes alone. Greedy and sampled outputs keep the model's distribution.

**Loops.** Inside the thinking, a cycle of 2 or 3 tokens repeated 4 times in a row, or one token repeated 8 times in a
row, where every token holds a letter and the cycle holds at least 2 letters (any script, e.g. one word written again
and again) gets the forced close of the thinking (a wrap-up sentence of its own and `</think>`, as at a
[thinking budget](#thinking-budget-and-the-answer-tail)), and the model goes on to its answer or tool call. A run whose
text also stands in the request's prompt (a hash, a masked key or a sequence the model quotes) is not counted while the
prompt holds as many copies. Brackets, operators, digits, rules such as `----` and one-letter repeats such as `%s%s%s%s`
never count, the answer and tool calls are never checked, and `forced close (loop, ...)` shows in the request's log line
(with a `[think] loop guard` line; `/api/stats` counts them as `thinking.forced_loop`; on by default for Qwen4-35B-A3B only; `QE_THINK_LOOP_GUARD=1` turns it on for the other models, `0` off). A reply whose last 600 tokens are one short fragment repeated is ended (`--loop-guard-tokens`). When an
agent keeps repeating earlier turns, whether one call or a short cycle of a few calls (same tool, exactly the same
arguments apart from the `description` of a shell call), each getting exactly the same result as before, for 3 turns
(`--loop-guard-turns`, on by default for Qwen4-35B-A3B only, `--loop-guard-turns 3` on the other models; calls that differ only in an id, such as a batch of deletes, and polls whose output changes are
not a loop), the next turn is generated with reasoning on even when thinking is off (at most 2048 reasoning tokens,
`--loop-guard-think`; the cached prompt is kept), with a short note on the tool result, a presence penalty on the
repeated reply and no lookup drafts. The reasoning comes on top of the request's `max_tokens`, and stop sequences apply
only to the answer. A guarded turn thinks even when the client disabled thinking (`enable_thinking: false`, `thinking: {"type": "disabled"}`,
`thinking_budget: 0`); `--loop-guard-think 0` turns this off. A long stretch of unchanged results can be legitimate waiting, so the guard backs off: it applies at 3,
6 and 12 turns, then every 24 turns (also for a client that sends only its last turns). Right after a user message it only turns reasoning on (harness text such as
`<system-reminder>` or `<task-notification>` blocks is not a user message). The note is left out when it would push the prompt over the context.
Conversations without tool results are never flagged. `"loop_guard": false` in a request turns it off.

**Turn end.** A generated `<|im_start|>` ends the reply like the end-of-turn token, so a reply never continues into a
turn the model made up. The log line (`stopping at a generated <|im_start|> ...`) shows the first and last 16 tokens of
the reply.

**Template markers in content.** Marker strings that a conversation only quotes (`<|im_start|>`, `<|im_end|>`,
`<think>`, `<tool_call>`, image placeholders, any added token of the tokenizer) are tokenized as plain text, wherever
they appear: user, system, assistant and tool messages, reasoning, tool-call names and arguments and tool
definitions, also a partial marker at the end of a name that the template would complete. Control tokens appear only
where the chat template puts them, so a conversation that pastes a chat template or server source does not split into
made-up turns, and the model does not copy a real end-of-turn token out of it. One exception follows the template's own
format: a user message that consists only of `<tool_response>...</tool_response>` blocks (tool results sent as a user
message) keeps the tags between and around the blocks. On the output side only the real `<think>`, `</think>` and
`<tool_call>` tokens switch between reasoning, answer and tool call; the same strings written as text stream as part of
the reply, and a tool-call argument that quotes `</parameter>` or `</function>` is not cut there. Conversations
without such strings in their content are tokenized exactly as before.

**Failure handling.**

- A stalled GPU or driver: an engine step that has not finished after `FLASH_RUN_TIMEOUT_S` (120 s, Flash-Next), or no
  scheduler progress for `QE_HANG_S` (180 s, both models), fails the open requests with an error at once, refuses new
  ones, writes bounded diagnostics (stacks, `nvidia-smi`; `QE_HANG_DIAG_S`, 30 s) to the log and exits with code 75 so
  Docker (`--restart`) or systemd restarts it. The step monitor is off under `ncu`, `nsys`, `compute-sanitizer` and a
  debugger. `kill -USR1 <pid>` writes the Python stacks at any time.
- A prompt the engine cannot start fails at once with the reason: an invalid or too-long prompt gets HTTP 400
  (`invalid_request_error`), so clients do not retry it unchanged. Only "no room yet" is retried, while other
  conversations run, for up to `QE_START_RETRY_S` (60 s).
- A request that produces no tokens fails with an error instead of waiting forever.
- Flash-Next's output guard fails a request whose forward produced non-finite values, instead of emitting garbage;
  the server goes on.
- Flash-Next keeps VRAM for its CUDA graphs (`FLASH_GRAPH_MB`, 256 MB per card, next to the expert cache) and frees
  its least recently used graphs to stay within it, prompt-processing graphs first (`/api/stats` -> `graphs` shows the
  use per card). A prompt-shaped graph is kept only when its shape came back within the last 64 prompt steps, and it
  never pushes out the decode graphs (it runs without a graph instead), so many different prompt lengths do not slow
  decoding down. If VRAM still runs short for a new graph, it gives up a small
  reserve, then drops cached graphs, then runs the step without a graph; it does not stop.
- Both engines keep serving when another process (a browser, the desktop, another application) takes GPU memory
  while they run, and take the memory back once it is free again (log lines `VRAM pressure` / `VRAM free again`):
  Flash-Next moves its least-used resident expert groups to host memory (they are read from there, as the other
  host-resident experts; with prompts in a [pipeline](engine-settings.md#parallel-modes-flash_par), between pipelined prompts); 27B shrinks its KV
  cache (idle conversations go to the host-RAM archive; a reply that needs more room pauses with its KV in the archive,
  or waits, until the memory is free again; after `QE_PAUSE_TIMEOUT_S` (900 s) of waiting for memory another process
  holds, it ends with an error that says so; a queued request that fits nowhere with nothing running ends after
  `QE_NO_ROOM_S` (10 s) with such an error, and the server keeps serving). `FLASH_VRAM_LOW_MB`,
  `FLASH_VRAM_TARGET_MB`, `QE_VRAM_LOW_MB`, `QE_VRAM_TARGET_MB` set the marks, `FLASH_VRAM_ADAPT=0` / `QE_VRAM_ADAPT=0`
  turn it off. Measured: an application taking 1, 2 and 4 GB of one card during four streams and a 120K-token prompt,
  then freeing it (Flash-Next on 2 cards, also in the pipeline mode; 27B on 3 cards): every request served, speed back
  after the memory was freed.
- 27B and Flash-Next: a start that finds the GPUs still held by a previous engine waits up to `QE_GPU_LOCK_WAIT_S`
  (60 s), then names the processes holding them. The other engines take no GPU lock.

**Logs.**

- The whole output (engine messages and tracebacks too) is appended to `~/.cache/qengine/logs/<served-name>.log` with
  timestamps, survives crashes and restarts, and ends with the exit status and the kernel's lines about it (OOM kill,
  GPU Xid). Rotated at 64 MB (`--log-mb`); `--log-file` moves it, `--log-file ''` turns it off.
- Every model (since 2.2) prints `[server] ready: model <name>, context N, max seats S, kv vram|ram, listening on
  host:port` once the HTTP port is listening and requests are served: the served model name, the context per
  conversation, the most conversations at once (`max_num_seqs` in `/v1/models`), where the KV cache lives and the
  address. With separate copies the router prints it once every one of them serves (seats summed). Scripts and supervisors
  can wait for the `[server] ready:` prefix instead of polling `/health`. Before this line a start is still loading;
  long loads (large models, a slow disk or a busy host) can sit on their last start-up line for a while.
- Qwen4-35B-A3B and Flash-Next also end their engine start-up with `[qflash Ns] ready, context N, max seats S, kv vram` (or
  `kv ram` with `--kv-place ram`): the context per conversation, the most conversations at once (the dynamic-slot max,
  the same as `max_num_seqs` in `/v1/models`) and where the KV cache lives. Before 2.1 the line ended after the
  context.
- After every request: one line in vLLM's `SpecDecoding metrics` format and llama.cpp's `prompt eval time` /
  `eval time` format (`QE_STATS_LOG=0` turns them off).
- `WARNING empty reply`: a generated turn with no text and no tool call, with the slot, conversation, finish reason,
  thinking tokens, the `max_tokens` / budget that applied, whether `</think>` came, the last thinking tokens, and
  whether a retry follows; one more line reports the retry's outcome.
- `history: conversation N: the client's history has N assistant turn(s) with reasoning only; left out of the prompt`
  (Flash-Next): once per conversation and again only when the count grows. Such turns make the model end later turns
  empty, so they are left out (`--drop-empty-turns 0` keeps them). This is not an error.
- `/api/stats` counts thinking budgets, forced closes (`thinking.forced_budget`, `forced_max_tokens`, `forced_loop`),
  cross-turn loop guards (`loop_guard`), empty replies and retries, history drops, and shows the parallel
  mode and the CUDA-graph memory per card.

**Monitoring.** Live dashboard and Prometheus metrics on `http://127.0.0.1:9393/` (`--metrics-port`), terminal
monitor `server/qetop.py`. Both show the running version and build in the header (e.g. `QEngine 1.3.6 (build abc1234)`).

### Both models: context and the KV archive

- `--max-ctx` (default 262,144) is the context of one conversation; the KV pool of all conversations together is
  sized from free VRAM. The served context is never larger than the pool: when the pool is smaller than `--max-ctx`,
  the server still starts, serves at most the pool's length (`max_model_len` in `/v1/models`, the length check) and
  says so in one start-up line (27B on 2 cards with `--max-ctx 1M`, a log of 1.3.5.4): `context: requested 1048576 tokens, KV pool 659456 tokens, served 659456 tokens per conversation`.
- Conversations that leave VRAM go to a **host-RAM archive** (`--idle-ram`; by default a third
  of the RAM left after the model, at least 48 / 32 GB where that fits, see [Host memory](hardware.md#host-memory-flash-next)): returning to a 50K-token conversation is a
  copy, not a recompute.
- **Restore points at message starts** (Flash-Next): the model carries a recurrent
  state that cannot be cut back to an arbitrary token, so a conversation resumes only where a state was saved. Each
  prompt now also keeps the state at the start of its last two messages. An agent client that appends a short
  message to every request and drops it on the next one (a runtime-context or reminder message), or that drops the
  reasoning of its last reply, resumes at that message instead of the end of the system prompt: on a 125K-token
  Flash-Next conversation 15.5-16.3 s -> 0.4-0.6 s per turn (from the second such turn; the first pays the one-time
  archive copy). Inkling-2-Mini gets the same in a later release. No state is planned when the last
  message starts within 512 tokens of the point the prompt resumed from, so an append-only agent loop is unchanged;
  each state takes about 0.12 GB of host RAM. A changed tool list still recomputes the whole prompt (the chat template
  puts the tools at its start). Flash-Next on 2 cards (more than 10 GB of host-backed
  experts per card, so every prefill batch copies them again) keeps these states off unless `FLASH_CKPT_TAIL_SNAP=1`
  (a tail turn of a 67K conversation 10.3 s -> 0.95 s, a cold multi-message prompt about 0.6 s slower). `FLASH_CKPT_TAIL=0`: off.
- **Pinned system prompts**: the KV and state at the end of each agent kind's system prompt and tools are kept apart
  from the archive (`FLASH_PREFIX_GB` / `QE_PREFIX_GB`, 8 GB), so a new agent of that kind starts after its system
  prompt even when the archive is full.
- There is no disk cache by default, because it [wears out the SSD](advanced.md#disk-cache): each save writes the whole conversation again. With `--disk-cache DIR` (Qwen3.8-27B, Flash-Next and Qwen4 only; 200 GB at most, `--disk-cache-gb`) conversations
  are also written to files and survive a restart: a conversation that returns is read back instead of recomputed. Flash-Next
  has it since 1.3.5.3, experimental; details in
  [docs/advanced.md](advanced.md#disk-cache). A failing disk costs only the cache; the server keeps serving. Files are
  written at `--persist-idle` (120 s idle) and at shutdown, so this covers a graceful restart; the opt-in `--disk-eager` also
  writes after every reply (survives a `kill -9`, at the cost of rewriting the file every turn). On the 27B a conversation
  that shares a pinned system prompt is saved together with it, so each file restores on its own.

## Conversations at once (dynamic slots)

Since 2.1, Qwen4-35B-A3B and Qwen3.8-Flash-Next use dynamic conversation slots. You set only the most conversations
that run at once (`--max-seqs`, on Windows the panel's "Max conversations at once"); the rest is automatic:

- The server starts with one active slot. A new conversation gets another slot only when it needs one: when every
  other conversation is busy, when an idle one is likely to come back soon (an agent between tool calls), or when the
  expert cache has memory to spare. Otherwise it takes over the slot of an idle conversation.
- A slot without a conversation gives its memory to the model's expert cache, so a high max costs little speed.
  On one 8 GB card (Linux) the slots beyond the first don't even take memory until they are first used, so the max no
  longer costs context.
- An idle conversation that gives up its slot moves to the host-RAM archive, and its next turn is restored from there.
  It is never lost for this: when its copy would not fit in the archive (or the archive is off), it keeps its slot and
  the new conversation gets a fresh one instead.
- Beyond the max, new requests wait in the queue, as before.
- Qwen4-35B-A3B holds up to 32 conversations by default on one or two 24 GB cards (16 elsewhere, and on one card with
  `--max-ctx` above 262,144), and above 16 they decode in one batched step of up to 64 rows (`FLASH_BATCH_ROWS`)
  instead of two groups of 16. Each conversation's recurrent (DeltaNet) state is kept in fp16 between steps
  (`FLASH_STATE16=0` keeps fp32): half the bytes every batched step reads and writes, and half the memory per
  conversation, so one card keeps its experts resident with 32 conversations. Total output at 32 concurrent short
  requests is about 23 % higher than in 2.3 on one RTX 3090 and about 21 % higher on two (TP2); single-request speed
  and first-token time are unchanged. Over 8,192-token generations the fp16 state differs from fp32 less than two fp32
  runs with a different batch size differ from each other.
- Qwen3.8-Flash-Next holds up to 32 conversations by default on three 24 GB cards (16 on one or two cards, in the
  modes in which they work one after the other, and in each of several copies), and above 16 they decode in one batched step of up to 64
  rows (`FLASH_BATCH_ROWS`). Total output at 32 concurrent requests on three RTX 3090: 1,331 tok/s with a development build of 2.5, 1,119 in
  2.4.0; at 48 requests 1,032 with 32 slots instead of 842 with 16, at 64 1,231 instead of 1,043;
  one request, 16 requests and a 32K-token prompt keep their speed, and the 262,144-token context is unchanged (idle
  slots lend their memory to the expert cache). Its conversation state stays fp32 (`FLASH_STATE16=0`).
- Inkling-2-Mini on one card works the same way with `--max-seqs` as the max (8 by default now): a slot's fixed state
  (~0.34 GB) is taken from the KV pool only while the slot is used, so one conversation keeps 122,848 tokens of context
  (stored in 16 bits; about 229K in 8 bits, the default since 2.7.3) at the max of 8 instead of 62,432 (`INK_DYN_SLOTS=0`: the fixed slots of 2.0).
- Qwen3.8-27B works the same way with `--max-seqs` as the max: a slot's recurrent state is taken from the KV pool's top
  only while the slot is used, so the KV pool at the default max of 16 holds 1,374,208 tokens on 3 cards (2.0: 1,229,824),
  815,104 on 2 (623,616), and one card serves 204,800 tokens per conversation instead of 57,344 (`QE_SLOT_LAZY=0`: 2.0). On one card the
  default since 2.1 is the DFlash2 drafter with the context that fits next to it (166,912 tokens; one conversation
  +21-22 % faster); `--max-ctx 204800` gives the whole 204,800 with MTP.

Measured gains (one RTX 3090 limited to 16 or 8 GB, a development build of 2.1 against the 2.0 behaviour):
after 16 one-shot conversations on 16 GB, the expert cache keeps 11,327 slots instead of 9,618 (decode about 3 %
faster), and 15,040 instead of 10,650 with the KV cache in host RAM (`--kv-place ram`, decode 9-11 % faster); one 8 GB
card with `--kv-place ram` decodes one conversation at 86.4-86.6 instead of 76.4 tok/s; on 8 GB (Linux) the context at
start is 57,344 tokens instead of 40,960, also with the max at 16, which did not start before. The switches are under
[Settings of single engines](engine-settings.md#qwen38-flash-next) (`FLASH_DYN_SLOTS`, `FLASH_SLOT_LAZY`); details in
[Serving behaviour](#serving-behaviour).
