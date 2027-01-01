# Clients

Back to the [README](../README.md).

| what | address |
|---|---|
| OpenAI-compatible API | `http://127.0.0.1:8080/v1` |
| Anthropic-compatible API | `http://127.0.0.1:8080` |
| dashboard and metrics | `http://127.0.0.1:9393` |

By default the server does not check API keys; clients that require one accept any value (to require a key, set [`QE_API_KEY`](advanced.md#common-settings)). On Windows the base URL is
`http://127.0.0.1:9292/v1`, as shown on the "Connect other apps" page of the panel.

Endpoints and request fields: [API](api.md#api).

## Model names

| model | name in the API |
|---|---|
| Qwen4-35B-A3B | `qwen4-35b-a3b-qengine` (checkpoint B: `qwen4-35b-a3b-qengine-int4`) |
| Qwen3.8-Flash-Next | `qwen3.8-flash-next-qengine` |
| Qwen3.8-27B | `qwen3.8-27b-qengine` |
| DeepSeek-V4.1-Flash | `deepseek-v4.1-flash-qengine` |
| GLM-5.3-Flash | `glm-5.3-flash-qengine` |
| gpt-oss-120B | `gpt-oss-120b-qengine` |
| Inkling-2-Mini | `inkling-2-mini-qengine` |
| Mistral 5 Nano | `mistral-5-nano-qengine` |
| Muse Glimmer 1.5 | `muse-glimmer-1.5-30b-qengine` |

`--served-name` sets another name.

## Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=dummy CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

`CLAUDE_CODE_ATTRIBUTION_HEADER=0` keeps the system prompt the same on every request, so the prompt cache works.
On Windows, `claude-local` in Start menu > QEngine > Tools sets these variables.

## Behind llama-swap (or another model switcher)

QEngine works behind [llama-swap](https://github.com/mostlygeek/llama-swap). `./start.sh` prints a ready entry for its `config.yaml` at the end of the setup, with the settings you chose. It looks like this:

```yaml
healthCheckTimeout: 900          # the first start of a model takes longer (see below)
models:
  qwen3.8-flash-next-qengine:
    cmd: >-
      /path/to/QEngine/server/run.sh --port ${PORT}
      --model /path/to/models/Qwen3.8-Flash-Next-QE-INT4 --max-seqs 4
    checkEndpoint: /health
  qwen3.8-27b-qengine:
    cmd: >-
      /path/to/QEngine/server/run.sh --port ${PORT}
      --model /path/to/models/Qwen3.8-27B-INT4 --max-seqs 4
    checkEndpoint: /health
```

Configuration for Docker (the switcher stops the container by name):

```yaml
  qwen3.8-flash-next-qengine:
    cmd: >
      docker run --rm --name qengine-fn --gpus all --ipc=host --ulimit memlock=-1
      -p 127.0.0.1:${PORT}:8080 -v /path/to/models:/app/models:ro -v qengine-cache:/root/.cache/qengine
      -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4 ghcr.io/bpx03/qengine:latest
    cmdStop: docker stop -t 60 qengine-fn
    checkEndpoint: /health
```

- If you start `server/run.sh` from a script of your own, put `exec` in front: then the server is the process that the switcher stops, and a stop ends the engine and frees the
  cards.
- `GET /health` answers only once the model is loaded and the API is up, so it is the readiness check.
- Every response carries llama.cpp-style `timings` (prompt and decode rates, cached tokens, draft counters), so
  llama-swap's activity page shows each request's speed ([per-request timings](api.md#per-request-timings)).
- A start takes longer the first time on a machine: the GEMMs are tuned for the card count, the 27B downloads its
  tuned MTP head and draft ranking and the DFlash2 drafter (about 1.28 GB), Qwen4-35B-A3B its DFlash2 drafter (about
  0.79 GB) when the model directory has none, and with `--sparse-prompts 1` the index map. All of it is cached in `~/.cache/qengine`
  (Docker: keep the `qengine-cache` volume), so later starts skip it.
- The 27B and Flash-Next lock the cards they use. A second one of them that starts while the first is still exiting
  waits up to 60 s and then stops with the first one's pid and command line. GLM-5.3-Flash,
  DeepSeek-V4.1-Flash, gpt-oss-120b, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 take no lock: nothing stops one of them on cards already in
  use. So the switcher must stop one QEngine model before it starts another on the same GPUs (llama-swap does that by default: one model at a time).
  Two models side by side need separate cards (`--cards`).
