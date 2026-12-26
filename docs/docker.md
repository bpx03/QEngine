# Docker

Back to the [README](../README.md). For a first start, see the [Quick start](../README.md#linux-with-docker).

Requirements on the host: an NVIDIA driver with CUDA 13.1 support and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). One image serves all
models; it picks the engine from the model's `config.json` (DeepSeek-V4.1-Flash: from the GGUF files; Mistral 5 Nano:
from `params.json` and `tekken.json`).

<a id="run-it"></a>
## Running the server

```bash
docker run -d --name qengine --restart unless-stopped --gpus all --ipc=host --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:9393:9393 \
  -v /path/to/models:/app/models:ro -v qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-QE-INT4 \
  ghcr.io/bpx03/qengine:latest
```

- Without `QE_MODEL` the container serves `/app/models/Qwen3.8-27B-INT4`.
- The API listens on 127.0.0.1 only, as the source start does. To reach it from other machines, publish it as
  `-p 8080:8080` (all interfaces) and set `-e QE_API_KEY=<secret>` (clients send `Authorization: Bearer <secret>` or
  `x-api-key: <secret>`), or put a firewall or an authenticating proxy in front. The monitoring port (`9393`) is not
  protected by `QE_API_KEY` and includes `POST /api/reset`, so publish it on loopback only
  (`-p 127.0.0.1:9393:9393`) or turn it off (`-e QE_METRICS_PORT=0`).
- `--restart unless-stopped` matters: after a stalled GPU the server exits with code 75 and relies on a restart (see
  [Failure handling](api.md#serving-behaviour)).
- The image has its own init (tini), so the server is not PID 1: `docker stop` ends it cleanly, its exit code is the
  container's (an abort is 134), and `-e QE_CORE_DUMP=1` keeps a core dump of a crash. `--init` is not needed (it
  does no harm).
- **Settings go after the image name,** with the same names as everywhere: `ghcr.io/bpx03/qengine:latest --max-ctx 1M --max-seqs 4 --think 0`. [Common options](advanced.md#common-options) lists them. `QE_EXTRA_ARGS` holds
  the same as an environment variable, for Compose. The [settings of single engines](engine-settings.md) go in front of the image name with `-e`.
- `--cards 0,2` picks the GPUs (host ids with `--gpus all`; default: every GPU in the container, Inkling-2-Mini one). `-e QE_GPUS=0,2` does the same.
- Keep the `qengine-cache` volume: it holds the GEMM tuning table, the downloaded 27B files and the stats.
- **`--memory` does not count pinned host memory.** Mistral 5 Nano on one card keeps about 46 GiB of experts there; a container with
  `--memory 64g` ran fine and showed only 4 GiB. The start plans with the free memory of the host, not with the container's limit, so
  look at the host's memory when other programs run beside it.
- `--ipc=host` and `--ulimit memlock=-1` are needed for the pinned host memory. On SELinux hosts (Fedora, RHEL) add
  `--security-opt label=disable`.
- Port 8080: the API. Port 9393: monitoring dashboard, `/api/stats`, Prometheus `/metrics`.
- `--disk-cache` [wears out the SSD](advanced.md#disk-cache): each save writes the whole conversation again. It needs a directory the container can write and that outlives it. Mount one, e.g.
  `-v /path/to/kv-cache:/kv-cache`, and add `--disk-cache /kv-cache` after the image name.
- DeepSeek-V4.1-Flash, GLM-5.3-Flash, gpt-oss-120B, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5: the mount and the settings are
  under "Docker" on each model page. The DSV4, GLM, gpt-oss and Inkling engines add cuBLAS to the image.
- Mistral 5 Nano runs on one to four cards, e.g. `--cards 0` for [one card](models/mistral-5-nano.md#one-card).
- DeepSeek-V4.1-Flash reads faster with io_uring, which Docker's default seccomp profile blocks: see
  [io_uring and seccomp](#io_uring-and-seccomp).

The setup of `./start.sh` is for a clone, not for the image. Its summary prints the options that fit your computer, so `./start.sh NAME --dry-run` in a clone is a quick way to find them.

To change a setting, remove the container with `docker rm -f qengine` and start a new one. The models and the
`qengine-cache` volume are not affected.

<a id="io_uring-and-seccomp"></a>
## io_uring and seccomp (DeepSeek-V4.1-Flash)

DeepSeek-V4.1-Flash reads its Engram rows from the GGUF files with io_uring. Docker's default seccomp profile blocks
the io_uring system calls, so in a container started with the commands above the engine falls back to plain reads.
The only sign is one line in the log at start:

```
engram: io_uring unavailable (Operation not permitted): sync preads
```

With io_uring the line reads `engram: Q6_K rows read from the GGUF with O_DIRECT (io_uring: ...)`. On typical prose
the fallback costs next to nothing. Prompts that read many Engram rows, such as text of random words, lose around 10 %
of prefill speed with it (measured on three RTX 5080 cards with the 1017 checkpoint). The other models do not use
io_uring.

There are two ways to allow it:

- **A profile that adds only the io_uring calls** to Docker's default one. Build it once with `jq`, then add
  `--security-opt seccomp=$PWD/qengine-seccomp.json` to the `docker run` command:

  ```bash
  curl -fsSL https://raw.githubusercontent.com/moby/profiles/main/seccomp/default.json \
    | jq '.syscalls += [{"names": ["io_uring_setup", "io_uring_enter", "io_uring_register"], "action": "SCMP_ACT_ALLOW"}]' \
    > qengine-seccomp.json
  ```

  The download is Docker's current default profile with the three io_uring calls added (checked with Docker 29.9: the
  call fails with the default profile and succeeds with this one).
- **`--security-opt seccomp=unconfined`** turns the whole system-call filter off for the container. It is simpler,
  but it removes more protection than io_uring needs, which is why the commands in these docs do not use it.

Turning io_uring off on purpose, and its ring settings:
[Settings of single engines](engine-settings.md#deepseek-v41-flash).

## Images

`ghcr.io/bpx03/qengine:<tag>`:

| tag | what it is |
|---|---|
| `latest`, `2.7.3` | the current release without PyTorch: text, and images and videos on Muse Glimmer 1.5 |
| `vision`, `2.7.3-vision` | the current release with PyTorch, for images on the other models (`--vision 1`) |

Earlier releases stay available under their version tags. Each tag below also exists with `-vision` at the end:

- `2.7.2`, `2.7.1`, `2.7.0`, `2.6.2`, `2.6.0`, `2.5.0`, `2.4.0`, `2.3.0`, `2.2.0`, `2.1.0`, `2.0.0`
- `1.7.4`, `1.7.3`, `1.7.2`, `1.7.1`, `1.7.0`, `1.6.2`, `1.6.1`, `1.6.0`, `1.5.1`, `1.5.0`
- `1.3.6`, `1.3.5.9`, `1.3.5.8`, `1.3.5.7`, `1.3.5.6`, `1.3.5`
- experimental: `1.3.5.5`, `1.3.5.4`, `1.3.5.3`, `1.3.5.2`, `1.3.5.1`

## Compose

`QE_MODELS_DIR=/path/to/models docker compose up -d` (see `docker-compose.yml`). It builds the image
from this checkout (it does not pull `ghcr.io/bpx03/qengine`) and serves the 27B; for Flash-Next add
`QE_MODEL: /app/models/Qwen3.8-Flash-Next-QE-INT4` under `environment:`. It passes `QE_GPUS` and `QE_DEVICES`
from your shell (`QE_DEVICES=0,2 docker compose up -d`); with neither set it uses every GPU, as `docker run` does.
It also passes `QE_API_KEY` from your shell (empty or unset: off): `QE_API_KEY=<secret> QE_MODELS_DIR=/path/to/models docker compose up -d`
requires `Authorization: Bearer <secret>` or `x-api-key: <secret>` on the API.
Unlike the `docker run` line above, it publishes the API on **all interfaces** (`QE_HOST_PORT`, default 8080) and the monitoring on 127.0.0.1
(`QE_METRICS_HOST_PORT`, 9393). Anyone who can reach the API port without a key can use it, so set
`QE_API_KEY=<secret>`, `QE_HOST_PORT=127.0.0.1:8080` to keep it on this machine, or put it behind a firewall or an
authenticating proxy. The monitoring port is not protected by `QE_API_KEY` and includes `POST /api/reset`;
`docker-compose.yml` binds it to `127.0.0.1` only (`QE_METRICS_HOST_PORT`, default `9393`).
`QE_VISION_BUILD=0` builds the image without PyTorch, `QE_REVISION` sets the build hash.

## Building the image

`docker build -t qengine .` (with PyTorch), `--build-arg VISION=0` (without it),
`--build-arg CUDA_ARCHS=86` (RTX 3090 code only, faster build), `--build-arg REVISION=$(git rev-parse HEAD)` (the
build hash the monitoring headers show; without it they say `build unknown`). A rebuild on the same machine
recompiles only the changed engine files (compiler cache in a BuildKit cache mount; `docker builder prune` clears it).
