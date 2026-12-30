# Docker Compose examples

One self-contained example per supported model. Each folder has its own `docker-compose.yml`, `.env.example` and `README.md` with the `hf download` commands to fetch that model's weights first. The engine image is always `ghcr.io/bpx03/qengine`, but the weights are not always from bpx03: some come from the model's own publisher, as the Weights from column shows.

| Example | Image | GPUs by default | Weights from |
|---|---|---|---|
| [Qwen3.8-27B](qwen3.8-27b/) | `ghcr.io/bpx03/qengine:2.7.2-vision` | `0,1,2` | RedHatAI |
| [Qwen3.8-Flash-Next](qwen3.8-flash-next/) | `ghcr.io/bpx03/qengine:2.7.2-vision` | `0,1,2` | bpx03 |
| [Qwen4-35B-A3B](qwen4-35b-a3b/) | `ghcr.io/bpx03/qengine:2.7.2-vision` | `0,1` | bpx03 |
| [DeepSeek-V4.1-Flash](deepseek-v4.1-flash/) | `ghcr.io/bpx03/qengine:2.7.2` | `0,1,2` | bpx03 |
| [GLM-5.3-Flash](glm-5.3-flash/) | `ghcr.io/bpx03/qengine:2.7.2` | `0,1,2` | bpx03 |
| [gpt-oss-120B](gpt-oss-120b/) | `ghcr.io/bpx03/qengine:2.7.2` | `0,1,2` | openai |
| [Inkling-2-Mini](inkling-2-mini/) | `ghcr.io/bpx03/qengine:2.7.2` | `0` | thinkingmachines, plus two files from bpx03 |
| [Mistral 5 Nano](mistral-5-nano/) | `ghcr.io/bpx03/qengine:2.7.2-vision` | `0,1,2` | mistralai |
| [Muse Glimmer 1.5](muse-glimmer-1.5/) | `ghcr.io/bpx03/qengine:2.7.2` | `0,1` | meta-models |

## How to use one

```bash
cd examples/<model>
# download the model first (see the README in the folder)
cp .env.example .env   # optional
docker compose up -d
curl http://127.0.0.1:8080/v1/models
```

Every example mounts the model folder read-only (`${MODELS_DIR:-./models}:/app/models:ro`), uses `gpus: all` with `QE_GPUS` picking the cards, publishes the API on `127.0.0.1:8080` by default (the server has no API keys), and keeps its own `qengine-cache` volume for GEMM tuning. The examples use the published `ghcr.io/bpx03/qengine` image, not a build from this checkout; the root `docker-compose.yml` builds from source instead. The image version is the `QENGINE_VERSION` variable in `.env` (default `2.7.2`; vision examples get the matching `-vision` tag automatically).

Model pages with the full settings for each engine: [docs/models/](../../../docs/models/).
