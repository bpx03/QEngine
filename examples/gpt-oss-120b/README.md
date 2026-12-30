# gpt-oss-120B with Docker Compose

QEngine gpt-oss-120B on `ghcr.io/bpx03/qengine:2.7.2`. One service, one model, the model mounted read-only from the host.

## Requirements

Three 24 GB cards, compute capability 8.6 (RTX 3090 class; RTX 4000 runs untested). Download about 65 GB. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download openai/gpt-oss-120b --revision b5c939de --exclude "original/*" "metal/*" \
  --local-dir models/gpt-oss-120b
```

OpenAI's official checkpoint as published, read as it is: MXFP4 experts and bf16 dense weights, nothing converted. Two or four cards are accepted but untested; one card is refused.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-gpt-oss-120b-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
