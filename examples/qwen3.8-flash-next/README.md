# Qwen3.8-Flash-Next with Docker Compose

QEngine Qwen3.8-Flash-Next on `ghcr.io/bpx03/qengine:2.7.2-vision`. One service, one model, the model mounted read-only from the host.

## Requirements

2 or more cards (tuned for 3 and 2). Download about 129 GB. Host RAM: about 140 GB for the full defaults; the server starts with about 28 GB free. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download bpx03/Qwen3.8-Flash-Next-QEngine --local-dir models/Qwen3.8-Flash-Next-QE-INT4
```

This checkpoint is the supported way to run the model (converted weights, INT8 n-gram table, three small files). This example uses the `vision` image and `--vision 1` for image input; drop both to use the plain `2.7.2` image for text only.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-qwen3.8-flash-next-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
