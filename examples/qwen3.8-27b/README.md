# Qwen3.8-27B with Docker Compose

QEngine Qwen3.8-27B on `ghcr.io/bpx03/qengine:2.7.2-vision`. One service, one model, the model mounted read-only from the host.

## Requirements

3 x 24 GB cards tuned (2 cards work, 1 card is an experiment). Download about 19.5 GB. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download RedHatAI/Qwen3.8-27B-INT4 --local-dir models/Qwen3.8-27B-INT4
```

The weights come from RedHatAI (a W4A16 INT4 pack), not from bpx03. Two small tuned files (the MTP head and the draft ranking) are fetched automatically on the first start. This example uses the `vision` image and `--vision 1` for image input; drop both to use the plain `2.7.2` image for text only.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-qwen3.8-27b-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
