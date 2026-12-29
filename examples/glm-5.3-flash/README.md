# GLM-5.3-Flash with Docker Compose

QEngine GLM-5.3-Flash on `ghcr.io/bpx03/qengine:2.7.2`. One service, one model, the model mounted read-only from the host.

## Requirements

Three 24 GB cards plus about 192 GB of host RAM (the experts are pinned in host RAM). Download about 186 GB. An x86-64 CPU with AVX2. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download bpx03/GLM-5.3-Flash-INT4-QEngine --local-dir models/GLM-5.3-Flash-INT4-QEngine
```

The GLM engine runs only from this checkpoint, in QEngine's own INT4 layout. Other GLM-5.3-Flash quants, GGUF files and the original weights do not load.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-glm-5.3-flash-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
