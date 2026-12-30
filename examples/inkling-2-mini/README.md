# Inkling-2-Mini with Docker Compose

QEngine Inkling-2-Mini on `ghcr.io/bpx03/qengine:2.7.2`. One service, one model, the model mounted read-only from the host.

## Requirements

One 24 GB card (compute capability 8.6 only), or two with GPU P2P. Download about 20 GB in total. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download thinkingmachines/Inkling-2-Mini --revision b85c3cfa --local-dir models/Inkling-2-Mini
hf download bpx03/Inkling-2-Mini-QEngine dense8.safetensors mtp_qe.safetensors --local-dir models/Inkling-2-Mini
```

The second download puts the INT8 dense attention weights and the trained DSpark drafter next to the official checkpoint. The example runs on one card (`QE_GPUS=0`). For two cards set `QE_GPUS=0,1`; that needs GPU P2P between them.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-inkling-2-mini-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
